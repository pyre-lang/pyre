//! `FlowContext` / `build_flow` (`rpython/flowspace/flowcontext.py`).

use std::rc::Rc;

use majit_charon_reader::{
    FunDecl, Llbc,
    ullbc::{Place, PlaceKind, ProjectionElem, TyRef},
};

use super::desugar::std_call::{
    AtomicClass, ParsedBorrow, Shape, ShapeElem, ShapeRoot, append_projections,
    atomic_classes_equal, dyn_index_locals_inner_first, join_atomic_class, parse_borrow_place,
    split_deref_local_projections,
};
use super::operation::clear_impossible_annotation;
use super::*;

/// Per-local captured parent and dynamic-index slots for an atomic
/// receiver (`rptr.py InteriorPtrRepr`; `rptr.py rtype_getitem` keeps
/// `ptr` and `index`). Index slots are one per `DynIndex` position, in
/// path order. Indexed by MIR local.
#[derive(Clone, Debug, Default)]
pub(in crate::front::mir) struct AtomicShadow {
    pub parent: Option<usize>,
    pub indexes: Vec<usize>,
}

/// `objectmodel.keepalive_until_here`.
pub(crate) const KEEPALIVE_UNTIL_HERE_PATH: &str =
    "rpython::rlib::objectmodel::keepalive_until_here";

/// The `(base, index)` operands of a devirtualized index call, recorded
/// for the paired `*p = v` write.
///
/// Workspace / Vec / items-pointer consumers keep the resolving-block
/// Variable plus its source MIR local (`None` for a constant operand)
/// so the write site can re-resolve through `local_var` after the
/// operand is rebound across the call's block split. Fixed-array
/// `IndexMut` sets [`Self::captured_operands`] and consumes those
/// Variables directly; `finish` threads them with `ssa.py`
/// `SSA_to_SSI` (`thread_undefined_op_operands`), so a later binding
/// of the MIR local cannot redirect the store.
/// See [`Lowering::index_elem_alias`].
#[derive(Clone)]
pub(in crate::front::mir) struct IndexElemAlias {
    pub(in crate::front::mir) base_local: Option<usize>,
    pub(in crate::front::mir) base_var: Variable,
    pub(in crate::front::mir) index_local: Option<usize>,
    pub(in crate::front::mir) index_var: Variable,
    /// Consume the call-time SSA operands. Finish threads them into
    /// block-local inputargs (ssa.py SSA_to_SSI).
    pub(in crate::front::mir) captured_operands: bool,
    /// External item bank the source-level list exposes.  This can differ
    /// from the Rust pointee spelling: `[str]` is physically `GcArray(GCREF)`
    /// but its get/set boundary is `StringRepr`.
    pub(in crate::front::mir) item_ty: ValueType,
    /// Identity the paired write must repeat, so `arr[i] = v` keys the
    /// same ARRAY as the `arr[i]` read that recorded this alias.
    pub(in crate::front::mir) array_type_id: Option<String>,
    /// The item kind when `base_var` is the header address of a `Vec` of
    /// one-word items: the paired write then calls `ll_vec_setitem_fast`.
    pub(in crate::front::mir) rust_vec: Option<majit_ir::rvec::VecItemKind>,
    /// List spelling the paired read and write narrow the base through.
    /// `None` when the base is already that list (a `Vec` / slice place).
    /// An object-items pointer is not: its descr key is
    /// [`OBJECT_REF_GCARRAY_TYPE_ID`], which `project_struct_field_type`
    /// does not read as a list, so `getitem` would stay on the
    /// classdef-less pointer.
    pub(in crate::front::mir) list_root: Option<String>,
    /// `BytesArray` / `UnicodeArray` when the paired read substituted
    /// `ll_items` (`block`) for the `{ block, len }` wrapper. The write
    /// repeats that FieldRead off the remapped wrapper (`ll_setitem_fast`).
    pub(in crate::front::mir) items_owner: Option<&'static str>,
    /// Write-only `index_mut`. `ll_setitem_fast` stores the item and does
    /// not read the old one, so the local's Variable is not an element
    /// value and `edge_args` does not pass it.
    pub(in crate::front::mir) no_element: bool,
}

/// Header of a `(*p.add(i)).field` access.
///
/// `getinteriorfield` (`rewrite_op_getinteriorfield`) addresses
/// `entries[index].field` from the GcArray object. The descr adds
/// `get_array_token`'s items offset (`array_items_base`), so the base is
/// that object, not the item pointer `entries_item_ptr` / `entry_ptr` return.
#[derive(Clone)]
pub(in crate::front::mir) enum InteriorHeader {
    /// The add base is already the array object, or `entries_item_ptr`'s
    /// argument is. Both are one MIR local.
    Local { local: usize, var: Variable },
    /// `entry_ptr(&dict)`. The use site emits `FieldRead entries` off the
    /// receiver, then the interior op off that result.
    Entries {
        recv_local: usize,
        recv_var: Variable,
        field: FieldDescriptor,
        ty: ValueType,
    },
}

/// A `ptr::add` whose result is used only as `(*dest).field`. The field
/// itself is known at the use, so the add records the header and index
/// and aliases the destination to the item pointer for every other consumer.
#[derive(Clone)]
pub(in crate::front::mir) struct InteriorFieldAlias {
    pub(in crate::front::mir) header: InteriorHeader,
    pub(in crate::front::mir) index_local: usize,
    pub(in crate::front::mir) index_var: Variable,
    /// `GcArray<Entry>` / `GcArray<Point>` for a non-generic pointee;
    /// `GcArray<rordereddict_entries::Entry<K,V>>` when the class root is
    /// instantiation-suffixed. `extract_element_type_from_str` peels the
    /// `GcArray<>` wrapper (first `<` to last `>`), so a suffixed Entry
    /// element keeps `<K,V>`. The wrapper is the length-prefixed ARRAY
    /// spelling: `nolength_from_array_type_id` is false, matching
    /// `interiorfielddescrof_keyed`.
    pub(in crate::front::mir) array_type_id: String,
}

/// `<[T]>::get` of a Copy struct fused to `i < len(s)` plus an interior
/// field alias on the Some/Continue payload (`rewrite_op_getinteriorfield`).
#[derive(Clone)]
pub(in crate::front::mir) struct FusedCopyStructGet {
    pub(in crate::front::mir) slice_local: usize,
    pub(in crate::front::mir) slice_var: Variable,
    pub(in crate::front::mir) index_local: usize,
    pub(in crate::front::mir) index_var: Variable,
    pub(in crate::front::mir) array_type_id: String,
}

/// A native conversion's temporary aggregate tail, consumed immediately after
/// MIR framestate threading. This is frontend work order, not a ClassDef or
/// per-box side table: annotation only sees ordinary variant constructors and
/// branch/join links (flowcontext.py::BlockRecorder.guessbool).
pub(in crate::front::mir) struct TaggedPairAggregateSite {
    pub(in crate::front::mir) block: BlockId,
    pub(in crate::front::mir) operation_index: usize,
    pub(in crate::front::mir) result: Variable,
    pub(in crate::front::mir) owner: String,
    pub(in crate::front::mir) payload_owner: String,
    pub(in crate::front::mir) disc: Variable,
    pub(in crate::front::mir) payload: Variable,
    pub(in crate::front::mir) payload_ty: ValueType,
    pub(in crate::front::mir) variant_ids: [Option<majit_ir::descr::StructId>; 2],
}

/// Variant table of one marked exception-class enum, recorded on the
/// discriminant alias so `SwitchInt` can emit an `isinstance` cascade.
#[derive(Clone, Debug)]
pub(in crate::front::mir) struct ExceptionDiscInfo {
    pub(in crate::front::mir) enum_path: String,
    pub(in crate::front::mir) by_discr: Vec<(i64, String)>,
    pub(in crate::front::mir) parent_of: Vec<(String, Option<String>)>,
}

/// Fresh block-input id → the predecessor Variable `FrameState.copy` minted
/// it from. Indexed by `id - base`, where `base` is the first Variable id
/// this `Lowering` can mint. `u64::MAX` is "no entry". A dst below `base`
/// is stored in `below_base` and searched linearly.
pub(in crate::front::mir) struct InputCopiedFrom {
    base: u64,
    dense: Vec<u64>,
    below_base: Vec<(u64, u64)>,
}

impl InputCopiedFrom {
    fn new(base: u64) -> Self {
        Self {
            base,
            dense: Vec::new(),
            below_base: Vec::new(),
        }
    }

    pub(in crate::front::mir) fn get(&self, id: u64) -> Option<u64> {
        if id < self.base {
            return self
                .below_base
                .iter()
                .find(|(dst, _)| *dst == id)
                .map(|(_, src)| *src);
        }
        let idx = (id - self.base) as usize;
        match self.dense.get(idx).copied() {
            Some(src) if src != u64::MAX => Some(src),
            _ => None,
        }
    }

    pub(in crate::front::mir) fn insert(&mut self, dst: u64, src: u64) {
        if dst < self.base {
            if let Some(slot) = self.below_base.iter_mut().find(|(d, _)| *d == dst) {
                slot.1 = src;
            } else {
                self.below_base.push((dst, src));
            }
            return;
        }
        let idx = (dst - self.base) as usize;
        if idx >= self.dense.len() {
            self.dense.resize(idx + 1, u64::MAX);
        }
        self.dense[idx] = src;
    }
}

pub(in crate::front::mir) struct Lowering<'a> {
    pub(in crate::front::mir) graph: FunctionGraph,
    pub(in crate::front::mir) llbc: &'a Llbc,
    /// Cross-crate struct field harvest. An Opaque scalar-word projection
    /// reads the declared name from the defining crate's harvest; `__pos_N`
    /// is only the missing-row fallback. `None` in unit tests that do not
    /// lower Opaque scalar fields.
    pub(in crate::front::mir) struct_fields:
        Option<&'a crate::front::semantic::StructFieldRegistry>,
    /// Live translation layout table. Empty in unit tests that call
    /// [`Lowering::new`] directly.
    pub(in crate::front::mir) struct_layouts: crate::codewriter::call::StructLayoutTable,
    /// Inlined variant-payload records (`expand_inline_field`). Empty
    /// until `lower_unstructured_with_static_addrs_and_attrs` assigns
    /// the caller's table; nested BindingGraphCache reflow reads it.
    pub(in crate::front::mir) inline_variant_fields: &'a [InlineVariantField],
    /// Harvested `_alloc_flavor_ = raw` structs. `get_type_flag` banks a
    /// pointer to one as an unsigned int word (`descr.py get_type_flag`).
    pub(in crate::front::mir) raw_alloc_flavor_structs: std::collections::HashSet<String>,
    /// Harvested `#[dont_look_inside]` marker set (keyed by
    /// `llbc_hints::fun_decl_hint_keys`, the same spelling
    /// `stamp_return_token` uses at the whole-program registration loop).
    /// A residual-marked inherent method must not route as
    /// `CallTarget::Method`: that surfaces `getattr(recv, method)` on a
    /// classed receiver whose classdict carries no method source, which
    /// blocks at annotate. The call-target builder declines the Method
    /// hint for a callee in this set so it routes as a `FunctionPath` the
    /// registry resolves to the same residual fnaddr.
    pub(in crate::front::mir) dont_look_inside: &'a std::collections::HashSet<String>,
    /// Harvested `specialize:memo` FunDecl keys (`llbc_hints`). A
    /// MemoTable-registered OnceLock / newtype accessor carrying this
    /// hint folds to the row payload (`objectmodel.py specialize.memo`,
    /// `specialize.py` `memo` / `all_values`). Computed once with
    /// `dont_look_inside` from the same harvest.
    pub(in crate::front::mir) specialize_memo: &'a std::collections::HashSet<String>,
    /// Membership of FunDecl paths that carry an `oopspec:` marker:
    /// this artefact's marker consts, and the program-wide harvested set.
    /// Residual `&Scalar` spills skip those callees: `jtransform.py`
    /// `handle_builtin_call` rewrites them instead of the rustc `&T`
    /// pointer ABI.
    pub(in crate::front::mir) oopspec_fns: OopspecFns<'a>,
    /// Leaves whose `struct_origins` entry `harden_duplicate_leaf_metadata`
    /// cleared. A duplicated leaf is not a class; [`adt_node_class_root_with`]
    /// paints the declaration path instead. Owned by the program build
    /// that computed `struct_origins`, and borrowed for this lowering.
    pub(in crate::front::mir) tombstoned_leaves: &'a std::collections::HashSet<String>,
    /// Gc structs and enums for this lowering. Absence is Raw.
    pub(in crate::front::mir) gc_struct_ids:
        &'a std::collections::HashSet<majit_ir::descr::StructId>,
    /// `tyref_to_value_type_with` results for this crate's sets, indexed by hash-cons type id.
    pub(in crate::front::mir) value_type_by_id:
        Option<&'a std::cell::RefCell<Vec<Option<ValueType>>>>,
    /// `_immutable_fields_` harvested once for this artefact.
    pub(in crate::front::mir) immutable_fields: &'a ImmutableFieldsTable,
    pub(in crate::front::mir) body: &'a Unstructured,
    pub(in crate::front::mir) static_addrs: crate::HostStaticAddrs<'a>,
    /// Configured receiver-type paths whose marker methods identify a
    /// `JitDriver`.  The same roots feed `jit_marker_key_from_target` in the
    /// codewriter; carrying them into the front end lets a read of the
    /// corresponding prebuilt driver const become a value constant before
    /// the nullary residual-call fallback.
    pub(in crate::front::mir) jitdriver_receiver_roots: &'a [String],
    pub(in crate::front::mir) arg_count: usize,
    /// `local_var[i] = Some(LocalValue::One(var))` once MIR local `i` has been bound to
    /// a flowspace Variable. Slot 0 is the return value, 1..arg_count
    /// are arguments, the rest are introduced lazily by the first
    /// `Assign` that writes them. Local 0 stays `None` until a Return
    /// terminator wires it up — the Return path reads MIR local 0 and
    /// drops a `Link([value], returnblock)` so we never need to mint
    /// a Variable for it.
    pub(in crate::front::mir) local_var: Vec<Option<LocalValue>>,
    /// Sorted MIR local indices whose declared type is a raw pointer to rstr `STR`.
    rstr_str_ptr_locals: Vec<usize>,
    /// Shadow slot carrying a pair's length, or a slice iterator's item
    /// pointer, across block inputargs and link args. Readers take the
    /// words from [`LocalValue`], not from this table.
    pub(in crate::front::mir) len_shadow: Vec<Option<usize>>,
    /// Extra slot carrying a window's GC owner (`rffi.get_raw_address_of_string`
    /// / list header) across block inputargs. Not a startblock ABI param.
    pub(in crate::front::mir) owner_shadow: Vec<Option<usize>>,
    /// Extra slot carrying a Repeat GC-array view's start index
    /// (`ListIteratorRepr`). Not a startblock ABI param; `FrameState.copy`
    /// / `union` forward it with the other live words.
    pub(in crate::front::mir) start_shadow: Vec<Option<usize>>,
    /// Body-derived locals that hold only a constant slice length
    /// (`FixedSizeListRepr.prepare_const`). Hydration must not pair them.
    pub(in crate::front::mir) length_only: Vec<bool>,
    /// Per-local captured parent and dynamic-index slots for an atomic
    /// receiver's copy chain (`rptr.py InteriorPtrRepr`: the parent
    /// pointer is the value, the field names are static; `rptr.py
    /// rtype_getitem` also stores the evaluated index). Threaded through
    /// block inputargs and link args like [`Self::owner_shadow`]; not a
    /// startblock ABI param.
    pub(in crate::front::mir) atomic_shadow: Vec<AtomicShadow>,
    /// Static class of each MIR local the atomic arms care about
    /// (`rptr.py InteriorPtrRepr`). Indexed by MIR local.
    pub(in crate::front::mir) atomic_class: Vec<AtomicClass>,
    /// Representative interior template of each `Interior` local, cloned
    /// from a contributing borrow (`rptr.py rtype_getattr` appends).
    pub(in crate::front::mir) atomic_template: Vec<Option<Place>>,
    /// Variables that [`Self::emit_atomic_parent_unbound`] produced: the
    /// gc null or int zero pushed for an unbound atomic slot on an edge.
    /// [`Self::atomic_captured_slot`] rejects only these, or a
    /// `FrameState.copy` of one, so a captured index of 0 is kept.
    pub(in crate::front::mir) atomic_unbound_defaults: Vec<Variable>,
    /// The local slot holding the trailing length-slot parameter of a body
    /// that returns a pair slice.
    pub(in crate::front::mir) ret_len_slot_local: Option<usize>,

    /// `raw_array[i]` is the role MIR local `i` plays in a `[T; N]` array
    /// kept in a raw item buffer (see [`raw_array_roles`]).
    pub(in crate::front::mir) raw_array: Vec<Option<RawArrayRole>>,
    /// MIR locals whose value is the address word of a slice `get` /
    /// `first` / `last` option (and `copied` / `cloned` of one). One-shot,
    /// from the body, like [`raw_array`].
    pub(in crate::front::mir) item_addr: Vec<bool>,
    /// Repeat object-pointer `[T; N]` view (`rlist.py` `FixedSizeListRepr`):
    /// the pair pointer is the GC array, not an integer items address.
    pub(in crate::front::mir) repeat_view: Vec<bool>,
    /// `slice_next_iter[opt] = Some(iter)` when `opt` is the destination of
    /// `next` on pair-slice iterator local `iter`. One-shot, from the body.
    pub(in crate::front::mir) slice_next_iter: Vec<Option<usize>>,
    /// Address-only call destinations erased after the interior-field use proof.
    /// Indexed by MIR local.
    pub(in crate::front::mir) interior_pointer_alias_calls: Vec<bool>,
    /// `block_id[i]` = FunctionGraph BlockId for MIR basic block `i`,
    /// when `i` is in the lowered closure. Incoming edges always target
    /// this entry. A bounds fork does not retarget it.
    pub(in crate::front::mir) block_id: MirBlockMap,
    /// Graph block that currently receives operations for MIR `i`. Starts
    /// equal to [`Self::block_id`]; a bounds fork moves it to the in-bounds
    /// tail so later ops and the terminator stay after the guard.
    pub(in crate::front::mir) emit_block: MirBlockMap,
    /// [`forward_reachable_mask`] of this body. Scans that classify a
    /// local from every assignment consult it and skip the rest.
    pub(in crate::front::mir) forward_reached: Vec<bool>,
    /// Locals some forward-reached `Call` terminator writes whole, for
    /// [`Self::local_is_call_dest`]; built on first query. A unique
    /// Regular call also records its argument operands so a pointer
    /// identity cast can name the place its operand names.
    pub(in crate::front::mir) call_dest_locals: std::cell::OnceCell<CallDestLocals>,
    /// Root locals of some forward-reached projected `Assign` destination,
    /// for [`Self::local_has_projected_store`]; built on first query.
    pub(in crate::front::mir) projected_store_roots: std::cell::OnceCell<bit_set::BitSet>,
    /// Predecessors of each MIR block, over the forward-reached blocks, for
    /// [`Self::block_predecessors`]; built on first query.
    pub(in crate::front::mir) block_predecessors: std::cell::OnceCell<Vec<Vec<usize>>>,
    /// MIR locals that are live when entering each block. Non-entry
    /// blocks receive these through `Block.inputargs`, and predecessor
    /// edges pass the matching current Variables via `Link.args`.
    block_live_in: Vec<LocalSet>,
    /// MIR locals this body moves out of.  A root-bracket guard among them is
    /// dropped under an initialisation flag the artefact does not carry, so
    /// its bracket is left open rather than closed on a path that may not own
    /// it (see [`moved_out_locals`]).
    pub(in crate::front::mir) root_scope_moved_locals: MovedOutLocals<'a>,
    /// Root brackets this body keeps out of its jitcode entirely
    /// (see [`RootBracketPlan`]).
    pub(in crate::front::mir) root_bracket: RootBracketPlan,
    /// rbigint owner-root handles this body lowers as the value they root
    /// (see [`OwnerRootPlan`]).
    pub(in crate::front::mir) owner_root: OwnerRootPlan,
    /// The `RBigIntGcRoot::new` call that re-roots the producer value the
    /// current call terminator is lowering (see
    /// [`Self::owner_root_reroot_call`]).
    pub(in crate::front::mir) owner_root_reroot: Option<CallPayload>,
    /// Cell local the current assignment or call writes, with its cell pointer.
    /// A lowering that binds the result directly leaves the value in `local_var`;
    /// `settle_assigned_cell` stores it in the cell.
    pub(in crate::front::mir) assigned_cell: Option<(usize, Variable)>,
    pub(in crate::front::mir) block_entry_local_var: Vec<PackedLocalRow>,
    /// Fresh block-input id → the predecessor Variable `FrameState.copy`
    /// minted it from. The target body is lowered before pass 2 writes
    /// those pairs as link args, so a use in the target reads the map.
    pub(in crate::front::mir) input_copied_from: InputCopiedFrom,
    /// Header addresses of a `Vec<PyObjectRef>`. A whole-list mutable
    /// view (`deref_mut`, `as_mut_slice`, `index_mut(RangeFull)`) aliases
    /// `&mut vec` / `&mut vec[..]` to this word. A block input copied from
    /// it is recorded too.
    pub(in crate::front::mir) object_vec_headers: std::collections::HashSet<u64>,
    /// Definitely-initialised `Vec` Drops recorded while lowering. The
    /// `ll_vec_free_*` is emitted after block links are in SSA-final form
    /// (framestate Pass 2 / monotonic `edge_args`), because
    /// `rewrite_op_free` follows the header through those links and a
    /// Pass-1 leftover inputarg position does not match a live-in link.
    pub(in crate::front::mir) pending_vec_frees:
        Vec<(BlockId, Variable, majit_ir::rvec::VecItemKind)>,
    pub(in crate::front::mir) block_entry_positional_aggregate_locals:
        Vec<std::collections::HashMap<usize, String>>,
    block_positional_seen: Vec<LocalSet>,
    block_positional_conflict: Vec<LocalSet>,
    pub(in crate::front::mir) block_entry_string_byte_view_locals: Vec<LocalSet>,
    pub(in crate::front::mir) block_byte_view_seen: Vec<LocalSet>,
    pub(in crate::front::mir) block_byte_view_conflict: Vec<LocalSet>,
    block_entry_list_view_locals: Vec<LocalSet>,
    block_list_view_seen: Vec<LocalSet>,
    block_list_view_conflict: Vec<LocalSet>,
    block_entry_whole_owner: Vec<LocalSet>,
    /// Maps each MIR local whose current binding was produced by a
    /// positional [`Rvalue::Aggregate`] (tuple / array / closure — any
    /// kind for which [`Lowering::resolve_aggregate_adt`] returns
    /// `None`) to the `owner_root` its construction-side `FieldWrite`
    /// chain used.  Such a local holds a synthetic transparent-ctor
    /// base with a `__pos_<i>` `FieldWrite` chain, so its `.N` reads
    /// must resolve to a symmetric `FieldRead __pos_<N>` in
    /// [`Lowering::resolve_place`] — carrying the *same* `owner_root` —
    /// rather than collapsing to the base Variable.  The stored owner
    /// is required because Charon's tuple `Aggregate` kind serialises
    /// as `{"Adt": [{"id": 0, "builtin": "Tuple", ..}, ..]}` (owner_root `"Adt"`)
    /// while the matching `Field` projection container serialises as
    /// `{"Tuple": N}`, so the read side cannot re-derive the
    /// construction owner from its own payload.  Excludes the
    /// `*Checked` `(value, bool)`-as-`BinOp` locals (those are bound by
    /// [`Rvalue::BinaryOp`], never an Aggregate), so their `.0` reads
    /// still fall through.
    pub(in crate::front::mir) positional_aggregate_locals: std::collections::HashMap<usize, String>,
    /// MIR locals bound by a scalar [`Rvalue::BinaryOp`] anywhere in the
    /// body.  A `*Checked (value, bool)` operation lowers to a single
    /// scalar `BinOp` (the [`Rvalue::BinaryOp`] arm), so the destination
    /// local — though MIR-typed `(numeric, bool)` — holds one scalar
    /// Variable, not a tuple.  Its `.0` projection therefore collapses to
    /// that scalar instead of extracting a tuple element; a `.1` read is
    /// the Rust overflow bit, which the JIT IR does not model, so it fails
    /// loud in [`Lowering::resolve_place`] rather than aliasing the
    /// overflow bool to the arithmetic value.  A MIR local's type is
    /// fixed, so a local bound by `BinaryOp` is a scalar at every read
    /// site (its `(numeric, bool)` type can never alias a genuine data
    /// tuple); a single function-wide set needs no per-block propagation.
    /// Distinguishes the collapse case from a genuine Ref tuple `.N` read
    /// in [`Lowering::resolve_place`].
    pub(in crate::front::mir) binop_result_locals: std::collections::HashSet<usize>,
    /// Whether this function contains a builder-form accumulator. The canonical
    /// lowering sets it directly from [`graph_has_builder_accumulator`]; ctor /
    /// append / terminal-materialisation sites then emit the
    /// `__majit_stringbuilder_{new,append,build}` markers (`flowspace_adapter` →
    /// `newstringbuilder` / `append` / `build`) instead of a parallel
    /// `ll_strconcat` graph. Whether a given local *is* such an
    /// accumulator is [`accum`](Self::accum), filled once from
    /// [`is_builder_mode_accumulator`] when this lowering starts.
    pub(in crate::front::mir) builder_mode: bool,
    /// Per-local string-builder recognizer answers for this body.
    pub(in crate::front::mir) accum: AccumulatorFacts,
    /// MIR locals bound by a devirtualized workspace `Index::index` /
    /// `IndexMut::index_mut` call, mapped to the `(base, index)`
    /// operand pair.  Those impls bottom out at raw-slice
    /// construction (`as_mut_slice` → `from_raw_parts`), which has no
    /// graph lowering, so the callsite is lowered as RPython's
    /// getarrayitem instead and the paired `*p = v` write
    /// ([`Lowering::emit_projection_write`] `Deref` arm) consults
    /// this map to emit `ArrayWrite` rather than the opaque
    /// `__deref_write` marker.  Workspace / Vec / items-pointer
    /// consumers keep the base/index as both the resolving-block
    /// Variable and their source MIR local: the write usually lands
    /// in a later block (the index call terminates its own block),
    /// where the operands have been rebound to fresh inputarg
    /// Variables, so the consumer re-resolves through `local_var` by
    /// local and only falls back to the recorded Variable for a
    /// base/index without a backing local (a constant). Fixed-array
    /// `IndexMut` records [`IndexElemAlias::captured_operands`] and
    /// consumes the call-time Variables; `finish` threads them
    /// (`ssa.py` `SSA_to_SSI`) instead of re-reading the MIR locals.
    pub(in crate::front::mir) index_elem_alias: std::collections::HashMap<usize, IndexElemAlias>,
    /// MIR locals bound by `ptr::add` or `Vec::index_mut` whose result is
    /// used only as `(*dest).field` / `(*dest).field[i]` on a struct
    /// pointee. The use emits `InteriorFieldRead` / `InteriorFieldWrite`
    /// off the recovered GcArray / list header (`getinteriorfield`), not
    /// off the item pointer. Same block-split re-resolve as
    /// [`Lowering::index_elem_alias`]: the header and index are kept as
    /// the resolving-block Variable plus the source MIR local.
    pub(in crate::front::mir) interior_field_alias:
        std::collections::HashMap<usize, InteriorFieldAlias>,
    /// Option dest of a fused Copy-struct `<[T]>::get`, bound to `i < len`.
    pub(in crate::front::mir) fused_copy_struct_get:
        std::collections::HashMap<usize, FusedCopyStructGet>,
    /// ControlFlow dest of `Try::branch` of a fused get dest.
    pub(in crate::front::mir) fused_copy_struct_get_cf: std::collections::HashMap<usize, usize>,
    /// Same-body MIR locals whose `ptr::add` dest is a first-class GcArray
    /// element (`getitem`). Address-of `(*dest).field` consults this set.
    /// Not a cross-call side table.
    pub(in crate::front::mir) interior_elem_locals: std::collections::HashSet<usize>,
    /// MIR locals bound by `_i = &place` / `&raw place`, mapped to the place
    /// they borrowed, for the place-addressed consumers of a borrow (`*p = v`,
    /// `core::mem::{replace,swap,take}`, raw / scalar alias paths). The atomic
    /// `load` / `store` arms do not read it: they take the borrowed place from
    /// the reaching definitions and the parent from
    /// [`Self::atomic_shadow`].
    ///
    /// Only locals outside [`Lowering::multi_assigned_locals`] enter, the
    /// same restriction [`Lowering::const_discriminant_locals`] carries:
    /// this map is not a flow-state.
    pub(in crate::front::mir) atomic_ref_place: std::collections::HashMap<usize, Place>,
    /// Locals that hold a MutRef cell: `&mut T` parameters whose `T` is a
    /// GC reference, whole-local copies of those, the Some payload of an
    /// [`Self::gc_mut_ref_option_params`] member, and a reborrow
    /// (`&mut *p` / `&TwoPhaseMut *p` / `&*p`) of a member. The local
    /// holds the one-field cell, not the reference word.
    ///
    /// `_trace` unwraps `operr: Option<&mut OperationError>` then
    /// reborrows it for `reload` / `normalize_exception`
    /// (`executioncontext.py` `_trace`). The Option formal is the
    /// same cell, nullable (`gc_mut_ref_input_stamp`).
    pub(in crate::front::mir) gc_mut_ref_params: std::collections::HashSet<usize>,
    /// Parameter locals declared `Option<&mut T>` whose payload occupies
    /// a MutRef cell. The Option word is that cell, nullable; members
    /// are not `&mut T`, so [`Lowering::gc_mut_ref_param_root`] keeps
    /// naming only `&mut T`.
    pub(in crate::front::mir) gc_mut_ref_option_params: std::collections::HashSet<usize>,
    /// Flow-carried `MutRef` cell provenance per tuple or tuple-borrow slot
    /// (`SomeTuple.union`). `None` before initialization or when empty in
    /// framestate mode.
    pub(in crate::front::mir) gc_mut_ref_tuple_fields: Vec<Option<TupleCellProvenance>>,
    /// What each `&mut` GC local borrows at this point of the block
    /// (`FrameState.union` merges it). `None` before an assignment.
    pub(in crate::front::mir) borrow_referents: Vec<Option<BorrowReferent>>,
    /// Locals declared `&mut T` of a GC reference; only they have a
    /// [`Self::borrow_referents`] entry.
    pub(in crate::front::mir) gc_mut_ref_locals: bit_set::BitSet,
    /// Locals with more than one definition. A parameter's entry value is one.
    pub(in crate::front::mir) reassigned_locals: bit_set::BitSet,
    /// Some operation reads a Variable captured at a borrow, so it may name
    /// one of an earlier block (`ssa.py` `SSA_to_SSI`).
    pub(in crate::front::mir) captured_borrow_locals_used: bool,
    /// Tuple locals with one construction that are argument 1 of an
    /// Fn-family call.
    pub(in crate::front::mir) fn_family_args_tuples: bit_set::BitSet,
    /// True while [`Self::lower_framestate`] is lowering per-block flowstates
    /// (overwrites rather than monotonic exact-mask merges on reassignment).
    pub(in crate::front::mir) in_framestate: bool,
    /// Loop-header slots to seed generalized when the body is lowered
    /// (`FlowContext.mergeblock` records the generalized block).
    pub(in crate::front::mir) widened_header_slots: Vec<WidenedHeaderSlot>,
    /// A back edge that disagreed with the header the body was lowered against.
    pub(in crate::front::mir) header_to_widen: Option<WidenedHeaderSlot>,
    /// Function-local primitive scalars whose address is a raw scalar
    /// pointer argument. `local_var` holds the Char-varsize cell pointer;
    /// reads `raw_load`, writes `raw_store`.
    pub(in crate::front::mir) cell_locals: bit_set::BitSet,
    pub(in crate::front::mir) cell_descr: Vec<Option<CellDescr>>,
    pub(in crate::front::mir) cell_has_storage_live: bit_set::BitSet,
    /// Residual `&T` of a parameter or field: extra Char-varsize slots
    /// freed at every modeled function exit (`ScopedAlloc` of caller
    /// storage).
    pub(in crate::front::mir) function_scope_cells: Vec<FunctionScopeCell>,
    /// MIR locals bound to a `core::sync::atomic::Ordering` value, mapped to
    /// the variant's name.
    ///
    /// Charon does not hand the ordering to `load` / `store` as a constant
    /// operand: it assigns `_i = Ordering::<V>` as a fieldless-enum
    /// `Aggregate` and passes `move _i`, so the variant is only knowable from
    /// that statement.  [`Lowering::is_atomic_store`]'s arm folds a `Relaxed`
    /// store of any field, and a `Release` store of a quasi-immutable field
    /// whose descr carries `store_is_release` so the setfield is the Release
    /// store (the store twin of the Acquire `?` load fold).  A Release store
    /// of any other field, SeqCst, and AcqRel stay the residual call.  A
    /// reaching borrow whose parent was not captured, or whose reaching
    /// templates disagree, is Unsupported rather than a fold.
    /// Which makes reading the WRONG variant a dropped barrier, so this map
    /// carries the single-assignment restriction for the same reason
    /// [`Lowering::atomic_ref_place`] does.
    pub(in crate::front::mir) atomic_ordering_locals: std::collections::HashMap<usize, String>,
    /// `FunctionDesc.cachedgraph` for this lowering. `None` outside the
    /// whole-program walk.
    pub(in crate::front::mir) spec:
        Option<&'a std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    /// This body is a `cachedgraph` copy, so clause refs have been
    /// replaced and a `TraitImpl` call names the impl method.
    pub(in crate::front::mir) spec_body: bool,
    /// Loaded artefacts of this program. An Opaque-imported generic
    /// enqueues its spec on the crate that holds the body.
    pub(in crate::front::mir) cross_crate:
        Option<&'a dyn crate::front::clause_spec::CrossCrateLookup>,
    /// Concrete `generics.types` / `const_generics` of this `cachedgraph`
    /// copy. Empty outside a spec body. `size_align_const_from_tyexpr`
    /// substitutes leftover depth-0 `TypeVar`s with these.
    pub(in crate::front::mir) spec_types: &'a [serde_json::Value],
    pub(in crate::front::mir) spec_const_generics: &'a [serde_json::Value],
    /// MIR locals whose enum discriminant is a translation-time
    /// constant: single-assignment locals bound by an always-`Ok`
    /// decomposed conversion ([`Lowering::try_lower_usize_try_from`]).
    /// `Rvalue::Discriminant` on such a local emits `ConstInt(tag)`
    /// instead of the synthetic FieldRead, which lets the
    /// `lower_switch` Constant fold drop the statically dead
    /// `Err`/panic arm even though MIR calls terminate their block
    /// (the switch always sits in a successor block).  Only locals
    /// outside [`Lowering::multi_assigned_locals`] enter this map, so
    /// a re-bound local can never carry a stale tag.
    pub(in crate::front::mir) const_discriminant_locals: std::collections::HashMap<usize, i64>,
    /// Integer fields of a single-assignment local bound to a multi-field
    /// integer NamedConst. Indexed by MIR local. A field projection emits
    /// the literal; reading the local as one word is refused. The whole
    /// struct is not a flow op: an unregistered nullary call of the const
    /// would still fail annotation.
    pub(in crate::front::mir) const_struct_fields: Vec<Option<Vec<u64>>>,
    /// MIR locals assigned more than once anywhere in the body
    /// (statement assigns + call destinations).  Guard set for
    /// [`Lowering::const_discriminant_locals`].
    pub(in crate::front::mir) multi_assigned_locals: std::collections::HashSet<usize>,
    /// Locals whose value the body can change through a mutable borrow of
    /// the local itself (`&mut l` / `&raw mut l`).  Whole-body set from
    /// [`compute_mutably_borrowed_locals`]; no `Assign` names the local
    /// for such a write, so these locals have no single definition.
    pub(in crate::front::mir) mutably_borrowed_locals: std::collections::HashSet<usize>,
    /// String variables whose Rust source obtained a `&[u8]` through
    /// `str`/`Wtf8::as_bytes`. RPython stores UTF-8/WTF-8 in a byte string,
    /// where `ord(s[i])` is the scalar byte read; the consumer gate below
    /// uses this provenance to emit exactly that pair of flowspace ops.
    /// Restored per block from [`Lowering::block_entry_string_byte_view_locals`],
    /// same shape as [`Lowering::positional_aggregate_locals`].
    pub(in crate::front::mir) string_byte_view_locals: Vec<usize>,
    /// Const `[u8; N]` byte-string literals and their Ref / Unsize aliases
    /// (`rstr.py` `ll_stritem_nonneg`). Subset of
    /// [`Self::string_byte_view_locals`]; a W1 STR owner is not this set.
    /// Whole-body census from [`const_byte_str_view_locals`]: a local is
    /// marked only when every member of its copy-component is
    /// single-assignment and immutable.
    pub(in crate::front::mir) const_byte_str_locals: Vec<bool>,
    /// Shared `&[u8]` locals that alias a W2 list owner (`Vec<u8>` /
    /// `Box<[u8]>` / `&mut [u8]`). One list word; converted to a window
    /// only at a window boundary. Restored per block from
    /// [`Lowering::block_entry_list_view_locals`].
    pub(in crate::front::mir) list_view_locals: Vec<usize>,
    /// Body-local `&mut [u8]` pair whose `{ptr, len}` is exactly the whole
    /// list owner (`rlist.py` `ll_items` / `ll_length`). Per-block entry
    /// facts come from a forward MUST dataflow
    /// ([`Lowering::compute_block_entry_whole_owner`]); lowering only
    /// reads those sets and applies the shared classifier in-block. A
    /// one-word sink of the pair reads this owner, never the CCHARP data
    /// word.
    pub(in crate::front::mir) whole_owner: Vec<bool>,
    /// Per-local: the list-view owner is a fixed-size list (`Box<[u8]>` /
    /// `[u8; N]`). Whole-body, from [`body_owner_view_locals`].
    pub(in crate::front::mir) list_view_fixed: Vec<bool>,
    /// Per-local: the list-view owner is a kind-None native `Vec` header
    /// (`*mut Vec<u8>`, `&*ptr`, `&Vec<u8>`/`&mut Vec<u8>` param or return).
    /// Whole-body, from [`body_owner_view_locals`].
    pub(in crate::front::mir) list_view_native_vec: Vec<bool>,
    /// Per-local: mirrors `native_vec_header_locals` (24-byte native
    /// `{cap, ptr, len}` `Vec<T>` header locals — never owned by-value
    /// `Adt(Vec<T>)` locals or borrows of them). Whole-body, from
    /// [`native_vec_header_locals`].
    pub(in crate::front::mir) native_vec_header_locals: Vec<bool>,
    /// Field-read results whose declared type is an inline fat pointer
    /// (`Box<[T]>`, `Box<str>`, `Box<dyn Trait>`). The length is the
    /// metadata word and an index uses the data word; neither is a
    /// length-prefixed GcArray. One field feeds both uses, so the mark
    /// sits on the result variable rather than on the shared read.
    pub(in crate::front::mir) fat_box_vars: Vec<Variable>,
    /// Field reads of a by-value `String` attr on a marked exception
    /// class. The word is rstr `Ptr(STR)`, not a rust-heap
    /// `{cap, ptr, len}` header.
    pub(in crate::front::mir) exception_rstr_attr_vars: Vec<Variable>,
    /// Result ids of calls that passed one of those attrs into a
    /// rust-heap `String` ABI. `finish` rejects the graph when that
    /// call is still a `Call` after format collapse.
    pub(in crate::front::mir) rust_heap_string_attr_call_results: Vec<u64>,
    /// Nesting of Field/Index projections whose inner place is being
    /// resolved. FieldRead further-projected is
    /// `field_read_result_is_later_base` at jtransform (the result is a
    /// later FieldRead/FieldWrite base). ArrayRead `taken_by_address`
    /// is `ITEM_TYPE` being a ContainerType (`rptr.py` `rtype_getitem`)
    /// at any depth.
    pub(in crate::front::mir) projection_base_depth: u32,
    /// MIR locals bound by [`Lowering::is_prebuilt_once_lock_get_or_init`].
    /// Each holds the `&usize` a `OnceLock<usize>` singleton hands back, and
    /// its word is the registered GC object, so a later `*local as *mut T`
    /// is that reference unchanged rather than a `cast_int_to_ptr`.
    pub(in crate::front::mir) prebuilt_once_value_locals: Vec<usize>,
    /// MIR locals holding the `ll_items(l)` view returned by the string-list
    /// slice adapters, each paired with the list's LOGICAL length.  Rust
    /// spells the element as a concrete raw pointer, but both byte and
    /// unicode strategies expose the same external `str` over one internal
    /// `GcArray(GCREF)`.
    ///
    /// The pair exists because the fold drops the fat slice's second word.
    /// That word is `l.length`, which upstream keeps strictly apart from the
    /// array header's `ll_fixed_length` / `arraylen_gc`
    /// (`rlist.py, 395-397`: `ll_length` reads `l.length` while
    /// `ll_getitem_fast` asserts against it).  A `Rvalue::Len` over one of
    /// these locals answers with the recorded length, never with `__len` of
    /// the header, which is the CAPACITY.
    pub(in crate::front::mir) string_array_view_locals: Vec<(usize, Variable)>,
    /// Twin of [`Self::string_array_view_locals`] for `IntArray` /
    /// `FloatArray` slice views. Float pair slices are outside
    /// [`PAIR_SLICE_ITEM_KINDS`], so a length read of the `[f64]` view
    /// would otherwise be `ll_fixed_length` of the items block.
    pub(in crate::front::mir) numeric_array_view_locals: Vec<(usize, Variable)>,
    /// `(header, items, len)` of a kind-None native Vec already split by
    /// `pair_of_native_vec` (`rlist.py` `ll_items` / `ll_length`). A later
    /// list-view copy or return wrapping reuses this window instead of
    /// pairing the header or the items word again.
    pub(in crate::front::mir) native_vec_windows: Vec<(Variable, Variable, Variable)>,
    /// Locals that held that header when it was split. Successor copies
    /// of the header are different Variables; the local index still
    /// names the window.
    pub(in crate::front::mir) native_vec_window_locals: Vec<(usize, Variable, Variable)>,
    /// Result `Variable`s of calls to callees whose declared result is
    /// `Result<T, PyError>`.  Each
    /// heads a `Try::branch` diamond that
    /// [`crate::front::result_exc::rewire_result_exc_call_sites`]
    /// rewires into `ExitSwitch::LastException` exits after the body
    /// lowering completes.  The paired `Option<String>` is the callee's
    /// per-instantiation `<…>` suffix (Ref-shaped payloads only) keying
    /// the rebuilt `Ok`/`Err` shells' ClassDef per instantiation.
    pub(in crate::front::mir) result_exc_call_results: Vec<crate::front::result_exc::ResultExcCall>,
    /// [`Self::result_exc_call_results`] entries that are a `SomePtr.call`
    /// of a class-backed Ok payload; their normal edge takes
    /// `cast_base_ptr_to_instance` after the exception-link rewrite.
    pub(in crate::front::mir) lowlevel_payload_recasts:
        Vec<crate::front::result_exc::LowLevelPayloadRecast>,
    /// Fallible rbigint residual sites (`jit_bigint_toint` OverflowError,
    /// division ZeroDivisionError). The rewrite (`front::result_exc`) stamps
    /// `LastException` after the body lowers. Sibling of
    /// [`Self::result_exc_call_results`]; `RBigIntError` is not an
    /// [`crate::ErrorCarrierSpec`].
    pub(in crate::front::mir) fallible_rbigint_sites:
        Vec<crate::front::result_exc::FallibleRbigintSite>,
    /// `Result<T, RBigIntError>::unwrap_or` sites fused onto the recorded
    /// rbigint residual's typed catch (`CarrierCatchKind::JoinDefault`).
    pub(in crate::front::mir) rbigint_combinator_sites:
        Vec<crate::front::result_exc::CarrierCombinatorSite>,
    /// Foreign `Option::ok_or_else(opt, closure)` results consumed immediately
    /// by `?`, recorded for the combined value-or-exception rewrite in
    /// [`crate::front::result_exc::rewire_option_ok_or_else_try_sites`].
    /// This cannot share `result_exc_call_results`: the Option combinator is
    /// not itself a translated scoped callee, so its `Result` shell must be
    /// removed together with the Option select.
    pub(in crate::front::mir) option_ok_or_else_try_sites:
        Vec<crate::front::result_exc::OptionOkOrElseTrySite>,
    /// Carrier `Result<T, PyError>` combinator sites (`unwrap_or` / `expect`
    /// / `unwrap`) fused by
    /// [`crate::front::result_exc::rewire_carrier_combinator_sites`] into the
    /// call's `LastException` join before the caller rule can catch-and-rewrap
    /// the call. `expect` / `unwrap` raise the implicit `AssertionError`
    /// (`core` `Result::expect`; `simplify.py` `remove_assertion_errors`;
    /// `interp_deque.py` `W_Deque.trimleft` / `popleft`).
    pub(in crate::front::mir) carrier_combinator_sites:
        Vec<crate::front::result_exc::CarrierCombinatorSite>,
    /// Dest-is-carrier `map_err` sites. The rewrite runs after
    /// `result_exc` hung LastException: Ok forwards T, Err calls the
    /// mapper and raises. A plain Result dest is the extracted helper.
    pub(in crate::front::mir) result_map_err_sites:
        Vec<crate::front::result_map_err::ResultMapErrSite>,
    /// `Iterator::next()` call results (`Option<T>`-typed) recorded for
    /// the `next`-diamond rewiring pass (`front::iter_next`) that runs
    /// after the body lowering completes.  The paired [`ValueType`] is the
    /// element `T` with the `&` a slice iterator adds peeled off — the only
    /// place the element's kind is still readable, since the fold's op
    /// carries the iterator and not the container's item type.
    pub(in crate::front::mir) next_call_results: Vec<(Variable, ValueType)>,
    /// How a `Wtf8CodePoints` item is built from the integer code point.
    /// Every such iterator has the one item type `CodePoint`.
    pub(in crate::front::mir) code_point_payload: Option<crate::front::wtf8_nth::NthPayload>,
    /// `Map::collect` construction sites recorded for the loop rewrite
    /// `front::iter_adapter` synthesizes before the `next`-diamond runs
    /// (see [`crate::front::iter_adapter::MapCollectSite`]).
    pub(in crate::front::mir) map_collect_sites: Vec<crate::front::iter_adapter::MapCollectSite>,
    /// `Iterator::any` construction sites recorded for the early-exit
    /// loop rewrite `front::iter_adapter` synthesizes beside Map::collect
    /// (see [`crate::front::iter_adapter::IteratorAnySite`]).
    pub(in crate::front::mir) iterator_any_sites: Vec<crate::front::iter_adapter::IteratorAnySite>,
    /// `Iterator::find` / `position` construction sites recorded for the
    /// Option-result loop rewrite (`IteratorFindSite`).
    pub(in crate::front::mir) iterator_find_sites:
        Vec<crate::front::iter_adapter::IteratorFindSite>,
    /// `Iterator::position` construction sites recorded for the counted
    /// early-exit loop rewrite `front::iter_adapter` synthesizes beside
    /// `Iterator::any` (see [`crate::front::iter_adapter::IteratorPositionSite`]).
    pub(in crate::front::mir) iterator_position_sites:
        Vec<crate::front::iter_adapter::IteratorPositionSite>,
    /// `i64::checked_{add,sub,mul}()` call sites (`Option<i64>`-typed)
    /// recorded for the checked-arith rewiring pass
    /// (`front::checked_arith`) that runs after the body lowering
    /// completes, rewriting each into an `*_ovf` op + OverflowError edge.
    /// Owners travel with the result so the general Some/None join can
    /// run when the match / paired `ok_or_else` rewrites decline.
    pub(in crate::front::mir) checked_arith_call_results:
        Vec<crate::front::checked_arith::CheckedArithSite>,
    /// List-family `Vec::pop()` call results (`Option<T>`-typed) recorded
    /// for the vec-pop rewiring pass (`front::vec_pop`) that runs after
    /// the body lowering completes, rewriting each residual into a raising
    /// `[__vec_pop]` marker + IndexError edge (`rlist.py`
    /// `rtype_method_pop` / `ll_pop_default`).
    pub(in crate::front::mir) vec_pop_call_results: Vec<Variable>,
    /// `Option::ok_or_else` continuations that may directly consume one of
    /// the signed checked-arith results above.  Type-owned closure/Result
    /// metadata is captured here so `front::checked_arith` can fuse that
    /// continuation into the `*_ovf` normal/overflow edges.
    pub(in crate::front::mir) checked_arith_ok_or_else_sites:
        Vec<crate::front::checked_arith::CheckedArithOkOrElseSite>,
    /// Unsigned `usize::checked_{add,mul}()` call sites (`Option<usize>`-
    /// typed) recorded for the native-overflow rewiring pass
    /// (`front::checked_arith_uint`) that runs after `front::checked_arith`,
    /// replacing each residual with `uint_mul_high`/`uint_lt`-based overflow
    /// tests + a virtualized `Option`.  Kept separate from
    /// `checked_arith_call_results` because the overflow test is the
    /// unsigned wrap (`uint_mul_high` / `uint_lt` / `uint_gt`) rather
    /// than `*_ovf`, and the site carries the operand atom width.
    pub(in crate::front::mir) checked_arith_uint_sites:
        Vec<crate::front::checked_arith_uint::CheckedArithUintSite>,
    pub(in crate::front::mir) tagged_pair_aggregate_sites: Vec<TaggedPairAggregateSite>,
    /// `Layout::from_size_align(size, const_align).ok()` call sites
    /// (`Option<Layout>`-typed) recorded for the native bound-check rewiring
    /// pass (`front::from_size_align`), which replaces the `from_size_align` +
    /// `ok` residual pair with a `uint_lt` bound test + a virtualized nested
    /// `Option<Layout>` aggregate.  The `Option`/`Some`/`Layout` owners and the
    /// payload type are resolved here from the `.ok()` destination type.
    pub(in crate::front::mir) from_size_align_sites:
        Vec<crate::front::from_size_align::FromSizeAlignSite>,
    pub(in crate::front::mir) from_size_align_expect_sites:
        Vec<crate::front::from_size_align::FromSizeAlignExpectSite>,
    /// `Layout::from_size_align(size, align)` producers (`Result<Layout, _>`),
    /// rewritten independently of a following `.ok()` / `.expect()` combinator.
    pub(in crate::front::mir) from_size_align_call_sites:
        Vec<crate::front::from_size_align::FromSizeAlignCallSite>,
    /// `Layout::size` / `Layout::align` field accessors on a virtualized Layout.
    pub(in crate::front::mir) layout_accessor_sites:
        Vec<crate::front::from_size_align::LayoutAccessorSite>,
    /// `cast_ptr_to_int` results of [`Self::leftover_f1_array_unsize_source`],
    /// checked by [`Self::note_moving_f1_array_storage`] on the finished graph.
    pub(in crate::front::mir) f1_array_addresses: Vec<Variable>,
    /// `<[T]>::first(slice)` call sites recorded for the length-checked
    /// `Option<&T>` diamond the `front::slice_first` post-pass synthesizes
    /// after the body lowering completes (see
    /// [`crate::front::slice_first::SliceFirstSite`]).
    pub(in crate::front::mir) slice_first_sites: Vec<crate::front::slice_first::SliceFirstSite>,
    /// `<[T]>::get(slice, i)` call sites recorded for the bounds-checked
    /// `Option<&T>` diamond the `front::slice_get` post-pass synthesizes
    /// after the body lowering completes (see
    /// [`crate::front::slice_get::SliceGetSite`]).
    pub(in crate::front::mir) slice_get_sites: Vec<crate::front::slice_get::SliceGetSite>,
    /// `<[u8]>::is_ascii(slice)` call sites recorded for the
    /// `rutf8.check_ascii` rewrite (`first_non_ascii_char(s) < 0`) the
    /// `front::slice_ascii` post-pass applies after body lowering (see
    /// [`crate::front::slice_ascii::SliceIsAsciiSite`]).
    pub(in crate::front::mir) slice_is_ascii_sites:
        Vec<crate::front::slice_ascii::SliceIsAsciiSite>,
    /// `{u64,usize}::saturating_mul` (unsigned high-word clamp) and
    /// `{i64,isize}::saturating_mul` (`mul_ovf` + sign-xor clamp) call
    /// results recorded for `front::saturating_mul` after body lowering.
    pub(in crate::front::mir) saturating_mul_sites: Vec<Variable>,
    /// `core::intrinsics::saturating_add` sites recorded for the clamp
    /// diamond `front::saturating_intrinsic` synthesizes after body
    /// lowering (same post-pass as `saturating_mul`).
    pub(in crate::front::mir) saturating_add_sites:
        Vec<crate::front::saturating_intrinsic::SaturatingAddSite>,
    /// `core::intrinsics::saturating_sub` sites recorded for the clamp
    /// diamond `front::saturating_intrinsic` synthesizes after body
    /// lowering (same post-pass as `saturating_mul`).
    pub(in crate::front::mir) saturating_sub_sites:
        Vec<crate::front::saturating_intrinsic::SaturatingSubSite>,
    /// Exclusive int-`Range { start, end }` aggregates (`for _ in a..b`)
    /// and inclusive `RangeInclusive::new(a, b)` calls (`for _ in a..=b`)
    /// recorded for the `range()` / `range(a, b + 1)` + list-iter divert
    /// the `front::range_iter` post-pass synthesizes so the `next`-diamond
    /// folds the loop (see [`crate::front::range_iter::RangeNewSite`]).
    pub(in crate::front::mir) range_iter_new_sites: Vec<crate::front::range_iter::RangeNewSite>,
    /// RangeFrom aggregates retained for the orthodox
    /// `getslice(start, None)` rewrite. The slice-index consumer proves the
    /// bound is a `usize`, hence non-negative as required by RPython's
    /// `decompose_slice_args`.
    pub(in crate::front::mir) slice_index_rangefrom_sites:
        Vec<crate::front::slice_index::SliceIndexRangeFromSite>,
    /// RangeTo aggregates retained as candidates for the slice-index
    /// recognizer. The end's unsigned coloring is captured from MIR here,
    /// before the operand can become a block inputarg.
    pub(in crate::front::mir) slice_index_rangeto_sites:
        Vec<crate::front::slice_index::SliceIndexRangeToSite>,
    /// Full `Range { start, end }` aggregates retained for the orthodox
    /// `getslice(start, stop)` rewrite.  The same aggregate may also be a
    /// `range_iter` candidate; both passes are consumer-gated.
    pub(in crate::front::mir) slice_index_range_sites:
        Vec<crate::front::slice_index::SliceIndexRangeSite>,
    /// Option/Result combinators whose body is a discriminant switch (plus an
    /// optional closure `call_once`).  Captured here so the post-pass can
    /// replace the opaque core residual with the if/else the flow graph
    /// would have had if the source had been written that way.
    pub(in crate::front::mir) disc_combinator_sites: Vec<DiscCombinatorSite>,
    /// `Try::branch(res)` sites whose receiver is a non-carrier `Result`.
    /// Option `?` is a regular call of the extracted `core::option::<Impl>::branch`
    /// body. Exception-carrier Results stay on [`Lowering::result_exc_call_results`].
    pub(in crate::front::mir) result_try_sites: Vec<ResultTrySite>,
    /// Result-var ids of one-word niche `Option` discriminant reads folded to
    /// a pointer null-test (`ne(base, null_mut())`, `build_rvalue`
    /// `Rvalue::Discriminant` niche arm).  Such a discriminant is a `SomeBool`
    /// (the `ne` result), so a `SwitchInt` terminator on it must close with
    /// `ExitCase::Bool` — not `ExitCase::Const(Int)` — or the bool exitswitch
    /// disagrees with its exitcases at rtype (`BoolRepr::convert_const(Int)`
    /// → "not a bool").  `lower_switch` consults this set to route the
    /// terminator through the `If` (`set_branch`) bool path; genuine
    /// two-variant enum tag switches (real `__discriminant` reads) are absent
    /// and keep the `Int`-exitcase path.
    pub(in crate::front::mir) niche_disc_vars: std::collections::HashSet<u64>,
    /// Marked exception-class discriminant aliases. The key is the
    /// scrutinee variable. Remap copies the entry onto the new id and
    /// keeps the old one. `lower_switch` reads it before the niche test.
    pub(in crate::front::mir) exception_disc_vars:
        std::collections::HashMap<u64, ExceptionDiscInfo>,
    /// Blocks `lower_exception_class_switch` inserted between a MIR
    /// `SwitchInt` and its variant arms. They are not MIR blocks, so
    /// framestate's successor walk has to follow them or the arms look
    /// unreached.
    pub(in crate::front::mir) exception_cascade_blocks: Vec<BlockId>,
    /// Source GC pointer of each `cast_ptr_to_int` / `p as usize` result.
    /// A following `cast_int_to_ptr` is `jtransform.py rewrite_op_cast_opaque_ptr`.
    pub(in crate::front::mir) cast_ptr_to_int_src: std::collections::HashMap<Variable, Variable>,
    /// `r_uint` result of `p as usize` when `p` is already the signed address
    /// of a Raw struct (`history.getkind`). Not a GC pointer, so it must not
    /// join [`Self::cast_ptr_to_int_src`]: that map folds `as *mut T` back to
    /// the source. `GcRef` construction still retypes this address.
    pub(in crate::front::mir) raw_address_uint_src: std::collections::HashMap<Variable, Variable>,
    /// Transparent `GcRef(p as usize)` results. The wrapper's Rust field is
    /// `usize`, but `GcRef::NULL` is `ConstRefNull` (`Ptr(GCREF)`), so the
    /// constructed word has to stay that pointer. `rgc.cast_ptr_to_adr`
    /// keeps the address kind the same way.
    pub(in crate::front::mir) pointer_word_vars: std::collections::HashSet<Variable>,
    /// Reads of an erased `OwnerRootGuard` word. `get().0 as *mut T` names
    /// the wrapper's `usize` field, but the stored word is the reference
    /// `new` wrote. A `cast_int_to_ptr` of that read would take the integer
    /// bank, which does not hold the reference.
    pub(in crate::front::mir) guard_word_vars: std::collections::HashSet<Variable>,
    /// Enum tag sites whose native header provenance can become visible only
    /// after SSI edges close (`InteriorPtrRepr` through a tuple/phi).
    pub(in crate::front::mir) native_header_tag_sites: Vec<(Variable, TyRef)>,
    /// Arrays that received a [`Self::pointer_word_vars`] store. A later
    /// `getitem` is that same word, not the wrapper's inner integer.
    pub(in crate::front::mir) pointer_word_arrays: std::collections::HashSet<Variable>,
    /// Destinations of a rewritten `RefCell::borrow` / `borrow_mut` /
    /// `get_mut` (`FieldRead value`). A following `Ref::deref` of that
    /// dest is `same_as`: the register already holds the payload, not a
    /// `Ref` guard.
    pub(in crate::front::mir) refcell_payload_vars: Vec<Variable>,
    /// Dest locals of a GC-root registration this body erased. `Drop` of
    /// a bare local in the set is nothing.
    pub(in crate::front::mir) erased_gc_root_locals: std::collections::HashSet<usize>,
    /// Per-crate memo of [`gc_root_registration::root_registration_effect`].
    pub(in crate::front::mir) gc_root_effects: Option<&'a gc_root_registration::EffectMemo>,
    /// [`gc_root_registration::locals_only_dropped`] for this body.
    pub(in crate::front::mir) gc_root_only_dropped: Option<Vec<bool>>,
    /// Unsize `VTable(TraitImpl { id }, _)` recorded against the data-word
    /// [`Variable`] the dest aliases. `local_var` Use / Ref(Deref) copies
    /// share that Variable, so the key is enough; block-input copies walk
    /// [`Self::input_copied_from`] (and are copied in
    /// [`Self::note_copied_block_inputs`]).
    pub(in crate::front::mir) unsize_vtable_impl: std::collections::HashMap<u64, u64>,
    /// Startblock Repr instantiation (`bindinputargs`). All-`One` is today's
    /// harvest graph.
    pub(in crate::front::mir) input_bindings: BindingKey,
    /// FunDecl id of this graph (`notify` caller identity).
    pub(in crate::front::mir) fn_id: u64,
    /// Specialize leaf of this graph (`FunctionDesc.cachedgraph` key).
    /// Harvest all-One is empty; a spec copy is `spec_leaf`.
    pub(in crate::front::mir) cache_leaf: String,
    /// `FunctionDesc.cachedgraph` for this lowering session.
    pub(in crate::front::mir) binding_graphs:
        Option<&'a std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
    /// Join of `_0` at every `TermKind::Return` (`binding(getreturnvar())`).
    pub(in crate::front::mir) return_merge: InteriorMerge,
    /// A union absorbed a pending callee's `Impossible` binding
    /// (`reflowfromposition` of that join).
    pub(in crate::front::mir) impossible_union: std::cell::Cell<bool>,
}

/// Two startblock Inputs for a residual tagged `Option<*mut T>` formal:
/// discriminant then payload (`descr.py get_call_descr` one register per
/// lltype word). The MIR local binds the payload (niched overlay).
fn emit_tagged_raw_option_startblock_inputs(
    graph: &mut FunctionGraph,
    input_ops: &mut Vec<SpaceOperation>,
    startblock_args: &mut Vec<Variable>,
    name: &str,
    local_index: usize,
    payload: Variable,
    payload_ty: ValueType,
    payload_class_root: Option<String>,
) {
    let disc = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    let disc_name = format!("{name}__discriminant");
    graph.name_value_var(&disc, disc_name.clone());
    input_ops.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::Input {
            name: disc_name,
            ty: ValueType::Int,
            class_root: None,
            param: Some(crate::model::InputParam::TaggedOptionDisc(local_index)),
        },
    });
    startblock_args.push(disc);
    input_ops.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::Input {
            name: name.to_string(),
            ty: payload_ty,
            class_root: payload_class_root,
            param: Some(crate::model::InputParam::TaggedOptionPayload(local_index)),
        },
    });
    startblock_args.push(payload);
}

/// `rtyper.py` `setconcretetype` of a parameter from `FUNC.ARGS`.
/// Parameters are minted `Unknown`; `getcalldescr` maps that cell to
/// `'r'` (`resolve_non_void_arg_types_from_vars`). Stamp the Input bank
/// here so a skipped-rtyper graph still matches, except `Ref`: a missing
/// cell is the by-value struct (`operand_is_already_raw_pointer`). A
/// `GcRef`/`Ptr` stamp would skip the raw-owned box rewrite of a moved
/// raw-flavor attr. A raw `Ptr` (`&CodeObject`, `*const CellFamily`)
/// stays a pointer in the dual-gate; `history.getkind` `'int'` is the
/// JIT kind (`get_type_flag` FLAG_UNSIGNED), not this bank.
///
/// `ValueType::Str` is rstr `STR` (`history.py` `getkind` `'ref'`).
/// Keep the `STRPTR` lltype so `<[u8]>::as_ptr` emits `cast_ptr_to_int`
/// of the string (`slice_as_ptr_word`) and `strgetitem` takes that
/// GCREF (`/ri>i`), not the chars pointer. Canonical `GcRef` is
/// `OBJECTPTR`; `stamp_as_rstr_str` writes `STRPTR` after it.
pub(in crate::front::mir) fn paint_str_param_gcref(var: &Variable, ty: &ValueType) {
    if matches!(ty, ValueType::Str) {
        stamp_as_rstr_str(var);
        return;
    }
    if matches!(ty, ValueType::Ref(_) | ValueType::StringBuilder) {
        return;
    }
    let want = concretetype_for_field(ty);
    if want != crate::model::ConcreteType::Unknown {
        FunctionGraph::set_concretetype_of_inline(var, want);
    }
}

/// `rtyper.py` `setconcretetype` of a parameter whose `FUNC.ARGS` entry is
/// a raw `Ptr`: a function pointer is `Ptr(FuncType)`, `*mut c_void` is
/// `rffi.VOIDP`. [`paint_str_param_gcref`] writes the bank (`history.py`
/// `getkind` `'int'`) as `Signed`; `rbuiltin.py` `gen_cast` reads
/// `v_value.concretetype`, where `Signed` is an integer.
fn stamp_raw_ptr_param(
    var: &Variable,
    ty: &ValueType,
    declared: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) {
    if !matches!(ty, ValueType::Int | ValueType::Unsigned) {
        return;
    }
    stamp_fn_ptr(var, declared, llbc, error_carrier, struct_fields);
    stamp_raw_c_void_ptr(var, declared, llbc);
}

/// `PyGraph.__init__` (`flowspace/pygraph.py`): the startblock of a
/// declared function, one named inputarg per formal parameter, built from
/// the code object's locals alone. Returns the local-to-Variable table
/// with the parameters bound.
pub(in crate::front::mir) fn pygraph_initial_block(
    graph: &mut FunctionGraph,
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    generics: Option<&FunGenerics>,
    trait_impl_id: Option<u64>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    gc_mut_ref_option_params: &std::collections::HashSet<usize>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    keep_zst_self: bool,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    block_u8: &[bool],
    error_carrier: crate::ErrorCarrierSpec<'_>,
    residual_raw_addr: bool,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
    split_tagged_raw_option: bool,
) -> Vec<Option<Variable>> {
    let n_locals = locals.locals.len();
    let mut local_var: Vec<Option<Variable>> = vec![None; n_locals];

    let arg_count = locals.arg_count as usize;
    // Same STR-view marks as the body (`pair_len_shadows`): dict keys.
    // `pygraph.py` has no flowed body, so owner-view locals stay empty.
    let mut str_views = vec![false; n_locals];
    mark_param_str_views(&graph.name, locals, llbc, &mut str_views);
    let len_shadow = pair_len_shadows_of(
        &graph.name,
        locals,
        llbc,
        &[],
        &str_views,
        &[],
        &[],
        &[],
        block_u8,
        &[],
        error_carrier,
    );
    let n_slots = n_locals + len_shadow.iter().flatten().count();
    let ret_len_slot_local = ret_len_slot_index(locals, llbc, &len_shadow, &[], n_slots);
    // Arguments become startblock inputargs in source order
    // (RPython parity: `flowcontext.py` `init_locals_stack` fills
    // `locals_w`; arguments are `model.py` `Block` inputargs).
    //
    // Each parameter is also emitted as a paired `OpKind::Input { name,
    // ty }` op into the startblock.  Downstream consumers
    // — `flowspace_adapter::derive_subject_inputcells`
    // (`translator/rtyper/flowspace_adapter.rs`),
    // `graph_non_void_arg_types` (`codewriter/call.rs`),
    // `type_state` (`codewriter/type_state.rs`) — locate
    // each inputarg's declared `ValueType` by scanning the leading
    // `OpKind::Input` ops with `op.result == &arg`.  Without the
    // Input op, `derive_subject_inputcells` fails-loud at
    // `flowspace_adapter.rs` for any MIR-built graph that
    // reaches the real-rtyper dual-gate.
    //
    // A pair-slice parameter is two inputargs, the item pointer and then
    // the length, the two words the fat reference arrives in.
    let mut startblock_args: Vec<Variable> = Vec::with_capacity(arg_count);
    let mut input_ops: Vec<SpaceOperation> = Vec::with_capacity(arg_count);
    let trampoline_tagged = if split_tagged_raw_option {
        tagged_formals_from_call_target_trampoline_leaf(llbc, &graph.name, arg_count)
    } else {
        Vec::new()
    };
    for (i, (local, slot)) in locals
        .locals
        .iter()
        .zip(local_var.iter_mut())
        .enumerate()
        .take(arg_count + 1)
        .skip(1)
    {
        let name = local.name.clone().unwrap_or_else(|| format!("arg{i}"));
        let var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        if let Some(ty) = gcarray_item_pointer_concretetype(
            &local.ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) {
            var.set_concretetype(Some(ty));
        }

        // Register a stable name so canonical comparison can spot
        // arg-renames.  Names live on the value via `name_value_var`
        // (mirrors the `parse.rs` arg-binding path).
        graph.name_value_var(&var, name.clone());
        *slot = Some(var.clone());
        // `*const Utf8Str` / `*mut Utf8Str` / `*const BytesBlock` are
        // `Ptr(STR)` from the pointee declaration (`rstr.py` `STR`).
        stamp_rstr_str_ptr_from_pointee(&var, &local.ty, llbc);
        stamp_cell_pointer(&var, &local.ty, llbc);
        // `FnOnce::Args` from the selected impl before `TUPLE_TYPE`.
        let resolved_fn_args = resolve_fn_family_args_ty(&local.ty, llbc, trait_impl_id);
        let param_ty = resolved_fn_args.as_ref().unwrap_or(&local.ty);
        let ty = tyref_to_value_type_with(
            param_ty,
            llbc,
            tombstoned_leaves,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        // A parameter with no runtime representation (`Arg<T>`'s
        // `PhantomData` marker is the case in point — rustc gives it no
        // ABI slot) has to read as `Void` here, matching upstream's
        // `getkind(lltype.Void)`: `NON_VOID_ARGS` (the caller's actual
        // arguments) and `FUNC.ARGS` filtered the same way (this
        // graph's declared parameters via `graph_non_void_arg_types`)
        // both filter by the identical is-not-Void test, so a param the
        // caller's own concretetype tracking already treats as
        // void-carrying must agree here or `getcalldescr` sees a
        // caller/callee arity mismatch and hard fails. Scoped to the
        // declared-parameter fallback only — not
        // `tyref_to_value_type` itself, which construction sites
        // (`AggregateKind` lowering et al.) also call, and which must
        // keep minting a real value for a zero-sized type until they
        // erase it the way rtyper does everywhere. Guarded on the
        // generic `Ref(None)` fallback so a real (non-zero-sized) Ref
        // param is never touched, and a fieldless enum — already
        // resolved to `Int` above regardless of its own zero-sized
        // layout — never reaches this arm.
        //
        // An empty class instance (`KwargsDictStrategy`) is still a
        // `SomeInstance` (`description.py` `MethodDesc.func_args`);
        // `tyref_input_class_root` names it, so the Input stays `Ref`
        // and `derive_subject_inputcells` seeds the ClassDef.
        // `Arg<T>` is a zero-sized marker (`tyref_is_bytecode_arg_marker`)
        // even when the instantiation has a class_root; it stays Void.
        //
        // A reference to a primitive is the same case in the other
        // bank. `lltype.Ptr.__new__` refuses a non-container pointee,
        // so `&i64` is not a GC ref: `Rvalue::Ref` aliases the scalar
        // and `history.py` `getkind` banks it as `int`. Recording
        // `Ref(None)` makes `FUNC.ARGS` disagree with that caller.
        // A raw pointer to a primitive is `int` (`getkind` of a raw
        // `Ptr`), including a byte pointer (`rffi.CCHARP`). A nested
        // `Ref` of a primitive (`&&i64`,
        // `PartialOrd<&B> for &A`) is the same scalar. See
        // [`tyref_scalar_pointee_value_type`] /
        // [`tyref_nested_ref_to_scalar_value_type`].
        //
        // An `indirectcalltarget` trait impl keeps ZST `&self` as Ref
        // (RPython `DictStrategy` instance / `history.getkind` of a Gc
        // Ptr): rustc still passes the pointer, and RPython method
        // `indirect_call` always has self. See [`fundecl_keeps_zst_self`].
        let mut ty =
            input_param_value_type(ty, param_ty, llbc, keep_zst_self, i == 1, tombstoned_leaves);
        // Residual `&T` of a copy word is the ADDRESS of that word
        // (`ResidualSlot` for `&T`; `history.py` `getkind` of a raw `Ptr`).
        // Same kind [`raw_scalar_borrow_spills`] passes, so `getcalldescr`
        // (`FUNC.ARGS`) matches `FunctionReprBase.call`.
        if split_tagged_raw_option
            && let Some(kind) = residual_shared_ref_arg_kind(param_ty, llbc, gc_struct_ids)
        {
            ty = kind;
        }
        if residual_raw_addr && let Some(kind) = pass_by_value_multiword_kind(param_ty, llbc) {
            ty = kind;
        }
        // Same membership as [`gc_mut_ref_param_locals`] /
        // [`gc_mut_ref_option_param_locals`], including the residual
        // exclusion: a cell parameter is the `MutRef<T>` the caller
        // passes, not `T`. An `Option<&mut T>` formal is that cell,
        // nullable. Seeding `T` hoists `value` onto `T`'s class.
        let cell_stamp = gc_mut_ref_input_stamp(
            &local.ty,
            i,
            gc_mut_ref_params,
            gc_mut_ref_option_params,
            llbc,
            tombstoned_leaves,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        // `class_root` carries the param's named-ADT leaf so
        // `derive_subject_inputcells` can seed the receiver's
        // `ClassDef`; only `Ref`-typed params consume it there.  A
        // generic param (`&T` where `T: Trait`, incl. trait default
        // bodies' `&Self`) has no ADT leaf — carry the bound
        // trait's qualified path instead, which the adapter
        // resolves through the unique-impl map
        // (`trait_unique_impls`, keyed by qualified path).
        // RPython's GC transformer casts a GC helper's pointer *argument*
        // to `llmemory.GCREF` before the call —
        // `framework.py gct_gc_identityhash` does
        // `[v_ptr] = hop.spaceop.args; v_ptr = hop.genop("cast_opaque_ptr",
        // [v_ptr], resulttype=llmemory.GCREF)`.  Rust's `PyObjectRef`
        // parameter is the physical carrier for that opaque slot, not a
        // W_Root instance.  Preserve the GCREF input boundary explicitly so
        // StringRepr and InstanceRepr callers never meet in one
        // source-level FunctionDesc cell.
        //
        // Key it on the LAST parameter, never on index 1: `pin_root` takes
        // one `PyObjectRef` and `pin_roots` takes the slice; the
        // `RootScope` method form puts `&self` first, so stamping index 1
        // there annotates the receiver and leaves the GC pointer untouched.
        let closure_args_root = (closure_args_tuple_param_local(locals, llbc, trait_impl_id)
            == Some(i))
        .then(|| tyref_closure_args_tuple_suffix(param_ty, llbc))
        .filter(|suffix| !suffix.is_empty())
        .map(|suffix| format!("Tuple{suffix}"));
        if let Some(root) = &closure_args_root {
            ty = ValueType::Ref(Some(root.clone()));
        }
        let class_root = if let Some(root) = closure_args_root {
            Some(root)
        } else if let Some((_, class_root)) = &cell_stamp {
            Some(class_root.clone())
        } else if i == arg_count && gc_root_pin_path(&graph.name) {
            Some("GCREF".to_string())
        } else if let Some(root) = tyref_fn_def_input_class_root(param_ty, llbc) {
            Some(root)
        } else if let Some(root) =
            tyref_refcount_header_input_class_root(param_ty, llbc, tombstoned_leaves)
        {
            Some(root)
        } else {
            match &ty {
                ValueType::Ref(_) => {
                    tyref_niche_option_gc_payload_spelling(
                        &local.ty,
                        llbc,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                    )
                    .or_else(|| tyref_raw_ptr_to_str_family_spelling(&local.ty, llbc))
                    .or_else(|| tyref_raw_ptr_to_classed_instance_spelling(&local.ty, llbc))
                    .or_else(|| tyref_generic_callable_bound_root(&local.ty, llbc, generics))
                    .or_else(|| {
                        tyref_ref_param_class_root(
                            param_ty,
                            llbc,
                            tombstoned_leaves,
                            generics,
                            struct_fields,
                        )
                    })
                    .or_else(|| {
                        // `Box` / `NonNull` of a flavor-raw ADT is
                        // `Ref(Some(root))` at the front; `tyref_ref_param_class_root`
                        // declines the alloc wrapper. Name the pointee so
                        // `derive_subject_inputcells` seeds `SomeInstance`.
                        // `Arc` / `Rc` point at the refcount header, not `T`
                        // (`deref_cast_root`).
                        raw_address_owner_root(
                            &local.ty,
                            llbc,
                            tombstoned_leaves,
                            gc_struct_ids,
                            raw_alloc_flavor_structs,
                        )
                    })
                }
                // A fieldless enum is `Int`-colored (`tyref_to_value_type`),
                // so it takes the non-`Ref` arm and would otherwise carry no
                // `class_root`.  Its variant-name metadata is a side table
                // keyed by the enum type (the RPython "names by int" model),
                // not a field on the value; carry the crate-stripped enum
                // path so the `Debug`-fmt collapse can recover the enum
                // identity from the value's origin (`debug_enum_disc_owner`)
                // now that no `__discriminant` field read remains to scavenge.
                // `derive_subject_inputcells` only consumes `class_root` on
                // the `Ref` arm, so the annotation seed stays a plain
                // `SomeInteger`.
                // A function pointer is `Int`-colored (`history.getkind` of
                // `Ptr(FuncType)`); carry the `fn(inputs) -> output` /
                // `Option<fn(inputs) -> output>` spelling so
                // `derive_subject_inputcells` seeds `Impossible`
                // (`fn_ptr_somevalue_for_spelling` is the recogniser)
                // instead of `valuetype_to_someshell`'s `SomeInteger`.
                // A `Vec` of one-word items is `Int`-colored (its header
                // address); carry its spelling so
                // `derive_subject_inputcells` seeds the `SomeRustVec`.
                // `char` is the same Int bank (`getkind` of UniChar);
                // carry `"char"` so the adapter seeds `SomeUnicodeCodePoint`.
                // A one-level bool / GCREF cell pointer is Int-banked
                // (`CArrayPtr(T)`); carry `"*mut bool"` / `"*mut GCREF"`
                // so `derive_subject_inputcells` seeds `SomePtr`.
                _ => tyref_cell_pointer_class_root(&local.ty, llbc)
                    .or_else(|| {
                        tyref_niche_option_gc_payload_spelling(
                            &local.ty,
                            llbc,
                            gc_struct_ids,
                            raw_alloc_flavor_structs,
                        )
                    })
                    .or_else(|| tyref_raw_ptr_to_str_family_spelling(&local.ty, llbc))
                    .or_else(|| tyref_raw_ptr_to_classed_instance_spelling(&local.ty, llbc))
                    .or_else(|| tyref_generic_callable_bound_root(&local.ty, llbc, generics))
                    .or_else(|| tyref_char_class_root(&local.ty, llbc))
                    .or_else(|| tyref_fn_ptr_input_class_root(&local.ty, llbc))
                    .or_else(|| tyref_rust_vec_class_root(&local.ty, llbc))
                    .or_else(|| tyref_fieldless_enum_class_root(&local.ty, llbc))
                    .or_else(|| {
                        niche_option_storage_raw_struct_root(&local.ty, llbc, tombstoned_leaves)
                    })
                    .or_else(|| {
                        if tyref_is_borrowed_fieldless_enum_free(&local.ty, llbc)
                            || tyref_is_borrowed_integer_newtype(&local.ty, llbc)
                        {
                            None
                        } else if let Some(root) =
                            tyref_rootscope_class_root(&local.ty, llbc, tombstoned_leaves)
                        {
                            // `&RootScope` / `RootScope` is the save_point int
                            // (`history.py` `getkind` of a raw `Ptr`). Carry the
                            // name so `derive_subject_inputcells` seeds SomePtr;
                            // do not let `raw_address_owner_root` paint a Ref.
                            Some(root)
                        } else {
                            raw_address_owner_root(
                                &local.ty,
                                llbc,
                                tombstoned_leaves,
                                gc_struct_ids,
                                raw_alloc_flavor_structs,
                            )
                        }
                    }),
            }
        };
        if let Some((root, _)) = cell_stamp {
            if !is_root_scope_class_root(&root) {
                ty = ValueType::Ref(Some(root));
            }
        }
        let len_slot = len_shadow[i];
        let (ty, class_root) = match len_slot {
            Some(_)
                if tyref_is_u8_window(&local.ty, llbc)
                    || tyref_is_shared_ref_to_u8_window(&local.ty, llbc) =>
            {
                // Window data word is CCHARP (`rffi.py` `CCHARP`). The
                // register bank stays Unsigned so `getcalldescr` sees
                // Int-kind; `class_root` lets `derive_subject_inputcells`
                // seed `SomePtr` so `ann_direct_ptradd` (`s_p`) unions.
                (ValueType::Unsigned, Some("CCHARP".to_string()))
            }
            Some(_) if tyref_is_fat_dyn(&local.ty, llbc) => {
                // Fat dyn data word is the GC instance pointer
                // (`rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
                (ty, class_root)
            }
            Some(_) => (ValueType::Unsigned, None),
            None if tyref_raw_u8_ptr_param_is_ccharp(&local.ty, llbc) => {
                // Every raw `*u8` parameter is CCHARP (`rffi.py` `CCHARP`).
                // Same bank as a window data word (`getkind` of a raw Ptr).
                (ValueType::Unsigned, Some("CCHARP".to_string()))
            }
            None if str_views.get(i).copied().unwrap_or(false)
                && tyref_is_u8_window(&local.ty, llbc) =>
            {
                (ValueType::Str, None)
            }
            None => (ty, class_root),
        };
        paint_str_param_gcref(&var, &ty);
        if len_slot.is_none() {
            stamp_raw_ptr_param(&var, &ty, &local.ty, llbc, error_carrier, struct_fields);
        }
        if class_root.as_deref() == Some("CCHARP") {
            stamp_as_ccharp(&var);
        }
        if split_tagged_raw_option
            && len_slot.is_none()
            && (tyref_is_host_tagged_option_of_raw_ptr(&local.ty, llbc)
                || trampoline_tagged.get(i - 1).copied().unwrap_or(false))
        {
            emit_tagged_raw_option_startblock_inputs(
                graph,
                &mut input_ops,
                &mut startblock_args,
                &name,
                i,
                var,
                ty,
                class_root,
            );
            continue;
        }
        let param = if len_slot.is_some() {
            crate::model::InputParam::Data(i)
        } else {
            crate::model::InputParam::Whole(i)
        };
        input_ops.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::Input {
                name: name.clone(),
                ty,
                class_root,
                param: Some(param),
            },
        });
        startblock_args.push(var);
        if len_slot.is_some() {
            let len_var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let len_name = format!("{name}_len");
            graph.name_value_var(&len_var, len_name.clone());
            paint_str_param_gcref(&len_var, &ValueType::Unsigned);
            input_ops.push(SpaceOperation {
                result: Some(len_var.clone()),
                kind: OpKind::Input {
                    name: len_name,
                    ty: pair_len_input_value_type(&local.ty, llbc),
                    class_root: None,
                    param: Some(crate::model::InputParam::Length(i)),
                },
            });
            startblock_args.push(len_var);
        }
    }
    if ret_len_slot_local.is_some() {
        let var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let name = "ret_len_slot".to_string();
        graph.name_value_var(&var, name.clone());
        paint_str_param_gcref(&var, &ValueType::Unsigned);
        input_ops.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::Input {
                name,
                ty: ValueType::Unsigned,
                class_root: None,
                param: Some(crate::model::InputParam::ReturnLen),
            },
        });
        startblock_args.push(var);
    }
    // Startblock gets the args as its inputargs. The startblock is
    // BlockId(0), already created by `FunctionGraph::new`.
    for var in &startblock_args {
        graph.push_inputarg_var(graph.startblock, var.clone());
    }
    // Push the paired `OpKind::Input` ops into the startblock so
    // `derive_subject_inputcells` can project each inputarg's
    // declared ValueType to a SomeValue shell.
    graph
        .block_mut(graph.startblock)
        .operations
        .extend(input_ops);
    local_var
}

/// A merge phi inherits `concretetype` only when both predecessors agree
/// (`unionof` of equal lowleveltypes). Disagreement leaves it unset.
fn copy_agreed_concretetypes(prev: &FrameState, ex: &FrameState, merged: &FrameState) {
    // `SomeInteriorPtr` agrees independently of `concretetype`
    // (`unionof` of equal annotations). A disagreeing path stays unset.
    copy_agreed_interior_annotation(prev, ex, merged);
    let n = merged
        .entries
        .len()
        .min(prev.entries.len())
        .min(ex.entries.len());
    for i in 0..n {
        let (Some(dst), Some(a), Some(b)) = (&merged.entries[i], &prev.entries[i], &ex.entries[i])
        else {
            continue;
        };
        if dst.id() == a.id() || dst.id() == b.id() {
            continue;
        }
        let agreed = match (a.concretetype(), b.concretetype()) {
            (Some(ct_a), Some(ct_b)) if ct_a == ct_b => Some(ct_a),
            _ => None,
        };
        dst.set_concretetype(agreed);
    }
}

/// Static interior-pointer classification and slot numbering
/// (`rptr.py InteriorPtrRepr`). Seeded from arg 0 of every atomic
/// `load` / `store` in a forward-reached block, then closed backward over
/// copy / move / pure reborrow / `from_ptr` / field-borrow bases. Classes
/// join to a fixpoint before slots are numbered from `start_slot`.
fn classify_atomic_locals(
    body: &Unstructured,
    llbc: &Llbc,
    forward_reached: &[bool],
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    start_slot: usize,
) -> (Vec<AtomicClass>, Vec<Option<Place>>, Vec<AtomicShadow>) {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mutably_borrowed = compute_mutably_borrowed_locals(llbc, body);
    let mut considered = vec![false; n];
    let mut work = Vec::new();
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward_reached.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        if !is_atomic_load(llbc, reg) && !is_atomic_store(llbc, reg) {
            continue;
        }
        if let Some(arg0) = operand_local(call.args.first())
            && arg0 < n
            && !considered[arg0]
        {
            considered[arg0] = true;
            work.push(arg0);
        }
    }
    while let Some(dest) = work.pop() {
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward_reached.get(bb_idx).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(index) = place.kind else {
                    continue;
                };
                if index as usize != dest {
                    continue;
                }
                if let Some(src) =
                    whole_local_copy_source(rvalue).or_else(|| atomic_pure_reborrow_source(rvalue))
                    && src < n
                    && !considered[src]
                {
                    considered[src] = true;
                    work.push(src);
                }
                if let Some(referent) = borrowed_place_referent(rvalue)
                    && let Some((src, trailing)) = split_deref_local_projections(&referent)
                    && !trailing.is_empty()
                    && src < n
                    && !considered[src]
                {
                    considered[src] = true;
                    work.push(src);
                }
            }
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            if !matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == dest) {
                continue;
            }
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            if !is_atomic_from_ptr_identity(llbc, gc_struct_ids, raw_alloc_flavor_structs, reg) {
                continue;
            }
            if let Some(src) = operand_local(call.args.first())
                && src < n
                && !considered[src]
            {
                considered[src] = true;
                work.push(src);
            }
        }
    }
    let mut classes = vec![AtomicClass::Unknown; n];
    let mut templates = vec![None; n];
    for i in 0..n {
        if considered[i] && (mutably_borrowed.contains(&i) || gc_mut_ref_params.contains(&i)) {
            classes[i] = AtomicClass::Invalid;
        }
    }
    loop {
        let mut progressed = false;
        for dest in 0..n {
            if !considered[dest] || matches!(classes[dest], AtomicClass::Invalid) {
                continue;
            }
            let (joined, tmpl) = atomic_class_contributions(
                body,
                llbc,
                forward_reached,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                gc_mut_ref_params,
                dest,
                arg_count,
                &classes,
                &templates,
            );
            if !atomic_classes_equal(&classes[dest], &joined) {
                classes[dest] = joined;
                templates[dest] = tmpl;
                progressed = true;
            } else if templates[dest].is_none()
                && tmpl.is_some()
                && matches!(classes[dest], AtomicClass::Interior(_))
            {
                templates[dest] = tmpl;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    for i in 0..n {
        if considered[i] && matches!(classes[i], AtomicClass::Unknown) {
            classes[i] = AtomicClass::Plain;
        }
    }
    let mut next = start_slot;
    let mut shadows = vec![AtomicShadow::default(); n];
    for i in 0..n {
        let AtomicClass::Interior(shape) = &classes[i] else {
            continue;
        };
        if matches!(shape.root, ShapeRoot::Deref { .. }) {
            shadows[i].parent = Some(next);
            next += 1;
        }
        for elem in &shape.path {
            if matches!(elem, ShapeElem::DynIndex) {
                shadows[i].indexes.push(next);
                next += 1;
            }
        }
    }
    (classes, templates, shadows)
}

fn atomic_class_contributions(
    body: &Unstructured,
    llbc: &Llbc,
    forward_reached: &[bool],
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    dest: usize,
    arg_count: usize,
    classes: &[AtomicClass],
    templates: &[Option<Place>],
) -> (AtomicClass, Option<Place>) {
    let n = body.locals.locals.len();
    let mut joined = AtomicClass::Unknown;
    let mut tmpl = None;
    if dest >= 1 && dest <= arg_count {
        (joined, tmpl) = join_atomic_class(joined, tmpl, AtomicClass::Plain, None);
    }
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward_reached.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(index) = place.kind else {
                continue;
            };
            if index as usize != dest {
                continue;
            }
            let (contrib, contrib_tmpl) =
                atomic_assign_contribution(body, gc_mut_ref_params, rvalue, classes, templates);
            (joined, tmpl) = join_atomic_class(joined, tmpl, contrib, contrib_tmpl);
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        if !matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == dest) {
            continue;
        }
        let CallFunc::Regular(reg) = &call.func else {
            (joined, tmpl) = join_atomic_class(joined, tmpl, AtomicClass::Plain, None);
            continue;
        };
        if is_atomic_from_ptr_identity(llbc, gc_struct_ids, raw_alloc_flavor_structs, reg) {
            if let Some(src) = operand_local(call.args.first()).filter(|src| *src < n) {
                let (contrib, contrib_tmpl) = copy_atomic_class(classes, templates, src);
                (joined, tmpl) = join_atomic_class(joined, tmpl, contrib, contrib_tmpl);
            } else {
                (joined, tmpl) = join_atomic_class(joined, tmpl, AtomicClass::Plain, None);
            }
        } else {
            (joined, tmpl) = join_atomic_class(joined, tmpl, AtomicClass::Plain, None);
        }
    }
    (joined, tmpl)
}

fn copy_atomic_class(
    classes: &[AtomicClass],
    templates: &[Option<Place>],
    src: usize,
) -> (AtomicClass, Option<Place>) {
    match classes.get(src) {
        Some(AtomicClass::Interior(shape)) => (
            AtomicClass::Interior(shape.clone()),
            templates
                .get(src)
                .and_then(|place| place.as_ref())
                .map(clone_place),
        ),
        Some(other) => (other.clone(), None),
        None => (AtomicClass::Unknown, None),
    }
}

fn atomic_assign_contribution(
    body: &Unstructured,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    rvalue: &Rvalue,
    classes: &[AtomicClass],
    templates: &[Option<Place>],
) -> (AtomicClass, Option<Place>) {
    if let Some(src) =
        whole_local_copy_source(rvalue).or_else(|| atomic_pure_reborrow_source(rvalue))
    {
        return copy_atomic_class(classes, templates, src);
    }
    let Some(place) = borrowed_place_referent(rvalue) else {
        return (AtomicClass::Plain, None);
    };
    match parse_borrow_place(&place, gc_mut_ref_params) {
        ParsedBorrow::PureReborrow { src } => copy_atomic_class(classes, templates, src),
        ParsedBorrow::DerefLocal {
            src,
            path,
            trailing,
        } => match classes.get(src) {
            Some(AtomicClass::Interior(shape)) => {
                let mut composed = shape.clone();
                composed.path.extend(path);
                let template = templates
                    .get(src)
                    .and_then(|place| place.as_ref())
                    .map(|base| append_projections(base, &trailing));
                (AtomicClass::Interior(composed), template)
            }
            Some(AtomicClass::Plain) => {
                let Some(local) = body.locals.locals.get(src) else {
                    return (AtomicClass::Invalid, None);
                };
                (
                    AtomicClass::Interior(Shape {
                        root: ShapeRoot::Deref {
                            ty: clone_tyref(&local.ty),
                        },
                        path,
                    }),
                    Some(clone_place(&place)),
                )
            }
            Some(AtomicClass::Invalid) => (AtomicClass::Invalid, None),
            Some(AtomicClass::Unknown) | None => (AtomicClass::Unknown, None),
        },
        ParsedBorrow::PinnedStatic { id, path } => (
            AtomicClass::Interior(Shape {
                root: ShapeRoot::PinnedStatic { id },
                path,
            }),
            Some(clone_place(&place)),
        ),
        ParsedBorrow::PinnedLocal { local, path } => (
            AtomicClass::Interior(Shape {
                root: ShapeRoot::PinnedLocal { local },
                path,
            }),
            Some(clone_place(&place)),
        ),
        ParsedBorrow::Invalid => (AtomicClass::Invalid, None),
    }
}

fn atomic_shadow_slot_ty<'b>(
    classes: &'b [AtomicClass],
    shadows: &[AtomicShadow],
    slot: usize,
) -> Option<&'b TyRef> {
    for (i, shadow) in shadows.iter().enumerate() {
        if shadow.parent == Some(slot) {
            if let Some(AtomicClass::Interior(Shape {
                root: ShapeRoot::Deref { ty },
                ..
            })) = classes.get(i)
            {
                return Some(ty);
            }
        }
    }
    None
}

fn atomic_shadow_slot_count(shadows: &[AtomicShadow]) -> usize {
    shadows
        .iter()
        .map(|shadow| usize::from(shadow.parent.is_some()) + shadow.indexes.len())
        .sum()
}

#[cfg(test)]
fn empty_program_oopspec() -> &'static std::collections::HashSet<String> {
    super::empty_hint_set()
}

fn atomic_shadow_is_parent_slot(shadows: &[AtomicShadow], slot: usize) -> bool {
    shadows.iter().any(|shadow| shadow.parent == Some(slot))
}

fn atomic_shadow_is_index_slot(shadows: &[AtomicShadow], slot: usize) -> bool {
    shadows
        .iter()
        .any(|shadow| shadow.indexes.iter().any(|index_slot| *index_slot == slot))
}

/// Type of the value an `Assign` stores into a trait associated-type
/// projection.
///
/// `e.field = v` copies the inlined struct's leaves only when `v` has
/// that same type (`tyrefs_equal`). `heaptracker.py` `all_fielddescrs`
/// flattens the struct; `lltype.py` `_interior_ptr` stores one primitive
/// or pointer. A place that is not a projection does not need the value
/// type: the place type is already the struct
/// (`tyref_by_value_struct_decl`).
fn projection_assign_value_ty(rvalue: &Rvalue, dest_ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let is_projection = tyref_node(dest_ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .is_some_and(|node| trait_type_projection_args(node).is_some());
    if !is_projection {
        return None;
    }
    match rvalue {
        Rvalue::Use(op, _) => operand_tyref(op).map(clone_tyref),
        Rvalue::Cast(_, _, ty) | Rvalue::ShallowInitBox(_, ty) => Some(clone_tyref(ty)),
        Rvalue::Aggregate(_, _) | Rvalue::Repeat { .. } => Some(clone_tyref(dest_ty)),
        _ => None,
    }
}

impl<'a> Lowering<'a> {
    #[cfg(test)]
    pub(in crate::front::mir) fn new(
        llbc: &'a Llbc,
        name: String,
        body: &'a Unstructured,
        static_addrs: crate::HostStaticAddrs<'a>,
        jitdriver_receiver_roots: &'a [String],
        generics: Option<&FunGenerics>,
        dont_look_inside: &'a std::collections::HashSet<String>,
        specialize_memo: &'a std::collections::HashSet<String>,
        tombstoned_leaves: &'a std::collections::HashSet<String>,
        gc_struct_ids: &'a std::collections::HashSet<majit_ir::descr::StructId>,
        immutable_fields: &'a ImmutableFieldsTable,
        raw_alloc_flavor_structs: &std::collections::HashSet<String>,
        accum: &AccumulatorFacts,
        root_stack: &RootStackAnalyzer<'_>,
        self_dont_look_inside: bool,
        keep_zst_self: bool,
    ) -> Result<Self, LowerError> {
        Self::new_with_program_oopspec(
            llbc,
            name,
            body,
            static_addrs,
            jitdriver_receiver_roots,
            generics,
            None,
            dont_look_inside,
            specialize_memo,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            accum,
            root_stack,
            self_dont_look_inside,
            keep_zst_self,
            empty_program_oopspec(),
            None,
            None,
            Default::default(),
            BindingKey::all_one(),
            None,
        )
    }

    pub(in crate::front::mir) fn new_with_program_oopspec(
        llbc: &'a Llbc,
        name: String,
        body: &'a Unstructured,
        static_addrs: crate::HostStaticAddrs<'a>,
        jitdriver_receiver_roots: &'a [String],
        generics: Option<&FunGenerics>,
        trait_impl_id: Option<u64>,
        dont_look_inside: &'a std::collections::HashSet<String>,
        specialize_memo: &'a std::collections::HashSet<String>,
        tombstoned_leaves: &'a std::collections::HashSet<String>,
        gc_struct_ids: &'a std::collections::HashSet<majit_ir::descr::StructId>,
        immutable_fields: &'a ImmutableFieldsTable,
        raw_alloc_flavor_structs: &std::collections::HashSet<String>,
        accum: &AccumulatorFacts,
        root_stack: &RootStackAnalyzer<'_>,
        self_dont_look_inside: bool,
        keep_zst_self: bool,
        program_oopspec: &'a std::collections::HashSet<String>,
        value_type_by_id: Option<&'a std::cell::RefCell<Vec<Option<ValueType>>>>,
        struct_fields: Option<&'a crate::front::semantic::StructFieldRegistry>,
        struct_layouts: crate::codewriter::call::StructLayoutTable,
        input_bindings: BindingKey,
        binding_graphs: Option<
            &'a std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>,
        >,
    ) -> Result<Self, LowerError> {
        let copied_from_base = crate::flowspace::model::next_var_id();
        let gc_mut_ref_params = gc_mut_ref_param_locals(
            body,
            llbc,
            tombstoned_leaves,
            gc_struct_ids,
            self_dont_look_inside,
            raw_alloc_flavor_structs,
            struct_fields,
            trait_impl_id,
        );
        let gc_mut_ref_locals: bit_set::BitSet = body
            .locals
            .locals
            .iter()
            .enumerate()
            .filter(|(_, local)| {
                tyref_gc_mut_ref_cell_root(
                    &local.ty,
                    llbc,
                    tombstoned_leaves,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                )
                .is_some()
            })
            .map(|(index, _)| index)
            .collect();
        let gc_mut_ref_option_params = gc_mut_ref_option_param_locals(
            body,
            llbc,
            tombstoned_leaves,
            gc_struct_ids,
            self_dont_look_inside,
            raw_alloc_flavor_structs,
            struct_fields,
            trait_impl_id,
        );
        let closure_args_tuple_param =
            closure_args_tuple_param_local(&body.locals, llbc, trait_impl_id);
        let n_locals = body.locals.locals.len();
        let mut gc_mut_ref_tuple_fields = vec![None; n_locals];
        let arg_locals = 1..=(body.locals.arg_count as usize);
        let mut borrow_referents = vec![None; n_locals];
        for param in arg_locals.clone() {
            if gc_mut_ref_locals.contains(param) {
                borrow_referents[param] = Some(if gc_mut_ref_params.contains(&param) {
                    BorrowReferent::Cell
                } else {
                    BorrowReferent::SelfWord
                });
            }
        }
        let mut defined_locals: bit_set::BitSet = arg_locals.collect();
        let mut reassigned_locals = bit_set::BitSet::new();
        for_each_assigned_place(llbc, body, |place| {
            if let PlaceKind::Local(local) = place.kind
                && !defined_locals.insert(local as usize)
            {
                reassigned_locals.insert(local as usize);
            }
        });
        if !self_dont_look_inside
            && let Some(args_local) = closure_args_tuple_param
            && let Some(local) = body.locals.locals.get(args_local)
        {
            let args_ty = resolve_fn_family_args_ty(&local.ty, llbc, trait_impl_id)
                .unwrap_or_else(|| local.ty.clone());
            let mut fields = TupleCellFields::Empty;
            for i in 0..tyref_tuple_arity(&args_ty, llbc) {
                if let Some(elem_ty) = tyref_tuple_element(&args_ty, i, llbc)
                    && tyref_gc_mut_ref_cell_root(
                        &elem_ty,
                        llbc,
                        tombstoned_leaves,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                        struct_fields,
                    )
                    .is_some()
                {
                    fields.insert(i);
                }
            }
            if args_local < gc_mut_ref_tuple_fields.len() {
                gc_mut_ref_tuple_fields[args_local] = Some(TupleCellProvenance::direct(fields));
            }
        }
        let (
            len_shadow,
            str_view_locals,
            list_view_locals,
            list_view_fixed,
            list_view_native_vec,
            native_vec_header_locals,
            block_u8,
        ) = pair_len_shadows(body, llbc, &name, accum, static_addrs.error_carrier);
        let const_byte_str_locals = const_byte_str_view_locals(body, llbc);
        let mut graph = FunctionGraph::new(name);
        let raw_array = raw_array_roles(body, llbc);
        let slice_next_iter = slice_next_iters(body, llbc, &len_shadow);
        let repeat_view = objectptr_pair_view_and_repeat(body, llbc).1;
        let item_addr = item_addr_locals(body, llbc, &slice_next_iter, &repeat_view);
        let length_only = length_only_locals(body, llbc);
        let owner_start = n_locals + len_shadow.iter().flatten().count();
        let owner_shadow = pair_owner_shadows_of(
            &body.locals,
            llbc,
            &len_shadow,
            static_addrs.error_carrier,
            owner_start,
        );
        let owner_end = owner_start + owner_shadow.iter().flatten().count();
        // `pair_owner_shadows_of` numbers the owner shadows consecutively
        // from `owner_start`. Repeat start shadows follow, then atomic
        // parent and index shadows, before the trailing return-length slot.
        let owner_slots = owner_start..owner_end;
        let mut start_mask = repeat_view.clone();
        for (i, flag) in start_mask.iter_mut().enumerate() {
            if *flag {
                continue;
            }
            if len_shadow.get(i).copied().flatten().is_none() {
                continue;
            }
            if body
                .locals
                .locals
                .get(i)
                .is_some_and(|loc| tyref_is_u8_window_iter_dest(&loc.ty, llbc))
            {
                *flag = true;
            }
        }
        let start_shadow = pair_start_shadows_of(&len_shadow, &start_mask, owner_end);
        let start_end = owner_end + start_shadow.iter().flatten().count();
        let forward_reached = forward_reachable_mask(llbc, body);
        let (atomic_class, atomic_template, atomic_shadow) = classify_atomic_locals(
            body,
            llbc,
            &forward_reached,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            &gc_mut_ref_params,
            start_end,
        );
        let n_slots = start_end + atomic_shadow_slot_count(&atomic_shadow);
        // A body returning a pair slice, a window, or a fat dyn takes
        // the address of the caller's length/metadata slot as a trailing
        // parameter (`rtuple.py` `TupleRepr`; `rclass.py`
        // `ClassRepr.getvtable`). A STR-view local 0 of a transparent
        // STR-pointer wrapper is one `Ptr(STR)` word (`space.bytes_w`); a
        // slot would convert it to a window at return
        // (`emit_str_to_window`). A `Utf8Str` header still takes the slot
        // (STR → window at the function boundary).
        let ret_len_slot_local =
            ret_len_slot_index(&body.locals, llbc, &len_shadow, &str_view_locals, n_slots);
        let mut n_slots = n_slots + usize::from(ret_len_slot_local.is_some());
        let mut local_var: Vec<Option<LocalValue>> = vec![None; n_slots];

        let arg_count = body.locals.arg_count as usize;
        // Arguments become startblock inputargs in source order
        // (RPython parity: `flowcontext.py` `init_locals_stack` fills
        // `locals_w`; arguments are `model.py` `Block` inputargs).
        //
        // Each parameter is also emitted as a paired `OpKind::Input { name,
        // ty }` op into the startblock.  Downstream consumers
        // — `flowspace_adapter::derive_subject_inputcells`
        // (`translator/rtyper/flowspace_adapter.rs`),
        // `graph_non_void_arg_types` (`codewriter/call.rs`),
        // `type_state` (`codewriter/type_state.rs`) — locate
        // each inputarg's declared `ValueType` by scanning the leading
        // `OpKind::Input` ops with `op.result == &arg`.  Without the
        // Input op, `derive_subject_inputcells` fails-loud at
        // `flowspace_adapter.rs` for any MIR-built graph that
        // reaches the real-rtyper dual-gate.
        //
        // A pair-slice parameter is two inputargs, the item pointer and then
        // the length, the two words the fat reference arrives in.
        let mut startblock_args: Vec<Variable> = Vec::with_capacity(arg_count);
        let mut input_ops: Vec<SpaceOperation> = Vec::with_capacity(arg_count);
        let mut len_params: Vec<(usize, Variable)> = Vec::new();
        let trampoline_tagged = if self_dont_look_inside {
            tagged_formals_from_call_target_trampoline_leaf(llbc, &graph.name, arg_count)
        } else {
            Vec::new()
        };
        for (i, (local, slot)) in body
            .locals
            .locals
            .iter()
            .zip(local_var.iter_mut())
            .enumerate()
            .take(arg_count + 1)
            .skip(1)
        {
            let name = local.name.clone().unwrap_or_else(|| format!("arg{i}"));
            let var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            if let Some(ty) = gcarray_item_pointer_concretetype(
                &local.ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            ) {
                var.set_concretetype(Some(ty));
            }

            // `_handle_list_call` reads `args[0].concretetype`
            // (`jtransform.py` `LIST = deref(args[0].concretetype)`).
            // A one-word `Vec` parameter is `RustVecRepr.lowleveltype`.
            stamp_rust_vec_header(&var, &local.ty, llbc, struct_fields, &struct_layouts);
            // Every raw `*u8` parameter is CCHARP (`rffi.py` `CCHARP`).
            // Live-in inputargs stamp the same way; `FrameState.copy` inherits it.
            stamp_raw_u8_ccharp(&var, &local.ty, llbc);
            stamp_cell_pointer(&var, &local.ty, llbc);
            // Register a stable name so canonical comparison can spot
            // arg-renames.  Names live on the value via `name_value_var`
            // (mirrors the `parse.rs` arg-binding path).
            graph.name_value_var(&var, name.clone());
            *slot = Some(LocalValue::One(var.clone()));
            if str_view_locals.get(i).copied().unwrap_or(false) {
                stamp_as_rstr_str(&var);
            }
            // `*const Utf8Str` / `*mut Utf8Str` / `*const BytesBlock` are
            // `Ptr(STR)` from the pointee declaration (`rstr.py` `STR`).
            // Same helper as [`pygraph_initial_block`].
            stamp_rstr_str_ptr_from_pointee(&var, &local.ty, llbc);
            // `FnOnce::Args` from the selected impl before `TUPLE_TYPE`.
            let resolved_fn_args = resolve_fn_family_args_ty(&local.ty, llbc, trait_impl_id);
            let param_ty = resolved_fn_args.as_ref().unwrap_or(&local.ty);
            let ty = tyref_to_value_type_with(
                param_ty,
                llbc,
                tombstoned_leaves,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            );
            // A parameter with no runtime representation (`Arg<T>`'s
            // `PhantomData` marker is the case in point — rustc gives it no
            // ABI slot) has to read as `Void` here, matching upstream's
            // `getkind(lltype.Void)`: `NON_VOID_ARGS` (the caller's actual
            // arguments) and `FUNC.ARGS` filtered the same way (this
            // graph's declared parameters via `graph_non_void_arg_types`)
            // both filter by the identical is-not-Void test, so a param the
            // caller's own concretetype tracking already treats as
            // void-carrying must agree here or `getcalldescr` sees a
            // caller/callee arity mismatch and hard fails. Scoped to the
            // declared-parameter fallback only — not
            // `tyref_to_value_type` itself, which construction sites
            // (`AggregateKind` lowering et al.) also call, and which must
            // keep minting a real value for a zero-sized type until they
            // erase it the way rtyper does everywhere. Guarded on the
            // generic `Ref(None)` fallback so a real (non-zero-sized) Ref
            // param is never touched, and a fieldless enum — already
            // resolved to `Int` above regardless of its own zero-sized
            // layout — never reaches this arm.
            // An empty class instance (`KwargsDictStrategy`) is still a
            // `SomeInstance` (`description.py` `MethodDesc.func_args`);
            // `tyref_input_class_root` names it, so the Input stays `Ref`.
            // `Arg<T>` stays Void (`tyref_is_bytecode_arg_marker`).
            // Same banks as [`pygraph_initial_block`]: a reference to a
            // primitive is the scalar word (`history.py` `getkind` of
            // `&i64` is `int`), and a raw pointer to a primitive is
            // `int`, including a byte pointer (`rffi.CCHARP`).
            //
            // An `indirectcalltarget` trait impl keeps ZST `&self` as Ref
            // (the same kind as a GC impl in the family). See
            // [`fundecl_keeps_zst_self`].
            let mut ty = input_param_value_type(
                ty,
                param_ty,
                llbc,
                keep_zst_self,
                i == 1,
                tombstoned_leaves,
            );
            // Residual `&T` of a copy word is the ADDRESS of that word
            // (`ResidualSlot` for `&T`; `history.py` `getkind` of a raw `Ptr`).
            // Same kind [`raw_scalar_borrow_spills`] passes, so `getcalldescr`
            // (`FUNC.ARGS`) matches `FunctionReprBase.call`.
            if self_dont_look_inside
                && let Some(kind) = residual_shared_ref_arg_kind(param_ty, llbc, gc_struct_ids)
            {
                ty = kind;
            }
            if self_dont_look_inside
                && let Some(kind) = pass_by_value_multiword_kind(&local.ty, llbc)
            {
                ty = kind;
            }
            // `class_root` carries the param's named-ADT leaf so
            // `derive_subject_inputcells` can seed the receiver's
            // `ClassDef`; only `Ref`-typed params consume it there.  A
            // generic param (`&T` where `T: Trait`, incl. trait default
            // bodies' `&Self`) has no ADT leaf — carry the bound
            // trait's qualified path instead, which the adapter
            // resolves through the unique-impl map
            // (`trait_unique_impls`, keyed by qualified path).
            // RPython's GC transformer casts a GC helper's pointer *argument*
            // to `llmemory.GCREF` before the call — `gct_gc_identityhash`
            // (`framework.py`) does
            // `[v_ptr] = hop.spaceop.args; v_ptr = hop.genop("cast_opaque_ptr",
            // [v_ptr], resulttype=llmemory.GCREF)`.  Rust's `PyObjectRef`
            // parameter is the physical carrier for that opaque slot, not a
            // W_Root instance.  Preserve the GCREF input boundary explicitly so
            // StringRepr and InstanceRepr callers never meet in one
            // source-level FunctionDesc cell.
            //
            // Key it on the LAST parameter, never on index 1: `pin_root` takes
            // one `PyObjectRef` and `pin_roots` takes the slice; the
            // `RootScope` method form puts `&self` first, so stamping index 1
            // there annotates the receiver and leaves the GC pointer untouched.
            // Same membership as [`gc_mut_ref_param_locals`] /
            // [`gc_mut_ref_option_param_locals`]: a cell parameter is
            // the `MutRef<T>` the caller passes, not `T`. An
            // `Option<&mut T>` formal is that cell, nullable.
            let cell_stamp = gc_mut_ref_input_stamp(
                &local.ty,
                i,
                &gc_mut_ref_params,
                &gc_mut_ref_option_params,
                llbc,
                tombstoned_leaves,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            );
            let closure_args_root = (closure_args_tuple_param == Some(i))
                .then(|| tyref_closure_args_tuple_suffix(param_ty, llbc))
                .filter(|suffix| !suffix.is_empty())
                .map(|suffix| format!("Tuple{suffix}"));
            if let Some(root) = &closure_args_root {
                ty = ValueType::Ref(Some(root.clone()));
            }
            let class_root = if let Some(root) = closure_args_root {
                Some(root)
            } else if let Some((_, class_root)) = &cell_stamp {
                Some(class_root.clone())
            } else if i == arg_count && gc_root_pin_path(&graph.name) {
                Some("GCREF".to_string())
            } else if let Some(root) = tyref_fn_def_input_class_root(param_ty, llbc) {
                Some(root)
            } else if let Some(root) =
                tyref_refcount_header_input_class_root(param_ty, llbc, tombstoned_leaves)
            {
                Some(root)
            } else {
                match &ty {
                    ValueType::Ref(_) => tyref_niche_option_gc_payload_spelling(
                        &local.ty,
                        llbc,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                    )
                    .or_else(|| tyref_raw_ptr_to_str_family_spelling(&local.ty, llbc))
                    .or_else(|| tyref_raw_ptr_to_classed_instance_spelling(&local.ty, llbc))
                    .or_else(|| tyref_generic_callable_bound_root(&local.ty, llbc, generics))
                    .or_else(|| {
                        tyref_ref_param_class_root(
                            param_ty,
                            llbc,
                            tombstoned_leaves,
                            generics,
                            struct_fields,
                        )
                    }),
                    // A fieldless enum is `Int`-colored (`tyref_to_value_type`),
                    // so it takes the non-`Ref` arm and would otherwise carry no
                    // `class_root`.  Its variant-name metadata is a side table
                    // keyed by the enum type (the RPython "names by int" model),
                    // not a field on the value; carry the crate-stripped enum
                    // path so the `Debug`-fmt collapse can recover the enum
                    // identity from the value's origin (`debug_enum_disc_owner`)
                    // now that no `__discriminant` field read remains to scavenge.
                    // `derive_subject_inputcells` only consumes `class_root` on
                    // the `Ref` arm, so the annotation seed stays a plain
                    // `SomeInteger`.
                    // A function pointer is `Int`-colored (`history.getkind` of
                    // `Ptr(FuncType)`); carry the `fn(inputs) -> output` /
                    // `Option<fn(inputs) -> output>` spelling so
                    // `derive_subject_inputcells` seeds `Impossible`
                    // (`fn_ptr_somevalue_for_spelling` is the recogniser)
                    // instead of `valuetype_to_someshell`'s `SomeInteger`.
                    // A `Vec` of one-word items is `Int`-colored (its header
                    // address); carry its spelling so
                    // `derive_subject_inputcells` seeds the `SomeRustVec`.
                    // `char` is the same Int bank (`getkind` of UniChar);
                    // carry `"char"` so the adapter seeds `SomeUnicodeCodePoint`.
                    // A one-level bool / GCREF cell pointer is Int-banked
                    // (`CArrayPtr(T)`); carry `"*mut bool"` / `"*mut GCREF"`
                    // so `derive_subject_inputcells` seeds `SomePtr`.
                    _ => tyref_cell_pointer_class_root(&local.ty, llbc)
                        .or_else(|| {
                            tyref_niche_option_gc_payload_spelling(
                                &local.ty,
                                llbc,
                                gc_struct_ids,
                                raw_alloc_flavor_structs,
                            )
                        })
                        .or_else(|| tyref_raw_ptr_to_str_family_spelling(&local.ty, llbc))
                        .or_else(|| tyref_raw_ptr_to_classed_instance_spelling(&local.ty, llbc))
                        .or_else(|| tyref_generic_callable_bound_root(&local.ty, llbc, generics))
                        .or_else(|| tyref_char_class_root(&local.ty, llbc))
                        .or_else(|| tyref_fn_ptr_input_class_root(&local.ty, llbc))
                        .or_else(|| tyref_rust_vec_class_root(&local.ty, llbc))
                        .or_else(|| tyref_fieldless_enum_class_root(&local.ty, llbc))
                        .or_else(|| {
                            niche_option_storage_raw_struct_root(&local.ty, llbc, tombstoned_leaves)
                        })
                        .or_else(|| {
                            if tyref_is_borrowed_fieldless_enum_free(&local.ty, llbc)
                                || tyref_is_borrowed_integer_newtype(&local.ty, llbc)
                            {
                                None
                            } else if let Some(root) =
                                tyref_rootscope_class_root(&local.ty, llbc, tombstoned_leaves)
                            {
                                Some(root)
                            } else {
                                raw_address_owner_root(
                                    &local.ty,
                                    llbc,
                                    tombstoned_leaves,
                                    gc_struct_ids,
                                    raw_alloc_flavor_structs,
                                )
                            }
                        }),
                }
            };
            if let Some((root, _)) = cell_stamp {
                if !is_root_scope_class_root(&root) {
                    ty = ValueType::Ref(Some(root));
                }
            }
            let len_slot = len_shadow[i];
            let (ty, class_root) = match len_slot {
                Some(_)
                    if tyref_is_u8_window(&local.ty, llbc)
                        || tyref_is_mut_u8_slice(&local.ty, llbc)
                        || tyref_is_shared_ref_to_u8_window(&local.ty, llbc) =>
                {
                    // Window data word is CCHARP (`rffi.py` `CCHARP`). The
                    // register bank stays Unsigned so `getcalldescr` sees
                    // Int-kind; `class_root` lets `derive_subject_inputcells`
                    // seed `SomePtr` so `ann_direct_ptradd` (`s_p`) unions.
                    (ValueType::Unsigned, Some("CCHARP".to_string()))
                }
                Some(_) if tyref_is_fat_dyn(&local.ty, llbc) => {
                    // Fat dyn data word is the GC instance pointer
                    // (`rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
                    (ty, class_root)
                }
                Some(_) => (ValueType::Unsigned, None),
                None if tyref_raw_u8_ptr_param_is_ccharp(&local.ty, llbc) => {
                    // Every raw `*u8` parameter is CCHARP (`rffi.py` `CCHARP`).
                    // Same bank as a window data word (`getkind` of a raw Ptr).
                    (ValueType::Unsigned, Some("CCHARP".to_string()))
                }
                None if str_view_locals.get(i).copied().unwrap_or(false)
                    && tyref_is_u8_window(&local.ty, llbc) =>
                {
                    (ValueType::Str, None)
                }
                None => (ty, class_root),
            };
            paint_str_param_gcref(&var, &ty);
            if len_slot.is_none() {
                stamp_raw_ptr_param(
                    &var,
                    &ty,
                    &local.ty,
                    llbc,
                    static_addrs.error_carrier,
                    struct_fields,
                );
            }
            if class_root.as_deref() == Some("CCHARP") {
                stamp_as_ccharp(&var);
            }
            if self_dont_look_inside
                && len_slot.is_none()
                && (tyref_is_host_tagged_option_of_raw_ptr(&local.ty, llbc)
                    || trampoline_tagged.get(i - 1).copied().unwrap_or(false))
            {
                emit_tagged_raw_option_startblock_inputs(
                    &mut graph,
                    &mut input_ops,
                    &mut startblock_args,
                    &name,
                    i,
                    var,
                    ty,
                    class_root,
                );
                continue;
            }
            let param = if len_slot.is_some() {
                crate::model::InputParam::Data(i)
            } else {
                crate::model::InputParam::Whole(i)
            };
            input_ops.push(SpaceOperation {
                result: Some(var.clone()),
                kind: OpKind::Input {
                    name: name.clone(),
                    ty,
                    class_root,
                    param: Some(param),
                },
            });
            startblock_args.push(var);
            if let Some(len_slot) = len_slot {
                let len_var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                let len_name = format!("{name}_len");
                graph.name_value_var(&len_var, len_name.clone());
                paint_str_param_gcref(&len_var, &ValueType::Unsigned);
                input_ops.push(SpaceOperation {
                    result: Some(len_var.clone()),
                    kind: OpKind::Input {
                        name: len_name,
                        ty: pair_len_input_value_type(&local.ty, llbc),
                        class_root: None,
                        param: Some(crate::model::InputParam::Length(i)),
                    },
                });
                startblock_args.push(len_var.clone());
                len_params.push((len_slot, len_var));
            }
        }
        if let Some(ret_slot) = ret_len_slot_local {
            let var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let name = "ret_len_slot".to_string();
            graph.name_value_var(&var, name.clone());
            paint_str_param_gcref(&var, &ValueType::Unsigned);
            input_ops.push(SpaceOperation {
                result: Some(var.clone()),
                kind: OpKind::Input {
                    name,
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: Some(crate::model::InputParam::ReturnLen),
                },
            });
            startblock_args.push(var.clone());
            len_params.push((ret_slot, var));
        }
        for (len_slot, len_var) in len_params {
            local_var[len_slot] = Some(LocalValue::One(len_var));
        }
        // Startblock gets the args as its inputargs. The startblock is
        // BlockId(0), already created by `FunctionGraph::new`.
        for var in &startblock_args {
            graph.push_inputarg_var(graph.startblock, var.clone());
        }
        // Push the paired `OpKind::Input` ops into the startblock so
        // `derive_subject_inputcells` can project each inputarg's
        // declared ValueType to a SomeValue shell.
        graph
            .block_mut(graph.startblock)
            .operations
            .extend(input_ops);

        // `FlowContext.build_flow` records a block only when `pendingblocks`
        // reaches it. Edges `successor_blocks` does not emit — every
        // `on_unwind`, and a `SwitchInt` panic default whose arms are
        // outside the niche shape — never enqueue a block, so those MIR
        // blocks get no `BlockId`, no per-block row, and no dead stub. A
        // niche-shaped `SwitchInt` keeps that default
        // (`lower_niche_option_switch`).
        let lowered = lowered_reachable_mask(llbc, body);
        let block_id = MirBlockMap::from_lowered(&mut graph, &lowered);
        let oopspec_fns = OopspecFns::new(oopspec_fn_paths(llbc), program_oopspec);
        let mut cell_plan = collect_cell_scalar_locals(
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            tombstoned_leaves,
            body,
            arg_count,
            &forward_reached,
            dont_look_inside,
            &oopspec_fns,
            struct_fields,
        );
        let function_scope_plan = collect_function_scope_spill_cells(
            llbc,
            gc_struct_ids,
            body,
            arg_count,
            &forward_reached,
            dont_look_inside,
            &oopspec_fns,
            &cell_plan.locals,
            struct_fields,
        );
        for (local, root) in
            compute_gc_cell_locals(llbc, body, &gc_mut_ref_locals, &gc_mut_ref_params, |ty| {
                mut_ref_cell_root_of(
                    ty,
                    llbc,
                    tombstoned_leaves,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                )
            })
        {
            if cell_plan.locals.contains(local) {
                continue;
            }
            if local >= cell_plan.descr.len() {
                cell_plan.descr.resize(local + 1, None);
            }
            cell_plan.locals.insert(local);
            cell_plan.descr[local] = Some(CellDescr::GcRef { root });
        }
        let function_scope_start = n_slots;
        n_slots += function_scope_plan.len();
        local_var.resize(n_slots, None);
        let mut extra_live =
            compute_index_write_extra_live(body, llbc, gc_struct_ids, struct_fields);
        let interior_live =
            compute_interior_field_extra_live(body, llbc, gc_struct_ids, tombstoned_leaves);
        let interior_pointer_alias_calls =
            interior_pointer_alias_calls(body, llbc, tombstoned_leaves);
        if extra_live.len() < interior_live.len() {
            extra_live.resize(interior_live.len(), Vec::new());
        }
        for (bb_idx, locals) in interior_live.into_iter().enumerate() {
            if bb_idx < extra_live.len() {
                extra_live[bb_idx].extend(locals);
            }
        }
        let iter_payload_live = slice_iter_payload_extra_live(body, &slice_next_iter);
        if extra_live.len() < iter_payload_live.len() {
            extra_live.resize(iter_payload_live.len(), Vec::new());
        }
        for (bb_idx, locals) in iter_payload_live.into_iter().enumerate() {
            extra_live[bb_idx].extend(locals);
        }
        let glue_call_drops = glue_call_drop_blocks(body, llbc);
        // A root-bracket guard's `Drop` lowers to a call that takes the
        // guard's one word, so the dropping block reads it.  Every
        // other drop is pure control flow as far as liveness is concerned;
        // without this the guard reaches no drop block's inputargs and the
        // close has no place to name.  `glue_call_drops` is the same fact for
        // the `drop_in_place` spelling #1689 already keeps live.
        let root_scope_moved_locals = MovedOutLocals::new(body, llbc);
        let root_bracket = analyze_root_brackets(body, llbc, &root_scope_moved_locals, root_stack);
        if extra_live.len() < body.body().len() {
            extra_live.resize(body.body().len(), Vec::new());
        }
        for (bb_idx, local) in root_scope_drop_sites(body, llbc, &root_scope_moved_locals) {
            // An erased bracket emits no close, so its guard is not read at
            // the drop and must not be kept live for one.
            if root_bracket.is_erased_scope(local) {
                continue;
            }
            extra_live[bb_idx].push(local);
        }
        // A `get` this pass answers with the pinned value is a use of that
        // value the MIR never spells, the same synthetic-use shape
        // `compute_index_write_extra_live` handles for a deferred array write.
        for (bb_idx, value_local) in &root_bracket.get_sites {
            extra_live[*bb_idx].push(*value_local);
        }
        for (bb_idx, slice_local, _) in root_bracket
            .slice_gets
            .iter()
            .chain(root_bracket.slice_copies.iter())
        {
            extra_live[*bb_idx].push(*slice_local);
        }
        // Rewritten leftover `get(base + len + i)` is `getarrayitem` of
        // that slice at the runtime index; the original `get` names
        // neither.
        for (bb_idx, slice_local, index_local) in &root_bracket.slice_gets_runtime {
            extra_live[*bb_idx].push(*slice_local);
            extra_live[*bb_idx].push(*index_local);
        }
        // The STR chars view aliases its slice to `base`, which the
        // `from_raw_parts` block does not spell. Keep `base` live there so
        // the alias names the block's own input, the same synthetic-use
        // shape as a deferred array write.
        for (bb_idx, base) in str_chars_view_extra_live(body, llbc) {
            if bb_idx < extra_live.len() {
                extra_live[bb_idx].push(base);
            }
        }
        // `StorageDead` of a window local is the last use of its GC owner
        // (`objectmodel.keepalive_until_here`).
        let owner_dead = window_owner_storage_dead_extra_live(llbc, body, &owner_shadow);
        if extra_live.len() < owner_dead.len() {
            extra_live.resize(owner_dead.len(), Vec::new());
        }
        for (bb_idx, locals) in owner_dead.into_iter().enumerate() {
            extra_live[bb_idx].extend(locals);
        }
        let borrow_live = compute_borrow_referent_extra_live(body, llbc, &gc_mut_ref_locals);
        if extra_live.len() < borrow_live.len() {
            extra_live.resize(borrow_live.len(), Vec::new());
        }
        for (bb_idx, locals) in borrow_live.into_iter().enumerate() {
            extra_live[bb_idx].extend(locals);
        }
        let cell_extra = cell_scope_extra_live(llbc, body, &cell_plan, &forward_reached);
        if extra_live.len() < cell_extra.len() {
            extra_live.resize(cell_extra.len(), Vec::new());
        }
        for (bb_idx, locals) in cell_extra.into_iter().enumerate() {
            extra_live[bb_idx].extend(locals);
        }
        // Unit-return unique `&mut` IntegerRepr argument is in-out of
        // that word (`rint.py` `IntegerRepr`). Keep it live at Return
        // so the rebound word is the CFG return (`ll_hash_int`).
        if let Some(local) = locals_mut_integer_newtype_inout_local(llbc, &body.locals) {
            if extra_live.len() < body.body().len() {
                extra_live.resize(body.body().len(), Vec::new());
            }
            for (bb_idx, slots) in extra_live.iter_mut().enumerate() {
                if bb_idx != 0 {
                    slots.push(local);
                }
            }
        }
        // Panic-abort blocks stay in the fixpoint above so their uses still
        // flow into the switch that targets them. Only the lowered closure
        // keeps a row; filtering before the extensions below keeps the
        // dropped rows from growing to `n_slots` bits.
        let mut gc_cell_locals = bit_set::BitSet::new();
        for local in cell_plan.locals.iter() {
            if matches!(
                cell_plan.descr.get(local).and_then(Option::as_ref),
                Some(CellDescr::GcRef { .. })
            ) {
                gc_cell_locals.insert(local);
            }
        }
        let mut block_live_in: Vec<(usize, LocalSet)> = compute_mir_liveness(
            llbc,
            body,
            &extra_live,
            &glue_call_drops,
            &cell_plan.locals,
            &gc_cell_locals,
        )
        .into_iter()
        .enumerate()
        .filter(|(mir_bb, _)| lowered.get(*mir_bb).copied().unwrap_or(false))
        .collect();
        // Seed live-in ordinary parameters with empty tuple provenance
        // (`SomeTuple.union`): an unused parameter whose entry value is
        // unconditionally overwritten before any read stays `None` so replacing
        // it with a cell-bearing tuple succeeds, while a partial reassignment
        // that can keep the entry path conflicts (`conflicting MutRef cell
        // layouts`).
        let bb0_live_in = block_live_in
            .iter()
            .find(|(mir_bb, _)| *mir_bb == 0)
            .map(|(_, live)| live);
        for idx in 1..=(body.locals.arg_count as usize) {
            if !self_dont_look_inside && closure_args_tuple_param == Some(idx) {
                continue;
            }
            if idx < gc_mut_ref_tuple_fields.len()
                && gc_mut_ref_tuple_fields[idx].is_none()
                && bb0_live_in.is_some_and(|live| live.contains(idx))
            {
                gc_mut_ref_tuple_fields[idx] = Some(TupleCellProvenance::empty());
            }
        }
        // The erased guard, its borrows, its `base()` results, the
        // `base + k` and `shadow_stack_len` indices, the `pin_roots`
        // argument temporaries and the closure-capture temporaries bind no
        // Variable, so no block may ask a predecessor to pass one. The
        // pinned values stay live: `get_sites` already pushed them.
        if root_bracket.enabled {
            for (_, live) in &mut block_live_in {
                for scope in root_bracket.scopes.iter() {
                    live.remove(scope);
                }
                for alias in root_bracket.aliases.keys() {
                    live.remove(*alias);
                }
                for base in root_bracket.base_results.keys() {
                    live.remove(*base);
                }
                for temp in root_bracket.slot_temps.keys() {
                    live.remove(*temp);
                }
                for temp in root_bracket.pin_temps.keys() {
                    // Const `[u8; N]` STR aliases stay live so Index of
                    // `*_t` sees the Constant (`rstr.py` `ll_stritem_nonneg`).
                    if !const_byte_str_locals.get(*temp).copied().unwrap_or(false) {
                        live.remove(*temp);
                    }
                }
                for temp in root_bracket.capture_temps.keys() {
                    if !const_byte_str_locals.get(*temp).copied().unwrap_or(false) {
                        live.remove(*temp);
                    }
                }
            }
        }
        // Local-aggregate `FrameLocalsRoot` dests bind no Variable
        // (`lower_erased_gc_root_registration_call`). `#276` `drop(_locals_root)`
        // keeps the dest live into the `mem::drop` block; strip it, and the
        // drop temps, the way erased `RootScope` guards are stripped.
        let gc_root_ident: gc_root_registration::EffectMemo =
            std::sync::Mutex::new(std::collections::HashMap::new());
        let erased_gc_root_locals =
            gc_root_registration::erased_registration_locals(body, llbc, &gc_root_ident);
        if !erased_gc_root_locals.is_empty() {
            for (_, live) in &mut block_live_in {
                for local in &erased_gc_root_locals {
                    live.remove(*local);
                }
            }
        }
        // A pair slice's length is live wherever its pointer is, and the
        // return length slot everywhere.
        let raw_array_storage: Vec<usize> = raw_array
            .iter()
            .enumerate()
            .filter_map(|(local, role)| {
                matches!(role, Some(RawArrayRole::Storage { .. })).then_some(local)
            })
            .collect();
        for (_, live) in &mut block_live_in {
            let lens: Vec<usize> = live
                .iter()
                .filter_map(|local| len_shadow.get(local).copied().flatten())
                .collect();
            live.extend(lens);
            live.extend(ret_len_slot_local);
            live.extend(raw_array_storage.iter().copied());
        }
        // Owner slots are not startblock ABI params (`(data, len)` only).
        // Function-scope residual-`&T` cells are the same: malloc on
        // entry, free on exit, live-in everywhere except bb0. Repeat start
        // indexes travel the same way (`FrameState.copy`).
        for (mir_bb, live) in &mut block_live_in {
            if *mir_bb == 0 {
                continue;
            }
            let owners: Vec<usize> = live
                .iter()
                .filter_map(|local| owner_shadow.get(local).copied().flatten())
                .collect();
            live.extend(owners);
            let starts: Vec<usize> = live
                .iter()
                .filter_map(|local| start_shadow.get(local).copied().flatten())
                .collect();
            live.extend(starts);
            live.extend(function_scope_start..n_slots);
        }
        for (mir_bb, live) in &mut block_live_in {
            if *mir_bb == 0 {
                continue;
            }
            let extras: Vec<usize> = live
                .iter()
                .filter_map(|local| atomic_shadow.get(local))
                .flat_map(|shadow| {
                    shadow
                        .parent
                        .into_iter()
                        .chain(shadow.indexes.iter().copied())
                })
                .collect();
            live.extend(extras);
        }
        // Filtered to lowered blocks before the slot extensions above, so
        // dropped rows never grew to `n_slots` bits.
        let block_live_in: Vec<LocalSet> =
            block_live_in.into_iter().map(|(_, live)| live).collect();
        let nrows = block_id.nrows();
        let mut block_entry_local_var = vec![
            PackedLocalRow {
                len: n_slots,
                bound: Vec::new(),
                interiors: Vec::new(),
            };
            nrows
        ];
        let block_entry_positional_aggregate_locals = vec![std::collections::HashMap::new(); nrows];
        // A `[T; N]` array borrowed as a slice lives in a raw item buffer
        // for the whole body, the frame slot a native frame gives it: the
        // buffer is allocated on entry, reused by every construction of the
        // array and freed at each return.
        for (local, role) in raw_array.iter().enumerate() {
            let Some(RawArrayRole::Storage { kind, len }) = role else {
                continue;
            };
            let length = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let items = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(graph.startblock).operations.extend([
                SpaceOperation {
                    result: Some(length.clone()),
                    kind: OpKind::ConstUInt(*len),
                },
                SpaceOperation {
                    result: Some(items.clone()),
                    kind: OpKind::Call {
                        target: CallTarget::FunctionPath {
                            segments: majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::BufferNew,
                                *kind,
                            )
                            .split("::")
                            .map(str::to_string)
                            .collect(),
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![length]),
                        result_ty: ValueType::Unsigned,
                    },
                },
            ]);
            local_var[local] = Some(LocalValue::One(items));
        }
        for local in cell_plan.locals.iter() {
            if !matches!(
                input_bindings.of_local(local),
                crate::front::repr_binding::ParamBinding::One
            ) {
                continue;
            }
            match cell_plan.descr.get(local).and_then(|d| d.as_ref()).cloned() {
                Some(CellDescr::GcRef { root }) => {
                    let start = graph.startblock;
                    let incoming = local_var[local].as_ref().and_then(|value| value.one().ok());
                    let cell = emit_mut_ref_cell_ctor(&mut graph, start, &root);
                    if local >= 1 && local <= arg_count {
                        if let Some(incoming) = incoming {
                            emit_mut_ref_cell_store(
                                &mut graph,
                                start,
                                cell.clone(),
                                &root,
                                incoming,
                            );
                        }
                    }
                    local_var[local] = Some(LocalValue::One(cell));
                }
                Some(CellDescr::Raw {
                    item_ty,
                    itemsize,
                    is_item_signed,
                }) => {
                    if cell_plan.has_storage_live.contains(local) {
                        continue;
                    }
                    let start = graph.startblock;
                    let incoming = local_var[local].as_ref().and_then(|value| value.one().ok());
                    let ptr = emit_raw_cell_malloc(&mut graph, start, itemsize);
                    if let Some(incoming) = incoming {
                        emit_raw_cell_store(
                            &mut graph,
                            start,
                            ptr.clone(),
                            incoming,
                            item_ty,
                            itemsize,
                            is_item_signed,
                        );
                    }
                    local_var[local] = Some(LocalValue::One(ptr));
                }
                Some(CellDescr::RawStruct { owner, zero, .. }) => {
                    if cell_plan.has_storage_live.contains(local) {
                        continue;
                    }
                    let start = graph.startblock;
                    let ptr = emit_raw_struct_cell_malloc(&mut graph, start, owner, zero);
                    local_var[local] = Some(LocalValue::One(ptr));
                }
                None => {}
            }
        }
        let mut function_scope_cells = Vec::with_capacity(function_scope_plan.len());
        for (i, plan) in function_scope_plan.into_iter().enumerate() {
            let slot = function_scope_start + i;
            let start = graph.startblock;
            let ptr = emit_raw_cell_malloc(&mut graph, start, plan.itemsize);
            local_var[slot] = Some(LocalValue::One(ptr));
            function_scope_cells.push(FunctionScopeCell {
                slot,
                place: plan.place,
            });
        }
        if !block_entry_local_var.is_empty() {
            block_entry_local_var[0] = PackedLocalRow::pack_bindings(&local_var);
        }
        let rstr_str_ptr_locals: Vec<usize> = body
            .locals
            .locals
            .iter()
            .enumerate()
            .filter_map(|(i, local)| {
                tyref_raw_ptr_pointee_is_string_value(&local.ty, llbc).then_some(i)
            })
            .collect();
        let mut local_entry_stamp: Vec<
            Option<(
                Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
                bool,
            )>,
        > = vec![None; body.locals.locals.len()];
        for (mir_bb, bid) in block_id.iter_lowered() {
            if mir_bb == 0 {
                continue;
            }
            let row = block_id.row(mir_bb);
            let Some(live) = block_live_in.get(row) else {
                continue;
            };
            for local_idx in live.iter() {
                let var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                // Loop-header inputargs are these variables
                // (`lower_framestate` Pass 0). `list.getitem` /
                // `list.setitem` read `args[0].concretetype`.
                if let Some(local) = body.locals.locals.get(local_idx) {
                    let entry = local_entry_stamp[local_idx].get_or_insert_with(|| {
                        let probe = Variable::new();
                        stamp_rust_vec_header(
                            &probe,
                            &local.ty,
                            llbc,
                            struct_fields,
                            &struct_layouts,
                        );
                        stamp_raw_u8_ccharp(&probe, &local.ty, llbc);
                        let is_rstr = rstr_str_ptr_locals.binary_search(&local_idx).is_ok();
                        if is_rstr {
                            stamp_as_rstr_str(&probe);
                        }
                        (probe.concretetype(), is_rstr)
                    });
                    if entry.1 {
                        FunctionGraph::set_concretetype_of_inline(
                            &var,
                            crate::model::ConcreteType::GcRef,
                        );
                    }
                    if let Some(ct) = &entry.0 {
                        var.set_concretetype(Some(ct.clone()));
                    }
                } else if let Some(slot_ty) =
                    atomic_shadow_slot_ty(&atomic_class, &atomic_shadow, local_idx)
                {
                    stamp_rust_vec_header(&var, slot_ty, llbc, struct_fields, &struct_layouts);
                    stamp_raw_u8_ccharp(&var, slot_ty, llbc);
                }
                if owner_slots.contains(&local_idx) {
                    crate::model::FunctionGraph::set_concretetype_of_inline(
                        &var,
                        crate::model::ConcreteType::GcRef,
                    );
                }
                graph.push_inputarg_var(bid, var.clone());
                block_entry_local_var[row].set(local_idx, var);
            }
        }
        let mut lowering = Self {
            graph,
            llbc,
            struct_fields,
            struct_layouts,
            inline_variant_fields: &[],
            raw_alloc_flavor_structs: raw_alloc_flavor_structs.clone(),
            dont_look_inside,
            specialize_memo,
            oopspec_fns,
            tombstoned_leaves,
            gc_struct_ids,
            value_type_by_id,
            immutable_fields,
            body,
            static_addrs,
            jitdriver_receiver_roots,
            arg_count,
            local_var,
            rstr_str_ptr_locals,
            len_shadow,
            owner_shadow,
            start_shadow,
            length_only,
            atomic_shadow,
            atomic_class,
            atomic_template,
            atomic_unbound_defaults: Vec::new(),
            ret_len_slot_local,
            raw_array,
            item_addr,
            repeat_view,
            slice_next_iter,
            interior_pointer_alias_calls,
            emit_block: block_id.clone(),
            block_id,
            forward_reached,
            call_dest_locals: std::cell::OnceCell::new(),
            projected_store_roots: std::cell::OnceCell::new(),
            block_predecessors: std::cell::OnceCell::new(),
            block_live_in,
            block_entry_local_var,
            input_copied_from: InputCopiedFrom::new(copied_from_base),
            object_vec_headers: std::collections::HashSet::new(),
            block_entry_positional_aggregate_locals,
            block_positional_seen: empty_block_local_sets(nrows),
            block_positional_conflict: empty_block_local_sets(nrows),
            block_entry_string_byte_view_locals: {
                let mut rows = empty_block_local_sets(nrows);
                for (i, marked) in str_view_locals.iter().enumerate() {
                    if *marked {
                        for row in &mut rows {
                            row.insert(i);
                        }
                    }
                }
                // BytesBlock / STR `as_bytes` dests (`block_u8`) are the
                // same one-word view (`rstr.py` `STR`); `[p..p+count]` is
                // `__getslice_range` (`LLHelpers.ll_stringslice_startstop`).
                for (i, marked) in block_u8.iter().enumerate() {
                    if *marked {
                        for row in &mut rows {
                            row.insert(i);
                        }
                    }
                }
                rows
            },
            block_byte_view_seen: empty_block_local_sets(nrows),
            block_byte_view_conflict: empty_block_local_sets(nrows),
            block_entry_list_view_locals: {
                let mut rows = empty_block_local_sets(nrows);
                for (i, marked) in list_view_locals.iter().enumerate() {
                    if *marked {
                        for row in &mut rows {
                            row.insert(i);
                        }
                    }
                }
                rows
            },
            block_list_view_seen: empty_block_local_sets(nrows),
            block_list_view_conflict: empty_block_local_sets(nrows),
            block_entry_whole_owner: empty_block_local_sets(nrows),
            positional_aggregate_locals: std::collections::HashMap::new(),
            binop_result_locals: compute_binop_result_locals(llbc, body),
            builder_mode: false,
            accum: accum.clone(),
            index_elem_alias: std::collections::HashMap::new(),
            interior_field_alias: std::collections::HashMap::new(),
            fused_copy_struct_get: std::collections::HashMap::new(),
            fused_copy_struct_get_cf: std::collections::HashMap::new(),
            interior_elem_locals: std::collections::HashSet::new(),
            atomic_ref_place: std::collections::HashMap::new(),
            gc_mut_ref_params,
            gc_mut_ref_option_params,
            gc_mut_ref_tuple_fields,
            borrow_referents,
            gc_mut_ref_locals,
            reassigned_locals,
            captured_borrow_locals_used: false,
            fn_family_args_tuples: fn_family_args_tuple_operands(body, llbc)
                .iter()
                .enumerate()
                .filter(|(_, operands)| operands.is_some())
                .map(|(local, _)| local)
                .collect(),
            in_framestate: false,
            widened_header_slots: Vec::new(),
            header_to_widen: None,

            cell_locals: cell_plan.locals,
            cell_descr: cell_plan.descr,
            cell_has_storage_live: cell_plan.has_storage_live,
            function_scope_cells,
            atomic_ordering_locals: std::collections::HashMap::new(),
            spec: None,
            spec_body: false,
            cross_crate: None,
            spec_types: &[],
            spec_const_generics: &[],
            const_discriminant_locals: std::collections::HashMap::new(),
            const_struct_fields: vec![None; n_locals],
            multi_assigned_locals: compute_multi_assigned_locals(llbc, body),
            mutably_borrowed_locals: compute_mutably_borrowed_locals(llbc, body)
                .into_iter()
                .collect(),
            string_byte_view_locals: str_view_locals
                .iter()
                .enumerate()
                .filter_map(|(i, marked)| marked.then_some(i))
                .chain(
                    block_u8
                        .iter()
                        .enumerate()
                        .filter_map(|(i, marked)| marked.then_some(i)),
                )
                .collect(),
            const_byte_str_locals,
            list_view_locals: list_view_locals
                .iter()
                .enumerate()
                .filter_map(|(i, marked)| marked.then_some(i))
                .collect(),
            whole_owner: vec![false; n_locals],
            list_view_fixed,
            list_view_native_vec,
            native_vec_header_locals,
            fat_box_vars: Vec::new(),
            exception_rstr_attr_vars: Vec::new(),
            rust_heap_string_attr_call_results: Vec::new(),
            projection_base_depth: 0,
            prebuilt_once_value_locals: Vec::new(),
            string_array_view_locals: Vec::new(),
            numeric_array_view_locals: Vec::new(),
            native_vec_windows: Vec::new(),
            native_vec_window_locals: Vec::new(),
            result_exc_call_results: Vec::new(),
            lowlevel_payload_recasts: Vec::new(),
            fallible_rbigint_sites: Vec::new(),
            rbigint_combinator_sites: Vec::new(),
            option_ok_or_else_try_sites: Vec::new(),
            carrier_combinator_sites: Vec::new(),
            result_map_err_sites: Vec::new(),
            next_call_results: Vec::new(),
            code_point_payload: None,
            map_collect_sites: Vec::new(),
            iterator_any_sites: Vec::new(),
            iterator_find_sites: Vec::new(),
            iterator_position_sites: Vec::new(),
            checked_arith_call_results: Vec::new(),
            vec_pop_call_results: Vec::new(),
            checked_arith_ok_or_else_sites: Vec::new(),
            checked_arith_uint_sites: Vec::new(),
            tagged_pair_aggregate_sites: Vec::new(),
            from_size_align_sites: Vec::new(),
            from_size_align_expect_sites: Vec::new(),
            from_size_align_call_sites: Vec::new(),
            layout_accessor_sites: Vec::new(),
            f1_array_addresses: Vec::new(),
            slice_first_sites: Vec::new(),
            slice_get_sites: Vec::new(),
            slice_is_ascii_sites: Vec::new(),
            saturating_mul_sites: Vec::new(),
            saturating_add_sites: Vec::new(),
            saturating_sub_sites: Vec::new(),
            range_iter_new_sites: Vec::new(),
            slice_index_rangefrom_sites: Vec::new(),
            slice_index_rangeto_sites: Vec::new(),
            slice_index_range_sites: Vec::new(),
            disc_combinator_sites: Vec::new(),
            result_try_sites: Vec::new(),
            niche_disc_vars: std::collections::HashSet::new(),
            exception_disc_vars: std::collections::HashMap::new(),
            exception_cascade_blocks: Vec::new(),
            cast_ptr_to_int_src: std::collections::HashMap::new(),
            raw_address_uint_src: std::collections::HashMap::new(),
            pointer_word_vars: std::collections::HashSet::new(),
            guard_word_vars: std::collections::HashSet::new(),
            native_header_tag_sites: Vec::new(),
            refcell_payload_vars: Vec::new(),
            pointer_word_arrays: std::collections::HashSet::new(),
            unsize_vtable_impl: std::collections::HashMap::new(),
            root_scope_moved_locals,
            root_bracket,
            owner_root: analyze_owner_roots(body, llbc),
            owner_root_reroot: None,
            assigned_cell: None,
            pending_vec_frees: Vec::new(),
            erased_gc_root_locals,
            gc_root_effects: None,
            gc_root_only_dropped: None,
            input_bindings,
            fn_id: 0,
            cache_leaf: String::new(),
            binding_graphs,
            return_merge: InteriorMerge::Unseen,
            impossible_union: std::cell::Cell::new(false),
        };
        lowering.stamp_param_bindings()?;
        if !lowering.block_entry_local_var.is_empty() {
            lowering.block_entry_local_var[0] = PackedLocalRow::pack_bindings(&lowering.local_var);
        }
        lowering.block_entry_whole_owner = lowering.compute_block_entry_whole_owner();
        Ok(lowering)
    }

    /// Overwrite startblock parameters from `input_bindings` (`bindinputargs`).
    fn stamp_param_bindings(&mut self) -> Result<(), LowerError> {
        if self.input_bindings.is_all_one() {
            return Ok(());
        }
        for local in 1..=self.arg_count {
            match self.input_bindings.of_local(local) {
                ParamBinding::One => {}
                ParamBinding::ScalarAddress(kind) => {
                    let Some(var) = self
                        .local_var
                        .get(local)
                        .and_then(Option::as_ref)
                        .and_then(|v| v.one().ok())
                    else {
                        continue;
                    };
                    self.rewrite_scalar_address_input(&var);
                    if let Some(slot) = self.local_var.get_mut(local) {
                        *slot = Some(LocalValue::ScalarAddress(var, kind));
                    }
                }
                ParamBinding::FieldInterior(key) => {
                    let repr = self.field_interior_repr_from_dict_key(&key)?;
                    let Some(var) = self
                        .local_var
                        .get(local)
                        .and_then(Option::as_ref)
                        .and_then(|v| v.one().ok())
                    else {
                        continue;
                    };
                    var.set_concretetype(None);
                    self.rewrite_field_interior_input(&var, &key);
                    if let Some(slot) = self.local_var.get_mut(local) {
                        *slot = Some(LocalValue::FieldInterior(var, repr));
                    }
                }
                ParamBinding::SharedItemInterior(ll) => {
                    let Some(var) = self
                        .local_var
                        .get(local)
                        .and_then(Option::as_ref)
                        .and_then(|v| v.one().ok())
                    else {
                        continue;
                    };
                    self.seed_shared_item_interior_input(&var, &ll);
                }
            }
        }
        Ok(())
    }

    /// Formal is the caller's interior word (`bindinputargs`).
    ///
    /// `LowLevelAnnotatorPolicy.lowlevelspecialize` passes that word
    /// unchanged. The annotation is the same `SomeInteriorPtr`
    /// `bind_extended_interior_word` stamps, so a field use is
    /// `getinteriorfield` (`InteriorPtrRepr.rtype_getattr`).
    /// `concretetype` is `InteriorPtrRepr.lowleveltype`
    /// (`InteriorPtr::repr_lowleveltype`). The local stays
    /// [`LocalValue::One`]: the annotation rides the Variable.
    fn seed_shared_item_interior_input(
        &mut self,
        var: &Variable,
        ll: &crate::translator::rtyper::lltypesystem::lltype::InteriorPtr,
    ) {
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::llannotation::SomeInteriorPtr;

        if let Some(ct) = ll.repr_lowleveltype() {
            var.set_concretetype(Some(ct));
        }
        *var.annotation.borrow_mut() = Some(std::rc::Rc::new(SomeValue::InteriorPtr(
            SomeInteriorPtr::new(ll.clone()),
        )));
        for op in &mut self.graph.block_mut(self.graph.startblock).operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let OpKind::Input {
                ty, class_root: cr, ..
            } = &mut op.kind
            {
                *ty = crate::model::ValueType::Ref(None);
                *cr = None;
            }
        }
    }

    fn rewrite_field_interior_input(&mut self, var: &Variable, key: &FieldInteriorDictKey) {
        let class_root = key.owner_fallback.clone();
        for op in &mut self.graph.block_mut(self.graph.startblock).operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let OpKind::Input {
                ty, class_root: cr, ..
            } = &mut op.kind
            {
                *ty = crate::model::ValueType::Ref(Some(class_root.clone()));
                *cr = Some(class_root.clone());
            }
        }
    }

    /// ScalarAddress formals are the address word (`PtrRepr.lowleveltype`).
    fn rewrite_scalar_address_input(&mut self, var: &Variable) {
        for op in &mut self.graph.block_mut(self.graph.startblock).operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let OpKind::Input {
                ty, class_root: cr, ..
            } = &mut op.kind
            {
                let (word_ty, word_cr) =
                    crate::front::repr_binding::scalar_address_word_type(ty.clone(), cr.clone());
                *ty = word_ty;
                *cr = word_cr;
            }
        }
        crate::front::repr_binding::stamp_scalar_address_word(var);
    }

    /// Rebuild interned `InteriorPtrRepr` from the dict key (`getrepr`).
    /// The dummy Place's Local index is unused; `defined_local` is the owner.
    pub(in crate::front::mir) fn field_interior_repr_from_dict_key(
        &self,
        key: &FieldInteriorDictKey,
    ) -> Result<Rc<FieldInteriorRepr>, LowerError> {
        if key.container {
            return Ok(Rc::new(FieldInteriorRepr {
                dict_key: key.clone(),
                place: None,
            }));
        }
        let place = self.dummy_place_from_dict_key(key).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "no TypeDecl for FieldInterior {}::{}",
                key.owner_fallback, key.field_name
            ))
        })?;
        self.field_interior_repr_from_place(&place)?.ok_or_else(|| {
            LowerError::Unsupported(format!(
                "dummy Place for {}::{} is not a scalar GC field",
                key.owner_fallback, key.field_name
            ))
        })
    }

    fn dummy_place_from_dict_key(&self, key: &FieldInteriorDictKey) -> Option<Place> {
        let def_id = key.owner_def_id?;
        let td = self.llbc.type_by_id(def_id)?;
        let fields = type_decl_struct_fields(td, self.llbc)?;
        let field_idx = fields.iter().enumerate().find_map(|(i, f)| {
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
            (name == key.field_name).then_some(i)
        })?;
        let owner_adt = serde_json::json!({
            "Adt": {
                "id": def_id,
                "generics": key.owner_generics.clone()
            }
        });
        let owner_ty = TyRef::Other(owner_adt.clone().into());
        let field_ty = tyref_subst_bound_typevar(&fields[field_idx].ty, &owner_ty, self.llbc);
        let owner_ref = serde_json::json!({"Ref": [null, owner_adt, "Mut"]});
        Some(Place {
            kind: PlaceKind::Projection(
                Box::new(Place {
                    kind: PlaceKind::Projection(
                        Box::new(Place {
                            kind: PlaceKind::Local(0),
                            ty: TyRef::Other(owner_ref.into()),
                        }),
                        ProjectionElem::Atom("Deref".to_string()),
                    ),
                    ty: owner_ty,
                }),
                ProjectionElem::Tagged(
                    serde_json::json!({"Field": [serde_json::Value::Null, field_idx as u64]})
                        .into(),
                ),
            ),
            ty: field_ty,
        })
    }

    pub(in crate::front::mir) fn note_impossible_union(&self) {
        self.impossible_union.set(true);
    }

    pub(in crate::front::mir) fn note_return_binding(&mut self) -> Result<(), LowerError> {
        let incoming = local_interior_merge(self.local_var.first().and_then(|s| s.as_ref()));
        let acc = std::mem::replace(&mut self.return_merge, InteriorMerge::Unseen);
        if interior_union_absorbs_impossible(&acc, &incoming) {
            self.note_impossible_union();
        }
        self.return_merge = merge_field_interior(acc, incoming).map_err(|_| {
            LowerError::Unsupported("return bindings disagree (convert_from_to)".to_string())
        })?;
        Ok(())
    }

    pub(in crate::front::mir) fn finish_return_binding(&mut self) {
        self.graph.impossible_union = self.impossible_union.get();
        self.graph.return_binding = match &self.return_merge {
            InteriorMerge::Unseen | InteriorMerge::NonInterior => {
                crate::model::GraphReturnBinding::One
            }
            InteriorMerge::Impossible => crate::model::GraphReturnBinding::Impossible,
            InteriorMerge::ScalarAddress(ScalarAddressKind::Raw) => {
                crate::model::GraphReturnBinding::ScalarAddressRaw
            }
            InteriorMerge::ScalarAddress(ScalarAddressKind::Interior) => {
                crate::model::GraphReturnBinding::ScalarAddressInterior
            }
            InteriorMerge::Interior(repr) => {
                crate::model::GraphReturnBinding::FieldInterior(repr.dict_key.clone())
            }
        };
    }

    pub(in crate::front::mir) fn param_binding_of_local(
        &self,
        local: usize,
    ) -> Result<ParamBinding, LowerError> {
        match self.local_var.get(local).and_then(Option::as_ref) {
            Some(LocalValue::FieldInterior(_, repr)) => {
                Ok(ParamBinding::FieldInterior(repr.dict_key.clone()))
            }
            Some(LocalValue::ScalarAddress(_, kind)) => Ok(ParamBinding::ScalarAddress(*kind)),
            Some(
                LocalValue::One(var) | LocalValue::Impossible(var) | LocalValue::ItemAddr(var),
            ) => {
                if super::operation::interior_annotation_has_field(var)
                    && let Some(interior) = super::operation::annotated_interior(var)
                {
                    Ok(ParamBinding::SharedItemInterior(interior.ll_ptrtype))
                } else {
                    Ok(ParamBinding::One)
                }
            }
            _ => Ok(ParamBinding::One),
        }
    }

    pub(in crate::front::mir) fn binding_key_of_call_args(
        &self,
        func: &CallFunc,
        arg_locals: &[Option<usize>],
    ) -> Result<BindingKey, LowerError> {
        let formals = regular_call_substituted_inputs(func, self.llbc);
        let mut params = Vec::with_capacity(arg_locals.len());
        for (i, loc) in arg_locals.iter().enumerate() {
            let actual = match loc {
                Some(local) => self.param_binding_of_local(*local)?,
                None => ParamBinding::One,
            };
            let binding = match actual {
                ParamBinding::FieldInterior(_)
                | ParamBinding::ScalarAddress(_)
                | ParamBinding::SharedItemInterior(_) => actual,
                ParamBinding::One => {
                    if formals.get(i).is_some_and(|ty| {
                        tyref_mut_raw_pointer_slot_descr(ty, self.llbc, self.gc_struct_ids)
                            .is_some()
                    }) {
                        ParamBinding::ScalarAddress(ScalarAddressKind::Raw)
                    } else {
                        ParamBinding::One
                    }
                }
            };
            params.push(binding);
        }
        Ok(BindingKey::from_params(params))
    }

    pub(in crate::front::mir) fn rewrite_look_inside_binding_args<A>(
        &self,
        mir_bb: usize,
        args: &mut [A],
        arg_locals: &[Option<usize>],
        spliced_positions: &[usize],
    ) -> Result<(), LowerError>
    where
        A: From<Variable>,
    {
        for (i, local) in arg_locals.iter().enumerate() {
            let Some(local) = *local else {
                continue;
            };
            let Some(&pos) = spliced_positions.get(i) else {
                continue;
            };
            let Some(slot) = args.get_mut(pos) else {
                continue;
            };
            match self.param_binding_of_local(local)? {
                ParamBinding::One => {}
                ParamBinding::ScalarAddress(_) => {
                    let word = self.defined_local(mir_bb, local)?;
                    crate::front::repr_binding::stamp_scalar_address_word(&word);
                    *slot = word.into();
                }
                ParamBinding::FieldInterior(_) | ParamBinding::SharedItemInterior(_) => {
                    *slot = self.defined_local(mir_bb, local)?.into();
                }
            }
        }
        Ok(())
    }

    pub(in crate::front::mir) fn dest_from_return_binding(
        &self,
        result_var: Variable,
        binding: &crate::model::GraphReturnBinding,
    ) -> Result<LocalValue, LowerError> {
        self.local_value_from_return_binding(result_var, binding)
    }

    fn local_value_from_return_binding(
        &self,
        result_var: Variable,
        binding: &crate::model::GraphReturnBinding,
    ) -> Result<LocalValue, LowerError> {
        match binding {
            crate::model::GraphReturnBinding::One => Ok(LocalValue::One(result_var)),
            crate::model::GraphReturnBinding::Impossible => Ok(LocalValue::Impossible(result_var)),
            crate::model::GraphReturnBinding::ScalarAddressRaw => Ok(LocalValue::ScalarAddress(
                result_var,
                ScalarAddressKind::Raw,
            )),
            crate::model::GraphReturnBinding::ScalarAddressInterior => Ok(
                LocalValue::ScalarAddress(result_var, ScalarAddressKind::Interior),
            ),
            crate::model::GraphReturnBinding::FieldInterior(key) => {
                let repr = self.field_interior_repr_from_dict_key(key)?;
                Ok(LocalValue::FieldInterior(result_var, repr))
            }
        }
    }

    /// `FunctionDesc.cachedgraph` + `recursivecall` at a look-inside Call.
    /// A miss only schedules (`addpendingblock`); `processblock` is not
    /// called recursively. The current `return_binding` is returned
    /// (`s_ImpossibleValue` until the callee finishes). `None` is no
    /// graph (`find_all_graphs` residualizes `func.graph.is_none()`).
    pub(in crate::front::mir) fn ensure_cached_graph(
        &self,
        fd: &FunDecl,
        bindings: &BindingKey,
        generics: Option<&serde_json::Value>,
    ) -> Result<Option<crate::model::GraphReturnBinding>, LowerError> {
        let Some(cache) = self.binding_graphs else {
            return Err(LowerError::Unsupported(
                "look-inside BindingKey Call without FunctionDesc._cache".to_string(),
            ));
        };
        let (key, spec) = crate::front::clause_spec::binding_cache_identity(
            fd,
            self.llbc,
            bindings.clone(),
            generics,
        );
        let caller = crate::front::repr_binding::BindingCacheKey {
            fn_id: self.fn_id,
            leaf: self.cache_leaf.clone(),
            bindings: self.input_bindings.clone(),
        };
        let mut cache = cache.borrow_mut();
        if cache.get(&key).is_some_and(|entry| entry.failed) {
            cache.register_notify(&key, crate::front::repr_binding::NotifySite::Local(caller));
            return Ok(None);
        }
        if cache.get(&key).is_none() {
            cache.insert_in_progress(key.clone(), spec);
            cache.enqueue_pending(key.clone());
        }
        cache.register_notify(&key, crate::front::repr_binding::NotifySite::Local(caller));
        let return_binding = cache
            .get(&key)
            .map(|entry| entry.return_binding.clone())
            .unwrap_or(crate::model::GraphReturnBinding::Impossible);
        Ok(Some(return_binding))
    }

    /// `tyref_to_value_type_with` over this lowering's sets, memoised per hash-cons id.
    pub(in crate::front::mir) fn value_type_of(&self, ty: &TyRef) -> ValueType {
        let id = match ty {
            TyRef::Dedup { id } => Some(*id as usize),
            TyRef::Inline { value: (id, _) } => Some(*id as usize),
            TyRef::Other(_) => None,
        };
        if let (Some(cache), Some(id)) = (self.value_type_by_id, id) {
            let hit = cache.borrow().get(id).cloned().flatten();
            if let Some(cached) = hit {
                return cached;
            }
        }
        let value = tyref_to_value_type_with(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        if let (Some(cache), Some(id)) = (self.value_type_by_id, id) {
            let mut cache = cache.borrow_mut();
            if id >= cache.len() {
                cache.resize(id + 1, None);
            }
            cache[id] = Some(value.clone());
        }
        value
    }

    /// Switch this lowering to builder form so the ctor / append /
    /// terminal materialisation sites of a builder-mode accumulator
    /// ([`is_builder_mode_accumulator`]) emit the `StringBuilder` markers
    /// instead of `ll_strconcat`. The canonical frontend selects this before
    /// lowering whenever [`graph_has_builder_accumulator`] succeeds.
    /// Returns whether any accumulator was found. Per-local membership is
    /// [`accum`](Self::accum); this records only the mode flag.
    pub(in crate::front::mir) fn enable_builder_mode(&mut self) -> bool {
        self.builder_mode = true;
        // Same "any builder-mode accumulator?" question as the pre-check, over
        // the owned-builder candidates only (see [`owned_builder_dest_locals`]).
        self.accum.has_builder
    }

    pub(in crate::front::mir) fn accumulator_is_builder_mode(&self, c: usize) -> bool {
        match self.accum.builder_mode.get(c) {
            Some(flag) => *flag,
            None => {
                let cache = ScanCache::new(self.body.locals.locals.len());
                cache.precompute_fresh(self.body, self.llbc);
                is_builder_mode_accumulator(&cache, self.body, self.llbc, c)
            }
        }
    }

    pub(in crate::front::mir) fn accumulator_of_append_arg(&self, rt: usize) -> Option<usize> {
        match self.accum.append_accumulator.get(rt) {
            Some(hit) => *hit,
            None => append_accumulator_of_arg_temp(self.body, self.llbc, rt),
        }
    }

    pub(in crate::front::mir) fn piece_accumulator_of_append_arg(
        &self,
        rt: usize,
    ) -> Option<usize> {
        match self.accum.append_piece_accumulator.get(rt) {
            Some(hit) => *hit,
            None => append_piece_accumulator_of_arg_temp(self.body, self.llbc, rt),
        }
    }

    pub(in crate::front::mir) fn accumulator_of_identity_arg(&self, rt: usize) -> Option<usize> {
        match self.accum.identity_accumulator.get(rt) {
            Some(hit) => *hit,
            None => identity_accumulator_of_arg_temp(self.body, self.llbc, rt),
        }
    }

    /// Owned `String` / `Wtf8Buf` accumulator `mem::take` rebinds.
    /// Walks `atomic_ref_place` through a two-phase `&mut` the way
    /// [`append_accumulator_of_arg_temp`] walks append receivers, then
    /// falls back to a MIR scan of [`take_receiver_of_borrow`].
    pub(in crate::front::mir) fn string_accumulator_of_take_arg(
        &self,
        take_arg: Option<usize>,
    ) -> Option<usize> {
        let rt = take_arg?;
        if let Some(MemSlot::Place(place)) = self.mem_slot(Some(rt)) {
            let place = self.concrete_borrow_place(place);
            if let PlaceKind::Local(i) = place.kind {
                let i = i as usize;
                if tyref_is_owned_str_builder(&place.ty, self.llbc)
                    || self
                        .body
                        .locals
                        .locals
                        .get(i)
                        .is_some_and(|local| tyref_is_owned_str_builder(&local.ty, self.llbc))
                {
                    return Some(i);
                }
            }
        }
        let cache = ScanCache::new(self.body.locals.locals.len());
        cache.precompute_fresh(self.body, self.llbc);
        let forward_blocks = forward_reachable_mask(self.llbc, self.body);
        for candidate in owned_builder_dest_locals(self.body, self.llbc) {
            if !is_fresh_str_builder(&cache, self.body, self.llbc, candidate) {
                continue;
            }
            for (bb_idx, block) in self.body.body().iter().enumerate() {
                if !forward_blocks[bb_idx] {
                    continue;
                }
                for stmt in &block.statements {
                    let Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) =
                        stmt.stmt_kind_ref()
                    else {
                        continue;
                    };
                    if matches!(source.kind, PlaceKind::Local(i) if i as usize == candidate)
                        && let PlaceKind::Local(direct_borrow) = place.kind
                        && take_receiver_of_borrow(self.body, self.llbc, direct_borrow as usize)
                            == Some(rt)
                    {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    pub(in crate::front::mir) fn lower(&mut self, order: BlockOrder) -> Result<(), LowerError> {
        self.seed_conflicting_borrow_referents()?;
        // Each MIR basic block is a FlowGraph block.  Locals live across
        // a successor edge are explicit `Link.args` into the target
        // block's `inputargs`, mirroring FlowContext.mergeblock rather
        // than relying on a function-wide slot table.
        for mir_bb in self.block_processing_order(order) {
            self.lower_block(mir_bb)?;
        }
        Ok(())
    }

    /// Block processing order over the lowered closure.
    ///
    /// Reverse-postorder of [`Self::model_succs`] from bb0
    /// (`flowcontext.py` `mergeblock`: a block is built from its incoming
    /// FrameState). Every non-loop-header predecessor is lowered first;
    /// a loop header hydrates the merged forward-edge state already in
    /// `block_entry_local_var`. Blocks `pendingblocks` would never reach
    /// are absent. `order` is kept so call sites still name Linear /
    /// ReversePostorder; both walk RPO.
    pub(in crate::front::mir) fn block_processing_order(&self, _order: BlockOrder) -> Vec<usize> {
        self.model_rpo()
    }

    // Framestate-threaded lowering (acyclic GAP-B path)

    /// Snapshot the current `local_var` table as a [`FrameState`].  Only
    /// the locals projection is populated — MIR has no value stack /
    /// pending exception / block-stack, so those stay at the `Default`
    /// (empty) shape.  `entries` is indexed by MIR local index; every
    /// framestate produced in this lowering uses the same indexing, so
    /// [`FrameState::union`] / [`FrameState::getvariables`] /
    /// [`FrameState::getoutputargs`] — all purely positional over
    /// `entries` / `locals_w` — line up across predecessors and merge
    /// targets without consulting any external slot table.
    pub(in crate::front::mir) fn link_words(&self) -> Vec<Option<Variable>> {
        link_words_of(&self.local_var)
    }

    /// Rebuild pair and slice-iterator locals from the link words a
    /// [`FrameState`] or a block-entry row carries. The shadow slot holds
    /// the length, or the item pointer of a slice iterator.
    pub(in crate::front::mir) fn hydrate_words(
        &self,
        words: Vec<Option<Variable>>,
    ) -> Vec<Option<LocalValue>> {
        let mut out: Vec<Option<LocalValue>> = words
            .iter()
            .cloned()
            .map(|word| word.map(LocalValue::One))
            .collect();
        for (local, shadow) in self.len_shadow.iter().enumerate() {
            let Some(shadow) = *shadow else {
                continue;
            };
            let Some(LocalValue::One(first)) = out.get(local).cloned().flatten() else {
                continue;
            };
            let Some(LocalValue::One(second)) = out.get(shadow).cloned().flatten() else {
                continue;
            };
            // `Enumerate<IterMut<T>>` of a Repeat object array is the
            // same slice iterator (`ListIteratorRepr`): the local word
            // is the index and the shadow is the item pointer. A pair
            // slice's shadow is the length, so only an iterator value
            // rebuilds `SliceIter`. Dest-driven `Iter<[u8; N]>` /
            // `Iter<u8>` / byte-window `Enumerate` use that same slot
            // (`assign_u8_window_iter_dest_shadows`).
            let is_iter = self.pair_local_is_iter(local)
                || self
                    .body
                    .locals
                    .locals
                    .get(local)
                    .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, self.llbc));
            let owner = self
                .owner_shadow
                .get(local)
                .copied()
                .flatten()
                .and_then(|slot| match out.get(slot).cloned().flatten() {
                    Some(LocalValue::One(v)) => Some(v),
                    _ => None,
                });
            let start = self
                .start_shadow
                .get(local)
                .copied()
                .flatten()
                .and_then(|slot| match out.get(slot).cloned().flatten() {
                    Some(LocalValue::One(v)) => Some(v),
                    _ => None,
                });
            if self.length_only.get(local).copied().unwrap_or(false) {
                out[local] = Some(LocalValue::One(first));
                continue;
            }
            out[local] = Some(if is_iter {
                LocalValue::SliceIter {
                    index: first,
                    items: second,
                }
            } else {
                LocalValue::Pair(first, second, owner, start)
            });
        }
        for (local, is_addr) in self.item_addr.iter().enumerate() {
            if *is_addr && let Some(LocalValue::One(addr)) = out.get(local).cloned().flatten() {
                out[local] = Some(LocalValue::ItemAddr(addr));
            }
        }
        out
    }

    /// Rebuild [`Self::local_var`] from a packed block-entry row, restoring
    /// the Repr annotation with the link words (`FrameState.setstate`).
    pub(in crate::front::mir) fn hydrate_row(
        &self,
        row: &PackedLocalRow,
    ) -> Vec<Option<LocalValue>> {
        let mut out = self.hydrate_words(row.unpack());
        overlay_interiors(&mut out, &row.interiors);
        out
    }

    pub(in crate::front::mir) fn getstate(&self) -> FrameState {
        FrameState {
            entries: self.link_words(),
            ..Default::default()
        }
    }

    /// Restore `local_var` from a [`FrameState`] produced by
    /// [`Self::getstate`] or [`FrameState::union`].  Slots are sized to
    /// the fixed local count; a `None` slot marks a local undefined on at
    /// least one predecessor path (union None-kill), so a later read
    /// fails-loud through [`Self::resolve_place`] as "uninitialised
    /// local" — the same use-before-def signal the monotonic path emits.
    pub(in crate::front::mir) fn setstate(&mut self, fs: &FrameState) {
        let n = self.local_var.len();
        let words = (0..n)
            .map(|i| fs.entries.get(i).cloned().flatten())
            .collect();
        self.local_var = self.hydrate_words(words);
    }

    /// Restore Variables and their field-only Repr from a packed
    /// [`FrameState`] (`setstate` plus the annotation `Variable.copy`
    /// keeps).
    fn restore_packed_with_state(&mut self, state: &FrameState, packed: &PackedFrameState) {
        self.setstate(state);
        overlay_interiors(&mut self.local_var, &packed.interiors);
        self.gc_mut_ref_tuple_fields.fill(None);
        for (slot, prov) in &packed.tuple_cells {
            let slot = *slot as usize;
            if !prov.is_empty() && slot < self.gc_mut_ref_tuple_fields.len() {
                self.gc_mut_ref_tuple_fields[slot] = Some(prov.clone());
            }
        }
        self.borrow_referents.fill(None);
        for (slot, referent) in &packed.borrow_referents {
            self.borrow_referents[*slot as usize] = Some(referent.clone());
        }
    }

    /// `Ptr(STR)` on every bound one-word local whose declared type is a
    /// raw pointer to rstr `STR`. Same helper as [`pygraph_initial_block`].
    fn stamp_bound_rstr_str_ptrs(&self) {
        for &i in &self.rstr_str_ptr_locals {
            let Some(slot) = self.local_var.get(i) else {
                continue;
            };
            let var = match slot {
                Some(
                    LocalValue::One(var)
                    | LocalValue::Impossible(var)
                    | LocalValue::FieldInterior(var, _)
                    | LocalValue::ScalarAddress(var, _)
                    | LocalValue::ItemAddr(var),
                ) => var,
                _ => continue,
            };
            stamp_as_rstr_str(var);
        }
    }

    /// Record `FrameState.copy`'s fresh input → predecessor Variable.
    ///
    /// Pass 2 writes the same pairs as link args after the target body
    /// is lowered. A use lowered in the target, such as the Acquire load
    /// of a quasi-immutable field, reads the predecessor operation through
    /// this map.
    pub(in crate::front::mir) fn note_copied_block_inputs(
        &mut self,
        source: &FrameState,
        copied: &FrameState,
    ) {
        let n = source.entries.len().min(copied.entries.len());
        for slot in 0..n {
            let (Some(src), Some(dst)) = (&source.entries[slot], &copied.entries[slot]) else {
                continue;
            };
            if src.id() != dst.id() {
                self.input_copied_from.insert(dst.id(), src.id());
                // `Variable.copy` (`flowspace/model.py`) keeps `concretetype`.
                // `FrameState.copy` leaves `annotation` unset; a
                // `SomeInteriorPtr` is the path on the value.
                copy_concretetype(src, dst);
                if let Some(&impl_id) = self.unsize_vtable_impl.get(&src.id()) {
                    self.unsize_vtable_impl.insert(dst.id(), impl_id);
                }
                copy_interior_annotation(src, dst);
            }
            self.inherit_copied_var(src, dst);
        }
    }

    /// `FrameState.copy` mints a fresh Variable per slot
    /// (`framestate.py` `_copy`). Provenance that lives on the source
    /// Variable has to follow that rename: the successor body reads the
    /// copy, not the predecessor's identity.
    pub(in crate::front::mir) fn inherit_copied_var(&mut self, src: &Variable, dst: &Variable) {
        if src.id() != dst.id() {
            self.input_copied_from.insert(dst.id(), src.id());
        }
        if let Some(orig) = self.cast_ptr_to_int_src.get(src).cloned() {
            self.cast_ptr_to_int_src.insert(dst.clone(), orig);
        }
        if let Some(orig) = self.raw_address_uint_src.get(src).cloned() {
            self.raw_address_uint_src.insert(dst.clone(), orig);
        }
        if self.var_is_object_vec_header(src) {
            self.object_vec_headers.insert(dst.id());
        }
        // Same set the `owner_root` FieldRead and erased `get` insert
        // (`tyref_is_erased_drop` / guard PATH). The Get dest aliases
        // that word; the successor's inputarg is this copy.
        if self.guard_word_vars.contains(src) {
            self.guard_word_vars.insert(dst.clone());
        }
        for site in &mut self.range_iter_new_sites {
            site.note_alias(src, dst);
        }
    }

    /// `framestate.py union` of two different values is a fresh Variable that
    /// stands for neither of them, so a fact about `dst` holds only when it
    /// holds for the value on both edges.
    pub(in crate::front::mir) fn join_copied_var(
        &mut self,
        a: &Variable,
        b: &Variable,
        dst: &Variable,
    ) {
        if dst.id() == a.id() || dst.id() == b.id() {
            return;
        }
        if let Some(origin) = self.common_copy_origin(a.id(), b.id()) {
            self.input_copied_from.insert(dst.id(), origin);
        }
        let agreed = |table: &std::collections::HashMap<Variable, Variable>| {
            let orig = table.get(a)?;
            (table.get(b)?.id() == orig.id()).then(|| orig.clone())
        };
        let ptr_src = agreed(&self.cast_ptr_to_int_src);
        let raw_src = agreed(&self.raw_address_uint_src);
        if let Some(orig) = ptr_src {
            self.cast_ptr_to_int_src.insert(dst.clone(), orig);
        }
        if let Some(orig) = raw_src {
            self.raw_address_uint_src.insert(dst.clone(), orig);
        }
        if self.var_is_object_vec_header(a) && self.var_is_object_vec_header(b) {
            self.object_vec_headers.insert(dst.id());
        }
        if self.guard_word_vars.contains(a) && self.guard_word_vars.contains(b) {
            self.guard_word_vars.insert(dst.clone());
        }
        for site in &mut self.range_iter_new_sites {
            if site.names(a) && site.names(b) {
                site.note_alias(a, dst);
            }
        }
    }

    /// The nearest Variable both `a` and `b` are `FrameState.copy` renames of.
    fn common_copy_origin(&self, a: u64, b: u64) -> Option<u64> {
        let chain = |start: u64| {
            std::iter::successors(Some(start), |id| self.input_copied_from.get(*id)).take(65)
        };
        chain(a).find(|id| chain(b).any(|other| other == *id))
    }

    /// `header` is the address of a `Vec<PyObjectRef>`.
    pub(in crate::front::mir) fn note_object_vec_header(&mut self, header: &Variable) {
        self.object_vec_headers.insert(header.id());
    }

    /// Whether `var` is that header, or a block input copied from one.
    pub(in crate::front::mir) fn var_is_object_vec_header(&self, var: &Variable) -> bool {
        if self.object_vec_headers.is_empty() {
            return false;
        }
        let mut id = var.id();
        // A chain longer than this, or a cycle, has no header within reach.
        for _ in 0..65 {
            if self.object_vec_headers.contains(&id) {
                return true;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return false,
            }
        }
        false
    }

    /// Whether MIR `local` currently holds a [`Self::note_object_vec_header`]
    /// address: the dest of a whole-list mut view (`deref_mut`,
    /// `as_mut_slice`, `index_mut(RangeFull)`).
    pub(in crate::front::mir) fn local_is_object_vec_header(&self, local: usize) -> bool {
        self.local_var
            .get(local)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())
            .is_some_and(|var| self.var_is_object_vec_header(&var))
    }

    /// The `Vec` header a pair-slice local was derived from (`deref` /
    /// `as_mut_slice`). Used to retarget `shadow_stack_copy_range` onto
    /// `shadow_stack_copy_range_into_vec` when the dest is the pair view
    /// (`rlist.py` `GcArray` write of the vec's item buffer).
    pub(in crate::front::mir) fn vec_header_var_of_slice_local(
        &self,
        local: usize,
    ) -> Option<Variable> {
        let mut cur = local;
        let mut seen = bit_set::BitSet::new();
        loop {
            if !seen.insert(cur) {
                return None;
            }
            let from_call = self.body.body().iter().find_map(|bb| {
                let Ok(TermKind::Call { call, .. }) = bb.term(self.llbc) else {
                    return None;
                };
                if !matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == cur) {
                    return None;
                }
                let CallFunc::Regular(reg) = &call.func else {
                    return None;
                };
                if !(is_rust_vec_slice_view_call(reg, self.llbc)
                    || is_deref_call(reg, self.llbc)
                    || vec_index_regular_unchecked_leaf(reg, self.llbc).is_some())
                {
                    return None;
                }
                tyref_rust_vec_item_kind(operand_tyref(call.args.first()?)?, self.llbc)?;
                let vec_local = operand_local(call.args.first())?;
                self.local_var
                    .get(vec_local)?
                    .as_ref()
                    .map(LocalValue::link_word)
            });
            if from_call.is_some() {
                return from_call;
            }
            cur = self.body.body().iter().find_map(|bb| {
                bb.statements.iter().find_map(|stmt| {
                    let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                        return None;
                    };
                    if place_base_local(place) != Some(cur) {
                        return None;
                    }
                    assign_copy_source(rvalue)
                })
            })?;
        }
    }

    /// Successor MIR blocks along the edges [`Self::lower_terminator`]
    /// actually materialises in the model graph.  This EXCLUDES
    /// `on_unwind` (dropped by `lower_call` and the `Assert` / `Drop`
    /// arms): the reachability / acyclicity / RPO that drive framestate
    /// threading must follow only the edges that exist in the produced
    /// `FunctionGraph`, otherwise an orphan cleanup chain would appear as
    /// a live merge predecessor.
    pub(in crate::front::mir) fn model_succs(&self, mir_bb: usize) -> Vec<usize> {
        successor_blocks(self.llbc, self.body, mir_bb, false)
    }

    /// True when MIR block `bb`'s terminator is a panic/abort stub
    /// (`Abort` / `Panic` / `UnwindResume`).  rustc lowers the out-of-range
    /// `default` arm of an enum-discriminant `SwitchInt` to such a block
    /// — an unreachable UB stub with no flowgraph analogue.  Excluding it
    /// from the switch's successors keeps the orphan `set_raise`
    /// cleanup chain (with its undefined etype/evalue) out of the produced
    /// graph instead of leaving it as a live, undefined-operand block.
    pub(in crate::front::mir) fn switch_default_targets_panic_abort(&self, bb: u64) -> bool {
        terminator_is_panic_abort(self.llbc, self.body, bb)
    }

    /// Reverse-postorder of the model-reachable component over
    /// [`Self::model_succs`].  Only blocks reachable from bb0 appear.
    /// In an acyclic graph RPO visits every predecessor of a block before
    /// the block itself, which is exactly the order the two-pass framestate
    /// threading relies on.
    pub(in crate::front::mir) fn model_rpo(&self) -> Vec<usize> {
        let n = self.body.body().len();
        if n == 0 {
            return vec![];
        }
        let mut state = vec![0u8; n];
        let mut postorder: Vec<usize> = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        state[0] = 1;
        while let Some(&(node, idx)) = stack.last() {
            let succs = self.model_succs(node);
            if idx < succs.len() {
                stack.last_mut().unwrap().1 += 1;
                let nxt = succs[idx];
                if state[nxt] == 0 {
                    state[nxt] = 1;
                    stack.push((nxt, 0));
                }
            } else {
                state[node] = 2;
                postorder.push(node);
                stack.pop();
            }
        }
        postorder.into_iter().rev().collect()
    }

    /// Stub `bb_id` as a dead bare-raise block: clear its body / exits /
    /// exitswitch, close it with a `set_raise`, and mark it `dead`.  Used
    /// for an `If`-arm a const-bool discriminant folded away
    /// (see [`Self::lower_framestate`]).  That arm is in the lowered
    /// closure — `model_succs` still lists both arms — so it has a graph
    /// block, and the fold is what makes the entry empty.  The real-path
    /// `function_graph_to_flowspace` prunes `dead` blocks
    /// (`remove_dead_blocks` parity), so the stub's orphan etype/evalue
    /// never reach the rtyper as undefined operands.  A block outside the
    /// closure is never recorded, so it needs no stub.
    pub(in crate::front::mir) fn stub_dead_block(&mut self, bb_id: BlockId) {
        let blk = self.graph.block_mut(bb_id);
        blk.operations.clear();
        blk.exits.clear();
        blk.exitswitch = None;
        self.graph.set_raise(bb_id, "mir-dead");
        self.graph.block_mut(bb_id).dead = true;
    }

    /// MIR blocks reached from `origin`'s exits, following exception-class
    /// cascade blocks. Those blocks are not in `block_to_mir` (they are
    /// created while the switch lowers), so a direct exit walk never sees
    /// the variant arms behind them. Each arm is returned once.
    fn framestate_mir_successors(&self, origin: BlockId, block_to_mir: &[usize]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen_cascade = Vec::new();
        let mut stack: Vec<BlockId> = self
            .graph
            .block(origin)
            .exits
            .iter()
            .map(|link| link.target)
            .collect();
        while let Some(tgt) = stack.pop() {
            if self.exception_cascade_blocks.contains(&tgt) {
                if seen_cascade.contains(&tgt) {
                    continue;
                }
                seen_cascade.push(tgt);
                stack.extend(self.graph.block(tgt).exits.iter().map(|link| link.target));
                continue;
            }
            let Some(tmir) = block_to_mir.get(tgt.0).copied() else {
                continue;
            };
            if tmir == usize::MAX || out.contains(&tmir) {
                continue;
            }
            out.push(tmir);
        }
        out
    }

    /// `true` when an exception-class cascade block is the only predecessor.
    /// Pass 2 rewrites MIR-to-MIR links only, so this arm must keep the
    /// inputargs `set_branch` already matched to the cascade link. A second
    /// predecessor would need both arities at once; decline to monotonic.
    fn cascade_arm_keeps_prebind_inputs(&self, bb_id: BlockId) -> Result<bool, LowerError> {
        if self.exception_cascade_blocks.is_empty() {
            return Ok(false);
        }
        let arity = self.graph.block(bb_id).inputargs.len();
        let mut from_cascade = false;
        let mut arity_mismatch = false;
        for &cid in &self.exception_cascade_blocks {
            for link in &self.graph.block(cid).exits {
                if link.target == bb_id {
                    from_cascade = true;
                    if link.args.len() != arity {
                        arity_mismatch = true;
                    }
                }
            }
        }
        if !from_cascade {
            return Ok(false);
        }
        let from_other = self.graph.blocks.iter().any(|block| {
            !self.exception_cascade_blocks.contains(&block.id)
                && block.exits.iter().any(|link| link.target == bb_id)
        });
        if from_other {
            return Err(LowerError::Unsupported(
                "exception-class cascade arm has a non-cascade predecessor".to_string(),
            ));
        }
        if arity_mismatch {
            return Err(LowerError::Unsupported(
                "exception-class cascade link arity disagrees with the arm inputargs".to_string(),
            ));
        }
        Ok(true)
    }

    /// Sorted identity ids of `bb_id`'s inputargs and of every operation
    /// result `variable_defined_in_block` would accept.
    fn block_defined_variable_ids(graph: &FunctionGraph, bb_id: BlockId) -> Vec<u64> {
        let b = graph.block(bb_id);
        let mut ids = Vec::with_capacity(b.inputargs.len() + b.operations.len());
        for var in &b.inputargs {
            ids.push(var.id());
        }
        for op in &b.operations {
            if let Some(var) = &op.result {
                ids.push(var.id());
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Lower the body threading locals as block inputargs / phis via
    /// per-block [`FrameState`]s, instead of the function-wide monotonic
    /// `local_var` table.  Handles both acyclic and cyclic bodies; this
    /// drains the GAP-B "undefined operand" census skips where a
    /// reassigned local reaches a merge with path-dependent values the
    /// monotonic single-slot scheme cannot represent, and puts cyclic
    /// bodies on the same orthodox flowspace shape as acyclic ones.
    ///
    /// `loop_headers` (from [`super::mir_cfg_loop_headers`]) marks the
    /// back-edge targets.  For an acyclic body it is all-`false` and this
    /// reduces exactly to the two-pass RPO walk.
    ///
    /// Two passes over the model-reachable blocks in reverse-postorder:
    ///
    ///   Pass 0 (cyclic only) — pre-seed every loop header's entry
    ///   framestate with the live-in phis `new` pre-bound for it
    ///   (`block_entry_local_var[H]`).  The RPO walk visits a loop header
    ///   before its back-edge predecessor (latch), so without a seed the
    ///   header's entry would miss the back-edge's contribution; seeding
    ///   it with the live-in Variables makes the header's inputargs real
    ///   phis that both the forward predecessor(s) and the latch thread
    ///   into during pass 2.
    ///
    ///   Pass 1 — for each block, `setstate` to its accumulated entry
    ///   framestate, set its (non-startblock) inputargs to the entry
    ///   framestate's variables, lower its statements + terminator
    ///   (reusing the monotonic per-op lowering, which closes
    ///   return / raise correctly and emits placeholder empty-args
    ///   goto / branch links because every successor still has empty
    ///   inputargs at close time), snapshot the exit framestate, and
    ///   union that exit into each model successor's entry framestate —
    ///   except a successor that is a loop header, whose pre-seeded entry
    ///   is fixed (the predecessor still threads into it in pass 2).
    ///
    ///   Pass 2 — re-argument each goto / branch link from the
    ///   predecessor exit / target entry framestates via `getoutputargs`,
    ///   preserving the link's target, exitcase, and the block's
    ///   `exitswitch`.
    ///
    /// Blocks outside the lowered closure are never recorded
    /// (`FlowContext.build_flow` / `pendingblocks`), so there is no orphan
    /// cleanup chain to stub.  bb0 (the startblock) keeps its
    /// `OpKind::Input`-paired parameter inputargs untouched — the
    /// opcode-dispatch arm extractor depends on that shape — so a
    /// back-edge into bb0 (which would demand reseeding the parameter
    /// slots as phis) declines to the monotonic fallback.
    pub(in crate::front::mir) fn lower_framestate(
        &mut self,
        loop_headers: &[bool],
    ) -> Result<(), LowerError> {
        self.in_framestate = true;
        let res = self.lower_framestate_inner(loop_headers);
        self.in_framestate = false;
        res
    }

    /// Lower with the frame state until the borrows of every loop header agree
    /// with its back edges. `flowcontext.py` `FlowContext.mergeblock` replaces
    /// a block whose state a later edge generalizes; here the body is lowered
    /// again with that header slot generalized. Each round generalizes a slot
    /// that was not, so the rounds end.
    pub(in crate::front::mir) fn lower_framestate_to_fixpoint(
        mut new_lowering: impl FnMut() -> Result<Lowering<'a>, LowerError>,
        loop_headers: &[bool],
    ) -> Result<Lowering<'a>, LowerError> {
        let mut widened: Vec<WidenedHeaderSlot> = Vec::new();
        loop {
            let mut lo = new_lowering()?;
            lo.widened_header_slots = widened.clone();
            match lo.lower_framestate(loop_headers) {
                Ok(()) => return Ok(lo),
                Err(e) => {
                    let Some(slot) = lo.header_to_widen.take() else {
                        return Err(e);
                    };
                    match widened.binary_search(&slot) {
                        Ok(_) => return Err(e),
                        Err(at) => widened.insert(at, slot),
                    }
                }
            }
        }
    }

    fn lower_framestate_inner(&mut self, loop_headers: &[bool]) -> Result<(), LowerError> {
        let n = self.body.body().len();
        if n == 0 {
            return Ok(());
        }
        // A back-edge into bb0 would force the parameter slots to become
        // phis, but bb0 must keep its `OpKind::Input`-paired parameter
        // inputargs (the opcode-dispatch arm extractor depends on that
        // shape).  Decline such bodies to the monotonic fallback.
        if loop_headers.first().copied().unwrap_or(false) {
            return Err(LowerError::Unsupported(
                "framestate: back-edge into startblock bb0 — declines to monotonic".to_string(),
            ));
        }
        let rpo = self.model_rpo();
        let returnblock = self.graph.returnblock;
        let exceptblock = self.graph.exceptblock;
        // Set once a header's body has been lowered. Forward edges stamp
        // before that; a back edge must not invent a path the body missed.
        let mut header_lowered = vec![false; n];

        // BlockId → MIR bb inverse.  returnblock / exceptblock (and any
        // non-MIR block) map to `usize::MAX` — they are merge sinks the
        // accumulation skips.
        let mut block_to_mir = vec![usize::MAX; self.graph.blocks.len()];
        for (mir, bid) in self.block_id.iter_lowered() {
            block_to_mir[bid.0] = mir;
        }

        let nrows = self.block_id.nrows();
        let mut entry_state: Vec<Option<PackedFrameState>> = vec![None; nrows];
        let mut exit_state: Vec<Option<PackedFrameState>> = vec![None; nrows];
        // bb0 enters with the parameter bindings established in `new`.
        entry_state[0] = Some(
            PackedFrameState::pack_exit_with_tuple_cells(
                self.getstate(),
                &self.local_var,
                &self.gc_mut_ref_tuple_fields,
            )
            .with_borrow_referents(&self.borrow_referents),
        );

        // Pass 0 (cyclic only) — pre-seed each loop header's entry
        // framestate with the live-in phis `new` pre-bound for it
        // (`block_entry_local_var[H]`, a fresh `Variable` per live-in
        // local already pushed as a `block_id[H]` inputarg).  The RPO
        // walk reaches a loop header before its latch, so this seed — not
        // a forward-predecessor union — is what makes the header's
        // inputargs the loop phis; the forward predecessor(s) and the
        // latch both thread into them in pass 2 via `getoutputargs`.
        // bb0 is never reseeded (guarded above + it is not in the merge
        // set), so its parameter inputargs / `Input` ops stay intact.
        for (h, &is_header) in loop_headers.iter().enumerate().take(n) {
            if is_header && h != 0 && self.block_id.is_lowered(h) {
                let row = self.block_id.row(h);
                let mut seed = PackedFrameState::pack_seed(FrameState {
                    entries: self.block_entry_local_var[row].unpack(),
                    ..Default::default()
                });
                for widened in &self.widened_header_slots {
                    if widened.header != h {
                        continue;
                    }
                    let key = widened.slot as u32;
                    if seed
                        .entries
                        .binary_search_by_key(&key, |(i, _)| *i)
                        .is_err()
                    {
                        continue;
                    }
                    match seed
                        .borrow_referents
                        .binary_search_by_key(&key, |(i, _)| *i)
                    {
                        Ok(i) => seed.borrow_referents[i].1 = BorrowReferent::Conflict,
                        Err(i) => seed
                            .borrow_referents
                            .insert(i, (key, BorrowReferent::Conflict)),
                    }
                }
                entry_state[row] = Some(seed);
            }
        }

        // Pass 1 — RPO walk: setstate, inputargs, lower, snapshot, union.
        for &bb in &rpo {
            let row = self.block_id.row(bb);
            let packed_st = match entry_state[row].as_ref() {
                Some(st) => st,
                None => {
                    // No live predecessor edge reached this block.  RPO
                    // over `model_succs` visits every model-predecessor
                    // before `bb`, and each unions its *lowered* exits
                    // into `bb`'s entry; a still-empty entry here means
                    // every model edge into `bb` was an `If`-arm that
                    // `lower_switch` folded away on a const-bool
                    // discriminant (a translation-time `const` gate such
                    // as `if WITHPREBUILTINT`), so `bb` is unreachable in
                    // the produced graph even though the raw `model_succs`
                    // closure — which reads the terminator before the fold —
                    // recorded a block for it.  Stub that block dead; the
                    // real-path adapter's reachability prune removes it, and
                    // threading dead state would only mint phis the legacy
                    // fallback cannot type.  `bb` is never bb0 (the
                    // startblock is seeded and visited first), so a bare
                    // raise stub is well-formed.
                    self.stub_dead_block(self.block_id[bb]);
                    continue;
                }
            };
            let st = packed_st.unpack();
            self.restore_packed_with_state(&st, packed_st);
            let bb_id = self.block_id[bb];
            // The startblock keeps its parameter inputargs + Input ops;
            // it is never a merge target in an acyclic body.
            // An arm entered only from an exception-class cascade keeps
            // the inputargs the cascade link was built against. Pass 2
            // does not rewrite that link (its source is not a MIR block).
            let keep_prebind = self.cascade_arm_keeps_prebind_inputs(bb_id)?;
            if bb != 0 && !keep_prebind {
                let inputargs = packed_st.getvariables();
                self.graph.block_mut(bb_id).inputargs = inputargs;
                // Anchor the block body to the framestate locals.
                // `lower_block` reloads `self.local_var` from
                // `block_entry_local_var[bb]` (the construction-time
                // per-block-entry Variables), so without this the body
                // would bind locals to those construction identities
                // while the inputargs above (and the `getoutputargs`
                // link args in Pass 2) carry the union-minted framestate
                // identities.  The mismatch leaves the body's operand
                // Variables defined as neither an inputarg nor an op
                // result, so `perform_register_allocation` assigns them
                // no colour and `assembler::lookup_coloring` aborts.
                // `self.local_var` here is exactly `restore_packed_with_state`'s
                // positional projection of the framestate entries, whose
                // Variable cells are the same identities `getvariables`
                // threaded into `inputargs`. The Repr rides the same pack.
                self.block_entry_local_var[row] = PackedLocalRow::pack_bindings(&self.local_var);
            }
            self.lower_block(bb)?;
            // A bounds fork or whole-enum move closes this MIR block's
            // head and leaves the real terminator on the tail / join.
            // Incoming edges still target `block_id`; successors are the
            // emit cursor's exits.
            let bb_id = self.emit_bb(bb);
            let mut ex = self.getstate();
            // Scrub phantom locals before threading.  A slot bound to a
            // Variable that is neither an inputarg nor an op result of this
            // block has no definition in the produced graph — e.g. a MIR
            // local the body never assigns, conservatively kept live by
            // `compute_mir_liveness` and prebound in `new`, that the
            // fully-inlined source leaves dead (the unread `MaybeUninit`
            // scratch a monomorphized `core::ptr::swap` carries).  The
            // monotonic path threads only `target_input_locals` (live-in)
            // via per-block prebind inputargs, so its copy is always a
            // defined block inputarg; the framestate threads every `Some`
            // slot positionally, so an undefined phantom would reach Pass 2
            // as a `Link.arg` defined at no source.  Drop it to `None`: a
            // dead local is irrelevant, and a later read of a genuinely
            // live-but-undefined slot still fails loud as an uninitialised
            // local through `resolve_place` — the same use-before-def
            // signal the monotonic `edge_args` raises.
            let defined_ids = Self::block_defined_variable_ids(&self.graph, bb_id);
            for slot in ex.entries.iter_mut() {
                if let Some(v) = slot
                    && defined_ids.binary_search(&v.id()).is_err()
                {
                    *slot = None;
                }
            }
            let packed_ex = PackedFrameState::pack_exit_with_tuple_cells(
                ex.clone(),
                &self.local_var,
                &self.gc_mut_ref_tuple_fields,
            )
            .with_borrow_referents(&self.borrow_referents);
            exit_state[row] = Some(packed_ex);
            let packed_ex = exit_state[row].as_ref().expect("just stored");
            // Union this exit into each model successor's entry state.
            // Successors are the just-closed exits, plus the MIR arms an
            // exception-class cascade reaches: those blocks are not MIR
            // blocks, and stopping at them left every later variant arm
            // with an empty entry. Pass 1 then `stub_dead_block`s the arm
            // (`set_raise` of AssertionError) and `remove_assertion_errors`
            // deletes the isinstance test that only existed to reach it.
            // Return / except sinks stay out (`block_to_mir` leaves them
            // as `usize::MAX`).
            let mir_succs = self.framestate_mir_successors(bb_id, &block_to_mir);
            header_lowered[bb] = true;
            for tmir in mir_succs {
                let trow = self.block_id.row(tmir);
                // A loop-header successor keeps its pre-seeded Variables
                // (Pass 0): its live-in phis are fixed, and this
                // predecessor threads into them in pass 2.  Unioning the
                // exit in would re-mint the phi Variables on the forward
                // edge and lose the seed the latch must thread into.
                // The Repr still unions (`FrameState.union` of the
                // annotation): equal interiors keep the interior,
                // interior vs non-interior is convert_from_to.
                // Shared `&K` of a by-value struct folds
                // `SomeInteriorPtr` onto that seed before the body
                // (`fold_loop_header_shared_interior`). A back edge
                // whose annotation is not that word is
                // `InteriorPtrRepr.convert_from_to` (`NotImplemented`).
                if loop_headers.get(tmir).copied().unwrap_or(false) {
                    if let Some(header) = entry_state[trow].as_mut() {
                        header
                            .merge_reprs_from(&packed_ex, &self.impossible_union)
                            .map_err(|slot| self.interior_convert_from_to_error(tmir, slot))?;
                        let lowered = header_lowered.get(tmir).copied().unwrap_or(true);
                        header
                            .merge_tuple_cells_from(&packed_ex, lowered)
                            .map_err(|(slot, left, right)| {
                                LowerError::Unsupported(format!(
                                    "bb{tmir}: conflicting MutRef cell layouts on tuple local {slot}: {left:?} vs {right:?}"
                                ))
                            })?;
                        // The seed binds only the locals live into the
                        // header, so a dead slot has no column entry.
                        header
                            .merge_borrow_referents_from(&packed_ex, lowered)
                            .map_err(|mismatch| {
                                let slot = match mismatch {
                                    HeaderBorrowMismatch::Changed(slot) => {
                                        self.header_to_widen = Some(WidenedHeaderSlot {
                                            header: tmir,
                                            slot,
                                        });
                                        slot
                                    }
                                    HeaderBorrowMismatch::CellAndWord(slot) => slot,
                                };
                                LowerError::Unsupported(format!(
                                    "bb{tmir}: loop-carried local {slot} merges borrows of different places"
                                ))
                            })?;
                        let seed = header.unpack();
                        let incoming = packed_ex.unpack();
                        let allow_new_stamp = !header_lowered.get(tmir).copied().unwrap_or(true);
                        self.fold_loop_header_shared_interior(&seed, &incoming, allow_new_stamp)
                            .map_err(|slot| {
                                self.loop_header_backedge_convert_from_to_error(tmir, slot)
                            })?;
                    }
                    continue;
                }
                let merged = match entry_state[trow].take() {
                    // First edge to reach `tmir` — `flowcontext.py`
                    // make_next_block`, whose whole body is `newstate =
                    // state.copy()` before `SpamBlock(newstate)`.
                    // `FrameState.copy` is "make a copy of this state in
                    // which all Variables are fresh" (framestate.py), and
                    // the freshness is what the flowspace shape rests on: a
                    // block's inputargs are Variables *distinct* from the
                    // link args feeding them, so per-Variable liveness can
                    // tell "read in the predecessor" apart from "read in the
                    // target".  Carrying `ex` through unchanged instead made
                    // the target's inputargs literally the predecessor's
                    // Variables — measured at 142598 of 153927 blocks — and
                    // `prune_dead_phis` (`transform_dead_op_vars`) then kept
                    // every link arg whose Variable happened to be read
                    // anywhere in the predecessor, however dead it was in the
                    // target.  Each slot is copied independently, so two
                    // slots holding one Variable become two distinct
                    // inputargs; `remove_duplicate_inputargs`
                    // (`remove_identical_vars_SSA`) recombines the ones that
                    // really are one phi column.
                    None => {
                        let copied = ex.copy(&mut self.graph);
                        self.note_copied_block_inputs(&ex, &copied);
                        packed_ex.with_copied_reprs(copied)
                    }
                    Some(prev) => {
                        let prev_fs = prev.unpack();
                        let merged = prev_fs.union(&ex, &mut self.graph).ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "framestate: union of predecessors failed at bb{tmir}"
                            ))
                        })?;
                        copy_agreed_concretetypes(&prev_fs, &ex, &merged);
                        for ((a, b), dst) in
                            prev_fs.entries.iter().zip(&ex.entries).zip(&merged.entries)
                        {
                            if let (Some(a), Some(b), Some(dst)) = (a, b, dst) {
                                self.join_copied_var(a, b, dst);
                            }
                        }
                        let interiors = prev
                            .union_reprs_for_entries(
                                &packed_ex,
                                &merged.entries,
                                &self.impossible_union,
                            )
                            .map_err(|slot| self.interior_convert_from_to_error(tmir, slot))?;
                        let tuple_cells = prev
                            .union_tuple_cells_for_entries(&packed_ex, &merged.entries)
                            .map_err(|(slot, left, right)| {
                                LowerError::Unsupported(format!(
                                    "bb{tmir}: conflicting MutRef cell layouts on tuple local {slot}: {left:?} vs {right:?}"
                                ))
                            })?;
                        let live = &self.block_live_in[trow];
                        let borrow_referents = prev
                            .union_borrow_referents_for_entries(&packed_ex, &merged.entries, |slot| {
                                live.contains(slot)
                            })
                            .map_err(|slot| {
                                LowerError::Unsupported(format!(
                                    "bb{tmir}: local {slot} merges a MutRef cell with another borrow"
                                ))
                            })?;
                        let mut packed = PackedFrameState::pack(merged);
                        packed.interiors = interiors;
                        packed.tuple_cells = tuple_cells;
                        packed.borrow_referents = borrow_referents;
                        packed.reprs_complete = true;
                        packed
                    }
                };
                entry_state[trow] = Some(merged);
            }
        }

        // `SomeImpossibleValue` was only the "seen a non-interior `&K`"
        // mark on loop-header seeds. The body has already been lowered.
        for (h, &is_header) in loop_headers.iter().enumerate().take(n) {
            if !is_header || h == 0 {
                continue;
            }
            let Some(packed) = entry_state.get(self.block_id.row(h)) else {
                continue;
            };
            let Some(packed) = packed.as_ref() else {
                continue;
            };
            for (_, var) in &packed.entries {
                clear_impossible_annotation(var);
            }
        }

        // Pass 2 — re-argument the goto / branch links from framestates.
        for &bb in &rpo {
            let row = self.block_id.row(bb);
            // A block Pass 1 stubbed dead (empty-entry const-fold orphan)
            // has no exit state and a bare-raise body — its links carry no
            // framestate args to re-argument.  Skip it; the final guard
            // and the real-path dead-block prune both ignore it too.
            if self.graph.block(self.block_id[bb]).dead {
                continue;
            }
            let bb_id = self.emit_bb(bb);
            let packed_ex = exit_state[row].as_ref().ok_or_else(|| {
                LowerError::Unsupported(format!("framestate: bb{bb} missing exit state in pass 2"))
            })?;
            let exits_meta: Vec<(usize, BlockId)> = self
                .graph
                .block(bb_id)
                .exits
                .iter()
                .enumerate()
                .map(|(i, l)| (i, l.target))
                .collect();
            let mut defined_ids = (!exits_meta.is_empty())
                .then(|| Self::block_defined_variable_ids(&self.graph, bb_id));
            for (idx, tgt) in exits_meta {
                if tgt == returnblock || tgt == exceptblock {
                    continue;
                }
                let tmir = block_to_mir.get(tgt.0).copied().unwrap_or(usize::MAX);
                if tmir == usize::MAX {
                    continue;
                }
                let packed_tgt =
                    entry_state[self.block_id.row(tmir)]
                        .as_ref()
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "framestate: bb{tmir} missing entry state in pass 2"
                            ))
                        })?;
                // `try_getoutputargs` (not the panicking `getoutputargs`):
                // a loop header pre-seeded with live-in phis bypasses the
                // union's None-kill, so a phantom slot scrubbed to `None`
                // in this predecessor's exit could leave a target
                // `Variable` slot unbound in `self`.  Decline such a
                // mismatch to the monotonic fallback instead of panicking.
                let outputargs = packed_ex.try_getoutputargs(packed_tgt).ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "framestate: getoutputargs phantom-slot mismatch on edge bb{bb} -> \
                         bb{tmir} in graph {:?} — declines to monotonic",
                        self.graph.name,
                    ))
                })?;
                // Disagreeing shared `&K` whose target is not an interior
                // word: copy the interior predecessor here, not at the
                // borrow (`materialize_disagreeing_shared_phi`). A target
                // that already carries the field interior is
                // `InteriorPtrRepr.convert_from_to`.
                let ops_before = self.graph.block(bb_id).operations.len();
                let outputargs =
                    self.materialize_disagreeing_shared_phi(bb, packed_tgt, outputargs)?;
                let ops_now = &self.graph.block(bb_id).operations;
                if ops_now.len() > ops_before
                    && let Some(ids) = defined_ids.as_mut()
                {
                    let mut grew = false;
                    for op in &ops_now[ops_before..] {
                        if let Some(var) = &op.result {
                            ids.push(var.id());
                            grew = true;
                        }
                    }
                    if grew {
                        ids.sort_unstable();
                    }
                }
                // Self-validation: every output arg is an exit-state cell
                // of `bb`, hence must be defined in `bb_id` (as an
                // inputarg or op result).  If the threading would emit a
                // Link.arg undefined at its source block, bail to the
                // monotonic path rather than hand a malformed graph to
                // the downstream rtyper / legacy fallback (which both
                // consume this same graph and would fault on the
                // undefined operand).  This is the `flowspace_adapter`
                // "every referenced operand must be defined as a block
                // inputarg or op result" invariant, checked at the
                // threading site.
                for arg in &outputargs {
                    if let LinkArg::Value(var) = arg
                        && defined_ids
                            .as_ref()
                            .is_none_or(|ids| ids.binary_search(&var.id()).is_err())
                    {
                        if std::env::var_os("MAJIT_MIR_FRAMESTATE_DEBUG").is_some() {
                            let ex = packed_ex.unpack();
                            let tgt_state = packed_tgt.unpack();
                            self.debug_dump_undefined_link_arg(
                                bb, bb_id, tgt, tmir, var, &ex, &tgt_state,
                            );
                        }
                        return Err(LowerError::Unsupported(format!(
                            "framestate: threaded Link.arg (var id={}) undefined in source \
                                 bb{bb} (BlockId {:?}) for edge -> bb{tmir} (BlockId {:?}) \
                                 in graph {:?}",
                            var.id(),
                            bb_id,
                            tgt,
                            self.graph.name,
                        )));
                    }
                }
                self.graph.inherit_inputarg_concretetypes(tgt, &outputargs);
                self.graph.block_mut(bb_id).exits[idx].args = outputargs;
            }
        }

        // Pass 1 hydrate / latch stamping are done; finish's prune can drop
        // unused block-input Variables once these rows no longer hold them.
        self.block_entry_local_var.clear();

        // Final adapter-rejection guard.  The real-path `flowspace_adapter`
        // rejects a graph if any non-dead block has a `Link.args` operand
        // that is not defined in its source block (an inputarg or op
        // result).  A model-reachable raise lowers to `set_raise`, whose
        // orphan etype/evalue are exactly such operands, so the graph is a
        // guaranteed real-path Skip — Pass 2 leaves those exceptblock /
        // returnblock links untouched, so scan every reachable block's
        // links here.  Threading framestate phis into a graph that will
        // Skip buys no census drain (it cannot Match) and hands the phis to
        // the legacy fallback, which cannot type non-startblock inputargs
        // and miscolours them `GcRef` (assembler Ref/Int mismatch).
        // Decline such graphs to the monotonic lowering, which the legacy
        // path consumes exactly as today; the decline is drain-neutral
        // because a Match is impossible while the orphan operand stands.
        for &bb in &rpo {
            if self.graph.block(self.block_id[bb]).dead {
                continue;
            }
            let bb_id = self.emit_bb(bb);
            let block = self.graph.block(bb_id);
            if block.exits.iter().all(|l| l.args.is_empty()) {
                continue;
            }
            let defined_ids = Self::block_defined_variable_ids(&self.graph, bb_id);
            let undefined: Option<u64> =
                block
                    .exits
                    .iter()
                    .flat_map(|l| l.args.iter())
                    .find_map(|arg| match arg {
                        LinkArg::Value(var) if defined_ids.binary_search(&var.id()).is_err() => {
                            Some(var.id())
                        }
                        _ => None,
                    });
            if let Some(id) = undefined {
                return Err(LowerError::Unsupported(format!(
                    "framestate: declines graph {:?} — reachable bb{bb} (BlockId {:?}) has a \
                     Link.args operand (var id={id}) undefined at its source (real-path adapter \
                     would Skip; monotonic lowering is legacy-safe)",
                    self.graph.name, bb_id,
                )));
            }
        }

        Ok(())
    }

    /// Diagnostic dump for a framestate threading that would emit a
    /// `Link.arg` undefined at its source block.  Gated behind
    /// `MAJIT_MIR_FRAMESTATE_DEBUG`.  Prints the source / target block
    /// shapes and both framestates so the alignment bug can be located.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn debug_dump_undefined_link_arg(
        &self,
        bb: usize,
        bb_id: BlockId,
        tgt: BlockId,
        tmir: usize,
        var: &Variable,
        ex: &FrameState,
        tgt_state: &FrameState,
    ) {
        let id_list = |entries: &[Option<Variable>]| -> String {
            entries
                .iter()
                .map(|e| match e {
                    Some(v) => v.id().to_string(),
                    None => "_".to_string(),
                })
                .collect::<Vec<_>>()
                .join(",")
        };
        let src = self.graph.block(bb_id);
        let src_inputargs: Vec<u64> = src.inputargs.iter().map(|v| v.id()).collect();
        let src_op_results: Vec<u64> = src
            .operations
            .iter()
            .filter_map(|op| op.result.as_ref().map(|v| v.id()))
            .collect();
        eprintln!(
            "[FRAMESTATE undefined-link-arg] graph={:?}\n  edge bb{bb}({:?}) -> bb{tmir}({:?})\n  \
             undefined var id={}\n  src.inputargs ids=[{:?}]\n  src.op_result ids=[{:?}]\n  \
             ex.entries ids=[{}]\n  tgt_state.entries ids=[{}]\n  \
             tgt_state.locals_w.len={} ex.locals_w.len={}",
            self.graph.name,
            bb_id,
            tgt,
            var.id(),
            src_inputargs,
            src_op_results,
            id_list(&ex.entries),
            id_list(&tgt_state.entries),
            tgt_state.locals_w.len(),
            ex.locals_w.len(),
        );
    }

    pub(in crate::front::mir) fn lower_block(&mut self, mir_bb: usize) -> Result<(), LowerError> {
        let bb: &BasicBlock = &self.body.body()[mir_bb];
        let row = self.block_id.row(mir_bb);
        self.local_var = self.hydrate_row(&self.block_entry_local_var[row]);
        self.assigned_cell = None;
        // `FrameState.copy` mints a fresh Variable per slot
        // (`framestate.py` `_copy` / `Variable(v)`) and leaves
        // `concretetype` unset. Stamp `Ptr(STR)` from the local's
        // declared type (`rstr.py` `STR`) so a residual `stroruni.concat`
        // arg that crossed a block edge still has `SoU.TO == rstr.STR`.
        self.stamp_bound_rstr_str_ptrs();
        // Framestate scrubs a write-only `index_mut` place (`ll_setitem_fast`
        // has no loaded item), so the entry row hydrates it as `None`.
        // Bind a fresh Variable with no element value so `mem_slot` still
        // answers `MemSlot::Index`.
        self.bind_unvalued_index_places();
        // `EnumerateIteratorRepr.rtype_next` `newtuple` at the Some-arm
        // entry (`rewire_next_call_sites` keeps the next-call block
        // recast-clean). The payload local then holds that tuple.
        self.emit_repeat_enumerate_payloads(mir_bb)?;
        self.positional_aggregate_locals =
            self.block_entry_positional_aggregate_locals[row].clone();
        self.string_byte_view_locals = self.block_entry_string_byte_view_locals[row]
            .iter()
            .collect();
        self.list_view_locals = self.block_entry_list_view_locals[row].iter().collect();
        self.whole_owner.fill(false);
        for local in self.block_entry_whole_owner[row].iter() {
            if local < self.whole_owner.len() {
                self.whole_owner[local] = true;
            }
        }

        // 1. Statements -> SpaceOperations on the corresponding block.
        for (s_idx, st) in bb.statements.iter().enumerate() {
            let kind = st
                .stmt_kind_ref()
                .map_err(|e| LowerError::Schema(e.to_string()))?;
            self.lower_statement(mir_bb, s_idx, kind.clone())?;
        }

        // 2. Terminator -> block exits (close the block).
        let term = bb
            .term_ref(self.llbc)
            .map_err(|e| LowerError::Schema(e.to_string()))?;
        self.lower_terminator(mir_bb, term.clone())
    }

    // Statements

    pub(in crate::front::mir) fn lower_statement(
        &mut self,
        mir_bb: usize,
        s_idx: usize,
        kind: StmtKind,
    ) -> Result<(), LowerError> {
        match kind {
            // `StorageLive` carries no IR except for a scoped Char-varsize
            // cell or a raw C-struct cell (`lltype.py` `ScopedAlloc.__enter__`).
            // `StorageDead` of a window pair plants `objectmodel.keepalive_until_here`
            // on the GC owner after the last use of the window local; a cell
            // local is `raw_free`'d (`ScopedAlloc.__exit__`).
            StmtKind::StorageLive(local) => {
                let local = local as usize;
                if self.is_raw_cell_local(local) && self.cell_has_storage_live.contains(local) {
                    self.emit_cell_free(mir_bb, local)?;
                    self.emit_cell_malloc_bind(mir_bb, local)?;
                }
                Ok(())
            }
            StmtKind::StorageDead(local) => {
                let local = local as usize;
                if self.is_raw_cell_local(local) {
                    self.emit_cell_free(mir_bb, local)?;
                }
                self.emit_window_owner_keepalive(mir_bb, local);
                Ok(())
            }
            StmtKind::Borrowck(_) => Ok(()),

            // `let _ = place` — read for side-effect tracking only.
            // The JIT does not need to materialize anything.
            StmtKind::PlaceMention(_) => Ok(()),

            // Statement-level Rust overflow / bounds assertion. Charon
            // emits every assert as a *terminator* (`TermKind::Assert`,
            // handled in `lower_terminator`), so this arm is not reached
            // by the current corpus; it is kept as defensive handling
            // for the paired `Assign(AddChecked) + Assert(!overflow)`
            // shape. Stripping is correct either way — same rationale as
            // the terminator arm: a Rust-debug check with no
            // Python-observable meaning.
            StmtKind::Assert(_) => Ok(()),

            StmtKind::Assign(place, rvalue) => {
                let dest = match place.kind {
                    PlaceKind::Local(i) => Some(i as usize),
                    _ => None,
                };
                let class = dest.and_then(|d| self.classify_whole_owner_assign(d, &rvalue));
                self.lower_assign(mir_bb, place, rvalue)?;
                if let (Some(dest), Some(class)) = (dest, class) {
                    self.apply_whole_owner_class(dest, class);
                }
                Ok(())
            }

            StmtKind::Unknown => Err(LowerError::Unsupported(format!(
                "bb{mir_bb} stmt#{s_idx}: unknown StmtKind"
            ))),
        }
    }

    pub(in crate::front::mir) fn tuple_local_cell_provenance(
        &self,
        local: usize,
    ) -> TupleCellProvenance {
        self.gc_mut_ref_tuple_fields
            .get(local)
            .and_then(Clone::clone)
            .unwrap_or_default()
    }

    pub(in crate::front::mir) fn tuple_local_cell_fields(&self, local: usize) -> TupleCellFields {
        let prov = self.tuple_local_cell_provenance(local);
        if prov.borrow_depth == 0 {
            prov.fields
        } else {
            TupleCellFields::Empty
        }
    }

    pub(in crate::front::mir) fn record_tuple_local_cell_provenance(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        mut prov: TupleCellProvenance,
    ) -> Result<(), LowerError> {
        let Some(slot) = self.gc_mut_ref_tuple_fields.get_mut(dest_local) else {
            return Ok(());
        };
        if self.in_framestate {
            *slot = (!prov.is_empty()).then_some(prov);
            return Ok(());
        }
        // The fallback walks each block once, so a call may come before the
        // assignment another path reaches it with.
        if matches!(prov.copy_outs, FnFamilyArgsCopyOuts::Built(_))
            && self.reassigned_locals.contains(dest_local)
        {
            prov.copy_outs = FnFamilyArgsCopyOuts::Conflict;
        }
        match slot.take() {
            None => *slot = Some(prov),
            // `rpython/annotator/binaryop.py` `SomeTuple.union`: compatible
            // control-flow merges preserve the shared field representation;
            // conflicting layouts fail closed.
            Some(existing) => {
                *slot = Some(existing.union(prov).map_err(|(existing, prov)| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: conflicting MutRef cell layouts on tuple local {dest_local}: {existing:?} vs {prov:?}"
                    ))
                })?);
            }
        }
        Ok(())
    }

    pub(in crate::front::mir) fn place_tuple_cell_provenance(
        &self,
        place: &Place,
    ) -> TupleCellProvenance {
        let mut cur = self.concrete_borrow_place(clone_place(place));
        let mut derefs: u8 = 0;
        while let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &cur.kind
            && atom == "Deref"
        {
            derefs = derefs.saturating_add(1);
            cur = self.concrete_borrow_place(inner.as_ref().clone());
        }
        let PlaceKind::Local(local) = cur.kind else {
            return TupleCellProvenance::empty();
        };
        let direct = self.tuple_local_cell_provenance(local as usize);
        if !direct.is_empty() {
            return direct.deref_by(derefs);
        }
        if derefs == 0 {
            let mut ref_local = local as usize;
            for hops in 1..=8u8 {
                let Some(next) = self.atomic_ref_place.get(&ref_local).cloned() else {
                    break;
                };
                let next = self.concrete_borrow_place(next);
                let PlaceKind::Local(next_local) = next.kind else {
                    break;
                };
                let prov = self.tuple_local_cell_provenance(next_local as usize);
                if !prov.is_empty() {
                    return TupleCellProvenance {
                        borrow_depth: prov.borrow_depth.saturating_add(hops),
                        ..prov
                    };
                }
                ref_local = next_local as usize;
            }
        }
        TupleCellProvenance::empty()
    }

    pub(in crate::front::mir) fn operand_tuple_cell_provenance(
        &self,
        op: &Operand,
    ) -> TupleCellProvenance {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self.place_tuple_cell_provenance(place),
            Operand::Const(_) => TupleCellProvenance::empty(),
        }
    }

    pub(in crate::front::mir) fn operand_tuple_cell_fields(&self, op: &Operand) -> TupleCellFields {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self.tuple_place_cell_fields(place),
            Operand::Const(_) => TupleCellFields::Empty,
        }
    }

    pub(in crate::front::mir) fn place_or_borrow_tuple_cell_fields(
        &self,
        place: &Place,
    ) -> TupleCellFields {
        self.place_tuple_cell_provenance(place).fields
    }

    pub(in crate::front::mir) fn operand_or_borrow_tuple_cell_fields(
        &self,
        op: &Operand,
    ) -> TupleCellFields {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                self.place_or_borrow_tuple_cell_fields(place)
            }
            Operand::Const(_) => TupleCellFields::Empty,
        }
    }

    pub(in crate::front::mir) fn place_is_gc_mut_ref_cell(&self, place: &Place) -> bool {
        if let PlaceKind::Local(local) = place.kind {
            let local = local as usize;
            if self.gc_mut_ref_params.contains(&local)
                || self.gc_mut_ref_cell_root(local).is_some()
                || self.gc_cell_root(local).is_some()
            {
                return true;
            }
        }
        if let Some(opt_base) = option_some_payload_base(place, self.llbc) {
            let opt_is_cell = match &opt_base.kind {
                PlaceKind::Local(opt_local) => self
                    .gc_mut_ref_option_params
                    .contains(&(*opt_local as usize)),
                PlaceKind::Projection(inner, ProjectionElem::Tagged(field))
                    if field.get("Field").is_some() && tyref_is_tuple(&inner.ty, self.llbc) =>
                {
                    tyref_option_gc_mut_ref_cell_root(
                        &opt_base.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                }
                _ => false,
            };
            if opt_is_cell {
                return true;
            }
        }
        if let PlaceKind::Projection(inner, elem @ ProjectionElem::Tagged(field)) = &place.kind
            && field.get("Field").is_some()
            && tyref_is_tuple(&inner.ty, self.llbc)
        {
            let field_idx = elem
                .field_payload()
                .and_then(|v| v.as_array())
                .and_then(|a| a.get(1))
                .and_then(serde_json::Value::as_u64)
                .map(|n| n as usize);
            if field_idx.is_some_and(|i| self.tuple_place_cell_fields(inner).contains(i))
                && tyref_gc_mut_ref_cell_root(
                    &place.ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
                .is_some()
            {
                return true;
            }
        }
        false
    }

    pub(in crate::front::mir) fn aggregate_tuple_cell_fields(
        &self,
        operands: &[Operand],
    ) -> TupleCellFields {
        let mut fields = TupleCellFields::Empty;
        for (index, operand) in operands.iter().enumerate() {
            let is_cell = match operand {
                Operand::Copy(place) | Operand::Move(place) => self.place_is_gc_mut_ref_cell(place),
                Operand::Const(_) => false,
            };
            if is_cell
                && operand_tyref(operand).is_some_and(|ty| {
                    tyref_gc_mut_ref_cell_root(
                        ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                })
            {
                fields.insert(index);
            }
        }
        fields
    }

    /// Cell mask of a tuple aggregate: existing cell operands, plus every
    /// GC `&mut` item when `dest` is the unique Fn-family Args definition
    /// (`rtuple.py` `TupleRepr.newtuple`).
    pub(in crate::front::mir) fn fn_family_args_tuple_cell_fields(
        &self,
        dest: usize,
        is_fn_family_args: bool,
        operands: &[Operand],
    ) -> TupleCellFields {
        let mut fields = self.aggregate_tuple_cell_fields(operands);
        if !is_fn_family_args {
            return fields;
        }
        let Some(dest_ty) = self.body.locals.locals.get(dest).map(|local| &local.ty) else {
            return fields;
        };
        for index in 0..operands.len() {
            if fields.contains(index) {
                continue;
            }
            if let Some(item_ty) = tyref_tuple_element(dest_ty, index, self.llbc)
                && tyref_gc_mut_ref_cell_root(
                    &item_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
                .is_some()
            {
                fields.insert(index);
            }
        }
        fields
    }

    /// Copy cell / Option-cell provenance onto a single-assignment dest.
    /// Multi-assigned dests stay out: the map is not a flow-state.
    fn inherit_gc_mut_ref_provenance(&mut self, dest_local: usize, rvalue: &Rvalue) {
        if self.multi_assigned_locals.contains(&dest_local) {
            return;
        }
        let dest_is_gc_mut_ref_option =
            self.body
                .locals
                .locals
                .get(dest_local)
                .is_some_and(|local| {
                    tyref_option_gc_mut_ref_cell_root(
                        &local.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                });
        match rvalue {
            Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                if let PlaceKind::Local(src_local) = src.kind {
                    let src_local = src_local as usize;
                    if self.gc_mut_ref_params.contains(&src_local) {
                        if dest_is_gc_mut_ref_option {
                            self.gc_mut_ref_option_params.insert(dest_local);
                        } else {
                            self.gc_mut_ref_params.insert(dest_local);
                        }
                    }
                    if self.gc_mut_ref_option_params.contains(&src_local) {
                        self.gc_mut_ref_option_params.insert(dest_local);
                    }
                }
                if let Some(opt_base) = option_some_payload_base(src, self.llbc) {
                    let opt_is_cell = match &opt_base.kind {
                        PlaceKind::Local(opt_local) => self
                            .gc_mut_ref_option_params
                            .contains(&(*opt_local as usize)),
                        PlaceKind::Projection(inner, ProjectionElem::Tagged(field))
                            if field.get("Field").is_some()
                                && tyref_is_tuple(&inner.ty, self.llbc) =>
                        {
                            tyref_option_gc_mut_ref_cell_root(
                                &opt_base.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                            .is_some()
                        }
                        _ => false,
                    };
                    if opt_is_cell {
                        self.gc_mut_ref_params.insert(dest_local);
                    }
                }
                // `rtuple.py` `TupleRepr.items_r` / `getitem_internal`:
                // each item keeps its stored repr through any tuple
                // projection, whether the tuple came from `closure_args_tuple_param`,
                // a move/deref of one, or a data tuple carrying an incoming
                // cell. `Option<&mut GC>` items stay nullable cells.
                if let PlaceKind::Projection(inner, elem @ ProjectionElem::Tagged(field)) =
                    &src.kind
                    && field.get("Field").is_some()
                    && tyref_is_tuple(&inner.ty, self.llbc)
                {
                    let field_idx = elem
                        .field_payload()
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.get(1))
                        .and_then(serde_json::Value::as_u64)
                        .map(|n| n as usize);
                    let tuple_item_is_cell =
                        field_idx.is_some_and(|i| self.tuple_place_cell_fields(inner).contains(i));
                    // A remaining-pointer payload is `InteriorPtrRepr`
                    // (`rptr.py` `InteriorPtrRepr.__init__`), not a cell;
                    // same as `tyref_option_gc_mut_ref_cell_root`.
                    if tuple_item_is_cell
                        && tyref_gc_mut_ref_cell_root(
                            &src.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .is_some()
                        && !tyref_remaining_mut_pointer_slot(&src.ty, self.llbc)
                    {
                        self.gc_mut_ref_params.insert(dest_local);
                    } else if tyref_option_gc_mut_ref_cell_root(
                        &src.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                    {
                        self.gc_mut_ref_option_params.insert(dest_local);
                    }
                }
            }
            Rvalue::Aggregate(_, operands) => {
                if dest_is_gc_mut_ref_option
                    && (operands.is_empty()
                        || operands.iter().any(|operand| {
                            operand_local(Some(operand)).is_some_and(|src_local| {
                                self.gc_mut_ref_params.contains(&src_local)
                                    || self.gc_mut_ref_option_params.contains(&src_local)
                            })
                        }))
                {
                    self.gc_mut_ref_option_params.insert(dest_local);
                }
            }
            Rvalue::Ref { place, .. } => {
                if self.reborrow_cell_param(place).is_some() {
                    self.gc_mut_ref_params.insert(dest_local);
                }
            }
            _ => {}
        }
    }

    /// Whether `local` holds the field-only interior owner
    /// (`InteriorPtrRepr`). Stamped on the current binding
    /// (`InteriorPtrRepr.__init__`). Remaining-pointer leftover
    /// (`&mut *mut T`) is parentptrtype on that binding; an Option dest
    /// stays `One` (`rtype_setattr` of the leftover is the remaining
    /// pointer, not the Option word).
    pub(in crate::front::mir) fn is_field_interior_local(&self, local: usize) -> bool {
        self.field_interior_place(local).is_some()
    }

    pub(in crate::front::mir) fn is_scalar_address_local(&self, local: usize) -> bool {
        self.local_var
            .get(local)
            .and_then(Option::as_ref)
            .is_some_and(LocalValue::is_scalar_address)
    }

    /// Field path stamped on `local` (`InteriorPtrRepr` offsets).
    pub(in crate::front::mir) fn field_interior_place(&self, local: usize) -> Option<&Place> {
        self.local_var
            .get(local)
            .and_then(Option::as_ref)
            .and_then(LocalValue::field_interior)
            .and_then(|repr| repr.place.as_ref())
    }

    /// Identity of the inlined struct field `local` borrows
    /// (`FieldInteriorDictKey::container`). The local's word is the parent.
    pub(in crate::front::mir) fn container_interior_key(
        &self,
        local: usize,
    ) -> Option<&FieldInteriorDictKey> {
        self.local_var
            .get(local)
            .and_then(Option::as_ref)
            .and_then(LocalValue::field_interior)
            .map(|repr| &repr.dict_key)
            .filter(|key| key.container)
    }

    /// `&(*r).field` of an inlined struct field of a GC object
    /// (`rptr.py` `InteriorPtrRepr.rtype_getattr` of a `ContainerType`
    /// returns the parent). The Ref bank cannot hold the address
    /// (`jtransform.py` `rewrite_op_getsubstruct`), so the borrow is the
    /// parent and the leaf is read at the use.
    ///
    /// Only a shared borrow of a one-word struct at a nonzero offset: that
    /// word is the one leaf a projection can name. Offset zero is already
    /// the parent address.
    fn container_interior_repr_from_ref(
        &self,
        rvalue: &Rvalue,
    ) -> Result<Option<(Rc<FieldInteriorRepr>, Place)>, LowerError> {
        let Rvalue::Ref { place, kind, .. } = rvalue else {
            return Ok(None);
        };
        if borrow_kind_is_exclusive(kind) {
            return Ok(None);
        }
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        let Some(payload) = elem.field_payload() else {
            return Ok(None);
        };
        let PlaceKind::Projection(ptr_place, ProjectionElem::Atom(label)) = &inner.kind else {
            return Ok(None);
        };
        if label != "Deref"
            || tyref_peel_one_ref_node(&ptr_place.ty, self.llbc).is_none()
            || self.ty_scan_is_item(&inner.ty)
            || self.place_is_raw_owned_exception_field(place)
            || self.field_ref_base_is_opaque_call_result(place)
        {
            return Ok(None);
        }
        if let PlaceKind::Local(local) = ptr_place.kind
            && (self.interior_field_alias.contains_key(&(local as usize))
                || self.index_only_interior_word(local as usize).is_some()
                || self.container_interior_key(local as usize).is_some())
        {
            return Ok(None);
        }
        if !self.inline_substruct_field_is_address(&place.ty)
            || container_declared_gc(
                &inner.ty,
                self.llbc,
                self.gc_struct_ids,
                self.immutable_fields,
                &self.raw_alloc_flavor_structs,
            ) != Some(true)
            || self.one_word_struct_leaf(&place.ty).is_none()
        {
            return Ok(None);
        }
        if !matches!(
            self.struct_field_offset_from_payload(&inner.ty, payload)?,
            Some(offset) if offset != 0
        ) {
            return Ok(None);
        }
        let Some((owner, name, ty, owner_id, _)) = self.resolve_adt_field(&inner.ty, payload)?
        else {
            return Ok(None);
        };
        let repr = Rc::new(FieldInteriorRepr {
            dict_key: FieldInteriorDictKey {
                owner_id,
                owner_fallback: owner,
                owner_def_id: None,
                owner_generics: crate::front::repr_binding::empty_generic_args(),
                field_name: name,
                field_ty: tyref_to_ast_string(&ty, self.llbc),
                container: true,
            },
            place: None,
        });
        Ok(Some((repr, clone_place(inner))))
    }

    /// The leaf of a by-value struct whose storage is one integer or raw
    /// pointer word, with the struct's own field name.
    pub(in crate::front::mir) fn one_word_struct_leaf(
        &self,
        ty: &TyRef,
    ) -> Option<crate::model::InlineLeaf> {
        let decl = tyref_by_value_struct_decl(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )?;
        let mut leaves = collect_by_value_struct_leaves(
            decl,
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )?;
        let leaf = leaves.pop()?;
        (leaves.is_empty()
            && leaf.super_path.is_empty()
            && !leaf.field.name.contains('.')
            && leaf.field.owner_id == Some(struct_copy_owner_keys(decl, self.tombstoned_leaves).1)
            && (value_type_is_int_bank(&leaf.ty)
                || tyref_is_raw_pointer(&leaf.source_ty, self.llbc)))
        .then_some(leaf)
    }

    /// `interior_ptr_repr_dict_key` of a scalar GC field place, or `None`
    /// when [`Self::scalar_gc_field_interior_parts`] rejects it.
    /// Identity is `owner_id` + field + field type
    /// (`InteriorPtrRepr.__init__` / `convert_from_to` `__dict__`).
    fn field_interior_dict_key(
        &self,
        place: &Place,
    ) -> Result<Option<FieldInteriorDictKey>, LowerError> {
        let Some((inner, payload)) = self.scalar_gc_field_interior_parts(place)? else {
            return Ok(None);
        };
        let (owner_def_id, owner_generics) = self.owner_place_identity(&inner.ty);
        if let Some((owner, name, ty, owner_id, _)) = self.resolve_adt_field(&inner.ty, payload)? {
            Ok(Some(FieldInteriorDictKey {
                owner_id,
                owner_fallback: owner,
                owner_def_id,
                owner_generics,
                field_name: name,
                field_ty: tyref_to_ast_string(&ty, self.llbc),
                container: false,
            }))
        } else if let Some((owner, name, _, _)) =
            self.opaque_scalar_field(&inner.ty, &place.ty, payload)?
        {
            Ok(Some(FieldInteriorDictKey {
                owner_id: None,
                owner_fallback: owner,
                owner_def_id,
                owner_generics,
                field_name: name,
                field_ty: tyref_to_ast_string(&place.ty, self.llbc),
                container: false,
            }))
        } else {
            let Some((_, field_idx)) = indexed_field_parts(payload) else {
                return Ok(None);
            };
            Ok(Some(FieldInteriorDictKey {
                owner_id: None,
                owner_fallback: format!("opaque#{field_idx}"),
                owner_def_id,
                owner_generics,
                field_name: format!("__pos_{field_idx}"),
                field_ty: tyref_to_ast_string(&place.ty, self.llbc),
                container: false,
            }))
        }
    }

    /// Owner Adt id and generics from the place (`type_decl_ref_adt_id` /
    /// `type_decl_ref_generics`). Feeds the dummy Place in `getrepr`.
    fn owner_place_identity(&self, base_ty: &TyRef) -> (Option<u64>, serde_json::Value) {
        let Some(adt) = self.field_base_adt(base_ty) else {
            return (None, crate::front::repr_binding::empty_generic_args());
        };
        let def_id = type_decl_ref_adt_id(adt);
        let generics = type_decl_ref_generics(adt, self.llbc)
            .cloned()
            .unwrap_or_else(crate::front::repr_binding::empty_generic_args);
        (def_id, generics)
    }

    /// Shared `InteriorPtrRepr` for a field place (`rtyper.getrepr`;
    /// `rptr.py` `InteriorPtrRepr.__init__`). Remaining-pointer leftovers
    /// rebuild from a remapped Field place, not from the Ref rvalue.
    pub(in crate::front::mir) fn field_interior_repr_from_place(
        &self,
        place: &Place,
    ) -> Result<Option<Rc<FieldInteriorRepr>>, LowerError> {
        let Some(dict_key) = self.field_interior_dict_key(place)? else {
            return Ok(None);
        };
        Ok(Some(Rc::new(FieldInteriorRepr {
            dict_key,
            place: Some(clone_place(place)),
        })))
    }

    /// Fresh `Rc` per `Rvalue::Ref` / `Rvalue::RawPtr`. Shared among
    /// copies, overlays, and merges of that binding; not interned per
    /// key (unlike `RPythonTyper.getrepr`'s `reprs` cache). Equality is
    /// by `dict_key`.
    fn field_interior_repr_from_ref(
        &self,
        rvalue: &Rvalue,
    ) -> Result<Option<Rc<FieldInteriorRepr>>, LowerError> {
        let place = match rvalue {
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place,
            _ => return Ok(None),
        };
        self.field_interior_repr_from_place(place)
    }

    fn leftover_interior_src(&self, rvalue: &Rvalue) -> Option<usize> {
        match rvalue {
            Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => match src.kind {
                PlaceKind::Local(i) => Some(i as usize),
                _ => option_payload_src_local(src, self.llbc)
                    .or_else(|| self.tuple_field_operand_local(src)),
            },
            Rvalue::Aggregate(kind, operands)
                if adt_aggregate_variant_index(kind) == Some(1) && operands.len() == 1 =>
            {
                operand_local(operands.first())
            }
            Rvalue::Aggregate(kind, operands) if aggregate_kind_is_tuple(kind) => {
                unique_remaining_pointer_operand_local(operands, self.llbc)
            }
            _ => None,
        }
    }

    fn tuple_field_operand_local(&self, place: &Place) -> Option<usize> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return None;
        };
        if crate::front::result_exc::tyref_is_option(&inner.ty, self.llbc) {
            return None;
        }
        let (variant, idx) = indexed_field_parts(elem.field_payload()?)?;
        if variant.is_some() {
            return None;
        }
        let PlaceKind::Local(tmp) = inner.kind else {
            return None;
        };
        self.tuple_src_operand(tmp as usize, idx)
    }

    /// Operand `idx` of a unique tuple aggregate, walking Use copies and
    /// `Option::Some` unwrap (leftover `.1` of `Option<(&K, &mut V)>`).
    /// `rtuple.py` `TupleRepr.getitem_internal` of that index.
    pub(in crate::front::mir) fn tuple_src_operand(
        &self,
        local: usize,
        idx: usize,
    ) -> Option<usize> {
        match self.tuple_src_operand_place(local, idx)?.kind {
            PlaceKind::Local(i) => Some(i as usize),
            _ => None,
        }
    }

    /// Place of tuple component `idx` (`rtuple.py`
    /// `TupleRepr.getitem_internal`), including a projected operand.
    pub(in crate::front::mir) fn tuple_src_operand_place(
        &self,
        mut local: usize,
        idx: usize,
    ) -> Option<Place> {
        for _ in 0..8 {
            let rv = unique_assign_rvalue_in_body(self.body, self.llbc, local)?;
            match rv {
                Rvalue::Aggregate(kind, operands) if aggregate_kind_is_tuple(&kind) => {
                    return operand_place(operands.get(idx)?).map(clone_place);
                }
                Rvalue::Aggregate(kind, operands)
                    if adt_aggregate_variant_index(&kind) == Some(1) && operands.len() == 1 =>
                {
                    match operands.first()? {
                        Operand::Copy(p) | Operand::Move(p) => match p.kind {
                            PlaceKind::Local(i) => local = i as usize,
                            _ => return None,
                        },
                        Operand::Const(_) => return None,
                    }
                }
                Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => match src.kind {
                    PlaceKind::Local(i) => local = i as usize,
                    _ => local = option_payload_src_local(&src, self.llbc)?,
                },
                _ => return None,
            }
        }
        None
    }

    fn field_interior_parent_from_repr(
        &mut self,
        mir_bb: usize,
        repr: &FieldInteriorRepr,
    ) -> Result<Variable, LowerError> {
        let parts = match &repr.place {
            Some(place) => self.scalar_gc_field_interior_parts(place)?,
            None => None,
        };
        let Some((inner, _)) = parts else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: remaining-pointer leftover lost InteriorPtrRepr parent \
                 (`rptr.py` `InteriorPtrRepr.__init__`)"
            )));
        };
        self.resolve_place(mir_bb, clone_place(inner))
    }

    fn remaining_pointer_interior_from_place(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Rc<FieldInteriorRepr>)>, LowerError> {
        let Some(repr) = self.field_interior_repr_from_place(place)? else {
            return Ok(None);
        };
        let parent = self.field_interior_parent_from_repr(mir_bb, &repr)?;
        Ok(Some((parent, repr)))
    }

    /// Unique field place of a remaining-pointer Option return, remapped
    /// onto caller args (`rptr.py` `InteriorPtrRepr.__init__`).
    pub(in crate::front::mir) fn remaining_pointer_interior_from_regular(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        arg_locals: &[Option<usize>],
    ) -> Result<Option<(Variable, Rc<FieldInteriorRepr>)>, LowerError> {
        let Some(id) = regular_call_fun_decl_id(&reg.kind) else {
            return Ok(None);
        };
        let Some(fd) = self.llbc.fn_by_id(id) else {
            return Ok(None);
        };
        let Some(body) = fd.unstructured_shared() else {
            return Ok(None);
        };
        let Some(place) = remaining_pointer_return_field_place(&body, self.llbc) else {
            return Ok(None);
        };
        let arg_count = body.locals.arg_count as usize;
        let Some(mapped) = remap_place_arg_locals(&place, arg_count, arg_locals) else {
            return Ok(None);
        };
        self.remaining_pointer_interior_from_place(mir_bb, &mapped)
    }

    fn remaining_pointer_interior_from_call(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
    ) -> Result<Option<(Variable, Rc<FieldInteriorRepr>)>, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(None);
        };
        let arg_locals: Vec<Option<usize>> =
            call.args.iter().map(|op| operand_local(Some(op))).collect();
        self.remaining_pointer_interior_from_regular(mir_bb, reg, &arg_locals)
    }

    /// Reconstruct parentptrtype of a remaining-pointer leftover dest
    /// (`InteriorPtrRepr`). Option dests stay `One`; the leftover extract
    /// rebuilds from `defining_call` / the unique field place.
    fn remaining_pointer_interior_of_rvalue(
        &mut self,
        mir_bb: usize,
        rvalue: &Rvalue,
    ) -> Result<Option<(Variable, Rc<FieldInteriorRepr>)>, LowerError> {
        if let Some(src) = self.leftover_interior_src(rvalue) {
            if let Some(LocalValue::FieldInterior(parent, repr)) =
                self.local_var.get(src).cloned().flatten()
            {
                return Ok(Some((parent, repr)));
            }
            if let Some(call) = defining_call(self.llbc, self.body, src)
                && let Some(interior) = self.remaining_pointer_interior_from_call(mir_bb, &call)?
            {
                return Ok(Some(interior));
            }
            if let Some(place) = leftover_field_place_of_local(self.body, self.llbc, src)
                && let Some(interior) =
                    self.remaining_pointer_interior_from_place(mir_bb, &place)?
            {
                return Ok(Some(interior));
            }
        }
        if let Some(place) = leftover_field_place_from_rvalue(self.body, self.llbc, rvalue)
            && let Some(interior) = self.remaining_pointer_interior_from_place(mir_bb, &place)?
        {
            return Ok(Some(interior));
        }
        if let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue
            && let PlaceKind::Projection(inner, _) = &src.kind
            && let PlaceKind::Local(owner) = inner.kind
            && let Some(place) = leftover_field_place_of_local(self.body, self.llbc, owner as usize)
            && let Some(interior) = self.remaining_pointer_interior_from_place(mir_bb, &place)?
        {
            return Ok(Some(interior));
        }
        Ok(None)
    }

    pub(in crate::front::mir) fn interior_convert_from_to_error(
        &self,
        mir_bb: usize,
        dest: usize,
    ) -> LowerError {
        LowerError::Unsupported(format!(
            "bb{mir_bb}: interior pointer convert_from_to not implemented for local {dest}"
        ))
    }

    /// Back edge into a loop header whose body already lowered a field
    /// interior. `InteriorPtrRepr.convert_from_to` returns the original
    /// value only for equal representations and `NotImplemented`
    /// otherwise. The message names the graph, the header block, and
    /// the local. The monotonic path does not apply that check to
    /// `SomeInteriorPtr` on a shared `&K`
    /// (`loop_header_interior_convert_is_final`).
    pub(in crate::front::mir) fn loop_header_backedge_convert_from_to_error(
        &self,
        mir_bb: usize,
        dest: usize,
    ) -> LowerError {
        match self.interior_convert_from_to_error(mir_bb, dest) {
            LowerError::Unsupported(msg) => {
                LowerError::Unsupported(format!("{}: {msg}", self.graph.name))
            }
            other => other,
        }
    }

    /// Whole-local operand whose current binding is field-only
    /// `InteriorPtrRepr`. A Deref of that local is getattr, not this.
    pub(in crate::front::mir) fn operand_is_whole_field_interior(&self, op: &Operand) -> bool {
        match op {
            Operand::Copy(place) | Operand::Move(place) => matches!(
                place.kind,
                PlaceKind::Local(i) if self.is_field_interior_local(i as usize)
            ),
            Operand::Const(_) => false,
        }
    }

    /// `ann_direct_fieldptr` is `SomePtr(Ptr(FixedSizeArray(FIELD, 1)))`.
    /// `jtransform` has no `rewrite_op_direct_fieldptr`, so a GC field
    /// address cannot exist in jitcode.
    pub(in crate::front::mir) fn refuse_direct_fieldptr_address(
        &self,
        mir_bb: usize,
    ) -> LowerError {
        LowerError::Unsupported(format!(
            "bb{mir_bb}: address of a GC scalar field (direct_fieldptr unsupported by jtransform)"
        ))
    }

    /// Stamp `InteriorPtrRepr` on the dest binding (`STORE_FAST`). The
    /// interior result is the parent (`rtype_getattr`). A copy inherits
    /// the Repr. Sequential reuse overwrites; conversion happens only at
    /// joins (`FrameState.union` / `convert_from_to`).
    fn apply_field_interior_rvalue(
        &mut self,
        mir_bb: usize,
        dest: usize,
        rvalue: &Rvalue,
    ) -> Result<bool, LowerError> {
        if dest >= self.local_var.len() {
            return Ok(false);
        }
        if let Some(repr) = self.field_interior_repr_from_ref(rvalue)? {
            let place = match rvalue {
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place,
                _ => return Ok(false),
            };
            // A callee with no body returns the pointer as a word
            // (`PtrRepr`). `&field` is `getsubstruct`
            // (`taken_by_address`), not `InteriorPtrRepr`
            // (`numitemoffsets == 0`) of a GC instance this graph
            // holds. A parameter, and a callee with an unstructured
            // body, still stamp that Repr. Residual `&mut` of it is
            // `direct_fieldptr` (`refuse_residual_interior_scalar_ptr`).
            if self.field_ref_base_is_opaque_call_result(place) {
                return Ok(false);
            }
            let Some((inner, _)) = self.scalar_gc_field_interior_parts(place)? else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: field-interior local {dest} lost its owner"
                )));
            };
            let owner = self.resolve_place(mir_bb, clone_place(inner))?;
            self.local_var[dest] = Some(LocalValue::FieldInterior(owner, repr));
            return Ok(true);
        }
        // The returned word is the address: a residual caller takes it from
        // the host function.
        if dest != 0
            && let Some((repr, inner)) = self.container_interior_repr_from_ref(rvalue)?
        {
            let owner = self.resolve_place(mir_bb, inner)?;
            self.local_var[dest] = Some(LocalValue::FieldInterior(owner, repr));
            return Ok(true);
        }
        let returned_container = |src: usize, lowering: &Self| {
            dest == 0 && lowering.container_interior_key(src).is_some()
        };
        // Remaining-pointer leftover dest is parentptrtype on this
        // binding (`InteriorPtrRepr.__init__`). Option dests stay `One`;
        // the leftover extract reconstructs via `defining_call`.
        if self
            .mir_local_ty(dest)
            .is_some_and(|ty| tyref_remaining_mut_pointer_slot(&ty, self.llbc))
            && let Some((parent, repr)) =
                self.remaining_pointer_interior_of_rvalue(mir_bb, rvalue)?
        {
            self.local_var[dest] = Some(LocalValue::FieldInterior(parent, repr));
            return Ok(true);
        }
        if let Some(src) = whole_local_copy_source(rvalue)
            && !returned_container(src, self)
            && let Some(LocalValue::FieldInterior(parent, repr)) =
                self.local_var.get(src).cloned().flatten()
        {
            self.local_var[dest] = Some(LocalValue::FieldInterior(parent, repr));
            return Ok(true);
        }
        // `q = &*p` / `q = &mut *p` / `q = &raw const *p` / `q = &raw mut *p`:
        // `InteriorPtrRepr` is the variable's representation; a reborrow is
        // the same variable (`InteriorPtrRepr.__init__`). Decision is `p`'s
        // current binding, not a body-wide use-scan. Address uses stay
        // `ann_direct_fieldptr` (`refuse_direct_fieldptr_address`).
        if let Rvalue::Ref { .. } | Rvalue::RawPtr { .. } = rvalue
            && let Some(src) = atomic_pure_reborrow_source(rvalue)
            && !returned_container(src, self)
            && let Some(LocalValue::FieldInterior(parent, repr)) =
                self.local_var.get(src).cloned().flatten()
        {
            self.local_var[dest] = Some(LocalValue::FieldInterior(parent, repr));
            return Ok(true);
        }
        Ok(false)
    }

    /// `(*p).field` where `p` is the single destination of a callee with
    /// no body (`FunDecl` opaque). That word is `PtrRepr`, not an
    /// instance this graph holds.
    fn field_ref_base_is_opaque_call_result(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, _) = &place.kind else {
            return false;
        };
        let PlaceKind::Projection(ptr_place, ProjectionElem::Atom(label)) = &inner.kind else {
            return false;
        };
        if label != "Deref" {
            return false;
        }
        let PlaceKind::Local(local) = ptr_place.kind else {
            return false;
        };
        let Some(call) =
            super::desugar::callee::defining_call(self.llbc, self.body, local as usize)
        else {
            return false;
        };
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| !fd.has_unstructured_body())
    }

    /// Stamp `cast_ptr_to_adr` / exposed interior on the dest binding
    /// (`STORE_FAST`). A copy inherits the address and its kind.
    /// `q = &mut *p` of a live address is that address
    /// (`InteriorPtrRepr.convert_from_to`). `q = &*p` of a
    /// ScalarAddress is the pointee (`InteriorPtrRepr.rtype_getattr` /
    /// `build_rvalue`): a lowerable shared `&T` is the value word.
    /// `q = &raw *p` of a ScalarAddress: Raw kind is the address word as
    /// `One` (`cast_ptr_to_adr`); Interior kind inherits the binding
    /// (`InteriorPtrRepr`; `ann_cast_ptr_to_adr` rejects an interior
    /// pointer). `q = &*p` of a raw primitive pointer is
    /// `cast_ptr_to_adr`.
    fn apply_scalar_address_rvalue(
        &mut self,
        dest: usize,
        rvalue: &Rvalue,
    ) -> Result<bool, LowerError> {
        if dest >= self.local_var.len() {
            return Ok(false);
        }
        if let Some(src) = whole_local_copy_source(rvalue)
            && let Some(LocalValue::ScalarAddress(addr, kind)) =
                self.local_var.get(src).cloned().flatten()
        {
            self.local_var[dest] = Some(LocalValue::ScalarAddress(addr, kind));
            return Ok(true);
        }
        if let Rvalue::Ref {
            kind: borrow_kind, ..
        } = rvalue
            && borrow_kind_is_exclusive(borrow_kind)
            && let Some(src) = atomic_pure_reborrow_source(rvalue)
            && let Some(LocalValue::ScalarAddress(addr, addr_kind)) =
                self.local_var.get(src).cloned().flatten()
        {
            self.local_var[dest] = Some(LocalValue::ScalarAddress(addr, addr_kind));
            return Ok(true);
        }
        if let Rvalue::RawPtr { .. } = rvalue
            && let Some(src) = atomic_pure_reborrow_source(rvalue)
            && let Some(LocalValue::ScalarAddress(addr, kind)) =
                self.local_var.get(src).cloned().flatten()
        {
            let dest_value = match kind {
                ScalarAddressKind::Raw => LocalValue::One(addr),
                ScalarAddressKind::Interior => LocalValue::ScalarAddress(addr, kind),
            };
            self.local_var[dest] = Some(dest_value);
            return Ok(true);
        }
        if let Rvalue::Ref { .. } = rvalue
            && let Some(src) = atomic_pure_reborrow_source(rvalue)
            && let Some(place) = borrowed_place_referent(rvalue)
            && self.current_raw_address_reborrow_inner(&place)?.is_some()
            && let Some(LocalValue::One(addr) | LocalValue::Impossible(addr)) =
                self.local_var.get(src).cloned().flatten()
        {
            self.local_var[dest] = Some(LocalValue::ScalarAddress(addr, ScalarAddressKind::Raw));
            return Ok(true);
        }
        Ok(false)
    }

    /// Whether `_i = &place` / `&raw place` records `place` on
    /// [`Self::atomic_ref_place`] during [`Self::lower_assign`].
    /// A raw-address reborrow of `p`'s current binding is `p`
    /// (`cast_ptr_to_adr`); it is not a recorded place. A field-only
    /// interior dest is `InteriorPtrRepr`: the owner is the dest's
    /// parent pointer (`rtype_getattr` / `rtype_setattr` at Deref).
    /// Recording the Field place would recover the owner MIR local,
    /// which may have been rebound. `q = &*p` / `q = &raw *p` inherit
    /// the current binding (`apply_field_interior_rvalue`). A RawPtr of
    /// a GC scalar field stamps the same interior (`ann_direct_fieldptr`
    /// is not a jitcode address). An ordinary `&mut local` uses main's
    /// predicate: not a raw-primitive reborrow of a currently unrecorded
    /// pointer (`current_raw_address_reborrow_inner` / `atomic_ref_place`),
    /// and a dest with one assignment (`PtrRepr.rtype_getattr` /
    /// `rtype_setitem`).
    pub(in crate::front::mir) fn records_atomic_ref_place(
        &self,
        dest_local: usize,
        rvalue: &Rvalue,
        place: &Place,
    ) -> Result<bool, LowerError> {
        if self.current_raw_address_reborrow_inner(place)?.is_some() {
            return Ok(false);
        }
        // Same decision as `apply_field_interior_rvalue`: construction
        // (`field_interior_repr_from_ref`) or inherit of a live
        // FieldInterior reborrow. Not a use-scan.
        if self.field_interior_repr_from_ref(rvalue)?.is_some()
            && !self.field_ref_base_is_opaque_call_result(place)
        {
            return Ok(false);
        }
        if atomic_pure_reborrow_source(rvalue).is_some_and(|src| self.is_field_interior_local(src))
        {
            return Ok(false);
        }
        // A borrow of a cell follows the word: this map keeps one place per
        // local, so it cannot name the cell of a local assigned twice.
        if let Some(cell) = self
            .reborrow_cell_param(place)
            .or_else(|| self.deref_cell_param_local(place))
        {
            return Ok(!self.reassigned_locals.contains(dest_local)
                && !self.reassigned_locals.contains(cell));
        }
        if let PlaceKind::Local(id) = place.kind
            && self.gc_cell_root(id as usize).is_some()
        {
            return Ok(false);
        }
        Ok(!self.multi_assigned_locals.contains(&dest_local))
    }

    pub(in crate::front::mir) fn open_assigned_cell(&mut self, local: usize) {
        self.assigned_cell = if self.is_cell_local(local) {
            match self.local_var.get(local) {
                Some(Some(LocalValue::One(ptr))) => Some((local, ptr.clone())),
                _ => None,
            }
        } else {
            None
        };
    }

    fn settle_assigned_cell(&mut self, mir_bb: usize) -> Result<(), LowerError> {
        let Some((local, ptr)) = self.assigned_cell.clone() else {
            return Ok(());
        };
        let bound = self.local_var.get(local).and_then(Clone::clone);
        match bound {
            None => Ok(()),
            Some(LocalValue::One(v) | LocalValue::Impossible(v)) if v == ptr => Ok(()),
            Some(LocalValue::One(value) | LocalValue::Impossible(value)) => {
                let bb = self.emit_bb(mir_bb);
                // A diamond reserves the destination with a placeholder that no
                // operation defines (`remap_diamond_goto_args`).
                if !self.graph.variable_defined_in_block(bb, &value)
                    || !self.graph.variable_defined_in_block(bb, &ptr)
                {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: value of cell local {local} is not defined in the block that stores it"
                    )));
                }
                self.assigned_cell = None;
                self.local_var[local] = Some(LocalValue::One(ptr));
                self.emit_cell_store(mir_bb, local, value)
            }
            Some(_) => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: cell local {local} bound to a value that is not one word"
            ))),
        }
    }

    pub(in crate::front::mir) fn lower_assign(
        &mut self,
        mir_bb: usize,
        dest: Place,
        rvalue: Rvalue,
    ) -> Result<(), LowerError> {
        self.require_gcarray_item_ptr_producer(
            mir_bb,
            &dest.ty,
            GcArrayItemPtrProducer::Rvalue(&rvalue),
        )?;
        // `r = &mut (*r).next` resolves the borrowed place with the word `r`
        // held before the assignment, and reads that word as what it was
        // (`flowcontext.py` `STORE_FAST` replaces the local last).
        let dest_local = match dest.kind {
            PlaceKind::Local(local) => Some(local as usize),
            _ => None,
        };
        let borrowed = match dest_local {
            Some(local) if self.gc_mut_ref_locals.contains(local) => {
                Some((local, self.borrow_referent_of_rvalue(local, &rvalue)))
            }
            _ => None,
        };
        if let Some(local) = dest_local {
            self.open_assigned_cell(local);
        } else {
            self.assigned_cell = None;
        }
        self.lower_assign_value(mir_bb, dest, rvalue)?;
        if dest_local.is_some() {
            self.settle_assigned_cell(mir_bb)?;
            self.assigned_cell = None;
        }
        if let Some((local, referent)) = borrowed {
            self.record_borrow_referent(local, referent);
        }
        Ok(())
    }

    fn lower_assign_value(
        &mut self,
        mir_bb: usize,
        dest: Place,
        rvalue: Rvalue,
    ) -> Result<(), LowerError> {
        // The destination place's post-projection type is the rvalue's
        // result type (for both a `Local` slot and a `place.field`
        // write).  `build_rvalue` reads it to pick a cast's result bank.
        // `_a = &_scope` for a bracket [`RootBracketPlan`] erased: the borrow
        // has no reader left, so it mints no Variable and the guard stays
        // unbound for the rest of the body. `Some(Move(guard))` / `None` of
        // an Option-wrapped opener is the same alias: the holder is stripped
        // from live-in, and reading the unbound guard would fail.
        if let PlaceKind::Local(alias) = dest.kind
            && self.root_bracket.is_erased_alias(alias as usize)
            && match &rvalue {
                Rvalue::Ref { .. } | Rvalue::Aggregate(..) => true,
                Rvalue::Use(op, _) => operand_local(Some(op))
                    .is_some_and(|src| self.root_bracket.is_erased_scope(src)),
                _ => false,
            }
        {
            return Ok(());
        }
        // rstr.py AbstractStringRepr.rtype_getitem / ll_stritem_nonneg on a
        // Constant string. descr_repr indexes a byte-string literal
        // (`b"..."[n]`) as that Constant, not as an uninitialised `[u8; N]`
        // local. Fold before the erased pin_temps skip so the Aggregate dest
        // is bound even when it is a pin_temp of an erased root-bracket.
        // Only a dest in the copy-component census is a Constant string
        // (`lltype.py` `_ptr.__setitem__`; `framestate.py` `FrameState.union`).
        if let PlaceKind::Local(dest_local) = dest.kind {
            let dest_local = dest_local as usize;
            if self.dest_is_const_str_storage(dest_local) {
                let text =
                    const_u8_array_aggregate_text(self.llbc, &rvalue, &dest.ty).or_else(|| {
                        self.body.locals.locals.get(dest_local).and_then(|local| {
                            const_u8_array_aggregate_text(self.llbc, &rvalue, &local.ty)
                        })
                    });
                if let Some(text) = text {
                    self.bind_const_u8_array_str(mir_bb, dest_local, &text);
                    return Ok(());
                }
            }
        }
        // `_t = &_s` / Unsize of a bound const `[u8; N]` STR is that
        // same Constant (`rstr.py` `ll_stritem_nonneg`; `descr_repr`
        // indexes it). Bind before the erased pin_temps skip so the
        // later Index of `*_t` does not peel to a dead array local.
        if let PlaceKind::Local(dest_local) = dest.kind
            && let Some(src) = self.const_byte_str_alias_source(&rvalue)
            && self.alias_const_byte_str_view(dest_local as usize, src)
        {
            return Ok(());
        }
        // `vec![e0, …, eN-1]` Array store into `(*box).Field(1).Field(0)`.
        // The into_vec terminator emits `ll_vec_newlist` + `ll_setitem_fast`
        // (`rlist.py` `rtype_newlist`). Nested FieldWrite of the Array into
        // a classdef-less box is not a fresh-alloc store, so prune cannot
        // reclaim it; skip the assign and leave the unused `new_uninit` for
        // `prune_dead_boxing_remnants`.
        if let Some(box_local) = vec_literal_uninit_array_place(&dest)
            && vec_literal_cluster(self.llbc, self.body, box_local).is_some()
        {
            return Ok(());
        }
        // `_t = copy _slot` for an erased bracket's `base()` result: the index
        // has no reader left either, since every `get` it fed is answered by
        // the pinned value, so the temporary mints no Variable.
        if let PlaceKind::Local(index) = dest.kind
            && let Some(scope) = self
                .root_bracket
                .base_results
                .get(&(index as usize))
                .copied()
            && self.root_bracket.is_erased_scope(scope)
            && matches!(&rvalue, Rvalue::Use(_, _))
        {
            return Ok(());
        }
        // `_s = base + k` and `_i = _s.0` for the same bracket: the slot index
        // a `get` names past the first pin.  That `get` is answered by the
        // value its pin published, so the index has no reader either.
        if let PlaceKind::Local(index) = dest.kind
            && let Some(scope) = self.root_bracket.slot_temps.get(&(index as usize)).copied()
            && self.root_bracket.is_erased_scope(scope)
            && matches!(&rvalue, Rvalue::Use(_, _) | Rvalue::BinaryOp(..))
        {
            return Ok(());
        }
        // The array, borrows and cast a `pin_roots(&[..])` argument is built
        // through: the erased pin was their only reader.
        if let PlaceKind::Local(temp) = dest.kind
            && let Some(scope) = self.root_bracket.pin_temps.get(&(temp as usize)).copied()
            && self.root_bracket.is_erased_scope(scope)
            && matches!(
                &rvalue,
                Rvalue::Aggregate(..)
                    | Rvalue::Ref { .. }
                    | Rvalue::UnaryOp(..)
                    | Rvalue::Use(_, _)
            )
            && self.const_byte_str_alias_source(&rvalue).is_none()
        {
            return Ok(());
        }
        // `_t = Move(guard)` into `core::mem::drop` of an erased
        // local-aggregate root registration. The dest binds no Variable.
        if let PlaceKind::Local(dest_local) = dest.kind {
            let dest_local = dest_local as usize;
            if self.erased_gc_root_locals.contains(&dest_local) {
                return Ok(());
            }
            if let Rvalue::Use(op, _) = &rvalue {
                let src = match op {
                    Operand::Move(place) | Operand::Copy(place) => match place.kind {
                        PlaceKind::Local(local) => Some(local as usize),
                        _ => None,
                    },
                    Operand::Const(_) => None,
                };
                if src.is_some_and(|local| self.erased_gc_root_locals.contains(&local)) {
                    self.erased_gc_root_locals.insert(dest_local);
                    return Ok(());
                }
            }
        }
        // The borrow, aggregate and argument tuple that build a closure over
        // an erased index. The call is answered by the pinned value, so these
        // bind nothing.
        if let PlaceKind::Local(temp) = dest.kind
            && let Some(scope) = self
                .root_bracket
                .capture_temps
                .get(&(temp as usize))
                .copied()
            && self.root_bracket.is_erased_scope(scope)
            && matches!(
                &rvalue,
                Rvalue::Ref { .. } | Rvalue::Aggregate(..) | Rvalue::Use(_, _)
            )
            && self.const_byte_str_alias_source(&rvalue).is_none()
        {
            return Ok(());
        }
        // A borrow of an erased owner-root handle is the handle's value, and
        // so is a reborrow through it ([`OwnerRootPlan`]).
        if let PlaceKind::Local(borrow) = dest.kind
            && let Some(handle) = self.owner_root.handle_of_borrow(borrow as usize)
            && matches!(&rvalue, Rvalue::Ref { .. })
        {
            let value = self.local_var[handle].as_ref().ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: borrow of erased owner-root handle {handle} before its definition"
                ))
            })?.one()?;
            self.local_var[borrow as usize] = Some(LocalValue::One(value));
            return Ok(());
        }
        // `&mut it` over a pair-slice iterator is the iterator itself, as a
        // borrow is everywhere in this value model; the referent is kept for
        // the `next` that reads through it. Take this before a dest
        // length-shadow would bind `{ptr, len}` from `SliceIter::pair`.
        if let PlaceKind::Local(i) = dest.kind
            && let Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } = &rvalue
            && let Some(place) = self.pair_iter_referent(place)
            && let PlaceKind::Local(iter) = place.kind
        {
            let iter_value = self.local_var[iter as usize].clone().ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: borrow of slice iterator local {iter} before any Assign"
                ))
            })?;
            self.local_var[i as usize] = Some(iter_value.clone());
            if let (Some(shadow), LocalValue::SliceIter { items, .. }) = (
                self.len_shadow.get(i as usize).copied().flatten(),
                &iter_value,
            ) {
                self.local_var[shadow] = Some(LocalValue::One(items.clone()));
            }
            if let (Some(src_slot), Some(dst_slot)) = (
                self.start_shadow.get(iter as usize).copied().flatten(),
                self.start_shadow.get(i as usize).copied().flatten(),
            ) {
                self.local_var[dst_slot] = self.local_var.get(src_slot).cloned().flatten();
            }
            return Ok(());
        }
        if let PlaceKind::Local(i) = dest.kind
            && self.len_shadow[i as usize].is_some()
        {
            // A const byte-string Unsize dest is one `Ptr(STR)` word
            // (`rstr.py` `ll_stritem_nonneg`). A length shadow would
            // split it into a window via `u8_array_unsize_source`.
            let dest_i = i as usize;
            let const_byte_str_unsize = self.string_byte_view_locals.contains(&dest_i)
                || match &rvalue {
                    Rvalue::UnaryOp(cast, op) | Rvalue::Cast(cast, op, _)
                        if cast_kind_is_unsize(cast) =>
                    {
                        self.operand_is_string_byte_view(op)
                    }
                    _ => false,
                };
            // A pair-ABI dest (`len_shadow`) is `{ptr, len}` or
            // `{data, vtable}` (`rtuple.py` `TupleRepr`;
            // `rclass.py` `ClassRepr.getvtable`). A field copy of a
            // fat `&dyn` slot into that dest is the two-word load
            // (`W_DictMultiObject.get_strategy`). A one-word dest
            // without a shadow stays one word
            // (`dyn_trait_field_vtable_slot_reads_the_metadata_word`).
            if !const_byte_str_unsize {
                return self.lower_pair_assign(mir_bb, i as usize, rvalue);
            }
        }
        // A one-word `&mut [u8]` dest (return local 0, a parameter) is the
        // list header. An interior pair cannot be stored there.
        if let PlaceKind::Local(i) = dest.kind {
            let dest_local = i as usize;
            if self.len_shadow.get(dest_local).copied().flatten().is_none()
                && self
                    .body
                    .locals
                    .locals
                    .get(dest_local)
                    .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
            {
                let src = match &rvalue {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
                        self.mut_u8_pair_operand_local(op)
                    }
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                        self.mut_u8_place_local(place)
                    }
                    _ => None,
                };
                if let Some(src) = src {
                    let owner = self.one_word_of_mut_u8_pair(mir_bb, src)?;
                    self.local_var[dest_local] = Some(LocalValue::One(owner));
                    self.positional_aggregate_locals.remove(&dest_local);
                    return Ok(());
                }
            }
        }
        // A raw-buffer array's literal stores into its buffer; a borrow of it
        // is its item pointer.
        if let PlaceKind::Local(i) = dest.kind {
            match self.raw_array[i as usize] {
                Some(RawArrayRole::Storage { .. }) => {
                    return self.lower_raw_array_assign(mir_bb, i as usize, rvalue);
                }
                Some(RawArrayRole::Borrow(storage)) => {
                    self.local_var[i as usize] = self.local_var[storage].clone();
                    return Ok(());
                }
                None => {}
            }
        }
        if self.cell_address_escapes_scope(&dest, &rvalue) {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: raw scalar spill address would escape the storage scope"
            )));
        }
        let dest_ty = clone_tyref(&dest.ty);
        match dest.kind {
            PlaceKind::Local(i) => {
                self.bind_atomic_shadow(i as usize, &rvalue);
                // `_i = &atomic_slot` — remember the referent so a later
                // `<Atomic*>::store` through this local can write to the
                // place rather than to the value it resolved to.  Read
                // before `build_rvalue` consumes the rvalue.
                if let Some(place) = borrowed_place_referent(&rvalue) {
                    let local = i as usize;
                    // A field-only interior dest is not recorded: the
                    // owner lives on `InteriorPtrRepr` (`rtype_getattr` /
                    // `rtype_setattr`). `q = &*p` / `q = &raw *p` of an
                    // interior inherit the current binding
                    // (`apply_field_interior_rvalue`). `q = &mut *p`
                    // of a ScalarAddress inherits that binding; `q = &*p`
                    // of one is the pointee (`build_rvalue`);
                    // `q = &raw *p` of one: Raw kind is the address word
                    // as `One` (`cast_ptr_to_adr`); Interior kind inherits
                    // the binding (`InteriorPtrRepr`; `ann_cast_ptr_to_adr`
                    // rejects an interior pointer).
                    // A raw-address reborrow of `p`'s current binding is `p`
                    // (`cast_ptr_to_adr`); it is not recorded.
                    // Ordinary `&mut local` still records here
                    // (`PtrRepr.rtype_getattr`).
                    // Const byte-string STR: `&s` aliases the Constant
                    // (`rstr.py` `ll_stritem_nonneg`). Recording the array
                    // local would peel a later Index of `*_t` to a dead slot.
                    if self.records_atomic_ref_place(local, &rvalue, &place)?
                        && self.place_const_byte_str_alias(&place).is_none()
                    {
                        self.atomic_ref_place.insert(local, place);
                    }
                }
                if let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = &rvalue
                    && let Some(alias) = self.fused_copy_struct_get_place_alias(src)
                {
                    self.interior_field_alias.insert(i as usize, alias);
                }
                if !self.multi_assigned_locals.contains(&(i as usize))
                    && let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = &rvalue
                    && let PlaceKind::Local(src_local) = src.kind
                    && let Some(alias) = self
                        .interior_field_alias
                        .get(&(src_local as usize))
                        .cloned()
                {
                    self.interior_field_alias.insert(i as usize, alias);
                }
                if !self.multi_assigned_locals.contains(&(i as usize)) {
                    // `_i = Ordering::<V>` — the ordering the store arm has
                    // to read before it may fold.
                    if let Some(name) = self.atomic_ordering_variant(&rvalue) {
                        self.atomic_ordering_locals.insert(i as usize, name);
                    }
                }
                // Capture the construction `owner_root` if this binding
                // is a positional aggregate, before `build_rvalue`
                // consumes the rvalue, so `.N` reads of the local can
                // later emit a symmetric `FieldRead __pos_<N>` carrying
                // the same owner (see `resolve_place`).
                let mut positional_owner = self.positional_aggregate_owner(&rvalue, &dest_ty)?;
                // `as_bytes()` marks its dest; a later `Copy` / `&*view`
                // assign must keep the mark so `slice::len` / `Rvalue::Len`
                // still emit `__strlen` rather than `arraylen_gc`.
                let dest_local = i as usize;
                // The `STR` word of a copied `as_ptr` view, not a `CCHARP`.
                let string_view_byte_ptr_copy = match &rvalue {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                        self.is_string_view_byte_ptr_copy(op, &dest_ty)
                    }
                    Rvalue::UnaryOp(kind, op) if unary_op_is_cast(kind) => {
                        self.is_string_view_byte_ptr_copy(op, &dest_ty)
                    }
                    Rvalue::RawPtr { place, .. } => {
                        self.is_string_view_byte_ptr_reborrow(place, &dest_ty)
                    }
                    _ => false,
                };
                let inherit_byte_view = match &rvalue {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                        self.operand_is_string_byte_view(op)
                            || operand_tyref(op).is_some_and(|ty| tyref_is_w1_str(ty, self.llbc))
                    }
                    // Charon spells `*const BytesBlock as *mut Utf8Str` as
                    // `Rvalue::UnaryOp` Cast, not `Rvalue::Cast`. Same
                    // operand predicate as the Cast arm so
                    // `stamp_as_rstr_str` runs when dest is a one-word
                    // STR view (`rstr.py` `STR`).
                    Rvalue::UnaryOp(kind, op) if unary_op_is_cast(kind) => {
                        self.operand_is_string_byte_view(op)
                            || operand_tyref(op).is_some_and(|ty| tyref_is_w1_str(ty, self.llbc))
                    }
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                        self.string_byte_view_locals
                            .iter()
                            .any(|&local| place_references_local(place, local))
                            || tyref_is_w1_str(&place.ty, self.llbc)
                    }
                    _ => false,
                };
                if inherit_byte_view {
                    if !self.string_byte_view_locals.contains(&dest_local) {
                        self.string_byte_view_locals.push(dest_local);
                    }
                } else {
                    // Last-write-wins, same as `positional_aggregate_locals`
                    // below: a later assign of an ordinary `&[u8]` must not
                    // keep `strlen`/`strgetitem` on a `W_UnicodeObject`.
                    self.string_byte_view_locals
                        .retain(|&local| local != dest_local);
                }
                let inherit_list_view = match &rvalue {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                        self.operand_is_list_view(op)
                            || operand_tyref(op).is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
                    }
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                        self.place_is_list_view(place)
                            || tyref_is_u8_list(&place.ty, self.llbc)
                            || matches!(
                                &place.kind,
                                PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                                    if atom == "Deref"
                                        && tyref_is_u8_list(&inner.ty, self.llbc)
                            )
                    }
                    _ => false,
                };
                if inherit_list_view {
                    if !self.list_view_locals.contains(&dest_local) {
                        self.list_view_locals.push(dest_local);
                    }
                } else {
                    self.list_view_locals.retain(|&local| local != dest_local);
                }
                // `_j = copy (*_i)` reads the singleton word out of the
                // `get_or_init` borrow; `_j` carries the same object.
                if let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = &rvalue
                    && !self.multi_assigned_locals.contains(&dest_local)
                    && self
                        .prebuilt_once_value_locals
                        .iter()
                        .any(|&local| place_references_local(src, local))
                {
                    self.prebuilt_once_value_locals.push(dest_local);
                }
                // `let q = p` keeps the cell ABI. `gc_mut_ref_param_root`
                // otherwise only names the original parameter local.
                // An `Option<&mut T>` Some payload and a reborrow of a
                // cell (`&mut *p`) inherit the same set; `_trace` unwraps
                // `operr` that way (`executioncontext.py` `_trace`).
                self.inherit_gc_mut_ref_provenance(dest_local, &rvalue);
                let new_prov = match &rvalue {
                    Rvalue::Aggregate(kind, operands) if aggregate_kind_is_tuple(kind) => {
                        let is_fn_family_args = self.fn_family_args_tuples.contains(dest_local);
                        TupleCellProvenance::direct(self.fn_family_args_tuple_cell_fields(
                            dest_local,
                            is_fn_family_args,
                            operands,
                        ))
                    }
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                        self.operand_tuple_cell_provenance(op)
                    }
                    Rvalue::UnaryOp(kind, op) if unary_op_is_cast(kind) => {
                        self.operand_tuple_cell_provenance(op)
                    }
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                        self.place_tuple_cell_provenance(place).borrow()
                    }
                    _ => TupleCellProvenance::empty(),
                };
                if dest_local == 0 && !new_prov.is_empty() {
                    let msg = if new_prov.borrow_depth == 0 {
                        "returning a tuple with GC MutRef cell fields is unsupported"
                    } else {
                        "returning a reference to a tuple with GC MutRef cell fields is unsupported"
                    };
                    return Err(LowerError::Unsupported(format!("bb{mir_bb}: {msg}")));
                }
                let dest_tracks_tuple = self.in_framestate
                    || tyref_is_tuple(&dest_ty, self.llbc)
                    || tyref_ref_to_tuple(&dest_ty, self.llbc)
                    || matches!(&rvalue, Rvalue::Aggregate(kind, _) if aggregate_kind_is_tuple(kind))
                    || !new_prov.is_empty()
                    || self
                        .gc_mut_ref_tuple_fields
                        .get(dest_local)
                        .is_some_and(|slot| slot.as_ref().is_some_and(|p| !p.is_empty()));
                if dest_tracks_tuple {
                    self.record_tuple_local_cell_provenance(mir_bb, dest_local, new_prov)?;
                }
                if positional_owner.is_some() && tyref_is_tuple(&dest_ty, self.llbc) {
                    let fields = self.tuple_local_cell_fields(dest_local);
                    if !fields.is_empty() {
                        let suffix =
                            tyref_tuple_suffix_with_cell_mask(&dest_ty, self.llbc, &fields);
                        if !suffix.is_empty() {
                            positional_owner = Some(format!("Tuple{suffix}"));
                        }
                    }
                }
                // `_j = move _i` of a whole always-`Ok` local is the same
                // payload, so `_j` keeps the constant tag its `expect` /
                // `Discriminant` readers fold against (`with_roots!` returns
                // its body's `Result` through such a temporary).
                if let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = &rvalue
                    && let PlaceKind::Local(src_local) = src.kind
                    && !self.multi_assigned_locals.contains(&dest_local)
                    && let Some(&tag) = self.const_discriminant_locals.get(&(src_local as usize))
                {
                    self.const_discriminant_locals.insert(dest_local, tag);
                }
                // A single-assignment copy of a multi-field integer NamedConst
                // keeps the field literals. The struct itself is not a flow
                // value: emitting the const's nullary call leaves that path
                // unregistered. `fold_op_list` keeps any operation it cannot
                // prove safe, so a projected store, address-taking, or
                // whole-value consumer leaves the aggregate. A whole-local
                // copy is safe when that dest is itself only field-read
                // (or copied onward the same way).
                if !self.multi_assigned_locals.contains(&dest_local)
                    && !self.local_has_projected_store(dest_local)
                    && let Some(fields) = self.take_const_struct_fields(&rvalue)
                    && const_struct_uses_are_field_reads(self.llbc, self.body, dest_local)
                {
                    self.const_struct_fields[dest_local] = Some(fields);
                    self.local_var[dest_local] = None;
                    self.positional_aggregate_locals.remove(&dest_local);
                    return Ok(());
                }
                if self.apply_field_interior_rvalue(mir_bb, dest_local, &rvalue)? {
                    self.positional_aggregate_locals.remove(&dest_local);
                    return Ok(());
                }
                if self.apply_scalar_address_rvalue(dest_local, &rvalue)? {
                    self.positional_aggregate_locals.remove(&dest_local);
                    return Ok(());
                }
                if self.is_raw_struct_cell_local(dest_local) {
                    match rvalue {
                        Rvalue::Aggregate(_, operands) => {
                            self.emit_raw_struct_cell_aggregate(mir_bb, dest_local, operands)?;
                            return Ok(());
                        }
                        _ => {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: raw struct cell {dest_local} whole-value assignment is not an aggregate"
                            )));
                        }
                    }
                }
                if self.is_cell_local(dest_local) {
                    let (op, result_var) =
                        self.build_rvalue(mir_bb, rvalue, &dest_ty, Some(dest_local))?;
                    if let Some(op) = op {
                        let bb_id = self.emit_bb(mir_bb);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(result_var.clone()),
                            kind: op,
                        });
                    }
                    self.emit_cell_store(mir_bb, dest_local, result_var)?;
                    return Ok(());
                }
                if self.list_view_locals.contains(&dest_local)
                    && tyref_is_u8_window(&dest_ty, self.llbc)
                {
                    let list = match &rvalue {
                        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                            Some(self.resolve_operand(mir_bb, op.clone())?)
                        }
                        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                            Some(match &place.kind {
                                PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                                    if atom == "Deref" =>
                                {
                                    self.resolve_place(mir_bb, inner.as_ref().clone())?
                                }
                                _ => self.resolve_place(mir_bb, place.clone())?,
                            })
                        }
                        _ => None,
                    };
                    if let Some(list) = list {
                        self.bind_list_view_local(dest_local, list);
                        self.positional_aggregate_locals.remove(&dest_local);
                        return Ok(());
                    }
                }
                let inherit_interior_src = if !self.multi_assigned_locals.contains(&dest_local) {
                    interior_alias_source_local(&rvalue).filter(|&src| src != dest_local)
                } else {
                    None
                };
                let unsize_impl = match &rvalue {
                    Rvalue::UnaryOp(op, _) if cast_kind_is_unsize(op) => {
                        unsize_cast_vtable_impl_id(op, self.llbc)
                    }
                    Rvalue::Cast(kind, _, _) if cast_kind_is_unsize(kind) => {
                        unsize_cast_vtable_impl_id(kind, self.llbc)
                    }
                    _ => None,
                };
                let (op, result_var) =
                    self.build_rvalue(mir_bb, rvalue, &dest_ty, Some(dest_local))?;
                if let Some(impl_id) = unsize_impl {
                    self.unsize_vtable_impl.insert(result_var.id(), impl_id);
                }
                if let Some(op) = op {
                    let bb_id = self.emit_bb(mir_bb);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(result_var.clone()),
                        kind: op,
                    });
                }
                // The destination local takes on the freshly-minted
                // result Variable. Subsequent reads of the local
                // resolve to this Variable until the next Assign
                // overwrites the slot. A pair-slice item address
                // (`IterMut` payload) keeps the address, so `*slot = v`
                // writes through `ptr`.
                if inherit_byte_view && tyref_is_one_word_str_view(&dest_ty, self.llbc) {
                    stamp_as_rstr_str(&result_var);
                }
                self.local_var[i as usize] = Some(
                    if self.item_addr.get(i as usize).copied().unwrap_or(false) {
                        LocalValue::ItemAddr(result_var.clone())
                    } else {
                        LocalValue::One(result_var.clone())
                    },
                );
                // Dest `*u8` is CCHARP (`rffi.py` `CCHARP`). `rbuiltin.py`
                // `gen_cast`: a GCREF source is a new dest-typed word, not
                // an alias (`llmemory.cast_ptr_to_adr` / `rffi.cast`).
                if !string_view_byte_ptr_copy {
                    self.bind_raw_u8_dest(mir_bb, i as usize, &dest_ty);
                }
                if let Some(src) = inherit_interior_src {
                    self.inherit_interior_elem_alias(dest_local, src);
                }
                // Keep the aggregate-local map in sync with the
                // last-write-wins slot: a non-aggregate rebind clears
                // the marker so the slot's reads collapse again.
                match positional_owner {
                    Some(owner) => {
                        self.positional_aggregate_locals.insert(i as usize, owner);
                    }
                    None => {
                        self.positional_aggregate_locals.remove(&(i as usize));
                    }
                }
                Ok(())
            }
            PlaceKind::Projection(inner, elem) => {
                // Storing an interior as a raw pointer word is
                // `direct_fieldptr` (`ann_direct_fieldptr`). Deref of
                // the interior itself is setattr (`rtype_setattr`).
                if let Some(src) = whole_local_copy_source(&rvalue)
                    && self.is_field_interior_local(src)
                    && tyref_is_raw_pointer(&dest_ty, self.llbc)
                {
                    return Err(self.refuse_direct_fieldptr_address(mir_bb));
                }
                // `place.field = val` / `*p = val` / `p[i] = val`.
                // Compute the rvalue, then emit a write op keyed by the
                // projection element. The destination local is NOT
                // updated — the write goes through indirection, the
                // base local remains the same Variable.
                if (tyref_is_u8_window(&dest_ty, self.llbc)
                    || (self.rvalue_is_str_view_source(&rvalue)
                        && tyref_is_bare_u8_slice(&dest_ty, self.llbc)))
                    && let Some((ptr, len)) = self.window_rvalue_parts(mir_bb, &rvalue)?
                {
                    let ptr = self.ensure_window_ccharp(mir_bb, ptr);
                    return self.emit_window_field_write(mir_bb, *inner, elem, ptr, len);
                }
                if tyref_is_fat_dyn(&dest_ty, self.llbc) {
                    return match self.dyn_fat_rvalue_parts(mir_bb, &rvalue, &dest_ty)? {
                        Some((ptr, meta)) => {
                            self.emit_dyn_fat_field_write(mir_bb, *inner, elem, ptr, meta)
                        }
                        None => {
                            let field = self.dyn_fat_write_field_name(&inner, &elem)?;
                            Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: one-word dyn-fat write into field {field}"
                            )))
                        }
                    };
                }
                if tyref_is_f1_two_word_field(&dest_ty, self.llbc)
                    && let Some((ptr, len)) = self.f1_rvalue_parts(mir_bb, &rvalue, &dest_ty)?
                {
                    return self.emit_f1_field_write(mir_bb, *inner, elem, ptr, len, &dest_ty);
                }
                let stored_ty = projection_assign_value_ty(&rvalue, &dest_ty, self.llbc);
                let value = match self.field_write_inline_const(&inner, &elem, &rvalue, &dest_ty)? {
                    // An int / bool / float field write keeps its constant
                    // operand inline (`LinkArg::Const`) instead of
                    // materialising a `ConstInt` / `ConstFloat` + copy into
                    // a register: the assembler then takes the short `c`
                    // byte (`setfield_gc_i/rcd`) or a pool slot
                    // (`/rid` for a wide int, `/rfd` for a float).
                    // Mirrors RPython keeping the `Constant` box as a
                    // `setfield_gc` argument and deferring the
                    // short-vs-pool choice to `assembler.py` `emit_const`.
                    // `Constant::new` defers `concretetype` to the rtyper
                    // like every front-end synthesized constant; the
                    // assembler recovers the value kind from the
                    // self-describing Int / Bool / Float `ConstValue`
                    // variant via `constant_kind` (`getkind` fallback), so
                    // the `setfield_gc_<kind>` opname is keyed correctly.
                    Some(const_value) => LinkArg::from(const_value),
                    None => {
                        let (op, value_var) = self.build_rvalue(mir_bb, rvalue, &dest_ty, None)?;
                        // If `build_rvalue` produced an op, emit it first
                        // so `value_var` is bound before the write reads
                        // it.
                        if let Some(op) = op {
                            let bb_id = self.emit_bb(mir_bb);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(value_var.clone()),
                                kind: op,
                            });
                        }
                        LinkArg::Value(value_var)
                    }
                };
                self.emit_projection_write(
                    mir_bb,
                    *inner,
                    elem,
                    value,
                    &dest_ty,
                    stored_ty.as_ref(),
                )
            }
            _ => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Assign to {:?} destination not yet supported",
                place_kind_label(&dest.kind)
            ))),
        }
    }

    /// Re-resolve a recorded [`IndexElemAlias`] operand to the Variable
    /// live in the current block: prefer the current `local_var` binding
    /// of its source MIR local (rebound to a fresh inputarg if the
    /// operand was threaded across the index call's block split), and
    /// fall back to the Variable captured at the index call for a
    /// constant operand with no backing local.
    pub(in crate::front::mir) fn realias_operand(
        &self,
        local: Option<usize>,
        recorded: Variable,
    ) -> Variable {
        local
            .and_then(|l| self.local_var.get(l).and_then(|slot| slot.as_ref()))
            .and_then(|value| value.one().ok())
            .unwrap_or(recorded)
    }

    // Terminators

    pub(in crate::front::mir) fn lower_terminator(
        &mut self,
        mir_bb: usize,
        term: TermKind,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        match term {
            TermKind::Return => {
                if let Some(ret) = self
                    .local_var
                    .get(0)
                    .and_then(|slot| slot.as_ref())
                    .and_then(|value| value.one().ok())
                    && self.variable_is_cell_ptr(&ret)
                {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: raw scalar spill address would escape the storage scope"
                    )));
                }
                // A `-> ()` body materializes its implicit return as a
                // unit aggregate (`_0 = ()`), which lowers to a
                // Ref-typed transparent ctor.  Feeding that into the
                // return block colors the result kind 'r', contradicting
                // the declared void kind ('v').  RPython filters void
                // out of return links (NON_VOID); mirror that by routing
                // an empty void return.
                // The raw buffers of the body's arrays end with the frame.
                for storage in 0..self.raw_array.len() {
                    if matches!(self.raw_array[storage], Some(RawArrayRole::Storage { .. })) {
                        let items = self.local_var[storage]
                            .as_ref()
                            .and_then(|value| value.one().ok())
                            .expect("a raw array buffer is bound in every block");
                        self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::SLICE_BUFFER_FREE,
                            vec![items],
                            ValueType::Void,
                        );
                    }
                }
                self.free_bound_cells(mir_bb)?;
                if is_unit_type(&self.body.locals.locals[0].ty, self.llbc) {
                    let acc = std::mem::replace(&mut self.return_merge, InteriorMerge::Unseen);
                    let incoming = InteriorMerge::NonInterior;
                    if interior_union_absorbs_impossible(&acc, &incoming) {
                        self.note_impossible_union();
                    }
                    self.return_merge = merge_field_interior(acc, incoming).map_err(|_| {
                        LowerError::Unsupported(
                            "return bindings disagree (convert_from_to)".to_string(),
                        )
                    })?;
                    // A unit-return unique `&mut` IntegerRepr argument is
                    // in-out of that word (`rint.py` `IntegerRepr`). Return
                    // the current binding so every caller rebinds. Stamp
                    // Signed: the Input may still be Unknown, and the
                    // returnblock phi is a distinct var.
                    if let Some(word) = self.integer_repr_hash_hash_return_word() {
                        crate::model::FunctionGraph::set_concretetype_of_inline(
                            &word,
                            crate::model::ConcreteType::Signed,
                        );
                        self.graph.set_return(bb_id, Some(word));
                        if let Some(phi) =
                            self.graph.block(self.graph.returnblock).inputargs.first()
                        {
                            crate::model::FunctionGraph::set_concretetype_of_inline(
                                phi,
                                crate::model::ConcreteType::Signed,
                            );
                        }
                        // FUNC.RESULT follows the hasher word. Residual
                        // `"()"` stays the FunDecl token; this stamp wins
                        // (`declared_graph_result_type`).
                        self.graph.return_type = Some("i64".to_string());
                    } else {
                        self.graph.set_return(bb_id, None);
                    }
                    return Ok(());
                }
                self.note_return_binding()?;
                // A pair slice or fat dyn returns its data word and stores
                // its metadata through the caller's slot (`rtuple.py`
                // `TupleRepr`; `rclass.py` `ClassRepr.getvtable`). A
                // STR-view local 0 becomes a window here
                // (`rffi.get_raw_address_of_string`).
                if self.is_field_interior_local(0) {
                    // FieldInterior `_0` is parentptrtype (`InteriorPtrRepr`
                    // `RETURN_VALUE`). `field_interior_value_at_use` stays
                    // only for a leftover that is not parentptrtype; none
                    // remains after remaining-pointer leftover already
                    // returns the parent.
                    let ret = self.defined_local(mir_bb, 0)?;
                    self.graph.set_return(bb_id, Some(ret));
                    return Ok(());
                }
                if self.is_scalar_address_local(0) {
                    // The returned word is the address (`InteriorPtrRepr`
                    // `RETURN_VALUE` / a raw `&T` pointer). A dereference
                    // is an explicit op at the use, not at the return.
                    let ret = self.defined_local(mir_bb, 0)?;
                    self.graph.set_return(bb_id, Some(ret));
                    return Ok(());
                }
                if self
                    .body
                    .locals
                    .locals
                    .first()
                    .is_some_and(|local| tyref_is_mut_u8_slice(&local.ty, self.llbc))
                {
                    let ret = self.one_word_of_mut_u8_pair(mir_bb, 0)?;
                    self.graph.set_return(bb_id, Some(ret));
                    return Ok(());
                }
                if let Some(ret_slot) = self.ret_len_slot_local {
                    let result_shell =
                        self.body.locals.locals.first().is_some_and(|local| {
                            self.result_pair_slice_kind(&local.ty).is_some()
                                || tyref_result_ok_is_leftover_f1(
                                    &local.ty,
                                    self.llbc,
                                    self.static_addrs.error_carrier,
                                )
                        }) && matches!(self.local_var[0].as_ref(), Some(LocalValue::One(_)));
                    if result_shell {
                        let ret = self.defined_local(mir_bb, 0)?;
                        self.graph.set_return(bb_id, Some(ret));
                        return Ok(());
                    }
                    let ret_src = self.local_var[0].clone();
                    let (ptr, len, owner) = match ret_src {
                        Some(LocalValue::One(header) | LocalValue::Impossible(header))
                            if self.local_holds_str_view(0) || self.var_is_str_repr(&header) =>
                        {
                            let (ptr, len, owner) = self.emit_str_to_window(mir_bb, header);
                            (self.ensure_window_ccharp(mir_bb, ptr), len, Some(owner))
                        }
                        Some(LocalValue::One(list) | LocalValue::Impossible(list))
                            if self.local_holds_list_view(0) =>
                        {
                            let (ptr, len) = self.emit_list_view_to_window(mir_bb, list.clone())?;
                            (ptr, len, Some(list))
                        }
                        _ => {
                            let (ptr, len) = self.pair_local_parts(mir_bb, 0)?;
                            (ptr, len, self.window_owner_of_local(0))
                        }
                    };
                    let slot = self.local_var[ret_slot]
                        .as_ref()
                        .and_then(|value| value.one().ok())
                        .expect("return length slot is bound in every block");
                    // A fat-dyn return stores the metadata word
                    // (`two_word_fat_struct` item 1; `rclass.py`
                    // `ClassRepr.getvtable`) through `ll_dyn_meta_slot_store`.
                    // A slice/str/Vec return stores the `usize` length through
                    // `ll_slice_len_slot_store` (`rtuple.py` `TupleRepr`).
                    // `__len` / FatLen is Signed (`rlist.py` `ll_length`);
                    // `r_uint` is the machine-word identity onto Unsigned
                    // (`rarithmetic.r_uint`), the same packing `pair_of_vec`
                    // uses for a Vec length.
                    let store_path = self
                        .body
                        .locals
                        .locals
                        .first()
                        .map(|local| pair_out_slot_store_path(&local.ty, self.llbc))
                        .unwrap_or(majit_ir::rvec::SLICE_LEN_SLOT_STORE);
                    let store_word = if store_path == majit_ir::rvec::SLICE_LEN_SLOT_STORE {
                        self.retype_word(mir_bb, len, &ValueType::Int, &ValueType::Unsigned)
                    } else {
                        len
                    };
                    self.emit_path_call(
                        mir_bb,
                        store_path,
                        vec![slot, store_word],
                        ValueType::Void,
                    );
                    // After the last use of `(data, len)` in this graph
                    // (`rtype_keepalive_until_here`). The owner does not
                    // cross the return (`rffi.get_raw_address_of_string`).
                    if let Some(owner) = owner {
                        self.emit_keepalive(mir_bb, owner);
                    }
                    self.graph.set_return(bb_id, Some(ptr));
                    return Ok(());
                }
                // Shared `&K` of a container field: the borrow bound the
                // interior word (`InteriorPtrRepr.rtype_getattr`). The
                // leaf copy is this return (`emit_inlined_struct_value_read`).
                let ret = if let Some(copied) = self.materialize_returned_shared_borrow(mir_bb)? {
                    copied
                } else {
                    self.local_var[0]
                        .as_ref()
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: Return without any Assign to MIR local 0"
                            ))
                        })?
                        .one()?
                };
                self.stamp_declared_return(&ret);
                self.graph.set_return(bb_id, Some(ret));
                Ok(())
            }
            TermKind::Abort(_) | TermKind::Panic { .. } | TermKind::UndefinedBehavior => {
                self.free_bound_cells(mir_bb)?;
                // A Rust panic-abort (`unreachable!()`, `panic!`,
                // failed `unwrap`), Charon `TerminatorKind::Panic`,
                // or Charon `TerminatorKind::UndefinedBehavior`.
                // Python-level exceptions never
                // reach here — they ride the `Result<_, PyError>`
                // Switch/Return edges as ordinary control flow — so
                // an Abort or Panic marks a "shouldn't occur at run-time"
                // path, exactly the implicit-exception raise of
                // `RaiseImplicit.nomoreblocks`
                // (`flowcontext.py`).  Closing the block
                // with `[Constant(AssertionError),
                // Constant(AssertionError(msg))]` lets
                // `remove_assertion_errors` (simplify.py)
                // prune the branch — e.g. the `else unreachable!()`
                // arm of a per-variant `let Instruction::X {..} =`
                // re-match folds away together with its discriminant
                // switch.
                self.graph.set_raise_implicit(bb_id, "AssertionError");
                melt_abort_message_chain(&mut self.graph, bb_id);
                Ok(())
            }
            TermKind::UnwindResume | TermKind::UnwindTerminate => {
                self.free_bound_cells(mir_bb)?;
                // Unwind-table cleanup resume, or Charon
                // `TerminatorKind::UnwindTerminate`.  Its only inbound edges
                // are `on_unwind` edges, all of which this lowering
                // drops, so the block is unreachable — close it as a
                // bare exception propagation; the flowspace adapter
                // converts only the reachable closure and never sees
                // it.  Python-level exceptions never reach here: they
                // ride the `Result<_, PyError>` Switch/Return edges as
                // ordinary control flow.
                self.graph.set_raise(bb_id, "mir-unwind");
                Ok(())
            }
            TermKind::Goto { target } => {
                let target_bb = self.block_id[target as usize];
                let args = self.edge_args(mir_bb, target as usize)?;
                self.graph.set_goto(bb_id, target_bb, args);
                Ok(())
            }
            TermKind::Assert {
                target, on_unwind, ..
            } => {
                // A Rust-level overflow / bounds / division-by-zero check
                // whose `on_unwind` successor is a bare UnwindResume panic
                // path. These are debug-build artifacts release builds
                // elide, with no Python-observable meaning: Python ints are
                // arbitrary-precision (no machine OverflowError), and any
                // IndexError / ZeroDivisionError is produced by an explicit
                // value-level guard that lowers to a `Result` Switch and is
                // already carried by the ArrayRead / BinOp op's canraise.
                // Strip the check — branch unconditionally to the success
                // continuation — leaving the panic path unreachable.
                // RPython does the same (`backendopt/removeassert.py`).
                let _ = on_unwind;
                let target_bb = self.block_id[target as usize];
                let args = self.edge_args(mir_bb, target as usize)?;
                self.graph.set_goto(bb_id, target_bb, args);
                Ok(())
            }
            TermKind::Switch { discr, targets } => self.lower_switch(mir_bb, discr, targets),
            TermKind::Call {
                call,
                target,
                on_unwind,
            } => {
                let dest_borrow = match call.dest.kind {
                    PlaceKind::Local(local) => Some(local as usize),
                    _ => None,
                };
                self.lower_call(mir_bb, call, target as usize, on_unwind as usize)?;
                if let Some(local) = dest_borrow {
                    self.record_borrow_referent(local, BorrowReferent::SelfWord);
                }
                // An intercept that closed the block itself never reached the
                // re-rooting `new`, and the handle would hold the bare value.
                if self.owner_root_reroot.take().is_some() {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: owner-root producer call closed before its re-rooting `new`"
                    )));
                }
                Ok(())
            }
            // RootScope drop closes the shadow-stack bracket opened by
            // `push_roots`.  #1689 spells that as the Charon `drop_in_place`
            // glue call; this branch spells the same rewind as the named
            // `root_scope_close_word` residual so a crate that only imports
            // the opaque guard can still name it, and so the residual takes
            // the guard's Int word.  Emit the named residual, not both — a
            // second close would truncate an already-rewound stack.
            // A local type with a user `Drop` impl is the drop-glue call
            // Charon named (`Drop::drop` then field glue). That is the
            // finally body `flowspace/flowcontext.py` `FinallyBlock.handle`
            // / `SETUP_FINALLY` / `END_FINALLY` records on every modelled
            // exit. `Drop.target` is the successor (`successor_blocks`);
            // `Drop.on_unwind` is panic cleanup and is not a successor,
            // the same as `Call.on_unwind` (`lower_call`). A `?` `Err`
            // rides the success edge as `Result::Err` and runs this Drop
            // on the normal CFG. Cleanup blocks that are normal
            // successors (`kept_block_normal_successor_is_cleanup`) are
            // modelled. Types with no drop glue and drops `emit_place_drop`
            // already accounts for stay `Goto`. A struct whose field type
            // implements `Drop` and holds a root-bracket guard lowers as
            // that field's drop (`root_scope_close_word`, the same
            // `pop_roots` `BaseFrameworkGCTransformer.pop_roots` emits).
            // Residual `drop_in_place` is only the fallback when the
            // field walk cannot run. A local aggregate of a
            // `_virtualizable_` root is ordinary user Drop.
            // Deref of the portal red virtualizable stays `Goto`
            // (`drop_place_is_live_virtualizable`; `pyframe.py` `PyFrame`
            // has no `__del__`, `executioncontext.py`
            // `ExecutionContext.leave` is teardown).
            TermKind::Drop {
                place,
                fn_ptr,
                target,
                on_unwind,
            } => {
                // The destructor effect. The goto below is this terminator's
                // edge; `core::mem::drop` emits the same effect and then its
                // own call edge. A local `Vec` whose header this graph did
                // not allocate is the glue call, when this block holds that
                // header word. Freeing an unproven header would double-free
                // it. A conditional drop whose header never reached this
                // block, and a projection drop, keep the goto.
                let handled = self.emit_place_drop(mir_bb, &place, Some(&fn_ptr))?;
                let bound_vec_header = match &place.kind {
                    PlaceKind::Local(local)
                        if tyref_rust_vec_item_kind(&place.ty, self.llbc).is_some() =>
                    {
                        self.local_var
                            .get(*local as usize)
                            .and_then(|slot| slot.as_ref())
                            .and_then(|value| value.one().ok())
                            .is_some()
                    }
                    _ => false,
                };
                // Residual `drop_in_place` of a local whose type merely
                // contains a root-bracket guard (a closure that captures
                // `RootScope`) leftover-News that aggregate as GC. The
                // field walk above already emits `root_scope_close_word`
                // for the guard field (`pop_roots`). Glue whose body is
                // the destructor, and a bound `Vec` header, stay the
                // glue call.
                if !handled
                    && (bound_vec_header || drop_glue_body_is_available(&place, &fn_ptr, self.llbc))
                {
                    return self.lower_drop_as_glue_call(
                        mir_bb,
                        place,
                        fn_ptr,
                        target as usize,
                        on_unwind as usize,
                    );
                }
                if !handled
                    && let Some(call) = user_drop_call_for_place(&place, Some(&fn_ptr), self.llbc)
                    && matches!(
                        place.kind,
                        PlaceKind::Local(local)
                            if vec_init_at_drop(self.body, self.llbc, mir_bb, local as usize)
                                == VecInit::Init
                    )
                {
                    return self.lower_drop_as_glue_call(
                        mir_bb,
                        place,
                        call,
                        target as usize,
                        on_unwind as usize,
                    );
                }
                if !handled
                    && tyref_has_local_user_drop(&place.ty, self.llbc)
                    && !drop_place_is_live_virtualizable(&place, self.llbc)
                {
                    if !self
                        .graph
                        .notes
                        .iter()
                        .any(|note| note == crate::decline::UNLOWERED_USER_DROP)
                    {
                        self.graph
                            .notes
                            .push(crate::decline::UNLOWERED_USER_DROP.to_string());
                    }
                    crate::decline::record_named(
                        crate::decline::gate::USER_DROP,
                        "unlowered",
                        &self.graph.name,
                    );
                }
                let _ = on_unwind;
                let target_bb = self.block_id[target as usize];
                let args = self.edge_args(mir_bb, target as usize)?;
                self.graph.set_goto(bb_id, target_bb, args);
                Ok(())
            }
            TermKind::Unknown => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: unknown TermKind"
            ))),
        }
    }

    pub(in crate::front::mir) fn lower_switch(
        &mut self,
        mir_bb: usize,
        discr: Operand,
        targets: SwitchTargets,
    ) -> Result<(), LowerError> {
        let discr_var = self.resolve_operand(mir_bb, discr)?;
        // A pair-slice Index scrutinee (`match bytes[0]`) is `pair_getitem`,
        // which `fork_in_bounds` closes the head of. Close the emit tail.
        let bb_id = self.emit_bb(mir_bb);
        match targets {
            SwitchTargets::If(then_bb, else_bb) => {
                // Constant-bool discriminant: take the known arm
                // unconditionally.  `flowcontext.py guessbool
                // FlowContext.guessbool` returns a Constant condition's
                // value directly instead of forking the recorder, so a
                // translation-time `const` gate like
                // `if WITHPREBUILTINT { ... }` leaves no branch in the
                // upstream graph.  The discriminant here is a fresh var
                // whose defining op sits in this same block when the
                // read folded to a constant (`static_addr_op` /
                // `global_literal_init_op` chain); the untaken target
                // stays in `block_id` but drops out via the adapter's
                // reachability prune.
                let const_cond = self
                    .graph
                    .block(bb_id)
                    .operations
                    .iter()
                    .rev()
                    .find(|op| op.result.as_ref() == Some(&discr_var))
                    .and_then(|op| match op.kind {
                        OpKind::ConstBool(b) => Some(b),
                        _ => None,
                    });
                if let Some(cond) = const_cond {
                    let taken = if cond { then_bb } else { else_bb };
                    let args = self.edge_args(mir_bb, taken as usize)?;
                    self.graph
                        .set_goto(bb_id, self.block_id[taken as usize], args);
                    return Ok(());
                }
                // Route through `set_branch` so the cond gets the
                // upstream `bool` UnaryOp wrap before becoming the
                // exitswitch (flowcontext.py POP_JUMP_IF_FALSE
                // `Variable.bool().eval(self)`).  Necessary because the
                // MIR discriminant for an `If` target can be a Ref
                // (e.g. a SyntheticTransparentCtor result) whereas
                // codewriter/assembler.rs::FlatOp::GotoIfNot expects
                // `cond.kind == RegKind::Int`.  `true_args` / `false_args`
                // carry each target block's input arguments; `set_branch`
                // asserts their arity against the block's `inputargs`.
                let then_args = self.edge_args(mir_bb, then_bb as usize)?;
                let else_args = self.edge_args(mir_bb, else_bb as usize)?;
                self.graph.set_branch(
                    bb_id,
                    discr_var,
                    self.block_id[then_bb as usize],
                    then_args,
                    self.block_id[else_bb as usize],
                    else_args,
                );
                Ok(())
            }
            SwitchTargets::SwitchInt(_int_ty, arms, default) => {
                if let Some(info) = self.exception_disc_for_var(discr_var.id()) {
                    return self.lower_exception_class_switch(
                        mir_bb, bb_id, discr_var, info, arms, default,
                    );
                }
                // A `SwitchInt` on a one-word niche `Option` discriminant
                // switches on a pointer null-test (`bool(p)` /
                // `ne(base, null)`) — a `SomeBool`, not an `Int` tag.
                // RPython never switches on a bool: `None`/`Some` on a
                // maybe-null `Ptr` is a True/False `If` (`ptr_nonzero`).
                // Route it through `set_branch` so the
                // bool exitswitch closes with `ExitCase::Bool`, matching the
                // `If` terminator path; a `SwitchInt` here would emit
                // `ExitCase::Const(Int)`, which rtype rejects against the
                // `BoolRepr` exitswitch (`BoolRepr::convert_const(Int)` → "not
                // a bool").  Genuine two-variant enum tag switches (real
                // `__discriminant` reads, `Int`/`IntegerRepr`) are not recorded
                // in `niche_disc_vars` and keep the `Int`-exitcase path below.
                if self.niche_disc_vars.contains(&discr_var.id())
                    || (arms.len() == 1 && arms[0].0.get("Ref").is_some())
                {
                    // A one-arm `Ref`+`DynTrait` SwitchInt is the `Some`
                    // side of a niche `Option` / pointer switch
                    // (`ptr_nonzero` `If`). `ExitCase::Const(Int)` would
                    // reject against the bool exitswitch.
                    return self.lower_niche_option_switch(mir_bb, bb_id, discr_var, arms, default);
                }
                let mut links: Vec<Link> = Vec::new();
                for (scalar, bb) in arms {
                    let case = scalar_to_const_value(&scalar, self.llbc).ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: SwitchInt case scalar shape not yet supported: {scalar}"
                        ))
                    })?;
                    let args = self.edge_args(mir_bb, bb as usize)?;
                    links.push(
                        Link::from_variables(
                            &self.graph,
                            args,
                            self.block_id[bb as usize],
                            Some(ExitCase::Const(case)),
                        )
                        .with_prevblock(bb_id)
                        .with_llexitcase_from_exitcase(),
                    );
                }
                if !self.switch_default_targets_panic_abort(default) {
                    let default_args = self.edge_args(mir_bb, default as usize)?;
                    links.push(
                        Link::from_variables(
                            &self.graph,
                            default_args,
                            self.block_id[default as usize],
                            Some(ExitCase::Const(ConstValue::UniStr("default".into()))),
                        )
                        .with_prevblock(bb_id),
                    );
                }
                self.graph.block_mut(bb_id).exitswitch = Some(ExitSwitch::Value(discr_var));
                self.graph.closeblock(bb_id, links);
                Ok(())
            }
        }
    }

    /// The marked-enum info recorded on `id`, following block-input copies.
    pub(in crate::front::mir) fn exception_disc_for_var(
        &self,
        id: u64,
    ) -> Option<ExceptionDiscInfo> {
        let mut current = id;
        for _ in 0..8 {
            if let Some(info) = self.exception_disc_vars.get(&current) {
                return Some(info.clone());
            }
            let Some(prev) = self.input_copied_from.get(current) else {
                break;
            };
            current = prev;
        }
        None
    }

    /// `SwitchInt` on a marked exception class. Each arm is
    /// `isinstance(scrutinee, VariantClass)` (`flowspace` `isinstance`,
    /// [`InstanceRepr::rtype_isinstance`](crate::translator::rtyper::rclass::InstanceRepr::rtype_isinstance)).
    /// A subclass is tested before its parent, the order
    /// `Arguments.parse_obj` uses for `except ArgErrUnknownKwds` then
    /// `except ArgErr`.
    ///
    /// Before a class that has subclasses, every descendant variant is
    /// tested, deepest first. A descendant the match does not list takes
    /// the otherwise target. A leaf adds no test. The last arm is the
    /// `ExitCase::Bool(false)` edge only when the default is a panic
    /// abort and the cascade already covers every variant.
    pub(in crate::front::mir) fn lower_exception_class_switch(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        discr_var: Variable,
        info: ExceptionDiscInfo,
        arms: Vec<(majit_charon_reader::ullbc::JsonVal, u64)>,
        default: u64,
    ) -> Result<(), LowerError> {
        let mut present: Vec<(String, u64)> = Vec::new();
        for (scalar, bb) in &arms {
            let case = scalar_to_const_value(scalar, self.llbc).ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: exception-class SwitchInt case scalar shape not supported: {scalar}"
                ))
            })?;
            let discr = match case {
                ConstValue::Int(value) => value,
                ConstValue::UInt(value) => i64::try_from(value).map_err(|_| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: exception-class SwitchInt case {value} does not fit i64"
                    ))
                })?,
                other => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: exception-class SwitchInt case {other:?} is not an integer"
                    )));
                }
            };
            let variant = info
                .by_discr
                .iter()
                .find(|(stored, _)| *stored == discr)
                .map(|(_, name)| name.clone())
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: exception-class SwitchInt discriminant {discr} is not a variant of {}",
                        info.enum_path
                    ))
                })?;
            present.push((variant, *bb));
        }
        let depth_of = |name: &str| -> usize {
            let mut depth = 1usize;
            let mut current = info
                .parent_of
                .iter()
                .find(|(variant, _)| variant == name)
                .and_then(|(_, parent)| parent.clone());
            while let Some(parent) = current {
                depth += 1;
                let next = parent.clone();
                current = info
                    .parent_of
                    .iter()
                    .find(|(variant, _)| variant == &next)
                    .and_then(|(_, parent)| parent.clone());
            }
            depth
        };
        // Listed arms, then every unlisted descendant of a listed class
        // that has subclasses. The descendant takes its own arm when the
        // match names it, and the otherwise target when it does not.
        // `sort_by` is stable, so equal depths keep switch order.
        let mut ordered = present.clone();
        let mut seen: Vec<String> = present.iter().map(|(name, _)| name.clone()).collect();
        for (name, _) in &present {
            let mut frontier = vec![name.clone()];
            while !frontier.is_empty() {
                let mut next_frontier = Vec::new();
                for current in &frontier {
                    for (child, parent) in &info.parent_of {
                        if parent.as_deref() != Some(current.as_str()) {
                            continue;
                        }
                        if seen.iter().any(|have| have == child) {
                            continue;
                        }
                        seen.push(child.clone());
                        ordered.push((child.clone(), default));
                        next_frontier.push(child.clone());
                    }
                }
                frontier = next_frontier;
            }
        }
        ordered.sort_by(|left, right| depth_of(&right.0).cmp(&depth_of(&left.0)));
        let universe: Vec<&str> = if info.parent_of.is_empty() {
            info.by_discr
                .iter()
                .map(|(_, name)| name.as_str())
                .collect()
        } else {
            info.parent_of
                .iter()
                .map(|(name, _)| name.as_str())
                .collect()
        };
        let covers_all = universe
            .iter()
            .all(|name| ordered.iter().any(|(have, _)| have == *name));
        let panic_default = self.switch_default_targets_panic_abort(default);
        if ordered.is_empty() {
            if panic_default {
                return Ok(());
            }
            let args = self.edge_args(mir_bb, default as usize)?;
            self.graph
                .set_goto(bb_id, self.block_id[default as usize], args);
            return Ok(());
        }
        // One covered variant and an unreachable default: the value is
        // that variant. A parent with a descendant expands `ordered`, so
        // this goto is only the lone leaf.
        if panic_default && covers_all && ordered.len() == 1 {
            let args = self.edge_args(mir_bb, ordered[0].1 as usize)?;
            self.graph
                .set_goto(bb_id, self.block_id[ordered[0].1 as usize], args);
            return Ok(());
        }
        // Omitting the last test sends every remaining value to that arm.
        // Sound only when every other variant already has a test.
        let elide_last = panic_default && covers_all && ordered.len() > 1;
        let split = if elide_last {
            ordered.len() - 1
        } else {
            ordered.len()
        };
        let tests = &ordered[..split];
        let final_arm = if elide_last {
            Some(ordered[split].clone())
        } else {
            None
        };
        let mut test_edges = Vec::with_capacity(tests.len());
        for (_, bb) in tests {
            test_edges.push(self.edge_args(mir_bb, *bb as usize)?);
        }
        let final_edges = match &final_arm {
            Some((_, bb)) => Some(self.edge_args(mir_bb, *bb as usize)?),
            None => None,
        };
        let default_edges = if final_arm.is_some() {
            None
        } else {
            Some(self.edge_args(mir_bb, default as usize)?)
        };
        let mut carry = vec![discr_var.clone()];
        let push_unique = |args: &[Variable], carry: &mut Vec<Variable>| {
            for arg in args {
                if !carry.iter().any(|have| have.id() == arg.id()) {
                    carry.push(arg.clone());
                }
            }
        };
        for edges in &test_edges {
            push_unique(edges, &mut carry);
        }
        if let Some(edges) = &final_edges {
            push_unique(edges, &mut carry);
        }
        if let Some(edges) = &default_edges {
            push_unique(edges, &mut carry);
        }
        let reorder = |fresh: &[Variable], wanted: &[Variable]| -> Vec<Variable> {
            wanted
                .iter()
                .map(|arg| {
                    let pos = carry
                        .iter()
                        .position(|have| have.id() == arg.id())
                        .expect("exception-class switch carry includes the arm edge");
                    fresh[pos].clone()
                })
                .collect()
        };
        let tests: Vec<(String, u64)> = tests.to_vec();
        let mut block = bb_id;
        let mut fresh: Option<Vec<Variable>> = None;
        for (index, (variant, arm_bb)) in tests.iter().enumerate() {
            let obj = match &fresh {
                Some(args) => args[0].clone(),
                None => discr_var.clone(),
            };
            let class_host = {
                let hints = llbc_exception_class_hints(self.llbc);
                let hint = exception_class_hint_for_paths(hints, &info.enum_path, &info.enum_path)
                    .ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: exception class `{}` has no harvested hierarchy",
                            info.enum_path
                        ))
                    })?;
                hint.classes
                    .variants
                    .iter()
                    .find(|(name, _)| name == variant)
                    .map(|(_, host)| host.clone())
                    .ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: exception class `{}` has no host for variant `{variant}`",
                            info.enum_path
                        ))
                    })?
            };
            let class_var = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let result = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(block).operations.push(SpaceOperation {
                result: Some(class_var.clone()),
                kind: crate::model::OpKind::ConstRef(class_host),
            });
            self.graph.block_mut(block).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind: crate::model::OpKind::IsInstance {
                    obj,
                    class_carrier: class_var,
                    result_ty: ValueType::Bool,
                },
            });
            let real_target = self.block_id[*arm_bb as usize];
            let real_args = match &fresh {
                Some(args) => reorder(args, &test_edges[index]),
                None => test_edges[index].clone(),
            };
            // The first test sits on the MIR switch block. A later test
            // sits on a cascade block. One arm reached from both would
            // make pass 2 rewrite only the MIR link. Route that first
            // edge through a cascade block so every predecessor agrees.
            let first_shared = index == 0
                && tests.len() > 1
                && (tests.iter().skip(1).any(|(_, other)| other == arm_bb)
                    || final_arm.as_ref().is_some_and(|(_, bb)| bb == arm_bb)
                    || (final_arm.is_none() && *arm_bb == default));
            let (true_target, true_args) = if first_shared {
                let (shim, shim_args) = self.graph.create_block_with_arg_vars(real_args.len());
                self.exception_cascade_blocks.push(shim);
                self.graph.set_goto(shim, real_target, shim_args);
                (shim, real_args)
            } else {
                (real_target, real_args)
            };
            let last = index + 1 == tests.len();
            let (false_target, false_args) = if !last {
                let (next, next_args) = self.graph.create_block_with_arg_vars(carry.len());
                self.exception_cascade_blocks.push(next);
                let false_args = match &fresh {
                    Some(args) => args.clone(),
                    None => carry.clone(),
                };
                fresh = Some(next_args);
                (next, false_args)
            } else if let Some(((_, arm), edges)) = final_arm.as_ref().zip(final_edges.as_ref()) {
                let false_args = match &fresh {
                    Some(args) => reorder(args, edges),
                    None => edges.clone(),
                };
                (self.block_id[*arm as usize], false_args)
            } else {
                let edges = default_edges.as_ref().expect("live default edge");
                let false_args = match &fresh {
                    Some(args) => reorder(args, edges),
                    None => edges.clone(),
                };
                (self.block_id[default as usize], false_args)
            };
            let next_fresh = fresh.clone();
            self.graph.set_branch(
                block,
                result,
                true_target,
                true_args,
                false_target,
                false_args,
            );
            if !last {
                block = false_target;
                fresh = next_fresh;
            }
        }
        Ok(())
    }

    /// Close a `SwitchInt` whose discriminant is a one-word niche `Option`
    /// null-test as a True/False `If` via [`FunctionGraph::set_branch`], so
    /// the bool exitswitch closes with `ExitCase::Bool` instead of
    /// `ExitCase::Const(Int)`.  Every niche Discriminant is Some=1
    /// (`bool(p)` / `ne` / `eq(is_none, false)`) at the value; `set_branch`
    /// then peels a switch-only `eq(is_none, false)` (`flowcontext.py`
    /// `FlowContext.not_` / `guessbool`) so the closed block switches on
    /// `is_none` with swapped exits (`Some` = tag 1 passed as `if_true`,
    /// then swapped).  `None` = tag 0 = null is the complementary arm.
    /// A two-variant match lowers to one explicit `(scalar, bb)` arm plus a
    /// `default` covering the complementary tag, so whichever of {0,1} is
    /// absent from `arms` is taken from `default` (the same 0/1/default
    /// triage as [`crate::front::result_exc::split_diamond_exits`]); a
    /// both-explicit shape (`arms.len() == 2`, no live default) is tolerated.
    pub(in crate::front::mir) fn lower_niche_option_switch(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        discr_var: Variable,
        arms: Vec<(majit_charon_reader::ullbc::JsonVal, u64)>,
        default: u64,
    ) -> Result<(), LowerError> {
        let mut some_bb: Option<u64> = None;
        let mut none_bb: Option<u64> = None;
        for (scalar, bb) in &arms {
            let case = scalar_to_const_value(scalar, self.llbc).ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: niche-Option SwitchInt case scalar shape not supported: {scalar}"
                ))
            })?;
            match case {
                ConstValue::Int(1) | ConstValue::UInt(1) => some_bb = Some(*bb),
                ConstValue::Int(0) | ConstValue::UInt(0) => none_bb = Some(*bb),
                other => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: niche-Option SwitchInt has non-0/1 case {other:?}"
                    )));
                }
            }
        }
        // The tag absent from `arms` is the `default` target; if both are
        // explicit there is no live default to place.
        match (some_bb, none_bb) {
            (Some(_), None) => none_bb = Some(default),
            (None, Some(_)) => some_bb = Some(default),
            (Some(_), Some(_)) => {}
            (None, None) => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: niche-Option SwitchInt lacks a 0/1 case"
                )));
            }
        }
        let some_bb = some_bb.expect("some arm resolved above");
        let none_bb = none_bb.expect("none arm resolved above");
        // Discriminant value is Some=1 (`bool(p)` / `ne` / `eq(is_none, false)`).
        let (true_bb, false_bb) = (some_bb, none_bb);
        let true_args = self.edge_args(mir_bb, true_bb as usize)?;
        let false_args = self.edge_args(mir_bb, false_bb as usize)?;
        self.graph.set_branch(
            bb_id,
            discr_var,
            self.block_id[true_bb as usize],
            true_args,
            self.block_id[false_bb as usize],
            false_args,
        );
        Ok(())
    }

    /// A write-only `index_mut` place has no loaded element
    /// (`ll_setitem_fast`). After framestate scrubs the undefined
    /// Variable, the block entry hydrates that local as `None`. Bind a
    /// fresh Variable with no element value so `mem_slot` still answers
    /// `MemSlot::Index`.
    pub(in crate::front::mir) fn bind_unvalued_index_places(&mut self) {
        let locals: Vec<usize> = self
            .index_elem_alias
            .iter()
            .filter(|(_, alias)| alias.no_element)
            .map(|(local, _)| *local)
            .collect();
        for local in locals {
            if self
                .local_var
                .get(local)
                .and_then(|slot| slot.as_ref())
                .is_some()
            {
                continue;
            }
            if local >= self.local_var.len() {
                continue;
            }
            let place = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.local_var[local] = Some(LocalValue::One(place));
        }
    }

    /// Drop `local` from not-yet-lowered block inputargs.
    ///
    /// `ll_setitem_fast` does not produce an element value, so `edge_args`
    /// must not pass one. A block that already uses the construction-time
    /// inputarg keeps it: removing the defining inputarg would leave that
    /// use undefined.
    pub(in crate::front::mir) fn drop_unvalued_index_local(&mut self, local: usize) {
        let targets: Vec<(usize, BlockId)> = self.block_id.iter_lowered().collect();
        for (mir_bb, bid) in targets {
            if mir_bb == 0 {
                continue;
            }
            let row = self.block_id.row(mir_bb);
            let (old_len, pos) = {
                let Some(live) = self.block_live_in.get(row) else {
                    continue;
                };
                if !live.contains(local) {
                    continue;
                }
                let Some(pos) = live.iter().position(|idx| idx == local) else {
                    continue;
                };
                (live.count(), pos)
            };
            let untouched = {
                let block = self.graph.block(bid);
                block.operations.is_empty()
                    && block.exits.is_empty()
                    && block.exitswitch.is_none()
                    && block.inputargs.len() == old_len
            };
            if !untouched {
                continue;
            }
            self.block_live_in[row].remove(local);
            self.block_entry_local_var[row].unset(local);
            self.graph.block_mut(bid).inputargs.remove(pos);
            for pred in &mut self.graph.blocks {
                for link in &mut pred.exits {
                    if link.target == bid && link.args.len() == old_len {
                        link.args.remove(pos);
                    }
                }
            }
        }
    }

    pub(in crate::front::mir) fn edge_args(
        &mut self,
        from_bb: usize,
        target_bb: usize,
    ) -> Result<Vec<Variable>, LowerError> {
        self.settle_assigned_cell(from_bb)?;
        self.apply_terminator_whole_owner(from_bb);
        // A place `drop_unvalued_index_local` removed from `block_live_in`
        // is absent here. `ll_setitem_fast` has no loaded item to pass.
        let local_indices = self.target_input_locals(target_bb)?;
        let mut converted_lens: Vec<(usize, Variable)> = Vec::new();
        let mut converted_owners: Vec<(usize, Variable)> = Vec::new();
        let mut args = Vec::with_capacity(local_indices.len());
        for local_idx in local_indices.iter().copied() {
            if let Some((_, len)) = converted_lens
                .iter()
                .find(|(shadow, _)| *shadow == local_idx)
            {
                args.push(len.clone());
                continue;
            }
            if let Some((_, owner)) = converted_owners
                .iter()
                .find(|(shadow, _)| *shadow == local_idx)
            {
                args.push(owner.clone());
                continue;
            }
            let shadow = self.len_shadow.get(local_idx).copied().flatten();
            let mut_u8_one = self
                .body
                .locals
                .locals
                .get(local_idx)
                .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
                && self
                    .local_var
                    .get(local_idx)
                    .and_then(|slot| slot.as_ref())
                    .and_then(|value| value.one().ok())
                    .is_some();
            let convert_on_link = (self.local_holds_str_view(local_idx)
                || self.local_holds_list_view(local_idx)
                || mut_u8_one)
                && shadow.is_some_and(|slot| local_indices.contains(&slot));
            if convert_on_link {
                let header = self
                    .local_var
                    .get(local_idx)
                    .and_then(|slot| slot.as_ref())
                    .and_then(|value| value.one().ok())
                    .ok_or_else(|| {
                        LowerError::Unsupported("owner view joins a window".to_string())
                    })?;
                let (ptr, len) = if self.local_holds_str_view(local_idx) {
                    let (ptr, len, owner) = self.emit_str_to_window(from_bb, header.clone());
                    if let Some(slot) = self.owner_shadow.get(local_idx).copied().flatten() {
                        converted_owners.push((slot, owner));
                    }
                    (self.ensure_window_ccharp(from_bb, ptr), len)
                } else {
                    let (ptr, len) = self.emit_list_view_to_window(from_bb, header.clone())?;
                    if let Some(slot) = self.owner_shadow.get(local_idx).copied().flatten() {
                        converted_owners.push((slot, header.clone()));
                    }
                    (ptr, len)
                };
                if let Some(slot) = shadow {
                    converted_lens.push((slot, len));
                }
                self.merge_positional_aggregate_state(target_bb, local_idx);
                self.merge_string_byte_view_state(target_bb, local_idx, false);
                self.merge_list_view_state(target_bb, local_idx, false);
                args.push(ptr);
                continue;
            }
            let is_mut_u8 = self
                .body
                .locals
                .locals
                .get(local_idx)
                .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc));
            if is_mut_u8
                && shadow.is_none()
                && matches!(
                    self.local_var.get(local_idx).and_then(|slot| slot.as_ref()),
                    Some(LocalValue::Pair(_, _, _, _))
                )
            {
                let owner = self.one_word_of_mut_u8_pair(from_bb, local_idx)?;
                self.merge_positional_aggregate_state(target_bb, local_idx);
                self.merge_string_byte_view_state(target_bb, local_idx, false);
                self.merge_list_view_state(target_bb, local_idx, false);
                args.push(owner);
                continue;
            }
            let var = match self
                .local_var
                .get(local_idx)
                .and_then(|slot| slot.as_ref())
                .map(LocalValue::link_word)
            {
                Some(var) => var,
                None => {
                    if self.owner_shadow.contains(&Some(local_idx)) {
                        args.push(self.emit_gc_null(from_bb));
                        continue;
                    }
                    if self.start_shadow.contains(&Some(local_idx)) {
                        args.push(self.emit_const_uint(from_bb, 0));
                        continue;
                    }
                    if atomic_shadow_is_parent_slot(&self.atomic_shadow, local_idx)
                        || atomic_shadow_is_index_slot(&self.atomic_shadow, local_idx)
                    {
                        args.push(self.emit_atomic_parent_unbound(from_bb, local_idx));
                        continue;
                    }
                    let owner_is_str = self.len_shadow.iter().enumerate().any(|(owner, slot)| {
                        *slot == Some(local_idx)
                            && (self.local_holds_str_view(owner)
                                || self.local_ty_is_str_view(owner))
                    });
                    if owner_is_str {
                        return Err(LowerError::Unsupported(format!(
                            "STR view joins a window (bb{from_bb} → bb{target_bb} local {local_idx})"
                        )));
                    }
                    let n_locals = self.body.locals.locals.len();
                    let ty = if local_idx < n_locals {
                        tyref_to_ast_string(&self.body.locals.locals[local_idx].ty, self.llbc)
                    } else {
                        "len_shadow_or_slot".to_string()
                    };
                    return Err(LowerError::Unsupported(format!(
                        "bb{from_bb}: edge to bb{target_bb} needs live MIR local {local_idx} ({ty}), \
                         but it is uninitialised"
                    )));
                }
            };
            self.merge_positional_aggregate_state(target_bb, local_idx);
            self.merge_string_byte_view_state(
                target_bb,
                local_idx,
                self.local_holds_str_view(local_idx),
            );
            self.merge_list_view_state(target_bb, local_idx, self.local_holds_list_view(local_idx));
            let incoming =
                local_interior_merge(self.local_var.get(local_idx).and_then(|slot| slot.as_ref()));
            let trow = self.block_id.row(target_bb);
            self.block_entry_local_var[trow]
                .merge_interior(local_idx, incoming, &self.impossible_union)
                .map_err(|_| self.interior_convert_from_to_error(from_bb, local_idx))?;
            args.push(var);
        }
        Ok(args)
    }

    pub(in crate::front::mir) fn target_input_locals(
        &self,
        target_bb: usize,
    ) -> Result<Vec<usize>, LowerError> {
        if !self.block_id.is_lowered(target_bb) {
            return Err(LowerError::Schema(format!(
                "edge references unknown target bb{target_bb}"
            )));
        }
        let row = self.block_id.row(target_bb);
        if target_bb == 0 {
            let mut locals = Vec::with_capacity(self.arg_count);
            for local_idx in 1..=self.arg_count {
                locals.push(local_idx);
                locals.extend(self.len_shadow[local_idx]);
            }
            locals.extend(self.ret_len_slot_local);
            if let Some(live_set) = self.block_live_in.get(row) {
                for local_idx in live_set.iter() {
                    if !locals.contains(&local_idx) {
                        return Err(LowerError::Unsupported(format!(
                            "edge to startblock bb0 requires non-argument MIR local {local_idx}"
                        )));
                    }
                }
            }
            return Ok(locals);
        }
        Ok(self
            .block_live_in
            .get(row)
            .map(|live_set| live_set.iter().collect())
            .unwrap_or_default())
    }

    /// GC null for a window-owner join where this predecessor has none
    /// (`push_niche_null` / `ConstRefNull`).
    pub(in crate::front::mir) fn emit_gc_null(&mut self, mir_bb: usize) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let null = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(null.clone()),
            kind: OpKind::ConstRefNull,
        });
        null
    }

    /// Integer zero for an unbound atomic parent whose root is not a GC
    /// reference. Same `ConstInt(0)` the Relaxed `raw_load` fallback emits
    /// as its offset.
    pub(in crate::front::mir) fn emit_int_zero(&mut self, mir_bb: usize) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let zero = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        zero
    }

    fn emit_atomic_parent_unbound(&mut self, from_bb: usize, slot: usize) -> Variable {
        let result = if self.atomic_parent_slot_root_is_gc_ref(slot) {
            self.emit_gc_null(from_bb)
        } else {
            self.emit_int_zero(from_bb)
        };
        self.atomic_unbound_defaults.push(result.clone());
        result
    }

    /// `registered_gc_ptr_class_root_with`: a `RawPtr` / `Ref` whose pointee
    /// is a registered GC struct. A raw address stays off this arm.
    fn atomic_parent_slot_root_is_gc_ref(&self, slot: usize) -> bool {
        let Some(ty) = atomic_shadow_slot_ty(&self.atomic_class, &self.atomic_shadow, slot) else {
            return false;
        };
        registered_gc_ptr_class_root_with(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )
        .is_some()
    }

    /// `objectmodel.keepalive_until_here` as the host call the annotator
    /// accepts (`robjmodel_keepalive_until_here`). `normalize_unary_op_name`
    /// rejects a unary op named `keepalive`.
    pub(in crate::front::mir) fn emit_keepalive(
        &mut self,
        mir_bb: usize,
        owner: Variable,
    ) -> Variable {
        self.emit_path_call(
            mir_bb,
            KEEPALIVE_UNTIL_HERE_PATH,
            vec![owner],
            ValueType::Void,
        )
    }

    /// Keep each STR/list owner that this call converted to a raw window
    /// pointer (`rffi.py` `get_raw_address_of_string`; callers
    /// `keepalive_until_here` across the use of that pointer).
    pub(in crate::front::mir) fn emit_converted_window_owner_keepalives(
        &mut self,
        mir_bb: usize,
        owners: impl IntoIterator<Item = Variable>,
    ) {
        for owner in owners {
            self.emit_keepalive(mir_bb, owner);
        }
    }

    /// Clear every atomic shadow slot of `dest`.
    pub(in crate::front::mir) fn clear_atomic_slots(&mut self, dest: usize) {
        let Some(shadow) = self.atomic_shadow.get(dest).cloned() else {
            return;
        };
        if let Some(slot) = shadow.parent {
            self.local_var[slot] = None;
        }
        for slot in shadow.indexes {
            self.local_var[slot] = None;
        }
    }

    /// Copy every atomic shadow slot of `src` onto `dest`, in path order
    /// (`rptr.py InteriorPtrRepr`; `rptr.py rtype_getattr` copies `ptr`
    /// and the existing indexes).
    pub(in crate::front::mir) fn copy_atomic_slots(&mut self, src: usize, dest: usize) {
        let Some(src_shadow) = self.atomic_shadow.get(src).cloned() else {
            return;
        };
        let Some(dest_shadow) = self.atomic_shadow.get(dest).cloned() else {
            return;
        };
        if let Some(dest_parent) = dest_shadow.parent {
            self.local_var[dest_parent] = src_shadow
                .parent
                .and_then(|slot| self.local_var.get(slot).cloned().flatten());
        }
        for (dest_slot, src_slot) in dest_shadow.indexes.iter().zip(src_shadow.indexes.iter()) {
            self.local_var[*dest_slot] = self.local_var.get(*src_slot).cloned().flatten();
        }
    }

    /// Bind atomic shadow slots of `dest` from the rvalue that defines it,
    /// before `build_rvalue` consumes that rvalue.
    fn bind_atomic_shadow(&mut self, dest: usize, rvalue: &Rvalue) {
        let Some(shadow) = self.atomic_shadow.get(dest) else {
            return;
        };
        if shadow.parent.is_none() && shadow.indexes.is_empty() {
            return;
        }
        if let Some(src) =
            whole_local_copy_source(rvalue).or_else(|| atomic_pure_reborrow_source(rvalue))
        {
            self.copy_atomic_slots(src, dest);
            return;
        }
        if let Some(place) = borrowed_place_referent(rvalue) {
            self.bind_atomic_shadow_terminal(dest, &place);
            return;
        }
        self.clear_atomic_slots(dest);
    }

    fn bind_atomic_shadow_terminal(&mut self, dest: usize, place: &Place) {
        let Some(dest_shadow) = self.atomic_shadow.get(dest).cloned() else {
            return;
        };
        if dest_shadow.parent.is_none() && dest_shadow.indexes.is_empty() {
            return;
        }
        let new_indexes = dyn_index_locals_inner_first(place);
        if let Some((s, trailing)) = split_deref_local_projections(place)
            && !trailing.is_empty()
        {
            match self.atomic_class.get(s) {
                Some(AtomicClass::Interior(_)) => {
                    if let Some(parent_slot) = dest_shadow.parent {
                        self.local_var[parent_slot] = self
                            .atomic_shadow
                            .get(s)
                            .and_then(|shadow| shadow.parent)
                            .and_then(|slot| self.local_var.get(slot).cloned().flatten());
                    }
                    let mut values = Vec::new();
                    if let Some(src_shadow) = self.atomic_shadow.get(s) {
                        for &src_slot in &src_shadow.indexes {
                            values.push(self.local_var.get(src_slot).cloned().flatten());
                        }
                    }
                    for op in new_indexes {
                        values.push(self.local_var.get(op).cloned().flatten());
                    }
                    for (slot, value) in dest_shadow.indexes.iter().zip(values) {
                        self.local_var[*slot] = value;
                    }
                    return;
                }
                Some(AtomicClass::Plain) | Some(AtomicClass::Unknown) => {
                    if let Some(parent_slot) = dest_shadow.parent {
                        self.local_var[parent_slot] =
                            match self.local_var.get(s).and_then(|value| value.as_ref()) {
                                Some(LocalValue::One(parent) | LocalValue::Impossible(parent)) => {
                                    Some(LocalValue::One(parent.clone()))
                                }
                                _ => None,
                            };
                    }
                    for (slot, op) in dest_shadow.indexes.iter().zip(new_indexes) {
                        self.local_var[*slot] = self.local_var.get(op).cloned().flatten();
                    }
                    return;
                }
                _ => {
                    self.clear_atomic_slots(dest);
                    return;
                }
            }
        }
        for (slot, op) in dest_shadow.indexes.iter().zip(new_indexes) {
            self.local_var[*slot] = self.local_var.get(op).cloned().flatten();
        }
    }

    /// True when `owner` is `emit_gc_null`'s `ConstRefNull`, or a
    /// `FrameState.copy` of one (`input_copied_from`).
    fn owner_is_gc_null(&self, owner: &Variable) -> bool {
        let mut id = owner.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            let produced = self.graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(op.kind, OpKind::ConstRefNull)
                        && op.result.as_ref().is_some_and(|r| r.id() == id)
                })
            });
            if produced {
                return true;
            }
            if !seen.insert(id) || seen.len() > 64 {
                return false;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return false,
            }
        }
    }

    /// True when `var` is a Variable [`Self::emit_atomic_parent_unbound`]
    /// produced, or a `FrameState.copy` of one (`input_copied_from`).
    pub(in crate::front::mir) fn is_atomic_unbound_default(&self, var: &Variable) -> bool {
        let mut id = var.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if self
                .atomic_unbound_defaults
                .iter()
                .any(|default| default.id() == id)
            {
                return true;
            }
            if !seen.insert(id) || seen.len() > 64 {
                return false;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return false,
            }
        }
    }

    /// `StorageDead` of a window local: keepalive the GC owner, then drop it.
    pub(in crate::front::mir) fn emit_window_owner_keepalive(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) {
        let Some(owner) = self.window_owner_of_local(local) else {
            return;
        };
        // A defined null is an empty GC root (`liveness.py` keeps Registers).
        if !self.owner_is_gc_null(&owner) {
            self.emit_keepalive(mir_bb, owner);
        }
        if let Some(LocalValue::Pair(_, _, slot, _)) =
            self.local_var.get_mut(local).and_then(Option::as_mut)
        {
            *slot = None;
        }
        if let Some(owner_slot) = self.owner_shadow.get(local).copied().flatten() {
            self.local_var[owner_slot] = None;
        }
    }

    pub(in crate::front::mir) fn merge_positional_aggregate_state(
        &mut self,
        target_bb: usize,
        local_idx: usize,
    ) {
        if !self.block_id.is_lowered(target_bb) {
            return;
        }
        let row = self.block_id.row(target_bb);
        if self.block_positional_conflict[row].contains(local_idx) {
            return;
        }
        let incoming = self.positional_aggregate_locals.get(&local_idx).cloned();
        if !self.block_positional_seen[row].contains(local_idx) {
            self.block_positional_seen[row].insert(local_idx);
            if let Some(owner) = incoming {
                self.block_entry_positional_aggregate_locals[row].insert(local_idx, owner);
            }
            return;
        }
        let current = self.block_entry_positional_aggregate_locals[row]
            .get(&local_idx)
            .cloned();
        if current != incoming {
            self.block_positional_conflict[row].insert(local_idx);
            self.block_entry_positional_aggregate_locals[row].remove(&local_idx);
        }
    }

    pub(in crate::front::mir) fn merge_string_byte_view_state(
        &mut self,
        target_bb: usize,
        local_idx: usize,
        incoming: bool,
    ) {
        if !self.block_id.is_lowered(target_bb) {
            return;
        }
        let row = self.block_id.row(target_bb);
        if self.block_byte_view_conflict[row].contains(local_idx) {
            return;
        }
        if !self.block_byte_view_seen[row].contains(local_idx) {
            self.block_byte_view_seen[row].insert(local_idx);
            if incoming {
                self.block_entry_string_byte_view_locals[row].insert(local_idx);
            }
            return;
        }
        let current = self.block_entry_string_byte_view_locals[row].contains(local_idx);
        if current != incoming {
            self.block_byte_view_conflict[row].insert(local_idx);
            self.block_entry_string_byte_view_locals[row].remove(local_idx);
        }
    }

    pub(in crate::front::mir) fn merge_list_view_state(
        &mut self,
        target_bb: usize,
        local_idx: usize,
        incoming: bool,
    ) {
        if !self.block_id.is_lowered(target_bb) {
            return;
        }
        let row = self.block_id.row(target_bb);
        if self.block_list_view_conflict[row].contains(local_idx) {
            return;
        }
        if !self.block_list_view_seen[row].contains(local_idx) {
            self.block_list_view_seen[row].insert(local_idx);
            if incoming {
                self.block_entry_list_view_locals[row].insert(local_idx);
            }
            return;
        }
        let current = self.block_entry_list_view_locals[row].contains(local_idx);
        if current != incoming {
            self.block_list_view_conflict[row].insert(local_idx);
            self.block_entry_list_view_locals[row].remove(local_idx);
        }
    }
}

/// `Some` payload of an `Option` place, including Charon's
/// `Field[null, 0]` on an Option-typed local without a `Downcast`.
pub(in crate::front::mir) fn option_payload_src_local(place: &Place, llbc: &Llbc) -> Option<usize> {
    if let Some(local) = option_some_payload_local(place) {
        return Some(local);
    }
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let field = elem.field_payload()?.as_array()?;
    if field.len() != 2 || !field[0].is_null() || field[1].as_u64() != Some(0) {
        return None;
    }
    if !crate::front::result_exc::tyref_is_option(&inner.ty, llbc) {
        return None;
    }
    match inner.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => peel_option_base(inner, true),
    }
}

/// `Some` payload of an `Option` place: field 0 of variant Some.
///
/// Charon spells that as `Field[1, 0]` on the Option, or `Downcast(1)`
/// then `Field[null, 0]` (`if let Some(p) = opt`). A leading Deref
/// covers `&Option`. Variant None (`Field[0, 0]`) is rejected.
pub(in crate::front::mir) fn option_some_payload_local(place: &Place) -> Option<usize> {
    match option_some_payload_base_place(place)?.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => None,
    }
}

/// [`option_some_payload_local`]'s base place: the `Option` place under the
/// `Some` payload projection, with `Deref` and `Downcast(1)` peeled.
pub(in crate::front::mir) fn option_some_payload_base_place(place: &Place) -> Option<&Place> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let field = elem.field_payload()?.as_array()?;
    if field.len() != 2 || field[1].as_u64() != Some(0) {
        return None;
    }
    if field[0].as_u64() == Some(1) {
        return peel_option_base_place(inner, true);
    }
    if field[0].is_null() {
        return peel_option_base_place(inner, false);
    }
    None
}

/// Base `Option` place beneath a `Some` payload projection (`Field[1, 0]`,
/// `Downcast(1)` then `Field[null, 0]`, or `Field[null, 0]` directly on an
/// `Option` place), peeling through `Deref` and `Downcast(1)`.
fn option_some_payload_base<'a>(place: &'a Place, llbc: &Llbc) -> Option<&'a Place> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let field = elem.field_payload()?.as_array()?;
    if field.len() != 2 || field[1].as_u64() != Some(0) {
        return None;
    }
    if field[0].as_u64() == Some(0) {
        return None;
    }
    if field[0].as_u64() == Some(1) {
        return peel_option_base_place(inner, true);
    }
    if field[0].is_null() {
        let bare_option = crate::front::result_exc::tyref_is_option(&inner.ty, llbc);
        return peel_option_base_place(inner, bare_option);
    }
    None
}

fn peel_option_base(place: &Place, saw_some: bool) -> Option<usize> {
    match peel_option_base_place(place, saw_some)?.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => None,
    }
}

fn peel_option_base_place(place: &Place, mut saw_some: bool) -> Option<&Place> {
    let mut cur = place;
    for _ in 0..8 {
        match &cur.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                cur = inner;
            }
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if v.get("Downcast").and_then(serde_json::Value::as_u64) == Some(1) =>
            {
                saw_some = true;
                cur = inner;
            }
            _ => return saw_some.then_some(cur),
        }
    }
    None
}

/// `*p` of a whole local `p`.
pub(in crate::front::mir) fn deref_of_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &place.kind else {
        return None;
    };
    if atom != "Deref" {
        return None;
    }
    match &inner.kind {
        PlaceKind::Local(i) => Some(*i as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
