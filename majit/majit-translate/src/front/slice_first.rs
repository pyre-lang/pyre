//! `<[T]>::first(slice)` and checked `get(start..)` → `Option` diamonds.
//!
//! ## Positioning
//!
//! `core::slice::<Impl>::first` is a foreign leaf whose body is Opaque in the
//! LLBC (Charon cannot extract `core`), so the caller emits a residual `first`
//! call — an unregistered callee the rtyper census Skips.  Its `Self` is the
//! primitive slice `[T]` (not an ADT), so `lower_call` keeps the raw
//! `FunctionPath` segments `["core","slice","<Impl>","first"]`,
//! receiver in `args[0]`.  The condition is
//! not an operand — `first` returns `Some(&slice[0])` iff `slice` is non-empty,
//! so this pass *synthesizes* the guard `len(slice) > 0`:
//!
//! ```text
//!     opt = first(slice)                 // residual `first` call
//! becomes
//!     if len(slice) > 0 { opt = Some(&slice[0]) } else { opt = None }
//! ```
//!
//! The branch is mandatory — the element read must not run when `slice` is
//! empty (`slice[0]` would be an out-of-bounds read), so a single-block
//! always-read encoding is unsound.  This is exactly why an *inline* fold (the
//! `emit_tagged_pair_aggregate` path, which writes `__pos_0` unconditionally in
//! the call's own block before the consumer's discriminant switch) cannot
//! express `first`; a post-pass that splits block A into a guarded Some/None
//! diamond can.
//!
//! The same control-flow skeleton handles the RangeFrom `get(start..)` form
//! retained by the #346 slice-range port: its successful arm emits the
//! ordinary RPython `getslice(start, None)` marker and its guard is
//! `start <= len(slice)`.  Scalar `get(i)` belongs to the dedicated
//! [`crate::front::slice_get`] pass from origin/main.
//!
//! ## Payload representation
//!
//! `first` returns `Option<&T>`, but the `Some` payload is materialised by
//! `OpKind::ArrayRead` (element 0), which yields the element VALUE, not a
//! pointer-to-slot.  RPython's list model likewise returns the item value from
//! `getitem`; no surviving consumer dereferences a Rust slot pointer.  This is
//! true for both GC-reference items and scalar items (`u8`, `i64`, …), and the
//! site's `payload_ty` keeps their register bank exact.  The receiver is a
//! `SomeList`-modelled slice, so `__len` and the element read repr-dispatch to
//! `arraylen_gc` / `getarrayitem` on the underlying length-prefixed GcArray.
//!
//! ## The rewrite (`rewire_one_slice_first_site`)
//!
//! Block A holds the residual `first` call producing `opt`.  Because
//! A reference-payload `Option<&PyObjectRef>` may append a trailing
//! `__cast_instance_intrinsic` after the call, so the call is not A's last op; a
//! scalar-payload `Option<u8>` has no such cast.  The block-A skeleton accepts
//! both shapes and absorbs the optional cast, exactly as
//! [`crate::front::option_variant::emit_narrow`] does.  The rewrite:
//! 1. drops the `first` call (+ absorbed cast) and closes A with a
//!    `bool(len(slice) > 0)` branch to two fresh arms;
//! 2. the `then_bb` arm reads `slice[0]` and wraps it in `Some`; a one-word
//!    reference niche forwards the typed payload directly, while value
//!    payloads build `__discriminant = 1` / `__pos_0 = elem`;
//! 3. the `else_bb` arm emits a typed null for that niche, or an aggregate
//!    `None` (`__discriminant = 0`) for value payloads;
//! 4. both arms re-apply the absorbed narrowing and forward to B, reproducing
//!    A's original exit args with the `opt` slot sourced from the arm's
//!    `Some`/`None` value and every other live value threaded through.
//!
//! It is **fail-safe**: any structural mismatch returns `Err`, the caller
//! leaves the residual call untouched, and the unregistered `first` callee
//! keeps the rtyper census Skip (no regression vs the legacy walker).

use crate::flowspace::model::Variable;
use crate::front::option_variant::{
    close_goto_mixed, emit_narrow, emit_option_variant, map_source, reproduce_exit_args,
};
use crate::model::{CallTarget, FunctionGraph, LinkArg, OpKind, SpaceOperation, ValueType};

/// A recognized `<[T]>::first(slice)` call site captured during body lowering
/// (`front::mir` `recognize_slice_first_site`).  The owner strings are resolved
/// at the recording site where the destination `Option<&T>` type is in hand;
/// the post-pass only needs them to spell the `Some`/`None` aggregates.
#[derive(Clone)]
pub(crate) struct SliceFirstSite {
    /// The `first` call result (the `Option<&T>` value) — locates block A.  The
    /// slice operand is read from that located call's `args[0]`.
    pub result_var: Variable,
    /// The access performed in the successful arm.  `RangeFrom` retains both
    /// the transparent range shell (for its exclusive-consumer proof/removal)
    /// and its scalar start bound (for the RPython `getslice(start, None)`).
    pub access: SliceAccess,
    /// The `Option` enum root `name_path` (per-instantiation, suffixed) — the
    /// ctor owner for the `Some`/`None` aggregates.
    pub option_owner: String,
    /// The `Option::Some` variant `name_path` — the `__pos_0` payload field
    /// owner (matching the variant-qualified `resolve_adt_field` read owner).
    pub some_owner: String,
    /// The `Option`'s payload `&T` projected to a [`ValueType`] — the
    /// `Some::__pos_0` field kind (`Ref(None)` for `Option<&PyObjectRef>`).
    pub payload_ty: ValueType,
    /// True when the result is the one-word nullable-reference Option niche.
    /// RPython represents that as the payload instance with
    /// `can_be_None=True`, without an Option aggregate.
    pub niche: bool,
    /// Repr projection of this receiver's niche null; see `FunctionGraph::push_niche_null`.
    pub niche_null_cast: Option<(String, ValueType)>,
    /// Int-bank null of a Vec-header / raw-address niche (`option_niche_int_null`).
    pub int_null: Option<crate::model::NicheIntNull>,
    /// Concrete payload class retained on both the successful pointer and
    /// the null arm of a niche result.
    pub payload_narrow_root: Option<String>,
    /// Concrete ARRAY identity for the element read, or `None` only for a
    /// proven thin-pointer element.  Threaded the same way
    /// [`crate::front::slice_get::SliceGetSite::array_type_id`] is.
    pub array_type_id: Option<String>,
    /// Object gcarray identity when the receiver is an object-pointer slice
    /// (`*mut PyObject`). `None` for `[u8]`, `[i64]`, `[f64]`, `[str]` and
    /// every other element. Distinct from [`Self::array_type_id`]: that one
    /// stays the element read's identity.
    pub object_array_type_id: Option<String>,
    /// True when the receiver is a `String|str|Wtf8::as_bytes` view.  That
    /// base is a `StringRepr`, not a GC array, so the successful arm must
    /// emit `__string_byte_getitem` rather than `ArrayRead`.
    pub string_byte_view: bool,
    /// Item descr of a pair receiver's `CArrayPtr` data word (`rffi.py`).
    /// `None` when the receiver is a list or the item is not a primitive.
    pub raw_item: Option<crate::model::RawWordDescr>,
    /// Instance STRUCT of the built `Some`, when the dest TyRef is concrete.
    pub some_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the built `None`.
    pub none_vsid: Option<majit_ir::descr::StructId>,
}

#[derive(Clone, Debug)]
pub(crate) enum SliceAccess {
    First,
    /// `<[T]>::last(slice)` — `Some(&slice[len-1])` when non-empty.
    Last,
    RangeFrom {
        range: Variable,
        start: Variable,
    },
}

/// Rewrite every recorded `<[T]>::first` call site into the length-checked
/// `Option` diamond.  Fail-safe: a site whose block does not fit the
/// residual-call shape is left untouched (Skip), so a mismatch never regresses
/// a graph the legacy walker already handled.  Returns the number of sites
/// rewritten.
pub(crate) fn rewire_slice_first_call_sites(
    graph: &mut FunctionGraph,
    sites: &[SliceFirstSite],
) -> usize {
    let mut rewritten = 0;
    for site in sites {
        match rewire_one_slice_first_site(graph, site) {
            Ok(()) => rewritten += 1,
            Err(_decline) => {
                // Leave the residual `first` call; the unregistered callee
                // keeps the rtyper census Skip for this graph.
            }
        }
    }
    rewritten
}

fn rewire_one_slice_first_site(
    graph: &mut FunctionGraph,
    site: &SliceFirstSite,
) -> Result<(), String> {
    let name = graph.name.clone();
    // Block A: the `first` residual call producing `result_var`.
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: slice::first result var has no producer block"))?;

    // Locate the `first` call op by its result (not assuming it is the block
    // tail — the trailing `__cast_instance_intrinsic` may follow, see below).
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: slice::first call op not found in block {a}"))?;
    let ops_len = graph.blocks[a].operations.len();

    // `Option<&PyObjectRef>` gains a trailing `__cast_instance_intrinsic` narrowing
    // op (`result_narrow_root`) whose output is what the block forwards on.
    // Absorb that optional cast: `flow_result` is the value B consumes,
    // `narrow_root` re-applies the narrowing per arm, `remove_upto` bounds the
    // ops to drop.  Any other trailing shape declines (fail-safe).
    let (flow_result, narrow_root, remove_upto) = if ci + 1 == ops_len {
        (site.result_var.clone(), None, ci)
    } else if ci + 2 == ops_len {
        let cast = &graph.blocks[a].operations[ci + 1];
        match cast.result.as_ref() {
            Some(narrowed)
                if let Some(root) =
                    crate::model::cast_instance_of(&cast.kind, &site.result_var) =>
            {
                (narrowed.clone(), Some(root.to_string()), ci + 1)
            }
            _ => {
                return Err(format!(
                    "{name}: slice::first call is not the last op of block {a}"
                ));
            }
        }
    } else {
        return Err(format!(
            "{name}: slice::first call is not the last op of block {a}"
        ));
    };

    // Capture the slice receiver and validate the recorded access operand.
    // A pair receiver is two arguments, `first(data, len)`
    // (`callparse.py` `getrinputs`): its bound is the length word.
    let (slice, recv_len) = match (&graph.blocks[a].operations[ci].kind, &site.access) {
        (OpKind::Call { args, .. }, SliceAccess::First | SliceAccess::Last) if args.len() == 1 => {
            (args[0].clone().into_variable(), None)
        }
        (OpKind::Call { args, .. }, SliceAccess::First | SliceAccess::Last) if args.len() == 2 => (
            args[0].clone().into_variable(),
            Some(args[1].clone().into_variable()),
        ),
        (OpKind::Call { args, .. }, SliceAccess::RangeFrom { range, .. })
            if args.len() == 2 && args[1] == *range =>
        {
            (args[0].clone().into_variable(), None)
        }
        other => {
            return Err(format!(
                "{name}: slice first/get producer does not match its recorded operands: {other:?}"
            ));
        }
    };
    if let SliceAccess::RangeFrom { range, .. } = &site.access
        && !crate::front::slice_index::range_feeds_only_index(graph, range, &site.result_var, false)
    {
        return Err(format!(
            "{name}: RangeFrom value has a non-get consumer — declining"
        ));
    }
    // `rlist.py ll_listslice_*` takes a GC list (`Ref`). An Int-banked
    // receiver is a Vec header or a scalar fat pointer; minting the helper
    // would `arraylen_gc` the header. Keep the ordinary residual `get`.
    if matches!(&site.access, SliceAccess::RangeFrom { .. })
        && crate::front::slice_index::receiver_is_int_banked(graph, &slice)
    {
        return Err(format!(
            "{name}: slice receiver is int-banked — declining getslice rewrite"
        ));
    }

    // A's single exit → B (the continuation consuming the Option).  Must be a
    // plain goto — `lower_call` closes with exactly this shape.
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!(
            "{name}: slice::first call block {a} does not have a single exit"
        ));
    };
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: slice::first call block {a} exit is not a plain goto"
        ));
    }
    // The data word of a pair receiver is an address: an item is read at its
    // own descr, and `Some` holds the value. A niche `Some` holds the item
    // address instead, so that call stays residual.
    if recv_len.is_some() && (site.raw_item.is_none() || site.niche) {
        return Err(format!("{name}: pair receiver has no raw item read"));
    }
    let saved_exit = exit.clone();
    let b_target = saved_exit.target;

    // `carried` = the distinct live Values A forwards to B other than the
    // Option itself (`flow_result`); each must be threaded through the diamond
    // arms to reach B (a fresh block cannot see A-scope Variables directly).
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != flow_result
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }

    // All structural validation passed; mutate the graph.

    // `then_bb` (`Some`) carries `carried` plus `slice` (the base for the
    // element read); `else_bb` (`None`) carries only `carried`.  The
    // source-var lists double as the branch link args.
    let mut then_sources = carried.clone();
    if !then_sources.contains(&slice) {
        then_sources.push(slice.clone());
    }
    // `last` indexes with `len - 1` in the `Some` arm.
    if matches!(site.access, SliceAccess::Last)
        && let Some(len) = &recv_len
        && !then_sources.contains(len)
    {
        then_sources.push(len.clone());
    }
    let success_operand = match &site.access {
        SliceAccess::First | SliceAccess::Last => None,
        SliceAccess::RangeFrom { start, .. } => Some(start),
    };
    if let Some(operand) = success_operand
        && !then_sources.contains(operand)
    {
        then_sources.push(operand.clone());
    }
    let (then_bb, then_inputs) = graph.create_block_with_arg_vars(then_sources.len());
    let (else_bb, else_inputs) = graph.create_block_with_arg_vars(carried.len());

    // `then_bb`: item = slice[0] or slice[start..]; opt = Some(item).
    let slice_in_then = map_source(&then_sources, &then_inputs, &slice)
        .ok_or_else(|| format!("{name}: slice not threaded into Some arm"))?;
    let elem = match &site.access {
        SliceAccess::First | SliceAccess::Last => {
            let item_index = graph.alloc_value_var();
            if matches!(site.access, SliceAccess::Last) {
                let len = match &recv_len {
                    Some(len) => map_source(&then_sources, &then_inputs, len)
                        .ok_or_else(|| format!("{name}: length not threaded into Some arm"))?,
                    None => crate::front::option_variant::emit_slice_len_op(
                        graph,
                        then_bb,
                        slice_in_then.clone(),
                        site.object_array_type_id.as_deref(),
                        site.string_byte_view,
                    ),
                };
                let one = graph.alloc_value_var();
                graph.block_mut(then_bb).operations.push(SpaceOperation {
                    result: Some(one.clone()),
                    kind: OpKind::ConstInt(1),
                });
                graph.block_mut(then_bb).operations.push(SpaceOperation {
                    result: Some(item_index.clone()),
                    kind: OpKind::BinOp {
                        op: "sub".to_string(),
                        lhs: len,
                        rhs: one,
                        result_ty: ValueType::Int,
                    },
                });
            } else {
                graph.block_mut(then_bb).operations.push(SpaceOperation {
                    result: Some(item_index.clone()),
                    kind: OpKind::ConstInt(0),
                });
            }
            if recv_len.is_some()
                && let Some(raw) = &site.raw_item
            {
                crate::front::slice_get::emit_raw_item_load(
                    graph,
                    then_bb,
                    slice_in_then,
                    item_index,
                    raw,
                )
            } else {
                let elem = graph.alloc_value_var();
                let kind = if site.string_byte_view {
                    // `as_bytes()` aliases the slice to the `StringRepr`; a
                    // generic ArrayRead would address the string object as a
                    // GC array.  The scalar-index path emits this marker so
                    // the adapter can build `ord(s[i])`.
                    OpKind::Call {
                        target: CallTarget::FunctionPath {
                            segments: vec!["__string_byte_getitem".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![slice_in_then, item_index]),
                        result_ty: ValueType::Int,
                    }
                } else {
                    OpKind::ArrayRead {
                        base: slice_in_then,
                        // The element read and the `Some::__pos_0` field write
                        // consume the same value, so their register banks match.
                        item_ty: site.payload_ty.clone(),
                        index: item_index,
                        array_type_id: site.array_type_id.clone(),
                        array: None,
                        nolength: crate::front::typestr::nolength_from_array_type_id(
                            site.array_type_id.as_deref(),
                        ),
                        gckind: crate::front::typestr::gckind_from_array_type_id(
                            site.array_type_id.as_deref(),
                        ),
                        pure: false,
                        taken_by_address: false,
                    }
                };
                graph.block_mut(then_bb).operations.push(SpaceOperation {
                    result: Some(elem.clone()),
                    kind,
                });
                elem
            }
        }
        SliceAccess::RangeFrom { start, .. } => {
            let start_in_then = map_source(&then_sources, &then_inputs, start)
                .ok_or_else(|| format!("{name}: RangeFrom start not threaded into Some arm"))?;
            let subslice = graph.alloc_value_var();
            // List getslice of `Vec<u8>` / `&mut [u8]` into a niche
            // `Option<&[u8]>` is a window borrow, not `ll_join_chars`.
            // A `string_byte_view` receiver is already W1 STR; identity
            // getslice. Owner → window never copies.
            // Stamp the array identity as a second path segment when the
            // sibling-array scan cannot recover it (`getslice_marker_segments`).
            // An unsuffixed marker that never meets the rtyper stays a
            // residual whose host never binds `__getslice_rangefrom`.
            let (item_ty, array_id) = if let Some(id) = site.array_type_id.as_deref() {
                let (item_ty, array_id) =
                    crate::front::slice_index::identity_from_array_type_id(id)
                        .unwrap_or_else(|| (site.payload_ty.clone(), Some(id.to_string())));
                (item_ty, array_id)
            } else if let Some(id) = site.object_array_type_id.as_deref() {
                (ValueType::Ref(None), Some(id.to_string()))
            } else {
                (site.payload_ty.clone(), None)
            };
            let segments = crate::front::slice_index::getslice_marker_segments_with_fallback(
                graph,
                &slice_in_then,
                "__getslice_rangefrom",
                Some((item_ty, array_id)),
            );
            graph.block_mut(then_bb).operations.push(SpaceOperation {
                result: Some(subslice.clone()),
                kind: OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments,
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice_in_then, start_in_then]),
                    result_ty: site.payload_ty.clone(),
                },
            });
            subslice
        }
    };
    let then_result = if site.niche {
        emit_narrow(graph, then_bb, elem, &site.payload_narrow_root)
    } else {
        let some_var = emit_option_variant(
            graph,
            then_bb,
            &site.option_owner,
            1,
            Some((&site.some_owner, elem, site.payload_ty.clone())),
            site.some_vsid,
        );
        emit_narrow(graph, then_bb, some_var, &narrow_root)
    };
    let then_link_args = reproduce_exit_args(
        &saved_exit,
        &flow_result,
        &then_result,
        &then_sources,
        &then_inputs,
        &name,
    )?;
    close_goto_mixed(graph, then_bb, b_target, then_link_args);

    // `else_bb`: opt = None.
    let else_result = if site.niche {
        let null = if let Some(int_null) = site.int_null.as_ref() {
            int_null.push(graph, else_bb)
        } else {
            graph.push_niche_null(else_bb, site.niche_null_cast.as_ref())
        };
        emit_narrow(graph, else_bb, null, &site.payload_narrow_root)
    } else {
        let none_var =
            emit_option_variant(graph, else_bb, &site.option_owner, 0, None, site.none_vsid);
        emit_narrow(graph, else_bb, none_var, &narrow_root)
    };
    let else_link_args = reproduce_exit_args(
        &saved_exit,
        &flow_result,
        &else_result,
        &carried,
        &else_inputs,
        &name,
    )?;
    close_goto_mixed(graph, else_bb, b_target, else_link_args);

    // A: drop the residual `first` call (+ absorbed cast), synthesize the guard
    // `len(slice) > 0`, branch on it.  `__len` on the `SomeList`-modelled slice
    // routes through the rtyper `len` op → `AbstractBaseListRepr.rtype_len` →
    // `arraylen_gc`; the `gt` of two `Int` operands lowers to `int_gt`.
    // `set_branch` appends the idempotent `bool(cond)` hop and installs the
    // Bool(false)/Bool(true) arm links, so the true (non-empty) arm is `then_bb`.
    let a_id = graph.blocks[a].id;
    for _ in ci..=remove_upto {
        graph.blocks[a].operations.remove(ci);
    }
    let len = recv_len.unwrap_or_else(|| {
        crate::front::option_variant::emit_slice_len_op(
            graph,
            a_id,
            slice.clone(),
            site.object_array_type_id.as_deref(),
            site.string_byte_view,
        )
    });
    let cond = graph.alloc_value_var();
    if let SliceAccess::RangeFrom { start: index, .. } = &site.access {
        // A RangeFrom start is `usize`.  Compare it with an unsigned view of
        // the RPython list length; `start == len` is the valid empty suffix.
        let len_u = graph.alloc_value_var();
        graph.block_mut(a_id).operations.push(SpaceOperation {
            result: Some(len_u.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![
                        "rpython".to_string(),
                        "rlib".to_string(),
                        "rarithmetic".to_string(),
                        "r_uint".to_string(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![len]),
                result_ty: ValueType::Unsigned,
            },
        });
        graph.block_mut(a_id).operations.push(SpaceOperation {
            result: Some(cond.clone()),
            kind: OpKind::BinOp {
                op: "le".to_string(),
                lhs: index.clone(),
                rhs: len_u,
                result_ty: ValueType::Int,
            },
        });
    } else {
        let zero = graph.alloc_value_var();
        graph.block_mut(a_id).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        graph.block_mut(a_id).operations.push(SpaceOperation {
            result: Some(cond.clone()),
            kind: OpKind::BinOp {
                op: "gt".to_string(),
                lhs: len,
                rhs: zero,
                result_ty: ValueType::Int,
            },
        });
    }
    if let SliceAccess::RangeFrom { range, .. } = &site.access {
        for block in &mut graph.blocks {
            block.operations.retain(|op| {
                let is_field_write =
                    matches!(&op.kind, OpKind::FieldWrite { base, .. } if base == range);
                let is_ctor = op.result.as_ref() == Some(range)
                    && matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::SyntheticTransparentCtor { .. },
                            ..
                        }
                    );
                !(is_field_write || is_ctor)
            });
        }
    }
    graph.set_branch(a_id, cond, then_bb, then_sources, else_bb, carried);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::CallTarget;

    fn slice_first_site(result_var: Variable) -> SliceFirstSite {
        SliceFirstSite {
            result_var,
            access: SliceAccess::First,
            option_owner: "core::option::Option".into(),
            some_owner: "core::option::Option::Some".into(),
            payload_ty: ValueType::Ref(None),
            niche: false,
            niche_null_cast: None,
            int_null: None,
            payload_narrow_root: None,
            array_type_id: None,
            object_array_type_id: None,
            string_byte_view: false,
            raw_item: None,
            some_vsid: None,
            none_vsid: None,
        }
    }

    /// Build the minimal `opt = first(slice)` shape — block A = the residual
    /// call closed by a single goto to B (which consumes the Option) — and
    /// assert the rewrite drops the call, synthesizes `len(slice) > 0`, and
    /// branches to a `Some` arm (`slice[0]` → `Some`) and a `None` arm, both
    /// merging to B.
    #[test]
    fn rewrite_lifts_first_to_length_checked_option() {
        let mut g = FunctionGraph::new("test_slice_first");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "first".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();

        // B: the continuation consuming the first() result.
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);

        let rewritten = rewire_slice_first_call_sites(&mut g, &[slice_first_site(opt.clone())]);
        assert_eq!(rewritten, 1, "the slice::first site must be rewritten");

        // The residual `first` call is gone from block A.
        assert!(
            !g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("first")
            )),
            "residual first call removed from A"
        );
        // A synthesizes the length guard and a `gt` compare, then branches.
        // No object-gcarray identity: the receiver is not an object-pointer
        // slice, so the guard stays the `__len` marker.
        assert!(
            g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.first().map(String::as_str) == Some("__len")
            )),
            "A keeps the __len marker"
        );
        assert!(
            !g.blocks[a.0]
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::ArrayLen { .. })),
            "a non-object receiver does not emit arraylen_gc"
        );
        assert!(
            g.blocks[a.0]
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "gt")),
            "A compares len > 0"
        );
        assert_eq!(g.blocks[a.0].exits.len(), 2, "A branches to Some/None arms");
        let elem_reads: Vec<Option<String>> = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter_map(|op| match &op.kind {
                OpKind::ArrayRead {
                    array_type_id,
                    array: _,
                    ..
                } => Some(array_type_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(elem_reads, vec![None], "the Some arm reads slice[0]");
        let disc_writes = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter(|op| {
                matches!(&op.kind, OpKind::FieldWrite { field, .. } if field.name == "__discriminant")
            })
            .count();
        assert_eq!(disc_writes, 2, "both arms write a discriminant");
    }

    #[test]
    fn rewrite_lifts_last_to_length_checked_option() {
        let mut g = FunctionGraph::new("test_slice_last");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        assert!(g.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "sub"))
        }));
        assert!(g.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::ArrayRead { .. }))
        }));
        // Exactly one arm reads an array element (the Some payload).
        let elem_reads = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter(|op| matches!(&op.kind, OpKind::ArrayRead { .. }))
            .count();
        assert_eq!(elem_reads, 1, "the Some arm reads slice[len-1]");
        let disc_writes = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter(|op| {
                matches!(&op.kind, OpKind::FieldWrite { field, .. } if field.name == "__discriminant")
            })
            .count();
        assert_eq!(disc_writes, 2, "both arms write a discriminant");
    }

    /// `last(data, len)`: the guard and the `len - 1` index both read the
    /// length word, and no length is read through the data word.
    #[test]
    fn last_of_a_pair_receiver_uses_its_length_word() {
        let mut g = FunctionGraph::new("test_slice_last_pair");
        let a = g.startblock;
        let data = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let len = g.push_op_var(a, OpKind::ConstInt(5), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![data, len.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        site.payload_ty = ValueType::Int;
        site.array_type_id = Some("[u32]".into());
        site.raw_item = Some(crate::model::RawWordDescr {
            item_ty: ValueType::Unsigned,
            itemsize: 4,
            is_item_signed: false,
        });
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        let ops = || g.blocks.iter().flat_map(|block| &block.operations);
        assert!(
            ops().any(|op| matches!(&op.kind,
                OpKind::BinOp { op, lhs, .. } if op == "gt" && *lhs == len)),
            "guard is len > 0; graph={}",
            g.dump()
        );
        // An empty slice has no `len - 1` and no item: both are in the block
        // that only the true exit of the guard enters.
        let blocks_with = |want: fn(&OpKind) -> bool| -> Vec<usize> {
            (0..g.blocks.len())
                .filter(|&b| g.blocks[b].operations.iter().any(|op| want(&op.kind)))
                .collect()
        };
        let sub = blocks_with(|kind| matches!(kind, OpKind::BinOp { op, .. } if op == "sub"));
        let load = blocks_with(|kind| matches!(kind, OpKind::RawLoad { .. }));
        assert_eq!(sub.len(), 1, "graph={}", g.dump());
        assert_eq!(sub, load, "graph={}", g.dump());
        let entries: Vec<_> = g
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(from, block)| block.exits.iter().map(move |link| (from, link)))
            .filter(|(_, link)| link.target.0 == sub[0])
            .collect();
        assert_eq!(entries.len(), 1, "graph={}", g.dump());
        assert_eq!(entries[0].0, a.0, "graph={}", g.dump());
        assert!(
            matches!(
                entries[0].1.exitcase,
                Some(crate::model::ExitCase::Bool(true))
            ),
            "graph={}",
            g.dump()
        );
        assert!(
            !ops().any(|op| matches!(&op.kind, OpKind::ArrayLen { .. })
                || matches!(&op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.first().is_some_and(|s| s == "__len"))),
            "no length read through the data word; graph={}",
            g.dump()
        );
    }

    #[test]
    fn last_threads_array_type_id_onto_the_element_read() {
        let mut g = FunctionGraph::new("test_slice_last_id");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        site.payload_ty = ValueType::Int;
        site.array_type_id = Some("[u8]".into());
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        let ids: Vec<Option<String>> = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter_map(|op| match &op.kind {
                OpKind::ArrayRead {
                    array_type_id,
                    array: _,
                    ..
                } => Some(array_type_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec![Some("[u8]".into())]);
        // `[u8]` names the element read. The receiver is a borrowed view, not
        // the object gcarray, so both lengths — A's guard and `Last`'s
        // `len - 1` — stay the `__len` marker.
        assert_eq!(
            g.blocks
                .iter()
                .flat_map(|blk| &blk.operations)
                .filter(|op| matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.first().map(String::as_str) == Some("__len")
                ))
                .count(),
            2,
            "a [u8] receiver keeps the __len marker"
        );
        assert!(
            !g.blocks
                .iter()
                .flat_map(|blk| &blk.operations)
                .any(|op| matches!(op.kind, OpKind::ArrayLen { .. })),
            "no arraylen_gc on a [u8] view"
        );
    }

    /// An object-pointer slice is the GC array `arraylen_gc` reads.
    /// `slice_object_array_type_id` names that array; both length reads carry
    /// it with `nolength: false`.
    #[test]
    fn last_on_an_object_pointer_slice_emits_arraylen() {
        let mut g = FunctionGraph::new("test_slice_last_object");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let id = crate::front::mir::OBJECT_REF_GCARRAY_TYPE_ID;
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        site.array_type_id = Some(id.into());
        site.object_array_type_id = Some(id.into());
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        let len_ids: Vec<(Option<String>, bool)> = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter_map(|op| match &op.kind {
                OpKind::ArrayLen {
                    array_type_id,
                    array: _,
                    nolength,
                    ..
                } => Some((array_type_id.clone(), *nolength)),
                _ => None,
            })
            .collect();
        assert_eq!(
            len_ids,
            vec![(Some(id.into()), false), (Some(id.into()), false)]
        );
    }

    /// A `Vec` indexes a headerless buffer, so its length is the third word of
    /// the `Vec` value and not an ARRAY header.  `arraylen_gc` would want a
    /// `lendescr` that identity has no reason to carry, so the guard keeps the
    /// `__len` marker the rtyper answers through `ll_length`.
    #[test]
    fn last_on_a_headerless_buffer_keeps_the_len_marker() {
        let mut g = FunctionGraph::new("test_slice_last_vec");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        site.payload_ty = ValueType::Int;
        site.array_type_id = Some("Vec<u8>".into());
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        assert_eq!(
            g.blocks
                .iter()
                .flat_map(|blk| &blk.operations)
                .filter(|op| matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.first().map(String::as_str) == Some("__len")
                ))
                .count(),
            2,
            "a headerless buffer keeps the __len marker"
        );
        assert!(
            !g.blocks
                .iter()
                .flat_map(|blk| &blk.operations)
                .any(|op| matches!(op.kind, OpKind::ArrayLen { .. })),
            "no arraylen_gc on a headerless buffer"
        );
    }

    #[test]
    fn last_on_a_string_byte_view_emits_the_string_byte_marker() {
        let mut g = FunctionGraph::new("test_slice_last_bytes");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "last".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::Last;
        site.payload_ty = ValueType::Int;
        site.string_byte_view = true;
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        assert!(g.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments == &["__string_byte_getitem"]
                )
            })
        }));
        assert!(!g.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::ArrayRead { .. }))
        }));
        // The bounds guard and the `len - 1` index read the same receiver, so
        // both take `ll_strlen` and neither reads an ARRAY header.
        let strlens = g
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments == &["__strlen"]
                )
            })
            .count();
        assert_eq!(strlens, 2, "guard and index length both use __strlen");
        assert!(!g.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::ArrayLen { .. }))
        }));
    }

    /// The production shape: an `Option<&RegisteredStruct>` result appends a
    /// trailing `__cast_instance_intrinsic` narrowing op, so the call is NOT the
    /// block tail.  The rewrite absorbs the cast, fires, and re-applies the
    /// narrowing in both arms.
    #[test]
    fn rewrite_absorbs_trailing_narrow_cast() {
        let mut g = FunctionGraph::new("test_slice_first_narrow");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "first".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let narrowed = g
            .push_op_var(
                a,
                crate::model::cast_instance_call("PyObject", opt.clone()),
                true,
            )
            .unwrap();

        // B consumes the NARROWED value (what the block actually forwards).
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![narrowed.clone()]);

        // Site records the CALL result; the rewrite discovers the trailing cast.
        let rewritten = rewire_slice_first_call_sites(&mut g, &[slice_first_site(opt.clone())]);
        assert_eq!(rewritten, 1, "the slice::first site must be rewritten");

        // The residual call and the trailing cast are gone from block A.
        assert!(
            !g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("first")
            )),
            "residual first call removed from A"
        );
        // Two arms each re-emit a `__cast_instance_intrinsic` narrowing.
        let narrow_casts = g
            .blocks
            .iter()
            .flat_map(|blk| &blk.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.first().map(String::as_str) == Some(crate::runtime_names::shims::CAST_INSTANCE)
                )
            })
            .count();
        assert_eq!(narrow_casts, 2, "each diamond arm re-applies the narrowing");
    }

    /// A call block whose trailing shape is neither the bare call nor a single
    /// absorbed cast declines (fail-safe): the residual call survives untouched.
    #[test]
    fn rewrite_declines_on_unexpected_trailing_shape() {
        let mut g = FunctionGraph::new("test_slice_first_decline");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "first".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        // Two trailing ops break both the "call is last" and "single cast" shapes.
        g.push_op_var(a, OpKind::ConstInt(9), true).unwrap();
        g.push_op_var(a, OpKind::ConstInt(8), true).unwrap();
        g.set_return(a, None);

        let rewritten = rewire_slice_first_call_sites(&mut g, &[slice_first_site(opt)]);
        assert_eq!(rewritten, 0, "an unexpected trailing shape declines");
        assert!(
            g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("first")
            )),
            "residual call survives on decline"
        );
    }

    /// A GC-list / STR receiver the RangeFrom getslice rewrite can mint
    /// against. `ConstInt` dummies sit in the integer bank and are declined
    /// (`receiver_is_int_banked`).
    fn dummy_gc_receiver(
        g: &mut FunctionGraph,
        block: crate::model::BlockId,
        class_root: &str,
    ) -> Variable {
        let slice = g.alloc_value_var();
        g.push_inputarg_var(block, slice.clone());
        g.push_op_with_result_var(
            block,
            OpKind::Input {
                name: "slice".into(),
                ty: ValueType::Ref(None),
                class_root: Some(class_root.into()),
                param: None,
            },
            slice.clone(),
        );
        slice
    }

    #[test]
    fn rangefrom_niche_list_getslice_copies_into_str() {
        let mut g = FunctionGraph::new("test_slice_rangefrom_join_chars");
        let a = g.startblock;
        let slice = dummy_gc_receiver(&mut g, a, "[u8]");
        let range = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let start = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "get".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice, range.clone()]),
                    result_ty: ValueType::Str,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::RangeFrom { range, start };
        site.niche = true;
        site.payload_ty = ValueType::Int;
        site.string_byte_view = false;
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        let getslice_segments = g
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.first().map(String::as_str) == Some("__getslice_rangefrom") => {
                    Some(segments.clone())
                }
                _ => None,
            })
            .expect("successful arm still emits getslice");
        assert_eq!(
            getslice_segments.first().map(String::as_str),
            Some("__getslice_rangefrom")
        );
        assert_eq!(
            getslice_segments.get(1).map(String::as_str),
            Some("int"),
            "suffix is the u8-list item kind"
        );
    }

    #[test]
    fn rangefrom_string_byte_view_skips_join_chars() {
        let mut g = FunctionGraph::new("test_slice_rangefrom_str_identity");
        let a = g.startblock;
        let slice = dummy_gc_receiver(&mut g, a, "&[u8]");
        let range = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let start = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "get".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice, range.clone()]),
                    result_ty: ValueType::Str,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt);
        site.access = SliceAccess::RangeFrom { range, start };
        site.niche = true;
        site.payload_ty = ValueType::Str;
        site.string_byte_view = true;
        assert_eq!(rewire_slice_first_call_sites(&mut g, &[site]), 1);
        assert!(
            !g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if segments.first().map(String::as_str)
                            == Some(crate::front::join_chars::LL_JOIN_CHARS)
                    )
                })
            }),
            "a STR receiver's getslice is already STR"
        );
    }

    /// `get(start..)` on an Int-banked receiver keeps the ordinary residual.
    /// Minting `__getslice_rangefrom` would `arraylen_gc` a Vec header.
    #[test]
    fn rangefrom_get_on_int_banked_receiver_keeps_ordinary_residual() {
        let mut g = FunctionGraph::new("test_slice_first_rangefrom_int");
        let a = g.startblock;
        let slice = g.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let k = g.push_op_var(a, OpKind::ConstInt(1), true).unwrap();
        let range = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::synthetic_transparent_ctor_with_owner(
                        vec!["core".into(), "ops".into(), "range".into()],
                        "RangeFrom",
                    ),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("core::ops::range::RangeFrom".into())),
                },
                true,
            )
            .unwrap();
        g.block_mut(a).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: range.clone(),
                field: crate::model::FieldDescriptor {
                    name: "start".into(),
                    owner_root: Some("core::ops::range::RangeFrom".into()),
                    owner_id: None,
                    base_is_deref: None,
                    taken_by_address: false,
                    inline_vec: false,
                    vec_part: None,
                    owner_declared_gc: None,
                    owner_typeptr_hint: false,
                    host_index: None,
                    scalar_word: None,
                },
                value: crate::model::LinkArg::Value(k.clone()),
                ty: ValueType::Ref(None),
            },
        });
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "core".into(),
                            "slice".into(),
                            "<Impl>".into(),
                            "get".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![slice, range.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(a, b, vec![opt.clone()]);
        let mut site = slice_first_site(opt.clone());
        site.access = SliceAccess::RangeFrom { range, start: k };
        assert_eq!(
            rewire_slice_first_call_sites(&mut g, &[site]),
            0,
            "an int-banked RangeFrom get keeps the ordinary residual"
        );
        assert!(
            g.blocks[a.0].operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("get")
            )),
            "residual get call survives"
        );
        assert!(
            !g.blocks
                .iter()
                .flat_map(|blk| &blk.operations)
                .any(|op| matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.first().map(String::as_str) == Some("__getslice_rangefrom")
                )),
            "no getslice marker is planted on an int-banked receiver"
        );
    }
}
