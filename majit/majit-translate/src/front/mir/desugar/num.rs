//! Hand lowering of integer / WTF-8 numeric callees.

use super::*;

impl<'a> Lowering<'a> {
    /// Normalize Opaque `core::cmp::{min,max}` (free function or
    /// `impls::<Impl>` method) to the `FunctionPath` the adapter already
    /// turns into `simple_call(min)` / `simple_call(max)`
    /// (`rtype_builtin_min`).  Left as a `Method`, the call never meets
    /// that arm and the rich-graph spine residualizes it.
    pub(in crate::front::mir) fn try_lower_cmp_minmax(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        let [first, family, ..] = segments else {
            return Ok(false);
        };
        if first != "core" || family != "cmp" {
            return Ok(false);
        }
        let Some(leaf) = call_template_leaf(segments) else {
            return Ok(false);
        };
        if !matches!(leaf, "min" | "max") {
            return Ok(false);
        }
        let result_ty = self.value_type_of(dest_ty);
        if crate::codewriter::minmax::minmax_value_ty(&result_ty).is_none() {
            return Ok(false);
        }
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["core".into(), "cmp".into(), leaf.to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(args.iter().cloned()),
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Opaque `core::cmp::{eq,ne,lt,le,gt,ge}` on a scalar pair is the
    /// like-named flowspace `BinOp` (`nonraising_core_bridge_opname`).
    /// The string-family arm above already takes `&Wtf8` / `&str`; this
    /// one is the integer and float impls that share `impls::<Impl>`
    /// and were left residual so they would not steal that fold.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_cmp_binop(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        first_arg_ty: Option<&TyRef>,
        second_arg_ty: Option<&TyRef>,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        // A generic `PartialEq::eq` monomorphized to two scalars stays the
        // trait path `["PartialEq", "eq"]`. Same `BinOp` as `core::cmp::eq`.
        let trait_eq = segments.len() == 2 && segments[0] == "PartialEq" && segments[1] == "eq";
        let leaf = if trait_eq {
            "eq"
        } else {
            match crate::codewriter::minmax::cmp_binop_leaf(&call_segments_with_template_leaf(
                segments,
            )) {
                Some(leaf) => leaf,
                None => return Ok(false),
            }
        };
        let lhs = first_arg_ty.and_then(|ty| self.scalar_cmp_bank(ty));
        let rhs = second_arg_ty.and_then(|ty| self.scalar_cmp_bank(ty));
        // A missing bank is a const only when that operand has no type.
        // A typed str (or any non-scalar) is not an int const. Trait
        // `PartialEq` on floats stays residual (`float` IEEE vs `int_eq`).
        let typed_nonscalar =
            (first_arg_ty.is_some() && lhs.is_none()) || (second_arg_ty.is_some() && rhs.is_none());
        let trait_eq_float = trait_eq
            && (matches!(lhs, Some(ValueType::Float)) || matches!(rhs, Some(ValueType::Float)));
        let scalar_ok = !typed_nonscalar
            && !trait_eq_float
            && crate::codewriter::minmax::scalar_cmp_banks_compatible(
                lhs.as_ref(),
                rhs.as_ref(),
                leaf,
            );
        // `[u8]` / `str` equality is `BinOp("eq")` (`ll_streq`). The generic
        // `PartialEq::eq` path is what a monomorphized `Equivalent` body
        // still emits for those operands.
        let string_eq = trait_eq
            && [first_arg_ty, second_arg_ty]
                .into_iter()
                .all(|ty| ty.is_some_and(|ty| self.tyref_compares_as_string(ty)));
        if !scalar_ok && !string_eq {
            return Ok(false);
        }
        let op = if scalar_ok {
            crate::codewriter::minmax::scalar_cmp_opname(leaf, lhs.as_ref(), rhs.as_ref())
        } else {
            "eq".to_string()
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op,
                lhs: args[0].clone(),
                rhs: args[1].clone(),
                result_ty: ValueType::Int,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Signed / unsigned / float / bool bank of `ty`, peeling one
    /// reference so `&i64` compares as `Int`.  Strings and ADTs stay
    /// `None` and keep their own folds.
    pub(in crate::front::mir) fn tyref_compares_as_string(&self, ty: &TyRef) -> bool {
        let peeled = self.tyref_peel_ref_to_pointee(ty);
        let ty = peeled.as_ref().unwrap_or(ty);
        if tyref_is_string_value(ty, self.llbc) {
            return true;
        }
        false
    }

    pub(in crate::front::mir) fn scalar_cmp_bank(&self, ty: &TyRef) -> Option<ValueType> {
        // `tyref_peel_ref_to_pointee` also peels `RawPtr`, so `*mut i64`
        // would look like `i64`.  Ordered pointer compares need
        // `cast_ptr_to_int`; there is no `ptr_lt`.
        if tyref_node(ty, self.llbc)
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
            .and_then(|node| node.as_object())
            .is_some_and(|obj| obj.contains_key("RawPtr"))
        {
            return None;
        }
        let peeled = self.tyref_peel_ref_to_pointee(ty);
        let ty = peeled.as_ref().unwrap_or(ty);
        // A slice is `{data, len}`. Its data word compares by address
        // (`rptr.py` `ptr_eq`), which is not the comparison of the items.
        if tyref_node(ty, self.llbc)
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
            .and_then(|node| node.as_object())
            .is_some_and(|obj| obj.contains_key("Slice") || obj.contains_key("DynTrait"))
        {
            return None;
        }
        match self.value_type_of(ty) {
            ty @ (ValueType::Int | ValueType::Unsigned | ValueType::Float | ValueType::Bool) => {
                Some(ty)
            }
            _ => None,
        }
    }

    /// Truncate a box-wide int (`jtransform.py` `_int_to_int_cast`:
    /// `int_and` unsigned, `int_signext` signed). The planner supplies
    /// [`crate::front::checked_arith_uint::WrappingTruncation`].
    pub(in crate::front::mir) fn emit_narrow_truncation(
        &mut self,
        bb_id: crate::model::BlockId,
        value: Variable,
        truncation: crate::front::checked_arith_uint::WrappingTruncation,
        result_ty: ValueType,
    ) -> Variable {
        use crate::front::checked_arith_uint::WrappingTruncation;
        match truncation {
            WrappingTruncation::None => value,
            WrappingTruncation::Mask(bits) => {
                let mask_val = (1u64 << bits) - 1;
                let mask = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(mask.clone()),
                    kind: OpKind::ConstUInt(mask_val),
                });
                let masked = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(masked.clone()),
                    kind: OpKind::BinOp {
                        op: "and".to_string(),
                        lhs: value,
                        rhs: mask,
                        result_ty,
                    },
                });
                masked
            }
            WrappingTruncation::SignExt(nbytes) => {
                // `jtransform.py` `_int_to_int_cast`: signed narrow target is
                // `int_signext(v, nbytes)` with `nbytes = size2` in bytes.
                // The front spells the leaf the way `"and"` becomes `int_and`.
                let width = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(width.clone()),
                    kind: OpKind::ConstInt(i64::from(nbytes)),
                });
                let extended = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(extended.clone()),
                    kind: OpKind::BinOp {
                        op: "signext".to_string(),
                        lhs: value,
                        rhs: width,
                        result_ty,
                    },
                });
                extended
            }
        }
    }

    pub(in crate::front::mir) fn try_lower_wrapping_binop(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(leaf) = crate::front::mir::num_impl_method_leaf(segments) else {
            return Ok(false);
        };
        // `wrapping_div` / `wrapping_rem` are the C-truncating primitives, so
        // they are `llop.int_floordiv` / `llop.int_mod` the same way
        // `wrapping_add` is `llop.int_add`: `rewrite_op_int_floordiv` /
        // `rewrite_op_int_mod` route those two to `support.py`
        // `_ll_2_int_floordiv` / `_ll_2_int_mod`.  Those bodies call
        // `ll_int_py_div` / `ll_int_py_mod` and correct back to truncation;
        // they are not these primitives.  Left as a `Call`, the leaf is
        // Opaque in the LLBC and every division becomes a symbolic host
        // call the caller must guard for an exception it cannot raise.
        //
        // Unsigned does not follow here. The rename table that folds
        // `uint_{add,sub,mul}` back onto `int_*` — one machine op under two
        // rtyper dispatches — has no entry for `uint_floordiv` / `uint_mod`,
        // which really are different instructions, so an unsigned receiver
        // keeps the `Call` form. Width / truncation / shift-count live in
        // `wrapping_plan`.
        let [lhs, rhs] = args else {
            return Ok(false);
        };
        // Same width gate as `try_lower_checked_neg`: the operand is the
        // receiver — `wrapping_add(self, rhs)` — so read `inputs[0]`.
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(src) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        let word_bytes = crate::layout::target_word_size();
        let signed_atom = self.tyref_literal_int_atom(src);
        let unsigned_atom = self.tyref_literal_uint_atom(src);
        let atom = match (signed_atom, unsigned_atom) {
            (Some(atom), None) | (None, Some(atom)) => atom,
            _ => return Ok(false),
        };
        use crate::front::checked_arith_uint::WrappingPlan;
        let Some(WrappingPlan::Inline {
            op,
            unsigned_receiver,
            shift_count_mask,
            truncation,
        }) = crate::front::checked_arith_uint::wrapping_plan(atom, leaf, word_bytes)
        else {
            return Ok(false);
        };
        if op == "neg" {
            return Ok(false);
        }
        let bb_id = self.emit_bb(mir_bb);
        let result_ty = if unsigned_receiver {
            ValueType::Unsigned
        } else {
            ValueType::Int
        };
        let shift_rhs = if let Some(count_mask) = shift_count_mask {
            // Rust `wrapping_shl` / `wrapping_shr` mask the count with
            // `bits - 1` of the receiver (`u32` and a 4-byte usize: 31).
            let mask = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(mask.clone()),
                kind: if unsigned_receiver {
                    OpKind::ConstUInt(u64::from(count_mask))
                } else {
                    OpKind::ConstInt(i64::from(count_mask))
                },
            });
            let masked = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(masked.clone()),
                kind: OpKind::BinOp {
                    op: "and".to_string(),
                    lhs: rhs.clone(),
                    rhs: mask,
                    result_ty: result_ty.clone(),
                },
            });
            masked
        } else {
            rhs.clone()
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op: op.to_string(),
                lhs: lhs.clone(),
                rhs: shift_rhs,
                result_ty: result_ty.clone(),
            },
        });
        let res = self.emit_narrow_truncation(bb_id, res, truncation, result_ty);
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `core::ptr::null_mut::<T>()` / `null::<T>()` (and the `std::ptr`
    /// re-exports) whose result is a pointer to a Raw ADT.
    ///
    /// Upstream writes that null as `lltype.nullptr(T)` of the raw
    /// `Ptr` (`rbuiltin.py` `rtype_null_raw`, `annotator/builtin.rs`
    /// `raw_ptr_null_constant`).
    ///
    /// Raw is [`ty_is_raw_address`] / [`raw_address_owner_root`]
    /// (`gc_struct_ids`). An `_alloc_flavor_ = raw` pointee that still
    /// banks as `Ref` (Opaque host fields fail `adt_def_is_raw_storage`)
    /// uses the same `null_raw` spelling; `raw_ptr_null_constant` then
    /// annotates a nullable `SomeInstance` of that classdef
    /// (`classdesc.get_param('_alloc_flavor_')`). `raw_struct_ptr_annotation`
    /// is storage-raw only and does not accept a flavor-raw spelling.
    /// A GC pointee whose class root is registered becomes a spelled
    /// `core.ptr.null_mut` (`push_null_gc_ptr_with_spelling`); a declared
    /// flexible GcArray wrapper pointee returns `false` for
    /// [`Self::try_lower_gcarray_ptr_null`]; any other pointee returns
    /// `false` and keeps the unspelled `null_mut`.
    /// The null value `try_lower_raw_adt_ptr_null` gives a pointer of type
    /// `dest_ty`, emitted into `mir_bb`'s block. `None` when no arm claims it.
    pub(in crate::front::mir) fn raw_adt_ptr_null_value(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        path: &str,
    ) -> Option<(BlockId, Variable)> {
        // Default of a raw `*u8` is `ptr::null_mut()` (`rffi.py` `CCHARP`).
        if !is_core_ptr_null_fun_path(path)
            && !(is_core_default_path(path) && tyref_is_raw_u8_ptr(dest_ty, self.llbc))
        {
            return None;
        }
        // The accessor body collapses onto the GC block (`rlist.py` `ll_items`),
        // so its null arm stays in the same Ref bank as the block arm.
        if tyref_is_raw_u8_ptr(dest_ty, self.llbc)
            && !graph_is_items_block_base_accessor(&self.graph.name)
        {
            let bb_id = self.emit_bb(mir_bb);
            let res = emit_ccharp_nullptr(&mut self.graph, bb_id);
            return Some((bb_id, res));
        }
        // `null_mut()` dest `*mut c_void` / `type HKEY = *mut c_void` is
        // `cast_int_to_ptr(VOIDP, 0)` (`rffi.py` `VOIDP` /
        // `ann_cast_int_to_ptr` → `SomePtr(VOIDP)`). A GC `null_mut` is
        // classdef-less `SomeInstance` (`ptr_null_constant`) and cannot
        // union with the SomePtr int-handle arm (`as_hkey`).
        if tyref_is_raw_c_void_ptr(dest_ty, self.llbc) {
            let bb_id = self.emit_bb(mir_bb);
            let res = emit_voidp_nullptr(&mut self.graph, bb_id);
            return Some((bb_id, res));
        }
        // `null_mut()` dest `void **` (`rffi.py` `VOIDPP`).
        if tyref_is_raw_c_void_pp(dest_ty, self.llbc) {
            let bb_id = self.emit_bb(mir_bb);
            let res = emit_voidpp_nullptr(&mut self.graph, bb_id);
            return Some((bb_id, res));
        }
        // A GC string pointer (`*mut Utf8Str`) is `SomeString`. `null_mut`
        // annotates as a classdef-less `SomeInstance` (`ptr_null_constant`).
        // Recast onto the str-family pointee the way `option_niche_null_cast`
        // recasts Option-string None (`push_niche_null`);
        // `cast_instance_intrinsic` then carries the operand's `can_be_none`.
        // The return merge is `SomeString ∪ SomeString`, not
        // `Instance(classdef-less) ∪ String`.
        if let Some(spelling) = tyref_raw_ptr_to_str_family_spelling(dest_ty, self.llbc) {
            let pointee = spelling
                .strip_prefix("*mut ")
                .or_else(|| spelling.strip_prefix("*const "))
                .unwrap_or(spelling.as_str())
                .trim()
                .to_string();
            let recast_ty = self.value_type_of(dest_ty);
            let bb_id = self.emit_bb(mir_bb);
            let res = self
                .graph
                .push_niche_null(bb_id, Some(&(pointee, recast_ty)));
            return Some((bb_id, res));
        }
        // `null_mut()` dest GCREF (`*mut GCREFOpaque` / `header::GCREF` /
        // `llmemory.GCREF`) is `_some_erased` (`rerased.py`) /
        // `cast_instance_to_gcref` (`annlowlevel.py`). `ptr_null_constant`
        // is a non-constant classdef-less `SomeInstance`; recast onto
        // GCREF the way the Utf8Str dest recast recasts onto SomeString.
        // `cast_instance_intrinsic` then returns
        // `lltype_to_annotation(GCREF)` (`SomePtr`), not a constant
        // nullptr. Family union is `SomePtr ∪ SomePtr`, not
        // `Instance(None) ∪ SomePtr`.
        if tyref_is_gcref_spelling(dest_ty, self.llbc) {
            // `recast_instance_to_gcref` / `cast_instance_call("GCREF")`
            // stamps `ValueType::Ref(Some("GCREF"))` so a later
            // GCREF→GCREF aliases (`src_already_gcref`).
            // `tyref_to_value_type_with` keeps `GCREFOpaque` / `*mut u8`
            // as `Ref(None)`; only VOIDP and `ty_is_raw_address` are Int.
            let recast_ty = ValueType::Ref(Some("GCREF".to_string()));
            let bb_id = self.emit_bb(mir_bb);
            let res = self
                .graph
                .push_niche_null(bb_id, Some(&("GCREF".to_string(), recast_ty)));
            return Some((bb_id, res));
        }
        // `null_mut()` dest `*mut ItemsBlock` / `*mut FixedObjectArray` is
        // the object-item GcArray
        // (`rlist.py` `FixedSizeListRepr` / `ll_fixed_items`). Residual
        // `ptr_null_constant` of that root is a classdef-less Instance
        // (`getuniqueclassdef_for_struct_root` refuses ItemsBlock). Recast
        // onto the pointee the way the Utf8Str dest recast recasts onto
        // SomeString; `cast_instance_intrinsic` projects it as `SomeList`
        // (`project_cast_root`). Family union is `SomeList ∪ SomeList`,
        // not `Instance(classdef-less) ∪ List`. `rlist.py`
        // `AbstractBaseListRepr.convert_const(None)` is `null_const()` /
        // `BaseListRepr.null_const` `nullptr(self.LIST)`; `model.py`
        // `SomeList.noneify` is the list itself. Takes precedence over
        // the spelled-GC tail (`push_null_gc_ptr_with_spelling`).
        if let Some(cast) = self.object_items_list_ptr_null_cast(dest_ty) {
            let bb_id = self.emit_bb(mir_bb);
            let res = self.graph.push_niche_null(bb_id, Some(&cast));
            return Some((bb_id, res));
        }
        // A declared-Gc `{integer, [T; 0]}` wrapper whose ITEM is not a
        // scalar is `lltype.nullptr(GcArray(ITEM))`. The wrapper is not a
        // class, so a spelled `ptr_null_constant` of it is a classdef-less
        // Instance, which absorbs the live array's pointer at a join. The
        // recast takes the annotation `project_cast_root` gives this root.
        // Scalar wrappers stay on [`Self::try_lower_gcarray_ptr_null`].
        if let Some(root) = self.gcarray_wrapper_ptr_null_root(dest_ty) {
            let bb_id = self.emit_bb(mir_bb);
            let cast = (root.clone(), ValueType::Ref(Some(root)));
            let res = self.graph.push_niche_null(bb_id, Some(&cast));
            return Some((bb_id, res));
        }
        if let Some(spelling) = self.raw_adt_ptr_null_spelling(dest_ty) {
            let bb_id = self.emit_bb(mir_bb);
            let res = self
                .graph
                .push_null_raw_ptr_with_spelling(bb_id, spelling.as_deref());
            return Some((bb_id, res));
        }
        // history.py getkind: Ptr with TO._gckind == 'raw' is 'int'.
        // lltype.py nullptr of that Ptr is cast_int_to_ptr(PTRTYPE, 0)
        // (ann_cast_int_to_ptr). A leftover GC null_mut is
        // ptr_null_constant's classdef-less Instance and cannot merge
        // with the dest-typed int arm (direct_arrayitems).
        if raw_ptr_nongc_adt_is_int_bank(
            dest_ty,
            self.llbc,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        ) {
            let bb_id = self.emit_bb(mir_bb);
            // `rptr.py` `InteriorPtrRepr.lowleveltype` determines both
            // arms of the return: nullptr uses the same GC Interior TYPE
            // as the non-null array item (`lltype.py` `nullptr`).
            let ptr_ty = gcarray_item_pointer_concretetype(
                dest_ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .or_else(|| self.nongc_raw_ptr_null_lltype(dest_ty));
            let res = if let Some(ptr_ty) = ptr_ty {
                emit_typed_nullptr(&mut self.graph, bb_id, ptr_ty)
            } else {
                self.graph.push_null_raw_ptr_with_spelling(bb_id, None)
            };
            return Some((bb_id, res));
        }
        // A declared two-field `{integer, [T; 0]}` GcArray
        // (`TypedItemsBlock`) is `lltype.nullptr(GcArray(ITEM))`:
        // `try_lower_gcarray_ptr_null` emits `cast_int_to_ptr`. A spelled
        // `core.ptr.null_mut` of the wrapper class would steal that dest.
        if self.tyref_is_scalar_flexible_gcarray(dest_ty) {
            return None;
        }
        if !is_core_ptr_null_fun_path(path) {
            return None;
        }
        // A flexible GcArray wrapper pointee is left to
        // `try_lower_gcarray_ptr_null` (`lltype.nullptr(GcArray(ITEM))`).
        if self.tyref_scalar_flexible_gcarray_item(dest_ty).is_some() {
            return None;
        }
        if let Some(cast) = self.struct_item_gcarray_ptr_null_cast(dest_ty) {
            let bb_id = self.emit_bb(mir_bb);
            let res = self.graph.push_niche_null(bb_id, Some(&cast));
            return Some((bb_id, res));
        }
        let Some(root) = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves) else {
            return None;
        };
        let dest_vt = self.value_type_of(dest_ty);
        if dest_vt != ValueType::Ref(Some(root.clone())) {
            return None;
        }
        let bb_id = self.emit_bb(mir_bb);
        let res = self.graph.push_null_gc_ptr_with_spelling(
            bb_id,
            &root,
            ValueType::Ref(Some(root.clone())),
        );
        Some((bb_id, res))
    }

    pub(in crate::front::mir) fn try_lower_raw_adt_ptr_null(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !call.args.is_empty() {
            return Ok(false);
        }
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        let Some((bb_id, res)) = self.raw_adt_ptr_null_value(mir_bb, &call.dest.ty, &path) else {
            return Ok(false);
        };
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Dest-Str restore of `null_mut()` / `null()` whose dest is an rstr
    /// `STR` pointer (`*mut Utf8Str`). Residual `core::ptr::null_mut`
    /// annotates classdef-less `SomeInstance` (`ptr_null_constant`); the
    /// live STR arm is `SomeString` after dest-Str restore
    /// (`ptr_cast_marker`). Their return merge is
    /// `String ∪ Instance(classdef-less)`.
    ///
    /// RPython: `lltype.nullptr(STR)` unions as
    /// `unionof(SomeString, s_None)` → `SomeString(can_be_None=True)`
    /// (`annmodel.SomeString.noneify`, `rstr.py` nullable STR). Same
    /// dest-Str paint [`FunctionGraph::push_niche_null`] already applies
    /// to a string-value Option None (`option_niche_null_cast`).
    pub(in crate::front::mir) fn str_family_ptr_null_cast(
        &self,
        dest_ty: &TyRef,
    ) -> Option<(String, ValueType)> {
        if !tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc) {
            return None;
        }
        let root = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)?;
        is_rstr_str_layout_declaration(&root).then_some((root, ValueType::Str))
    }

    /// `core::ptr::null_mut` / `null` (and the `std::ptr` re-exports)
    /// whose dest is an rstr `STR` pointer. A GC pointee is not
    /// [`Self::try_lower_raw_adt_ptr_null`]; without dest-Str the
    /// residual stays classdef-less.
    pub(in crate::front::mir) fn try_lower_str_family_ptr_null(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !call.args.is_empty() {
            return Ok(false);
        }
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if !is_core_ptr_null_fun_path(&path) {
            return Ok(false);
        }
        let Some(cast) = self.str_family_ptr_null_cast(&call.dest.ty) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = self.graph.push_niche_null(bb_id, Some(&cast));
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Dest-list restore of `null_mut()` / `null()` whose dest is a raw
    /// pointer to the object-items GcArray (`ItemsBlock`, or the
    /// never-resized `FixedObjectArray`). Residual
    /// `core::ptr::null_mut` annotates classdef-less `SomeInstance`
    /// (`ptr_null_constant`); the live items arm is `SomeList` after
    /// `project_cast_root` of that block. Their return merge is
    /// `List ∪ Instance(classdef-less)`.
    ///
    /// RPython: `lltype.nullptr(GcArray(OBJECTPTR))` unions as
    /// `unionof(SomeList, s_None)` → `SomeList` (`annmodel.SomeList.noneify`,
    /// `rlist.py` `AbstractBaseListRepr.convert_const(None)` /
    /// `BaseListRepr.null_const`). Same dest recast
    /// [`FunctionGraph::push_niche_null`] already applies to a list-value
    /// Option None (`option_niche_null_cast`). A scalar
    /// `TypedItemsBlock` stays on [`Self::try_lower_gcarray_ptr_null`].
    ///
    /// An object items-base accessor returns its block argument
    /// (`rlist.py` `ll_items` is `l.items`), so its `*mut *mut Class` null
    /// is `nullptr` of that block's array.
    pub(in crate::front::mir) fn object_items_list_ptr_null_cast(
        &self,
        dest_ty: &TyRef,
    ) -> Option<(String, ValueType)> {
        if is_object_items_block_base_accessor(&self.graph.name)
            && is_object_ref_items_ptr(dest_ty, self.llbc)
        {
            return self.object_items_list_ptr_null_cast(&self.mir_local_ty(1)?);
        }
        if self.tyref_is_scalar_flexible_gcarray(dest_ty) {
            return None;
        }
        if !tyref_is_raw_pointer(dest_ty, self.llbc) {
            return None;
        }
        let root = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)?;
        if !(majit_ir::descr::is_object_gcarray_items_block(&root)
            || type_spelling_is_fixed_object_array(&root))
        {
            return None;
        }
        // A crate-root Use dest strips to the TypeDecl leaf. Harvest intern's
        // the wrapper under the crate-stripped identity
        // (`Bookkeeper.getdesc`). The recast dest is that wrapper
        // (`gcarray_wrapper_resolved_root`); `resolved_owner_key` is the
        // identity when the wrapper rows are not yet in this artefact.
        // An instantiated root keeps its arguments
        // (`gcarray_wrapper_ptr_null_root`).
        if root.contains('<') {
            return Some((root.clone(), ValueType::Ref(Some(root))));
        }
        let root = self
            .struct_fields
            .and_then(|reg| {
                crate::annotator::bookkeeper::gcarray_wrapper_resolved_root(&root, Some(reg))
                    .or_else(|| reg.resolved_owner_key(&root))
            })
            .unwrap_or(root);
        Some((root.clone(), ValueType::Ref(Some(root))))
    }

    /// Dest restore of `null_mut()` / `null()` whose dest is a declared
    /// GcArray wrapper of an inlined non-GC struct (`rordereddict.py`
    /// `DICTENTRYARRAY`). `lltype.nullptr(DICTENTRYARRAY)` is
    /// `SomePtr(GcArray(DICTENTRY))`, the annotation `project_cast_root`
    /// gives this root and the live array carries. The wrapper is not a
    /// class, so a spelled `ptr_null_constant` of it is a classdef-less
    /// Instance, which absorbs that pointer at the join.
    fn struct_item_gcarray_ptr_null_cast(&self, dest_ty: &TyRef) -> Option<(String, ValueType)> {
        if !tyref_is_raw_pointer(dest_ty, self.llbc) {
            return None;
        }
        let root = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)?;
        let (_, items_ty) =
            crate::annotator::bookkeeper::gcarray_wrapper_items_field(&root, self.struct_fields)?;
        let (item, 0) = shaped_array_parts(&items_ty)? else {
            return None;
        };
        crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(
            self.struct_fields?,
            item,
        )
        .then(|| (root.clone(), ValueType::Ref(Some(root))))
    }

    /// `core::ptr::null_mut` / `null` whose dest is a declared two-field
    /// `{integer, [T; 0]}` GcArray wrapper (`TypedItemsBlock`). Residual
    /// `ptr_null_constant` is a classdef-less Instance; dest recast is
    /// skipped when `result_ty` already names that root. The live malloc
    /// arm is `SomePtr(GcArray)` (`flexible_gcarray_block_annotation`),
    /// and `pairtype(SomePtr, SomeObject).union` is UnionError
    /// (`llannotation.py`).
    ///
    /// The object-list items-base accessor (`rlist.py` `ll_items`) is
    /// the same residual, with dest `*mut PyObjectRef`: recast onto
    /// `object_array::ItemsBlock` so the return merge is List ∪ List.
    ///
    /// RPython: `lltype.nullptr(GcArray(ITEM))` is
    /// `cast_int_to_ptr(Ptr(GcArray(ITEM)), 0)` when `oddint == 0`
    /// (`lltype.py` `ann_cast_int_to_ptr` → `SomePtr(PTRTYPE)`).
    pub(in crate::front::mir) fn try_lower_gcarray_ptr_null(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !call.args.is_empty() {
            return Ok(false);
        }
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if !is_core_ptr_null_fun_path(&path) {
            return Ok(false);
        }
        // `items_block_items_base` (`rlist.py` `ll_items`) collapses the
        // offset arm onto the `*mut ItemsBlock` receiver (`SomeList`).
        // Residual `ptr_null_constant` is classdef-less; dest of this
        // `null_mut` is `*mut PyObjectRef`, so dest recast intern's
        // Instance(PyObject) or stays classdef-less.
        // `binaryop.py` pairtype(SomeList, SomeObject) has no arm for
        // List ∪ Instance. Recast onto the ItemsBlock list spelling
        // `malloc_varsize_clear_alloc` already shares
        // (`ITEMS_BLOCK_CAST_ROOT` / `project_cast_root`).
        if is_object_items_block_base_accessor(&self.graph.name) {
            let root = "object_array::ItemsBlock".to_string();
            let recast_ty = ValueType::Ref(Some(root.clone()));
            let bb_id = self.emit_bb(mir_bb);
            let res = self.graph.push_niche_null(bb_id, Some(&(root, recast_ty)));
            self.local_var[dest_local] = Some(LocalValue::One(res));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(true);
        }
        let Some(item) = self.tyref_scalar_flexible_gcarray_item(&call.dest.ty) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = emit_typed_nullptr(&mut self.graph, bb_id, ptr_gcarray_lltype(item));
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Ptr(ITEM)` of a non-GC ADT dest, for `lltype.nullptr` of that
    /// raw `Ptr` (`lltype.py` `ann_cast_int_to_ptr`). None when the
    /// ITEM overlay cannot be built; the caller keeps untyped `null_raw`.
    fn nongc_raw_ptr_null_lltype(
        &self,
        dest_ty: &TyRef,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        let reg = self.struct_fields?;
        let identity =
            instantiated_struct_item_spelling(dest_ty, self.llbc, self.tombstoned_leaves)?;
        if !crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, &identity) {
            return None;
        }
        gcarray_item_struct_ptr_lltype(reg, &identity)
    }

    /// Class root of a declared-Gc `{integer, [T; 0]}` wrapper pointer
    /// whose ITEM is not a scalar: the root
    /// `null_mut()` of it is recast onto. Scalar wrappers stay
    /// on [`Self::try_lower_gcarray_ptr_null`]. Object `ItemsBlock`
    /// stays on [`Self::object_items_list_ptr_null_cast`].
    ///
    /// `tyref_to_value_type` paints `*mut Wrapper` as `Ref(None)`, so the
    /// classed-ADT tail (`dest_vt == Ref(Some(root))`) never fires.
    /// Harvest rows may live only on the defining crate
    /// (`absorb_struct_field_registry`); the TypeDecl of this dest is
    /// the same two-field walk [`Self::tyref_scalar_flexible_gcarray_item`]
    /// already uses, and declared-Gc membership is this artefact or the
    /// absorbed registry (`lltype.py` `GcArray._gckind`).
    pub(in crate::front::mir) fn gcarray_wrapper_ptr_null_root(
        &self,
        dest_ty: &TyRef,
    ) -> Option<String> {
        if self.tyref_is_scalar_flexible_gcarray(dest_ty) {
            return None;
        }
        if !tyref_is_raw_pointer(dest_ty, self.llbc) {
            return None;
        }
        let root = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)?;
        if !self.tyref_is_object_item_flexible_gcarray(dest_ty) {
            return None;
        }
        // `rordereddict.py` `get_ll_dict` builds one `DICTENTRYARRAY` per
        // key/value pair, so an instantiated root keeps its arguments.
        // `resolved_owner_key` answers for the declaration, without them.
        if root.contains('<') {
            return Some(root);
        }
        Some(
            self.struct_fields
                .and_then(|reg| reg.resolved_owner_key(&root))
                .unwrap_or(root),
        )
    }

    /// Class-root argument of `null_raw` (`lltype.nullptr(T)`), or `None`
    /// to keep the GC `null_mut` lowering.
    ///
    /// Storage-raw pointees (`ty_is_raw_address`) use
    /// [`raw_address_owner_root`]. Flavor-raw pointees
    /// (`_alloc_flavor_ = raw`) use the class-root spelling
    /// harvested into `raw_alloc_flavor_structs`. Annotation of that
    /// spelling is `raw_ptr_null_constant`'s flavor-raw `SomeInstance`
    /// arm; `raw_struct_ptr_annotation` does not accept it.
    pub(in crate::front::mir) fn raw_adt_ptr_null_spelling(
        &self,
        dest_ty: &TyRef,
    ) -> Option<Option<String>> {
        if ty_is_raw_address(
            dest_ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        ) {
            return Some(raw_address_owner_root(
                dest_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            ));
        }
        let node = tyref_node(dest_ty, self.llbc).and_then(|n| strip_ty_wrappers(n, self.llbc))?;
        let root = raw_ptr_pointee_class_root_with(node, self.llbc, self.tombstoned_leaves)?;
        crate::front::llbc_hints::alloc_flavor_raw_contains(&self.raw_alloc_flavor_structs, &root)
            .then_some(Some(root))
    }

    /// `<*const T>::read` / `<*mut T>::read` of a one-word pointee is
    /// `raw_load` at offset 0. A multi-word `T` is the field-wise copy
    /// `rffi.py` `_get_structcopy_fn.copyfn` emits for `structcopy`.
    pub(in crate::front::mir) fn try_lower_ptr_read(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let [core, ptr, which, impl_seg, leaf] = segments else {
            return Ok(false);
        };
        if core.as_str() != "core"
            || ptr.as_str() != "ptr"
            || impl_seg.as_str() != "<Impl>"
            || crate::front::clause_spec::template_callable_leaf(leaf) != "read"
            || (which.as_str() != "const_ptr" && which.as_str() != "mut_ptr")
        {
            return Ok(false);
        }
        let [base] = args else {
            return Ok(false);
        };
        if let Some((item_ty, itemsize, is_item_signed)) = self
            .raw_word_descr(dest_ty)
            .or(self.span_raw_for_ty(dest_ty)?)
        {
            let bb_id = self.emit_bb(mir_bb);
            let offset = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(offset.clone()),
                kind: OpKind::ConstInt(0),
            });
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: OpKind::RawLoad {
                    base: base.clone(),
                    offset,
                    item_ty,
                    itemsize,
                    is_item_signed,
                },
            });
            self.local_var[dest_local] = Some(LocalValue::One(res));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(true);
        }
        // Multi-word pointee: `rffi.py` `_get_structcopy_fn.copyfn` copies
        // one field at a time. `ptr::read` is that copy with no store-back.
        // A residual `core::ptr::const_ptr::<Impl>::read` has no code
        // address, so the walker sets `symbolic_residual_abort` and
        // `run_blackhole_interp_to_cancel_tracing` refuses the frames.
        if self.move_plan(dest_ty)?.is_some() {
            let place = Place {
                kind: PlaceKind::Projection(
                    Box::new(Place {
                        kind: PlaceKind::Local(u64::MAX),
                        ty: unit_tyref(),
                    }),
                    ProjectionElem::Atom("Deref".to_string()),
                ),
                ty: clone_tyref(dest_ty),
            };
            if let Some(old) = self.read_moved_aggregate(mir_bb, &place, Some(base.clone()))? {
                self.local_var[dest_local] = Some(LocalValue::One(old));
                let bb_id = self.emit_bb(mir_bb);
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `highest_bit`'s power-of-two test, straight-line:
    /// `n != 0 and (n & (n - 1)) == 0`. `_rtype_template` lowers a Bool
    /// `and_` with `int_and` and converts back to Bool, so this does not
    /// branch. `uint_sub` wraps: `0 & MAX == 0`, and the `ne` against 0
    /// is the zero guard. A receiver narrower than the box is masked
    /// first (`_int_to_int_cast`).
    fn emit_unsigned_is_power_of_two(
        &mut self,
        bb_id: crate::model::BlockId,
        operand: Variable,
        truncation: crate::front::checked_arith_uint::WrappingTruncation,
    ) -> Variable {
        let value = self.emit_narrow_truncation(bb_id, operand, truncation, ValueType::Unsigned);
        let push = |graph: &mut FunctionGraph, kind: OpKind| {
            let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind,
            });
            result
        };
        let zero = push(&mut self.graph, OpKind::ConstUInt(0));
        let one = push(&mut self.graph, OpKind::ConstUInt(1));
        // Comparisons stay on the Int bank. An Unsigned result is
        // re-expressed as `r_uint` and would no longer be Bool.
        let nonzero = push(
            &mut self.graph,
            OpKind::BinOp {
                op: "ne".to_string(),
                lhs: value.clone(),
                rhs: zero.clone(),
                result_ty: ValueType::Int,
            },
        );
        let decremented = push(
            &mut self.graph,
            OpKind::BinOp {
                op: "sub".to_string(),
                lhs: value.clone(),
                rhs: one,
                result_ty: ValueType::Unsigned,
            },
        );
        let cleared_lowest = push(
            &mut self.graph,
            OpKind::BinOp {
                op: "and".to_string(),
                lhs: value,
                rhs: decremented,
                result_ty: ValueType::Unsigned,
            },
        );
        let single_bit = push(
            &mut self.graph,
            OpKind::BinOp {
                op: "eq".to_string(),
                lhs: cleared_lowest,
                rhs: zero,
                result_ty: ValueType::Int,
            },
        );
        push(
            &mut self.graph,
            OpKind::BinOp {
                op: "and".to_string(),
                lhs: nonzero,
                rhs: single_bit,
                result_ty: ValueType::Int,
            },
        )
    }

    /// `i64`/`u64`/`isize`/`usize::wrapping_neg` is `llop.int_neg`.  The
    /// binary wrapping table cannot take it: the method is unary. A
    /// receiver narrower than the i64 box (4-byte `usize`/`isize`, `i32`/
    /// `u32`) is `int_neg` then the same truncation as wrapping_add.
    /// Unsigned `is_power_of_two` is the other unary row of `wrapping_plan`.
    pub(in crate::front::mir) fn try_lower_wrapping_unop(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(leaf) = crate::front::mir::num_impl_method_leaf(segments) else {
            return Ok(false);
        };
        let [operand] = args else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(src) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        let word_bytes = crate::layout::target_word_size();
        let signed_atom = self.tyref_literal_int_atom(src);
        let unsigned_atom = self.tyref_literal_uint_atom(src);
        let atom = match (signed_atom, unsigned_atom) {
            (Some(atom), None) | (None, Some(atom)) => atom,
            _ => return Ok(false),
        };
        use crate::front::checked_arith_uint::WrappingPlan;
        let outcome = match crate::front::checked_arith_uint::wrapping_plan(atom, leaf, word_bytes)
        {
            Some(WrappingPlan::Inline {
                op: "neg",
                unsigned_receiver,
                truncation,
                ..
            }) => {
                let bb_id = self.emit_bb(mir_bb);
                let result_ty = if unsigned_receiver {
                    ValueType::Unsigned
                } else {
                    ValueType::Int
                };
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind: OpKind::UnaryOp {
                        op: "neg".to_string(),
                        operand: operand.clone(),
                        result_ty: result_ty.clone(),
                    },
                });
                let res = self.emit_narrow_truncation(bb_id, res, truncation, result_ty);
                Some((bb_id, res))
            }
            Some(WrappingPlan::IsPowerOfTwo { truncation }) => {
                let bb_id = self.emit_bb(mir_bb);
                let res = self.emit_unsigned_is_power_of_two(bb_id, operand.clone(), truncation);
                Some((bb_id, res))
            }
            _ => None,
        };
        let Some((bb_id, res)) = outcome else {
            return Ok(false);
        };
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Lower a constant `u64`/`usize::rotate_left` to the unsigned
    /// shift/or expansion used by PyPy's 64-bit tuple hash
    /// (`tupleobject.py`, `xxrotate`).  Core integer method bodies are
    /// opaque in LLBC; leaving this as a call therefore hides a primitive
    /// RPython operation behind an unregistrable Rust helper.
    ///
    /// Keep the gate deliberately narrow: the receiver must be a word-sized
    /// unsigned integer and the count must be a graph constant.  A signed
    /// receiver would require an explicit unsigned reinterpretation before
    /// the right shift, and a variable Rust count needs the full modulo-word
    /// normalization.  Neither is present in the current RPython-shaped
    /// source, so those forms remain residual instead of being guessed at.
    pub(in crate::front::mir) fn try_lower_word_rotate(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if crate::front::mir::num_impl_method_leaf(segments) != Some("rotate_left") {
            return Ok(false);
        }
        let [value, count] = args else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(receiver_ty) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        // Upstream picks the rotate constants from the word width
        // (`tupleobject.py`: `if sys.maxint == 2 ** 31 - 1` chooses
        // `(x << 13) | (x >> 19)`, the else arm `(x << 31) | (x >> 33)`).
        // The fold below is that 64-bit arm, so `u64` always qualifies and
        // `usize` only where the target word IS eight bytes.
        let width_matches_the_64_bit_arm = match self.tyref_literal_uint_atom(receiver_ty) {
            Some("U64") => true,
            Some("Usize") => crate::layout::target_word_size() == 8,
            _ => false,
        };
        if !width_matches_the_64_bit_arm {
            return Ok(false);
        }
        let Some(raw_count) = self
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| {
                (op.result.as_ref() == Some(count))
                    .then_some(match &op.kind {
                        OpKind::ConstInt(n) if *n >= 0 => Some(*n as u64),
                        OpKind::ConstUInt(n) => Some(*n),
                        _ => None,
                    })
                    .flatten()
            })
        else {
            return Ok(false);
        };
        let count = (raw_count & 63) as i64;
        let complement = (64 - count) & 63;
        let bb_id = self.emit_bb(mir_bb);
        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind,
            });
            result
        };
        let count = push_op(&mut self.graph, OpKind::ConstInt(count));
        let left = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "lshift".to_string(),
                lhs: value.clone(),
                rhs: count,
                result_ty: ValueType::Unsigned,
            },
        );
        let complement = push_op(&mut self.graph, OpKind::ConstInt(complement));
        let right = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "rshift".to_string(),
                lhs: value.clone(),
                rhs: complement,
                result_ty: ValueType::Unsigned,
            },
        );
        let result = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "or".to_string(),
                lhs: left,
                rhs: right,
                result_ty: ValueType::Unsigned,
            },
        );
        self.local_var[dest_local] = Some(LocalValue::One(result));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Returns `Ok(false)` when the call is not `checked_neg` /
    /// `checked_abs` (or the destination's `Option` decl cannot be
    /// resolved) so the generic `Call` lowering proceeds.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_checked_neg(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(leaf) = crate::front::mir::num_impl_method_leaf(segments) else {
            return Ok(false);
        };
        // `checked_abs` overflows at the same `i64::MIN` as `checked_neg`
        // (`rint.py rtype_abs_ovf` / `ll_int_abs_ovf`).  The Some payload
        // is wrapping `abs`; the None arm never reads it.
        let unop = match leaf {
            "checked_neg" => "neg",
            "checked_abs" => "abs",
            _ => return Ok(false),
        };
        let [arg] = args else {
            return Ok(false);
        };
        // The decomposition compares against `i64::MIN`; restrict it to
        // word-sized signed operands so a narrower `checked_neg` (which
        // overflows at its own `MIN`) is not miscompiled.  The operand
        // is the receiver — `checked_neg(self)` — so read `inputs[0]`.
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(src) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        if !matches!(self.tyref_literal_int_atom(src), Some("I64" | "Isize")) {
            return Ok(false);
        }
        // Resolve the destination `Option` decl so the FieldWrite owner
        // matches what `resolve_aggregate_adt` would record for a real
        // `Some(..)` construction site of the same type.
        let Some(def_id) = self.tyref_adt_def_id(dest_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        // Same owner-path / ctor-leaf split `resolve_aggregate_adt`
        // performs, so the ctor target and FieldWrite owner carry the
        // spellings the rest of the aggregate machinery expects.
        // Route the runtime-discriminant tagged-pair ctor to the SAME
        // per-instantiation enum root a static `Some(..)`/`Ok(..)` mints,
        // by suffixing the bare template name with the `<X>` the
        // destination `Option<X>`/`Result<X, E>` local carries.
        // Fail-closed: no splitting generic yields "" → bare owner.
        let owner = format!(
            "{}{}",
            td.item_meta.name_path_str(),
            tyref_enum_instantiation_suffix(dest_ty, self.llbc, self.tombstoned_leaves)
        );
        let arg = arg.clone();
        let bb_id = self.emit_bb(mir_bb);

        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind,
            });
            res
        };
        let payload = push_op(
            &mut self.graph,
            OpKind::UnaryOp {
                op: unop.to_string(),
                operand: arg.clone(),
                result_ty: ValueType::Int,
            },
        );
        let min = push_op(&mut self.graph, OpKind::ConstInt(i64::MIN));
        let disc = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "ne".to_string(),
                lhs: arg,
                rhs: min,
                result_ty: ValueType::Int,
            },
        );
        // Success (`arg != MIN`) is the `Some` variant (discriminant 1).
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 1).unwrap_or_else(|| owner.clone());
        self.emit_tagged_pair_aggregate(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            payload,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// Lower the runtime-fallible `i64::try_from(&RBigInt)`
    /// (a trait shell in the LLBC)
    /// to one elidable-can-raise residual (`jit_bigint_toint`) whose
    /// overflow edge is `except OverflowError` (`rpython/rlib/rbigint.py`
    /// `rbigint.toint`). Callers narrow a list/str/bytes index or a byte
    /// value; overflow raises a Python `IndexError`/`ValueError`, so the
    /// fallibility must survive the lowering.
    ///
    /// The arg type — not the module path — is the robust discriminator
    /// (same philosophy as the BigInt binary-operator retarget), so this
    /// guards on the exact `RBigInt` ADT identity rather than hard-matching a
    /// dependency path spelling.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_bigint_i64_try_from(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let [.., impl_seg, leaf] = segments else {
            return Ok(false);
        };
        if impl_seg.as_str() != "<Impl>"
            || crate::front::clause_spec::template_callable_leaf(leaf) != "try_from"
        {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        // Guard on the ARG type (the opaque BigInt ADT), not the module
        // path — the robust discriminator, so a same-named `try_from`
        // impl on any other type is never redirected.  The narrowed
        // operand is the receiver — `try_from(&BigInt)` — so read
        // `inputs[0]`.
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(src) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        if !tyref_is_rbigint(src, self.llbc) {
            return Ok(false);
        }
        // The synthesized fits test and payload are specifically the signed
        // machine-word conversion.  Other BigInt TryFrom impls (notably
        // `u32::try_from(&value)` in formatting.rs::char_arg) have different
        // bounds and must keep the ordinary residual call.  Read Result's
        // success payload from `generics.types[0]`, then apply the same
        // literal-width atom gate as the other integer conversion lowerings.
        // RPython keeps signed `toint`/`fits_int` distinct from unsigned
        // `touint` (`rpython/rlib/rbigint.py, 515-518`).
        let Some(success_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        if !matches!(
            self.tyref_literal_int_atom(&success_ty),
            Some("I64" | "Isize")
        ) {
            return Ok(false);
        }
        self.emit_fallible_rbigint_to_i64(mir_bb, arg.clone(), dest_local, dest_ty, target)
    }

    /// Lower the exact local `RBigInt::toint() -> Result<i64,
    /// RBigIntError>` method to the same elidable-can-raise residual as
    /// [`Self::try_lower_bigint_i64_try_from`].
    ///
    /// RPython's `rbigint.toint` is an elidable, overflow-raising scalar
    /// operation (`rpython/rlib/rbigint.py`). Rust carries that
    /// exceptional edge as `Result`; a dependent LLBC cannot translate into
    /// the pyre-object method body. The intercept retargets the call to
    /// `jit_bigint_toint` and records it for the OverflowError rewrite.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_rbigint_toint(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if call_template_leaf(segments) != Some("toint") {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        if !fd
            .signature
            .inputs
            .first()
            .is_some_and(|src| tyref_is_rbigint(src, self.llbc))
        {
            return Ok(false);
        }
        let Some(success_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        if !matches!(
            self.tyref_literal_int_atom(&success_ty),
            Some("I64" | "Isize")
        ) {
            return Ok(false);
        }
        self.emit_fallible_rbigint_to_i64(mir_bb, arg.clone(), dest_local, dest_ty, target)
    }

    /// Result-returning rbigint floor/mod projection. Intercepted at the
    /// method call so looking inside the non-elidable `floordiv` / `mod`
    /// bodies does not drop the projection residual.
    /// `descroperation::bigint_mod` is the pointer-ABI host spelling
    /// `long_mod` uses (`rbigint.mod`); its Ok payload is `*mut RBigInt`.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_rbigint_div_scalar(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        second_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let [receiver, divisor] = args else {
            return Ok(false);
        };
        let Some(leaf) = segments.last() else {
            return Ok(false);
        };
        let host_mod = *leaf == "bigint_mod"
            && segments
                .iter()
                .rev()
                .skip(1)
                .take(2)
                .eq(["descroperation", "objspace"]);
        if !host_mod && !segments.iter().any(|s| s == "rbigint") {
            return Ok(false);
        };
        if !first_arg_ty.is_some_and(|ty| tyref_is_rbigint(ty, self.llbc)) {
            return Ok(false);
        }
        let Some(second_arg_ty) = second_arg_ty else {
            return Ok(false);
        };
        let int_divisor = if self.tyref_literal_int_atom(second_arg_ty) == Some("I64") {
            true
        } else if tyref_is_rbigint(second_arg_ty, self.llbc) {
            false
        } else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_result(dest_ty, self.llbc)
            || !crate::front::result_exc::tyref_is_result_of_rbigint_error(dest_ty, self.llbc)
        {
            return Ok(false);
        }
        let Some(success_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        if int_divisor {
            let Some((residual, call_abi_ty)) =
                crate::front::rbigint_call::fallible_div_scalar_residual_for_method(leaf, true)
            else {
                return Ok(false);
            };
            match &call_abi_ty {
                ValueType::Int => {
                    if !matches!(
                        self.tyref_literal_int_atom(&success_ty),
                        Some("I64" | "Isize")
                    ) {
                        return Ok(false);
                    }
                }
                _ if !tyref_is_rbigint_gc_payload(&success_ty, self.llbc) => return Ok(false),
                _ => {}
            }
            self.emit_fallible_rbigint_residual(
                mir_bb,
                residual,
                vec![receiver.clone(), divisor.clone()],
                dest_local,
                dest_ty,
                target,
                call_abi_ty.clone(),
                call_abi_ty,
                crate::front::result_exc::FallibleRbigintKind::ZeroDivision,
                crate::front::result_exc::RbigintPairUse::None,
            )
        } else {
            let Some((residual, pair_use)) =
                crate::front::rbigint_call::fallible_div_pair_projection_residual_for_method(leaf)
            else {
                return Ok(false);
            };
            if !tyref_is_rbigint_gc_payload(&success_ty, self.llbc) {
                return Ok(false);
            }
            self.emit_fallible_rbigint_residual(
                mir_bb,
                residual,
                vec![receiver.clone(), divisor.clone()],
                dest_local,
                dest_ty,
                target,
                ValueType::Ref(Some("RBigIntPair".into())),
                ValueType::Ref(None),
                crate::front::result_exc::FallibleRbigintKind::ZeroDivision,
                pair_use,
            )
        }
    }

    /// Emit one elidable-can-raise `jit_bigint_toint` residual for a
    /// fallible signed-word RBigInt conversion. Shared by Rust's direct
    /// `RBigInt::toint` spelling and the `i64::try_from(&RBigInt)` trait
    /// spelling so the residual ABI cannot drift apart. The OverflowError
    /// rewrite (`front::result_exc`) stamps `LastException` on the call.
    pub(in crate::front::mir) fn emit_fallible_rbigint_to_i64(
        &mut self,
        mir_bb: usize,
        arg: Variable,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        self.emit_fallible_rbigint_residual(
            mir_bb,
            vec![
                crate::runtime_names::crates::OBJECT.to_string(),
                "longobject".to_string(),
                "jit_bigint_toint".to_string(),
            ],
            vec![arg],
            dest_local,
            dest_ty,
            target,
            ValueType::Int,
            ValueType::Int,
            crate::front::result_exc::FallibleRbigintKind::Overflow,
            crate::front::result_exc::RbigintPairUse::None,
        )
    }

    /// Emit one elidable-can-raise rbigint residual. The call is last in
    /// its block (`flowcontext.py` `guessexception`); dest_local binds the
    /// residual result. Pair FieldReads live on the normal successor.
    #[expect(
        clippy::too_many_arguments,
        reason = "call ABI, Ok wrap type, catch kind, and pair use are independent inputs of one residual emit"
    )]
    pub(in crate::front::mir) fn emit_fallible_rbigint_residual(
        &mut self,
        mir_bb: usize,
        residual: Vec<String>,
        args: Vec<Variable>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
        call_abi_ty: ValueType,
        wrap_ty: ValueType,
        kind: crate::front::result_exc::FallibleRbigintKind,
        pair_use: crate::front::result_exc::RbigintPairUse,
    ) -> Result<bool, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let ct = match &call_abi_ty {
            ValueType::Int => crate::model::ConcreteType::Signed,
            _ => crate::model::ConcreteType::Unknown,
        };
        let result = self.graph.alloc_value_var_with_type(ct);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(args),
                result_ty: call_abi_ty.clone(),
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(result.clone()));
        let suffix = crate::front::result_exc::tyref_result_instantiation_suffix(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
        );
        self.fallible_rbigint_sites
            .push(crate::front::result_exc::FallibleRbigintSite {
                raising: result,
                suffix,
                call_abi_ty,
                wrap_ty,
                kind,
                pair_use,
                ok_vsid: self.stamp_variant_vsid(dest_ty, "Ok")?,
                err_vsid: self.stamp_variant_vsid(dest_ty, "Err")?,
            });
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Lower `Wtf8::as_str() -> Result<&str, Utf8Error>` to the same
    /// runtime-tagged aggregate a translated RPython validity test followed
    /// by the string value would produce.
    ///
    /// PyPy's unicode value can carry lone surrogates, while the Rust host
    /// API exposes that distinction through `Result`.  The validity decision
    /// therefore remains a red residual scalar (`wtf8_key_is_utf8`), and only
    /// the `Ok` payload is the identity string value.  Folding the whole call
    /// to the receiver would incorrectly delete the lone-surrogate arm.
    ///
    /// This lowering is restricted to the current interpreter shape, whose
    /// `Wtf8::as_str` callers inspect only the tag and the `Ok` string.  A
    /// caller that consumes `Utf8Error` would require a separate
    /// foreign-boundary port of `valid_up_to` / `error_len`; this adapter must
    /// not be generalized to such a call site by pretending that payload has
    /// an RPython layout.
    pub(in crate::front::mir) fn try_lower_wtf8_as_str(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if segments != ["Wtf8", "as_str"] {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        let Some(ok_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        if !tyref_strips_to_str(&ok_ty, self.llbc) {
            return Ok(false);
        }
        let Some(err_ty) = self.tyref_adt_type_arg(dest_ty, 1) else {
            return Ok(false);
        };
        let err_is_utf8 = self
            .tyref_adt_def_id(&err_ty)
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|td| td.item_meta.name_path_str().ends_with("::Utf8Error"));
        if !err_is_utf8 {
            return Ok(false);
        }
        let Some(def_id) = self.tyref_adt_def_id(dest_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let owner = format!(
            "{}{}",
            td.item_meta.name_path_str(),
            tyref_enum_instantiation_suffix(dest_ty, self.llbc, self.tombstoned_leaves)
        );
        let bb_id = self.emit_bb(mir_bb);
        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind,
            });
            res
        };
        let valid = push_op(
            &mut self.graph,
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![
                        "pyre_object".to_string(),
                        "dictmultiobject".to_string(),
                        "wtf8_key_is_utf8".to_string(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![arg.clone()]),
                result_ty: ValueType::Bool,
            },
        );
        // Result convention is Ok=0 / Err=1.  Comparing the validity bool
        // with False therefore has exactly the required integer tag while
        // preserving the runtime arm.  This is the same flowspace shape as
        // the ordinary Rust `!bool` lowering above: RPython has no logical
        // `not` operation, because `UNARY_NOT` becomes a truth test plus a
        // branch in `flowcontext.py`; a scalar negation is `eq(b, False)`.
        let false_var = push_op(&mut self.graph, OpKind::ConstBool(false));
        let disc = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "eq".to_string(),
                lhs: valid,
                rhs: false_var,
                result_ty: ValueType::Int,
            },
        );
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
        self.emit_tagged_pair_aggregate_typed(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            arg.clone(),
            ValueType::Str,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// `Layout::new::<T>()` → the virtualized `{size, align}` aggregate
    /// [`crate::front::from_size_align::build_layout_aggregate`] already
    /// emits for `from_size_align`.  `new` is `size_of::<T>()` plus
    /// `align_of::<T>()`; both constants fold through
    /// [`Self::size_align_const_uint`], the same helper the inline
    /// `size_of`/`align_of` call fold uses.  Fail-closed: a missing type
    /// argument or unresolved layout leaves the residual call.
    pub(in crate::front::mir) fn try_lower_layout_new(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let segments: Vec<String> = fd
            .item_meta
            .name_path_str()
            .split("::")
            .map(String::from)
            .collect();
        if !crate::front::from_size_align::is_layout_new(&segments) {
            return Ok(false);
        }
        let Some(def_id) = self.tyref_adt_def_id(dest_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let layout_owner = td.item_meta.name_path_str();
        if !crate::front::from_size_align::is_layout_adt_owner(&layout_owner) {
            return Ok(false);
        }
        let Some(ty) = reg
            .generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|a| a.first())
        else {
            return Ok(false);
        };
        let Some(size) = self.size_align_const_uint(false, ty)? else {
            return Ok(false);
        };
        let Some(align) = self.size_align_const_uint(true, ty)? else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let push_const = |graph: &mut FunctionGraph, value: u64| {
            let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: OpKind::ConstUInt(value),
            });
            res
        };
        let size_var = push_const(&mut self.graph, size);
        let align_var = push_const(&mut self.graph, align);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        crate::front::from_size_align::build_layout_aggregate(
            &mut self.graph,
            bb_id,
            &layout_owner,
            res.clone(),
            size_var,
            align_var,
        );
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    /// `rbigint.int_divmod` / `rbigint.divmod` return `(div, mod)`. Both are
    /// `@jit.elidable`; RPython lowers the call to one residual returning the
    /// `tuple2` GcStruct. `RBigIntPair` is that struct. The residual is last
    /// in its block; item FieldReads and the Tuple ctor live on the normal
    /// successor (`flowcontext.py` `guessexception`).
    pub(in crate::front::mir) fn try_lower_rbigint_divmod_pair(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        second_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let [receiver, divisor] = args else {
            return Ok(false);
        };
        if !segments.iter().any(|s| s == "rbigint")
            || !first_arg_ty.is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
        {
            return Ok(false);
        }
        let Some(second_arg_ty) = second_arg_ty else {
            return Ok(false);
        };
        let int_divisor = if self.tyref_literal_int_atom(second_arg_ty) == Some("I64") {
            true
        } else if tyref_is_rbigint(second_arg_ty, self.llbc) {
            false
        } else {
            return Ok(false);
        };
        let Some(residual) = call_template_leaf(segments).and_then(|leaf| {
            crate::front::rbigint_call::divmod_pair_residual_for_method(leaf, int_divisor)
        }) else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_result(dest_ty, self.llbc)
            || !crate::front::result_exc::tyref_is_result_of_rbigint_error(dest_ty, self.llbc)
        {
            return Ok(false);
        }
        if divmod_result_escapes_as_result(self.body, self.llbc, dest_local) {
            return Ok(false);
        }
        let Some(success_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        let suffix = tyref_tuple_suffix(&success_ty, self.llbc);
        if suffix.is_empty() {
            return Ok(false);
        }
        let tuple_owner = format!("Tuple{suffix}");
        self.emit_fallible_rbigint_residual(
            mir_bb,
            residual,
            vec![receiver.clone(), divisor.clone()],
            dest_local,
            dest_ty,
            target,
            ValueType::Ref(Some("RBigIntPair".to_string())),
            ValueType::Ref(Some(tuple_owner)),
            crate::front::result_exc::FallibleRbigintKind::ZeroDivision,
            crate::front::result_exc::RbigintPairUse::Whole,
        )
    }

    /// `core::convert::num::ptr_try_from_impls::<Impl>::try_from`,
    /// `core::convert::num::<Impl>::try_from`, or any other Opaque
    /// `…::convert::<Impl>::try_from` shell. The FunDecl is Opaque; the
    /// source and destination atoms on the callee signature (falling back
    /// to the call-site operand when that signature is a TypeVar) pick
    /// the arm.
    fn int_try_from_callee_path(segments: &[String]) -> bool {
        if crate::front::mir::num_impl_method_leaf(segments) == Some("try_from") {
            return true;
        }
        let segs = crate::front::mir::path_without_impl_identity(segments);
        match segs.as_slice() {
            [first, .., module, impl_seg, leaf]
                if *first == "core"
                    && *module == "ptr_try_from_impls"
                    && *impl_seg == "<Impl>"
                    && crate::front::clause_spec::template_callable_leaf(leaf) == "try_from" =>
            {
                true
            }
            [.., "convert", "<Impl>", leaf]
                if crate::front::clause_spec::template_callable_leaf(leaf) == "try_from" =>
            {
                true
            }
            _ => false,
        }
    }

    /// `I64`/`U64` share the pointer word when Charon's target metadata
    /// proves an eight-byte pointer — the same gate the existing
    /// signed-word `usize::try_from` arm uses. `Isize`/`Usize` always
    /// are that word.
    fn try_from_pointer_word_is_64(&self) -> bool {
        self.llbc.target_pointer_size() == Some(8)
    }

    fn try_from_same_word_signed(&self, src: &str, dst: &str) -> bool {
        match (src, dst) {
            ("Isize", "Isize") | ("I64", "I64") => true,
            ("I64", "Isize") | ("Isize", "I64") => self.try_from_pointer_word_is_64(),
            _ => false,
        }
    }

    fn try_from_same_word_unsigned(&self, src: &str, dst: &str) -> bool {
        match (src, dst) {
            ("Usize", "Usize") | ("U64", "U64") => true,
            ("U64", "Usize") | ("Usize", "U64") => self.try_from_pointer_word_is_64(),
            _ => false,
        }
    }

    fn try_from_same_width_sign_pair(&self, signed: &str, unsigned: &str) -> bool {
        match (signed, unsigned) {
            // `Isize`/`Usize` are the machine word at any pointer width.
            // `I64`/`U64` are that word only when the pointer is eight
            // bytes (`rarithmetic.py` `intmask` / `r_uint` mask to
            // `LONG_BIT`); otherwise they are `r_longlong` / `r_ulonglong`.
            ("Isize", "Usize") => true,
            ("I64", "U64") | ("I64", "Usize") | ("Isize", "U64") => {
                self.try_from_pointer_word_is_64()
            }
            _ => false,
        }
    }

    /// Same-width signed↔unsigned `try_from`: one signed `int_lt(x, 0)`
    /// on the word, then `intmask` / `r_uint` (`rarithmetic.py`
    /// `intmask`, `r_uint`). RPython has no TryFrom object; the closest
    /// shape is that range test followed by the signedness narrowing.
    /// Result `Ok=0` / `Err=1` is that comparison, the same tagged-pair
    /// arms [`Self::try_lower_i64_to_i32_try_from`] materializes.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    fn emit_sign_bit_try_from_result(
        &mut self,
        mir_bb: usize,
        arg: Variable,
        src_unsigned: bool,
        dest_unsigned: bool,
        owner: &str,
        td: &TypeDecl,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind,
            });
            result
        };
        let cmp_word = if src_unsigned {
            push_op(
                &mut self.graph,
                rarithmetic_mask("intmask", arg.clone(), ValueType::Int),
            )
        } else {
            arg.clone()
        };
        let zero = push_op(&mut self.graph, OpKind::ConstInt(0));
        let disc = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "lt".to_string(),
                lhs: cmp_word.clone(),
                rhs: zero,
                result_ty: ValueType::Int,
            },
        );
        let (payload, payload_ty) = if dest_unsigned {
            (
                push_op(
                    &mut self.graph,
                    rarithmetic_mask("r_uint", arg, ValueType::Unsigned),
                ),
                ValueType::Unsigned,
            )
        } else {
            (cmp_word, ValueType::Int)
        };
        let payload_owner =
            Self::tagged_pair_payload_owner(td, owner, 0).unwrap_or_else(|| owner.to_string());
        self.emit_tagged_pair_aggregate_typed(
            mir_bb,
            owner,
            &payload_owner,
            disc,
            payload,
            payload_ty,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// Lower an integer `try_from` core shell whose source and
    /// destination atoms the callee signature names.
    ///
    /// Infallible same-word pairs (`isize::try_from(i64)`,
    /// `usize::try_from(u64)`, and the reverse, plus unsigned widening
    /// whose dest max is at least the source max
    /// (`usize::try_from(<u8|u16|u32>)`, `u32::try_from(u8)`)) become
    /// always-`Ok`: `__discriminant = 0` and `__pos_0 = arg`. Upstream
    /// `rarithmetic.py widen` is the same no-op on the word carrier.
    ///
    /// Same-width signed↔unsigned pairs, and `usize::try_from(<i8|i16|i32>)`
    /// (narrower signed sources, sign-extended in the Signed carrier;
    /// `value < 0` is the complete overflow predicate, `rarithmetic.py`
    /// `r_uint`), keep Rust's observable `Result` as a runtime tag via
    /// [`Self::emit_sign_bit_try_from_result`].
    ///
    /// Unsigned narrowing (`u8::try_from(u32)`) is `uint_gt(src, DST_MAX)`
    /// (`checked_arith_uint` overflow predicate); the Ok payload aliases
    /// the source on the proven-in-range arm.
    ///
    /// Dest `char` (`from_u32`): a unicode scalar is `src <= 0x10FFFF`
    /// and outside `0xD800..=0xDFFF`. The Ok payload is `unichr`
    /// (`rtype_unichr`). A source whose unsigned max is below `0xD800`
    /// is always `Ok`.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_usize_try_from(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !Self::int_try_from_callee_path(segments) {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        let sig_src = match kind {
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .and_then(|fd| fd.signature.inputs.first()),
            _ => None,
        };
        let src_signed = sig_src
            .and_then(|ty| self.tyref_literal_int_atom(ty))
            .or_else(|| first_arg_ty.and_then(|ty| self.tyref_literal_int_atom(ty)));
        let src_unsigned = sig_src
            .and_then(|ty| self.tyref_literal_uint_atom(ty))
            .or_else(|| first_arg_ty.and_then(|ty| self.tyref_literal_uint_atom(ty)));
        let result_ty = if self.tyref_adt_def_id(dest_ty).is_some() {
            dest_ty
        } else {
            self.body
                .locals
                .locals
                .get(dest_local)
                .map(|decl| &decl.ty)
                .unwrap_or(dest_ty)
        };
        let success_ty = self.tyref_adt_type_arg(result_ty, 0).or_else(|| {
            self.body
                .locals
                .locals
                .get(dest_local)
                .and_then(|decl| self.tyref_adt_type_arg(&decl.ty, 0))
        });
        let Some(success_ty) = success_ty else {
            return Ok(false);
        };
        let dst_signed = self.tyref_literal_int_atom(&success_ty);
        let dst_unsigned = self.tyref_literal_uint_atom(&success_ty);
        let dst_char = tyref_is_char(&success_ty, self.llbc);
        let word_bytes = self.llbc.target_pointer_size().unwrap_or(8) as usize;
        let src_umax = src_unsigned.and_then(|atom| {
            crate::front::saturating_intrinsic::unsigned_atom_max(atom, word_bytes)
        });
        let dst_umax = dst_unsigned.and_then(|atom| {
            crate::front::saturating_intrinsic::unsigned_atom_max(atom, word_bytes)
        });
        let unsigned_fits = matches!((src_umax, dst_umax), (Some(src), Some(dst)) if src <= dst);
        let unsigned_narrow = matches!((src_umax, dst_umax), (Some(src), Some(dst)) if src > dst);
        let src_is_small_uint = matches!(src_unsigned, Some("U8" | "U16" | "U32"));
        let infallible_same_word = match (src_signed, dst_signed, src_unsigned, dst_unsigned) {
            (Some(src), Some(dst), _, _) => self.try_from_same_word_signed(src, dst),
            (_, _, Some(src), Some(dst)) => self.try_from_same_word_unsigned(src, dst),
            _ => false,
        };
        let infallible = infallible_same_word
            || unsigned_fits
            || (src_is_small_uint && dst_unsigned == Some("Usize"));
        let sign_bit = match (src_signed, dst_unsigned, src_unsigned, dst_signed) {
            (Some(src), Some(dst), _, _) => {
                self.try_from_same_width_sign_pair(src, dst)
                    || (matches!(src, "I8" | "I16" | "I32") && dst == "Usize")
            }
            (_, _, Some(src), Some(dst)) => self.try_from_same_width_sign_pair(dst, src),
            _ => false,
        };
        if !infallible && !sign_bit && !unsigned_narrow && !dst_char {
            return Ok(false);
        }
        let Some(def_id) = self.tyref_adt_def_id(result_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        // Route the runtime-discriminant tagged-pair ctor to the SAME
        // per-instantiation enum root a static `Some(..)`/`Ok(..)` mints,
        // by suffixing the bare template name with the `<X>` the
        // destination `Option<X>`/`Result<X, E>` local carries.
        // Fail-closed: no splitting generic yields "" → bare owner.
        let owner = format!(
            "{}{}",
            td.item_meta.name_path_str(),
            tyref_enum_instantiation_suffix(result_ty, self.llbc, self.tombstoned_leaves)
        );
        let arg = arg.clone();
        if src_unsigned == Some("Usize") && dst_signed == Some("Isize") {
            let max = match self.llbc.target_pointer_size() {
                Some(4) => i32::MAX as u64,
                Some(8) => i64::MAX as u64,
                _ => return Ok(false),
            };
            let bb_id = self.emit_bb(mir_bb);
            let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
                let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(result.clone()),
                    kind,
                });
                result
            };
            let max = push_op(&mut self.graph, OpKind::ConstUInt(max));
            let disc = push_op(
                &mut self.graph,
                OpKind::BinOp {
                    op: "gt".to_string(),
                    lhs: arg.clone(),
                    rhs: max,
                    result_ty: ValueType::Int,
                },
            );
            let payload = push_op(
                &mut self.graph,
                rarithmetic_mask("intmask", arg, ValueType::Int),
            );
            let payload_owner =
                Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
            self.emit_tagged_pair_aggregate_typed(
                mir_bb,
                &owner,
                &payload_owner,
                disc,
                payload,
                ValueType::Int,
                dest_local,
                target,
            )?;
            return Ok(true);
        }
        if sign_bit {
            return self.emit_sign_bit_try_from_result(
                mir_bb,
                arg,
                src_unsigned.is_some(),
                dst_unsigned.is_some(),
                &owner,
                td,
                dest_local,
                target,
            );
        }
        if unsigned_narrow {
            let Some(dst_max) = dst_umax else {
                return Ok(false);
            };
            let bb_id = self.emit_bb(mir_bb);
            let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
                let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(result.clone()),
                    kind,
                });
                result
            };
            let max = push_op(&mut self.graph, OpKind::ConstUInt(dst_max));
            let disc = push_op(
                &mut self.graph,
                OpKind::BinOp {
                    op: "uint_gt".to_string(),
                    lhs: arg.clone(),
                    rhs: max,
                    result_ty: ValueType::Int,
                },
            );
            let payload_owner =
                Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
            self.emit_tagged_pair_aggregate_typed(
                mir_bb,
                &owner,
                &payload_owner,
                disc,
                arg,
                ValueType::Unsigned,
                dest_local,
                target,
            )?;
            return Ok(true);
        }
        if dst_char {
            if src_unsigned.is_none() {
                return Ok(false);
            }
            let bb_id = self.emit_bb(mir_bb);
            let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
                let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(result.clone()),
                    kind,
                });
                result
            };
            // `from_u32`: below U+D800 every unsigned value is a scalar.
            let disc = if src_umax.is_some_and(|m| m < 0xD800) {
                push_op(&mut self.graph, OpKind::ConstInt(0))
            } else {
                let max = push_op(&mut self.graph, OpKind::ConstUInt(0x10FFFF));
                let too_big = push_op(
                    &mut self.graph,
                    OpKind::BinOp {
                        op: "uint_gt".to_string(),
                        lhs: arg.clone(),
                        rhs: max,
                        result_ty: ValueType::Int,
                    },
                );
                let smin = push_op(&mut self.graph, OpKind::ConstUInt(0xD800));
                let ge_surr = push_op(
                    &mut self.graph,
                    OpKind::BinOp {
                        op: "uint_ge".to_string(),
                        lhs: arg.clone(),
                        rhs: smin,
                        result_ty: ValueType::Int,
                    },
                );
                let smax = push_op(&mut self.graph, OpKind::ConstUInt(0xDFFF));
                let le_surr = push_op(
                    &mut self.graph,
                    OpKind::BinOp {
                        op: "uint_le".to_string(),
                        lhs: arg.clone(),
                        rhs: smax,
                        result_ty: ValueType::Int,
                    },
                );
                let surr = push_op(
                    &mut self.graph,
                    OpKind::BinOp {
                        op: "and".to_string(),
                        lhs: ge_surr,
                        rhs: le_surr,
                        result_ty: ValueType::Int,
                    },
                );
                push_op(
                    &mut self.graph,
                    OpKind::BinOp {
                        op: "or".to_string(),
                        lhs: too_big,
                        rhs: surr,
                        result_ty: ValueType::Int,
                    },
                )
            };
            let payload = push_unichr(&mut self.graph, bb_id, arg);
            let payload_owner =
                Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
            self.emit_tagged_pair_aggregate_typed(
                mir_bb,
                &owner,
                &payload_owner,
                disc,
                payload,
                ValueType::Int,
                dest_local,
                target,
            )?;
            return Ok(true);
        }
        // Dest is a declared Result. Materialize the tagged-pair
        // instance so field reads (`__discriminant` / variant payload)
        // stay type-consistent with that enum, including when a later
        // combinator looks inside the core body. Always-`Ok`: the
        // payload belongs to the `Ok` variant (tag 0).
        let bb_id = self.emit_bb(mir_bb);
        let disc = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::ConstInt(0),
        });
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
        // `rint.py` `unsigned_repr`: an unsigned dest atom stays
        // `Unsigned`. `IntegerRepr.convert_from_to` keeps that signedness
        // on the Ok payload (`emit_tagged_pair_aggregate` hardcodes Int).
        let payload_ty = if dst_unsigned.is_some() {
            ValueType::Unsigned
        } else {
            ValueType::Int
        };
        self.emit_tagged_pair_aggregate_typed(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            arg,
            payload_ty,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// Lower a fallible signed `try_from` core shell to the checked
    /// narrowing shape PyPy writes directly in
    /// `ObjSpace.c_int_w` (`baseobjspace.py`): the value succeeds
    /// exactly when `DST_MIN <= value <= DST_MAX`. Rust carries the two
    /// branches in a `Result<T, TryFromIntError>`, so preserve that source
    /// CFG by materializing `Ok=0` / `Err=1` and leaving the caller's match
    /// arms untouched.
    ///
    /// `i32::try_from(i64)` aliases the i64 carrier as the payload: narrow
    /// integer widths do not have a distinct JIT register bank, and it is
    /// read only on the proven-in-range Ok arm. `i64::try_from(i128)`
    /// (`w_range_iter` one-past bound) uses `longlongmask`
    /// (`rbuiltin.py` `rarith_longlongmask`) so the Ok payload is the
    /// 64-bit signed word. `u32::try_from(i64)` is the unsigned sibling:
    /// `0 <= value <= u32::MAX`, then `r_uint` (`rarithmetic.py`). On a
    /// four-byte target `isize::try_from(i64)` is the same
    /// `i32::MIN..=i32::MAX` check. Other source/destination pairs stay
    /// residual until their own bounds and signedness rules are ported.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_i64_to_i32_try_from(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !Self::int_try_from_callee_path(segments) {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        // `convert::num::<Impl>::try_from` is a generic FunDecl; the
        // instantiation's source width is the call-site operand
        // (`w_range_iter` `i64::try_from(i128)`), not the TypeVar on
        // the template signature.
        let src_atom = match kind {
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .and_then(|fd| fd.signature.inputs.first())
                .and_then(|src| self.tyref_literal_int_atom(src)),
            _ => None,
        }
        .or_else(|| first_arg_ty.and_then(|ty| self.tyref_literal_int_atom(ty)));
        let Some(src_atom) = src_atom else {
            return Ok(false);
        };
        let success_ty = self.tyref_adt_type_arg(dest_ty, 0).or_else(|| {
            self.body
                .locals
                .locals
                .get(dest_local)
                .and_then(|decl| self.tyref_adt_type_arg(&decl.ty, 0))
        });
        let Some(success_ty) = success_ty else {
            return Ok(false);
        };
        let dst_signed = self.tyref_literal_int_atom(&success_ty);
        let dst_unsigned = self.tyref_literal_uint_atom(&success_ty);
        let i128_to_i64 = src_atom == "I128" && dst_signed == Some("I64");
        let i64_to_i32 = matches!(src_atom, "I64" | "Isize") && dst_signed == Some("I32");
        // `u32::MAX` is not a positive `Signed` word on a 32-bit target
        // (`IntegerRepr.convert_from_to`). Take this arm only when the
        // pointer word is 64-bit; otherwise decline.
        let i64_to_u32 = matches!(src_atom, "I64" | "Isize")
            && dst_unsigned == Some("U32")
            && self.try_from_pointer_word_is_64();
        let i64_to_isize_narrow = src_atom == "I64"
            && dst_signed == Some("Isize")
            && self.llbc.target_pointer_size() == Some(4);
        if !i128_to_i64 && !i64_to_i32 && !i64_to_u32 && !i64_to_isize_narrow {
            return Ok(false);
        }
        let result_ty = if self.tyref_adt_def_id(dest_ty).is_some() {
            dest_ty
        } else {
            self.body
                .locals
                .locals
                .get(dest_local)
                .map(|decl| &decl.ty)
                .unwrap_or(dest_ty)
        };
        let Some(def_id) = self.tyref_adt_def_id(result_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let owner = format!(
            "{}{}",
            td.item_meta.name_path_str(),
            tyref_enum_instantiation_suffix(result_ty, self.llbc, self.tombstoned_leaves)
        );
        let bb_id = self.emit_bb(mir_bb);
        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind,
            });
            result
        };
        // Bounds live in the signed word bank (`history.py` `getkind`
        // refuses `SignedLongLongLong`). `i64::MIN`/`MAX` are that bank;
        // a `ConstInt128` bound would not project.
        let (min_v, max_v) = if i128_to_i64 {
            (i64::MIN, i64::MAX)
        } else if i64_to_u32 {
            (0, i64::from(u32::MAX))
        } else {
            (i64::from(i32::MIN), i64::from(i32::MAX))
        };
        let min = push_op(&mut self.graph, OpKind::ConstInt(min_v));
        let below = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "lt".to_string(),
                lhs: arg.clone(),
                rhs: min,
                result_ty: ValueType::Int,
            },
        );
        let max = push_op(&mut self.graph, OpKind::ConstInt(max_v));
        let above = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "gt".to_string(),
                lhs: arg.clone(),
                rhs: max,
                result_ty: ValueType::Int,
            },
        );
        // `c_int_w` joins the two bound tests with `or`
        // (`baseobjspace.py`), so join them with the registered `or_`
        // operator (`operation.py`) rather than with arithmetic: the
        // result is the Result discriminant, 0 in range (Ok), 1 out of range
        // (Err).
        let disc = push_op(
            &mut self.graph,
            OpKind::BinOp {
                op: "or".to_string(),
                lhs: below,
                rhs: above,
                result_ty: ValueType::Int,
            },
        );
        // `i64::try_from(i128)` is in range on the Ok arm, so
        // `longlongmask` is the 64-bit signed word (`rbuiltin.py`).
        // `u32::try_from(i64)` retypes with `r_uint` (`rarithmetic.py`).
        let (payload, payload_ty) = if i128_to_i64 {
            (
                push_op(
                    &mut self.graph,
                    rarithmetic_mask("longlongmask", arg.clone(), ValueType::Int),
                ),
                ValueType::Int,
            )
        } else if i64_to_u32 {
            (
                push_op(
                    &mut self.graph,
                    rarithmetic_mask("r_uint", arg.clone(), ValueType::Unsigned),
                ),
                ValueType::Unsigned,
            )
        } else {
            (arg.clone(), ValueType::Int)
        };
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
        self.emit_tagged_pair_aggregate_typed(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            payload,
            payload_ty,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// `slice::from_ref(&x)` of a GC pointer is `newlist(x)`
    /// (`rlist.py` `rtype_newlist`). A one-element `&[PyObjectRef]` is
    /// the length-prefixed object array, the same `Unsize` of `[x; 1]`
    /// already rewrites.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_slice_from_ref(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !is_slice_from_ref_path(segments) {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        let dest_is_object_slice =
            matches!(
                tyref_object_pointer_slice_mutability(dest_ty, self.llbc),
                Some("Shared" | "Const")
            ) || self.body.locals.locals.get(dest_local).is_some_and(|decl| {
                matches!(
                    tyref_object_pointer_slice_mutability(&decl.ty, self.llbc),
                    Some("Shared" | "Const")
                )
            });
        let arg_is_object_ref =
            first_arg_ty.is_some_and(|ty| tyref_is_shared_ref_to_object_pointer(ty, self.llbc));
        if !dest_is_object_slice && !arg_is_object_ref {
            return Ok(false);
        }
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, GCREF, LowLevelType, Ptr, PtrTarget,
        };
        res.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::gc(GCREF.clone())),
        }))));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::NewList {
                args: vec![arg.clone()],
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Vec::try_reserve_exact(n) -> Result<(), TryReserveError>` is the
    /// fallible half of `ll_newlist_hint` (`rlist.py`). `newlist_hint`
    /// (`objectmodel.py`) is an ExtRegistry; `try_pyobject_vec_with_capacity`
    /// already takes that path. This generic body is inlined, so the std
    /// call has to become operations: an always-`Ok` Result shell whose
    /// `map_err(|_| reservation_failed())` arm stays the MemoryError edge
    /// when a later pass gives the discriminant a runtime value.
    pub(in crate::front::mir) fn try_lower_vec_try_reserve_exact(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if rust_vec_std_leaf(&call_segments_with_template_leaf(segments))
            != Some("try_reserve_exact")
        {
            return Ok(false);
        }
        if args.len() != 2 {
            return Ok(false);
        }
        let success_ty = self.tyref_adt_type_arg(dest_ty, 0).or_else(|| {
            self.body
                .locals
                .locals
                .get(dest_local)
                .and_then(|decl| self.tyref_adt_type_arg(&decl.ty, 0))
        });
        let Some(success_ty) = success_ty else {
            return Ok(false);
        };
        if !is_unit_type(&success_ty, self.llbc) {
            return Ok(false);
        }
        let result_ty = if self.tyref_adt_def_id(dest_ty).is_some() {
            dest_ty
        } else {
            self.body
                .locals
                .locals
                .get(dest_local)
                .map(|decl| &decl.ty)
                .unwrap_or(dest_ty)
        };
        let Some(def_id) = self.tyref_adt_def_id(result_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let owner = format!(
            "{}{}",
            td.item_meta.name_path_str(),
            tyref_enum_instantiation_suffix(result_ty, self.llbc, self.tombstoned_leaves)
        );
        let bb_id = self.emit_bb(mir_bb);
        let disc = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::ConstInt(0),
        });
        let payload = self.emit_unit(bb_id);
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
        self.emit_tagged_pair_aggregate(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            payload,
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// Lower an infallible numeric widening `<i64 as From<u32>>::from(x)` or
    /// `<usize as From<bool>>::from(flag)`
    /// (`core::convert::num::<Impl>::from`, Opaque in the LLBC) to an
    /// identity bind on the destination local.  `From` is implemented in
    /// core only for value-preserving conversions, and a
    /// smaller-than-word unsigned source widens into the word-sized
    /// carrier with no change of value — the same no-op `rarithmetic.py
    /// widen` performs — so no op is emitted, exactly as the always-`Ok`
    /// `usize::try_from` payload binds directly
    /// ([`Lowering::try_lower_usize_try_from`]).  `pyopcode.rs`
    /// `u32_as_i64` is `i64::from(x: u32)`.  Word-or-wider sources keep
    /// the `Call` form (no smaller-than-word identity to fold).
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_num_from(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if crate::front::mir::num_impl_method_leaf(segments) != Some("from") {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let Some(src) = fd.signature.inputs.first() else {
            return Ok(false);
        };
        // Smaller-than-word unsigned sources widen as a value-preserving
        // identity in the word carrier (the same gate
        // `try_lower_usize_try_from` uses). Bool is the RPython BoolRepr
        // sibling: converting it to Unsigned emits `cast_bool_to_uint`
        // through the ordinary `r_uint` builtin (`rbool.py`).
        let src_is_bool = self.value_type_of(src) == ValueType::Bool;
        let src_is_small_uint = matches!(
            self.tyref_literal_uint_atom(src),
            Some("U8" | "U16" | "U32")
        );
        if !src_is_small_uint && !src_is_bool {
            return Ok(false);
        }
        // Destination must be a word-sized integer carrier.  A signed
        // word destination needs the same annotation re-type the cast
        // path applies (the `Rvalue::Cast` unsigned→signed arm): aliasing
        // a `uN` source straight into an `iN` carrier preserves the source
        // `r_uint` annotation and trips the SomeInteger signedness
        // `UnionError` (binaryop.py union) when the value later meets a
        // signed operand.  Route signed destinations through
        // `rarithmetic.intmask` (identity on the i64 carrier, re-types
        // Signed); alias unsigned destinations directly, as upstream
        // `widen` leaves no op.
        let dest_signed_word =
            matches!(self.tyref_literal_int_atom(dest_ty), Some("I64" | "Isize"));
        let dest_unsigned_word =
            matches!(self.tyref_literal_uint_atom(dest_ty), Some("U64" | "Usize"));
        if !dest_signed_word && !dest_unsigned_word {
            return Ok(false);
        }
        let arg = arg.clone();
        let bb_id = self.emit_bb(mir_bb);
        if src_is_bool && dest_unsigned_word {
            let (kind, res) = signedness_retype_op(&mut self.graph, arg, false);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind,
            });
            self.local_var[dest_local] = Some(LocalValue::One(res));
        } else if dest_signed_word {
            let (kind, res) = signedness_retype_op(&mut self.graph, arg, true);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind,
            });
            self.local_var[dest_local] = Some(LocalValue::One(res));
        } else {
            // Identity widen: bind the destination directly to the operand —
            // no op materialized, exactly as upstream `widen` leaves none.
            self.local_var[dest_local] = Some(LocalValue::One(arg));
        }
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `i64::from_le_bytes([u8; 8])` / `u64::from_le_bytes` is the
    /// little-endian integer load `rstruct` / `rffi.cast` emit for a
    /// packed buffer. `from_ne_bytes` is the same load on a little-endian
    /// target. Core integer method bodies are Opaque, so a
    /// residual FunctionPath blocks `unpack_simple_int`. A CCHARP /
    /// int-kind base is a window pointer (`*(&[u8; N])` after the
    /// window recast): `raw_load` of each byte, the same load a window
    /// index uses. `getitem` of CCHARP is `SomeChar` and `lshift` of
    /// that char is blocked. A GC / raw array base keeps
    /// `getarrayitem` + `lshift` + `or`. Signed destinations then
    /// retype (`rarithmetic.py` `intmask`).
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_from_le_bytes(
        &mut self,
        mir_bb: usize,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let leaf = crate::front::mir::num_impl_method_leaf(segments);
        let from_le = leaf == Some("from_le_bytes");
        // Native order is little endian on every target this translator
        // lays out (`cfg!(target_endian = "little")`).
        let from_ne = leaf == Some("from_ne_bytes") && cfg!(target_endian = "little");
        if !from_le && !from_ne {
            return Ok(false);
        }
        let [bytes] = args else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let dest_signed = self
            .tyref_literal_int_atom(dest_ty)
            .or_else(|| self.tyref_literal_int_atom(&fd.signature.output));
        let dest_unsigned = self
            .tyref_literal_uint_atom(dest_ty)
            .or_else(|| self.tyref_literal_uint_atom(&fd.signature.output));
        let (width, signed) = match (dest_signed, dest_unsigned) {
            (Some("I8"), None) => (1u32, true),
            (Some("I16"), None) => (2, true),
            (Some("I32"), None) => (4, true),
            (Some("I64"), None) => (8, true),
            (Some("Isize"), None) => (crate::layout::target_word_size() as u32, true),
            (None, Some("U8")) => (1, false),
            (None, Some("U16")) => (2, false),
            (None, Some("U32")) => (4, false),
            (None, Some("U64")) => (8, false),
            (None, Some("Usize")) => (crate::layout::target_word_size() as u32, false),
            _ => return Ok(false),
        };
        if let Some(src) = fd.signature.inputs.first()
            && let Some((_, array_len)) = tyref_raw_array_parts(src, self.llbc)
        {
            if array_len != u64::from(width) {
                return Ok(false);
            }
        }
        let raw_array = fd
            .signature
            .inputs
            .first()
            .is_some_and(|ty| tyref_raw_array_parts(ty, self.llbc).is_some());
        let (gckind, nolength) = if raw_array {
            (crate::model::ArrayGcKind::Raw, true)
        } else {
            (crate::model::ArrayGcKind::Gc, false)
        };
        let bb_id = self.emit_bb(mir_bb);
        let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
            let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(result.clone()),
                kind,
            });
            result
        };
        let load_raw = self.var_already_ccharp(bytes) || self.var_is_int_kind(bytes);
        let base = if load_raw {
            self.ensure_window_ccharp(mir_bb, bytes.clone())
        } else {
            bytes.clone()
        };
        let mut byte_vars = Vec::with_capacity(width as usize);
        for i in 0..width {
            let idx = push_op(&mut self.graph, OpKind::ConstUInt(u64::from(i)));
            let byte = if load_raw {
                self.emit_window_raw_load(mir_bb, base.clone(), idx)
            } else {
                push_op(
                    &mut self.graph,
                    OpKind::ArrayRead {
                        base: base.clone(),
                        index: idx,
                        item_ty: ValueType::Unsigned,
                        array_type_id: None,
                        array: None,
                        nolength,
                        gckind,
                        pure: true,
                        taken_by_address: false,
                    },
                )
            };
            byte_vars.push(byte);
        }
        let Some(res) = accumulate_from_le_bytes(
            &mut self.graph,
            bb_id,
            &byte_vars,
            signed,
            crate::layout::target_signed_size(),
        ) else {
            return Ok(false);
        };
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Resolve a Result combinator on a receiver local recorded
    /// always-`Ok` (`const_discriminant_locals`, tag 0) to the receiver
    /// variable itself.  A tagged-pair Result dest no longer records
    /// that tag; this intercept remains for any leftover identity-bound
    /// payload local.  Returns `None` for any other callee or a
    /// receiver without the always-`Ok` record, keeping the generic
    /// `Call` form.
    pub(in crate::front::mir) fn expect_on_const_ok(
        &self,
        segments: &[String],
        args: &[Variable],
        arg_locals: &[Option<usize>],
    ) -> Option<Variable> {
        let [first, .., module, impl_seg, leaf] = segments else {
            return None;
        };
        if first.as_str() != "core"
            || module.as_str() != "result"
            || impl_seg.as_str() != "<Impl>"
            || !matches!(
                crate::front::clause_spec::template_callable_leaf(leaf),
                "expect" | "unwrap"
            )
        {
            return None;
        }
        let recv = args.first()?;
        let recv_local = (*arg_locals.first()?)?;
        if *self.const_discriminant_locals.get(&recv_local)? != 0 {
            return None;
        }
        Some(recv.clone())
    }

    /// Resolve the reflexive blanket `Into::into`
    /// (`core::convert::<Impl>::into` where the argument's declared
    /// type equals the destination's) to its operand.  `impl<T>
    /// From<T> for T` makes `x.into()` an identity, but the blanket
    /// fn's body is Opaque in the LLBC so the `Call` form is
    /// permanently unliftable.  Upstream has no counterpart: an
    /// identity conversion never appears as an op in RPython graphs.
    /// Non-reflexive `into` calls (source ≠ destination type) keep
    /// the generic `Call` form.
    pub(in crate::front::mir) fn reflexive_into_alias(
        &self,
        reg: &RegularCall,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        let spelled_blanket = matches!(
            segments,
            [first, .., module, impl_seg, leaf]
                if first == "core"
                    && module == "convert"
                    && impl_seg == "<Impl>"
                    && crate::front::clause_spec::template_callable_leaf(leaf) == "into"
        );
        if !spelled_blanket && !self.callee_is_blanket_into(reg) {
            return None;
        }
        self.identity_self_call_alias(args, first_arg_ty, dest_ty)
    }

    /// The callee is the blanket `impl<T, U: From<T>> Into<U> for T`
    /// method.  Read off the declaration, not the rendered call path: a
    /// monomorphized instance's `Self` is a concrete type, so its path
    /// renders under that type's name.
    pub(in crate::front::mir) fn callee_is_blanket_into(&self, reg: &RegularCall) -> bool {
        if self.callee_template_is(reg, "core::convert::<Impl>::into") {
            return true;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fun_decl_is_convert_into_impl(self.llbc, fd))
    }

    /// The callee is `From::from`: a `CallKind::Trait` on
    /// `core::convert::From`, or a FunDecl that is a method of a
    /// `core::convert::From` impl (`fundecl_is_core_convert_from_from`).
    /// Combined with a string/path-family source and dest this is the
    /// annotation identity the blanket `Into::into` body (`U::from(self)`)
    /// lowers to when the selected `From` impl is Opaque.
    pub(in crate::front::mir) fn callee_is_from_from(&self, reg: &RegularCall) -> bool {
        match &reg.kind {
            CallKind::Trait(v) => trait_payload_path_and_method(v, self.llbc)
                .is_some_and(|(path, method)| path == "core::convert::From" && method == "from"),
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .is_some_and(|fd| fundecl_is_core_convert_from_from(self.llbc, fd)),
            _ => false,
        }
    }

    /// The callee's declaration is named `path`, read off its template name
    /// so a monomorphized instance matches like the generic item.
    pub(in crate::front::mir) fn callee_template_is(&self, reg: &RegularCall, path: &str) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == path)
    }

    /// Resolve the reflexive blanket `IntoIterator::into_iter`
    /// (`core::iter::traits::collect::<Impl>::into_iter`) to its
    /// operand.  `impl<I: Iterator> IntoIterator for I` sets
    /// `IntoIter = Self` and `into_iter(self) -> Self { self }`, so the
    /// call is an identity whenever the receiver type equals the
    /// destination type.  The blanket fn's body is Opaque in the LLBC,
    /// leaving the `Call` form permanently unliftable; an
    /// already-an-iterator `into_iter` never appears as an op in RPython
    /// graphs.  Concrete `IntoIterator` impls (`&[T]` → `slice::Iter`,
    /// `Vec` → `vec::IntoIter`) have receiver ≠ destination and keep the
    /// generic `Call` form.
    pub(in crate::front::mir) fn reflexive_into_iter_alias(
        &self,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        if !call_path_ends_with(
            segments,
            &["iter", "traits", "collect", "<Impl>", "into_iter"],
        ) {
            return None;
        }
        self.identity_self_call_alias(args, first_arg_ty, dest_ty)
    }

    /// Shared resolution for an Opaque blanket-impl call whose receiver
    /// type equals its result type: the call is a no-op, so it resolves
    /// to its sole operand.  Used by the reflexive `Into::into` and
    /// `IntoIterator::into_iter` blanket-impl aliases above.
    pub(in crate::front::mir) fn identity_self_call_alias(
        &self,
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        let [arg] = args else {
            return None;
        };
        let src = self.tyref_body(first_arg_ty?)?;
        let dst = self.tyref_body(dest_ty)?;
        from_trait_args_are_reflexive(&[src.clone(), dst.clone()]).then(|| arg.clone())
    }

    /// Resolve the trait-spelled `Into::into` (`["Into", "into"]` — a
    /// generic-parameter receiver, so Charon cannot select the impl at
    /// the call site) to its operand when the destination is a
    /// string-family value (`alloc::string::String` or the `Wtf8` /
    /// `Wtf8Buf` wrappers).  `impl Into<String>` / `impl Into<Wtf8Buf>`
    /// message parameters (the `PyError` constructor family) reach
    /// `msg.into()` inside the generic body; the annotation model maps
    /// `String`, `str`, `Wtf8` and `Wtf8Buf` to the same string value
    /// (`project_struct_field_type` — `s_unicode0`), matching upstream's
    /// single string type (`rstr.py`), so the conversion is an identity
    /// at the annotation level.  Other destination types keep the
    /// generic `Call` form.
    ///
    /// A monomorphized caller names the selected impl instead: the
    /// blanket `core::convert::<Impl>::into` instance, which is the same
    /// conversion.  That body is `U::from(self)`; when the selected
    /// `From` is Opaque (`From<&str> for String`, `From<String> for
    /// PathBuf`) the inner call residualizes as `["From", "from"]` and
    /// takes the same alias when source and dest are both string- or
    /// os-path-family (`rpath.py` `s_Str0`). `From<Vec<u8>> for OsString`
    /// keeps the Call.
    pub(in crate::front::mir) fn trait_into_string_alias(
        &self,
        reg: &RegularCall,
        segments: &[String],
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        let spelled_into =
            matches!(segments, [trait_seg, leaf] if trait_seg == "Into" && leaf == "into");
        let spelled_from =
            matches!(segments, [trait_seg, leaf] if trait_seg == "From" && leaf == "from");
        let from_call = spelled_from || self.callee_is_from_from(reg);
        let into_call = spelled_into || self.callee_is_blanket_into(reg);
        if !from_call && !into_call {
            return None;
        }
        let [arg] = args else {
            return None;
        };
        if !tyref_is_string_or_os_path_family(dest_ty, self.llbc) {
            return None;
        }
        if from_call || tyref_is_os_path_family(dest_ty, self.llbc) {
            let src = first_arg_ty?;
            if !tyref_is_string_or_os_path_family(src, self.llbc) {
                return None;
            }
        }
        Some(arg.clone())
    }

    /// Resolve the WTF-8 string wrappers `Wtf8::new(&str) -> &Wtf8` and
    /// `Wtf8Buf::from_string(String) -> Wtf8Buf`, and the reverse reinterpret
    /// `wtf8_key_as_str_unchecked(&Wtf8) -> &str`, to their sole string
    /// argument.  Rust's `&str` / `String` / `Wtf8` / `Wtf8Buf` all map
    /// to the single immutable rpy_string value (`project_struct_field_type`
    /// — `s_unicode0`, matching upstream's one string type in `rstr.py`),
    /// so the wrap is an identity at the annotation level; the boxing the
    /// callers want (`box_str_constant`) happens downstream on the bound
    /// value.  The `Wtf8` bodies are Opaque in the LLBC (external
    /// `rustpython_wtf8` crate), leaving the generic `Call` permanently
    /// unliftable; `wtf8_key_as_str_unchecked` is a pyre free fn whose
    /// `from_utf8_unchecked` body is likewise left unlifted by folding the
    /// call away.  It is matched by leaf name because its qualified path
    /// (`pyre_object::dictmultiobject::wtf8_key_as_str_unchecked`) differs
    /// between the defining-crate LLBC and a cross-crate caller.
    pub(in crate::front::mir) fn wtf8_string_identity_alias(
        &self,
        segments: &[String],
        args: &[Variable],
    ) -> Option<Variable> {
        let [arg] = args else {
            return None;
        };
        let is_wrap = wtf8_string_identity_segments(segments);
        let is_str_reinterpret =
            matches!(segments, [.., leaf] if leaf == "wtf8_key_as_str_unchecked");
        (is_wrap || is_str_reinterpret).then(|| arg.clone())
    }
}

/// Little-endian byte fold. Signed values narrower than `lltype.Signed`
/// apply `unpack_int` (`make_int_unpacker.unpack_int`): the high byte
/// `x >= 128` subtracts 256 before the shift. Pointer width is not this
/// width: wasm32 Signed is 8 while the pointer is 4, so i32 / isize still
/// sign-extend. i64 / Signed-width signed and every unsigned width keep
/// the unsigned fold plus `intmask` for signed dests.
fn accumulate_from_le_bytes(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    byte_vars: &[Variable],
    signed: bool,
    signed_lltype_width: usize,
) -> Option<Variable> {
    let width = byte_vars.len() as u32;
    if width == 0 {
        return None;
    }
    let narrow_signed = signed && (width as usize) < signed_lltype_width;
    let acc_ty = if narrow_signed {
        ValueType::Int
    } else {
        ValueType::Unsigned
    };
    let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
        let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind,
        });
        result
    };
    let mut acc: Option<Variable> = None;
    for (i, byte) in byte_vars.iter().enumerate() {
        let mut term_src = byte.clone();
        if narrow_signed && i + 1 == width as usize {
            // `unpack_int`: signed high byte `x >= 128` → `x -= 256`.
            let seven = push_op(graph, OpKind::ConstUInt(7));
            let sign = push_op(
                graph,
                OpKind::BinOp {
                    op: "rshift".to_string(),
                    lhs: term_src.clone(),
                    rhs: seven,
                    result_ty: ValueType::Unsigned,
                },
            );
            let eight = push_op(graph, OpKind::ConstUInt(8));
            let adj = push_op(
                graph,
                OpKind::BinOp {
                    op: "lshift".to_string(),
                    lhs: sign,
                    rhs: eight,
                    result_ty: ValueType::Unsigned,
                },
            );
            term_src = push_op(
                graph,
                OpKind::BinOp {
                    op: "sub".to_string(),
                    lhs: term_src,
                    rhs: adj,
                    result_ty: acc_ty.clone(),
                },
            );
        }
        let term = if i == 0 {
            term_src
        } else {
            let shift = push_op(graph, OpKind::ConstUInt(u64::from(8 * i as u32)));
            push_op(
                graph,
                OpKind::BinOp {
                    op: "lshift".to_string(),
                    lhs: term_src,
                    rhs: shift,
                    result_ty: acc_ty.clone(),
                },
            )
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => push_op(
                graph,
                OpKind::BinOp {
                    op: "or".to_string(),
                    lhs: prev,
                    rhs: term,
                    result_ty: acc_ty.clone(),
                },
            ),
        });
    }
    let acc = acc?;
    if signed {
        let (kind, recast) = signedness_retype_op(graph, acc, true);
        graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(recast.clone()),
            kind,
        });
        Some(recast)
    } else {
        Some(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CallTarget, FunctionGraph, OpKind};

    fn eval_startblock(graph: &FunctionGraph, result: &Variable) -> i64 {
        let mut vals: std::collections::HashMap<Variable, i64> = std::collections::HashMap::new();
        let block = graph.block(graph.startblock);
        for op in &block.operations {
            let dest = op.result.clone().expect("unpack op defines a result");
            let value = match &op.kind {
                OpKind::ConstUInt(n) => *n as i64,
                OpKind::ConstInt(n) => *n,
                OpKind::BinOp { op, lhs, rhs, .. } => {
                    let l = *vals.get(lhs).expect("lhs");
                    let r = *vals.get(rhs).expect("rhs");
                    match op.as_str() {
                        "rshift" => ((l as u64) >> (r as u32)) as i64,
                        "lshift" => l.wrapping_shl(r as u32),
                        "sub" => l.wrapping_sub(r),
                        "or" => (l as u64 | r as u64) as i64,
                        other => panic!("unexpected binop {other}"),
                    }
                }
                OpKind::Call { target, args, .. } => {
                    let name = match target {
                        CallTarget::FunctionPath { segments, .. } => segments.last(),
                        _ => None,
                    };
                    assert_eq!(name.map(String::as_str), Some("intmask"));
                    *vals
                        .get(&args[0].clone().into_variable())
                        .expect("intmask arg")
                }
                other => panic!("unexpected unpack op {other:?}"),
            };
            vals.insert(dest, value);
        }
        *vals.get(result).expect("unpack result")
    }

    fn unpack_le_with(bytes: &[u8], signed: bool, signed_lltype_width: usize) -> i64 {
        let mut graph = FunctionGraph::new("from_le_bytes");
        let bb = graph.startblock;
        let byte_vars: Vec<Variable> = bytes
            .iter()
            .map(|b| {
                graph
                    .push_op_var(bb, OpKind::ConstUInt(u64::from(*b)), true)
                    .expect("byte")
            })
            .collect();
        let result =
            accumulate_from_le_bytes(&mut graph, bb, &byte_vars, signed, signed_lltype_width)
                .expect("non-empty unpack");
        eval_startblock(&graph, &result)
    }

    fn unpack_le(bytes: &[u8], signed: bool) -> i64 {
        unpack_le_with(bytes, signed, crate::layout::target_signed_size())
    }

    #[test]
    fn from_le_bytes_sign_extends_i8_i16_i32() {
        assert_eq!(unpack_le(&[0xff], true), -1);
        assert_eq!(unpack_le(&[0xff, 0xff], true), -1);
        assert_eq!(unpack_le(&[0x00, 0x80], true), -32768);
        assert_eq!(unpack_le(&[0xff, 0xff, 0xff, 0xff], true), -1);
        assert_eq!(unpack_le(&[0x00, 0x00, 0x00, 0x80], true), i32::MIN as i64);
    }

    #[test]
    fn from_le_bytes_sign_extends_i32_on_wasm32_and_native_signed() {
        let wasm32_signed = crate::layout::signed_size_for("wasm32", 4);
        assert_eq!(wasm32_signed, 8);
        assert_eq!(unpack_le_with(&[0xff; 4], true, wasm32_signed), -1);
        let native_signed = crate::layout::signed_size_for("x86_64", 8);
        assert_eq!(native_signed, 8);
        assert_eq!(unpack_le_with(&[0xff; 4], true, native_signed), -1);
    }
}
