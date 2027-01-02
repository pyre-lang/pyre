//! Constant folding of globals and const bodies.

use super::*;

impl<'a> Lowering<'a> {
    /// Resolve a global `def_id` to its fully-qualified path segments
    /// via the reader's `global_decls` table.
    ///
    /// Statics local to one function can share a leaf.
    /// Charon stores the disambiguator as the `u64` of `NameSeg::Ident`;
    /// [`static_key_segments`] keeps it, so a `HostStaticAddrs` row names
    /// one of them.
    pub(in crate::front::mir) fn global_segments(
        &self,
        mir_bb: usize,
        def_id: u64,
    ) -> Result<Vec<String>, LowerError> {
        self.llbc
            .global_by_id(def_id)
            .map(|g| static_key_segments(&g.item_meta.name))
            .ok_or_else(|| {
                LowerError::Schema(format!(
                    "bb{mir_bb}: Place::Global references unknown GlobalDecl id {def_id}"
                ))
            })
    }

    /// Emit the inline `RangeInclusive::new(lo, hi)` a promoted
    /// `(a..=b)` constant becomes once its AnonConst init is folded.
    pub(in crate::front::mir) fn emit_promoted_int_range_inclusive(
        &mut self,
        mir_bb: usize,
        lo: i64,
        hi: i64,
        place_ty: &TyRef,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let lo_v = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(lo_v.clone()),
            kind: OpKind::ConstInt(lo),
        });
        let hi_v = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(hi_v.clone()),
            kind: OpKind::ConstInt(hi),
        });
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        // Owner-qualified associated-function spelling
        // `unspecialized_fun_segments` emits for `RangeInclusive::new`
        // (`ops::range::RangeInclusive::new`).
        let result_ty = self.value_type_of(place_ty);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(["ops", "range", "RangeInclusive", "new"]),
                args: crate::model::call_args(vec![lo_v.clone(), hi_v.clone()]),
                result_ty,
            },
        });
        res
    }

    /// Inner `Place::Global` of an `AnonConst` whose initializer only copies
    /// that global (`FunDecl::is_global_initializer` / PromotedConst).
    pub(in crate::front::mir) fn anon_const_copied_global(&self, def_id: u64) -> Option<Place> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("AnonConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        let inner = promoted_const_copied_global(&body)?;
        if inner_global_id(&inner) == def_id {
            return None;
        }
        Some(inner)
    }

    /// Fold an `AnonConst` whose initializer is pure constant construction
    /// (`_1 = const C; _0 = &_1`, a fieldless-enum `Aggregate`, a literal).
    pub(in crate::front::mir) fn anon_const_literal_op(&self, def_id: u64) -> Option<OpKind> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("AnonConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        if let Some(value) = promoted_const_copied_const(&body)
            && let Ok(decoded) = decode_constant(self.llbc, &value)
        {
            return Some(decoded_const_to_op(decoded));
        }
        const_eval_init_body(self.llbc, &body)
    }

    /// Fold a `NamedConst` global (Rust `const`) whose initializer is a
    /// single literal assignment to its `ConstInt` / `ConstBool` /
    /// `ConstFloat` value.  `None` for statics (`global_kind` ≠
    /// `NamedConst`), absent initializers, or any non-trivial init body
    /// (a computed const keeps the accessor path so it is not
    /// mis-evaluated here).
    ///
    /// A foreign `const` is recorded `Opaque` in the caller's LLBC, so
    /// this also resolves the same path from the defining crate's harvest
    /// (seeded while that crate's artefact is loaded).  A `libc` errno
    /// constant is not harvested: its initializer is opaque and the host
    /// `libc` value is not the target's (`EAGAIN` is 35 on macOS and 11
    /// on Linux and wasm). Leave that read residual.
    pub(in crate::front::mir) fn fold_named_const_global(&self, def_id: u64) -> Option<OpKind> {
        fold_named_const_on_llbc(self.llbc, def_id).or_else(|| {
            let gd = self.llbc.global_by_id(def_id)?;
            if gd.global_kind_str() != Some("NamedConst") {
                return None;
            }
            named_const_fold_for_path(gd.item_meta.name_path_str())
        })
    }

    /// Emit a folded named constant as a value. A `char` constant goes
    /// through [`Self::emit_decoded_const`] (`bookkeeper.py`
    /// `immutablevalue` `SomeUnicodeCodePoint`), the same two ops a
    /// char literal uses.
    pub(in crate::front::mir) fn emit_named_const_value(
        &mut self,
        mir_bb: usize,
        def_id: u64,
        place_ty: &TyRef,
    ) -> Option<Variable> {
        let decoded = decoded_named_const_on_llbc(self.llbc, def_id).or_else(|| {
            let inner = named_const_promoted_in_anon(self.llbc, def_id)?;
            decoded_named_const_on_llbc(self.llbc, inner)
        });
        let const_op = if decoded.is_none() {
            self.fold_named_const_global(def_id).or_else(|| {
                let inner = named_const_promoted_in_anon(self.llbc, def_id)?;
                self.fold_named_const_global(inner)
                    .or_else(|| self.const_eval_global(inner))
            })
        } else {
            None
        };
        if decoded.is_none() && const_op.is_none() {
            return None;
        }
        let bb_id = self.emit_bb(mir_bb);
        if let Some(decoded) = decoded {
            return Some(self.emit_decoded_const(bb_id, decoded));
        }
        let const_op = const_op?;
        Some(self.emit_const_op_for_place(bb_id, place_ty, const_op))
    }

    /// Emit a folded `OpKind` as a place value. A `char` place with
    /// `ConstInt` is the same UniChar pair a char literal uses
    /// (`bookkeeper.py` `immutablevalue` `SomeUnicodeCodePoint`).
    pub(in crate::front::mir) fn emit_const_op_for_place(
        &mut self,
        bb_id: crate::model::BlockId,
        place_ty: &TyRef,
        op: OpKind,
    ) -> Variable {
        if tyref_is_char(place_ty, self.llbc)
            && let OpKind::ConstInt(code) = op
            && let Ok(code) = u32::try_from(code)
        {
            return self.emit_decoded_const(bb_id, DecodedConst::UniChar(code));
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        // FixedSizeListRepr.prepare_const allocates a GcArray of the
        // converted items. An instance item is represented by OBJECTPTR.
        if let OpKind::ConstPrebuilt { value, .. } = &op
            && let PrebuiltConst::List(items) = value.as_ref()
            && matches!(
                items.first(),
                Some(PrebuiltConst::Variant { .. } | PrebuiltConst::Struct { .. })
            )
        {
            res.set_concretetype(Some(super::ptr_gcarray_lltype(
                crate::translator::rtyper::rclass::OBJECTPTR.clone(),
            )));
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: op,
        });
        res
    }

    /// Pointer type of a `NamedConst` whose initializer is `null_mut()` /
    /// `null()`, optionally passed through `Atomic*::new`. `lltype.nullptr(T)`
    /// is a prebuilt constant; the read lowers as the inline spelling does.
    pub(in crate::front::mir) fn named_const_null_ptr_ty(&self, def_id: u64) -> Option<TyRef> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("NamedConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        let blocks = body.body();
        let n_blocks = blocks.len();
        let mut bb = 0usize;
        let mut cur: Option<u64> = None;
        let mut ty: Option<TyRef> = None;
        for _ in 0..n_blocks {
            let block = blocks.get(bb)?;
            for stmt in &block.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::StorageLive(_)) | Ok(StmtKind::StorageDead(_)) => {}
                    _ => return None,
                }
            }
            match block.term_ref(self.llbc) {
                Ok(TermKind::Call { call, target, .. }) if cur.is_none() => {
                    if !call.args.is_empty() {
                        return None;
                    }
                    let CallFunc::Regular(reg) = &call.func else {
                        return None;
                    };
                    let path = regular_call_name_path(reg, self.llbc)?;
                    if !is_core_ptr_null_fun_path(&path) {
                        return None;
                    }
                    let PlaceKind::Local(n) = call.dest.kind else {
                        return None;
                    };
                    cur = Some(n);
                    ty = Some(call.dest.ty.clone());
                    bb = *target as usize;
                }
                Ok(TermKind::Call { call, target, .. }) => {
                    let cur_local = cur?;
                    if call.args.len() != 1 {
                        return None;
                    }
                    let place = match &call.args[0] {
                        Operand::Move(p) | Operand::Copy(p) => p,
                        Operand::Const(_) => return None,
                    };
                    let PlaceKind::Local(src) = place.kind else {
                        return None;
                    };
                    if src != cur_local {
                        return None;
                    }
                    let CallFunc::Regular(reg) = &call.func else {
                        return None;
                    };
                    if !self.is_atomic_new_identity(reg) {
                        return None;
                    }
                    let PlaceKind::Local(m) = call.dest.kind else {
                        return None;
                    };
                    cur = Some(m);
                    bb = *target as usize;
                }
                Ok(TermKind::Goto { target }) if cur.is_some() => {
                    bb = *target as usize;
                }
                Ok(TermKind::Return) => {
                    let cur_local = cur?;
                    return (cur_local == 0).then_some(ty?);
                }
                _ => return None,
            }
        }
        None
    }

    /// Fold a `NamedConst` global whose initializer builds a fixed-size
    /// array of integer literals (`OP_STACKDEL: [i32; N] = [c0, c1, …]`),
    /// or borrows that literal (`HEX: &[u8; N] = b"..."`),
    /// into the synthetic prebuilt-constant-array define-op the adapter
    /// re-folds to `Constant(list)`
    /// (`flowspace_adapter.rs::is_const_int_array_define`).  A
    /// module-level constant array is a prebuilt `Constant(ll_array)`
    /// whose `arr[i]` runtime-index read is a foldable `getarrayitem`
    /// (the `ArrayRead` the `Index` projection arm emits); baking the
    /// literals here lets that read resolve against a constant base
    /// instead of a residual accessor `Call` no registry can bind.
    ///
    /// Accepts only the exact `_0 = [c0, c1, …]; return` shape, or the
    /// borrow spelling Charon emits for a byte string:
    ///
    /// ```text
    /// _array = [c0, c1, …]
    /// _borrow = &_array
    /// _0 = move _borrow
    /// return
    /// ```
    ///
    /// The array operands must all be integer literals and control flow may
    /// contain only linear `Goto`s to a `Return`.  Anything richer (computed
    /// elements, non-integer items, a `Repeat` fill, an extra assignment)
    /// returns `None` and keeps the residual accessor path; so does a foreign
    /// const whose init body Charon left opaque (no readable body to bake).
    pub(in crate::front::mir) fn fold_named_const_int_array_global(
        &self,
        def_id: u64,
    ) -> Option<OpKind> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("NamedConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        let mut array: Option<(u64, Vec<i64>)> = None;
        let mut borrow: Option<(u64, u64)> = None;
        let mut return_alias: Option<u64> = None;
        let forward_blocks = forward_reachable_mask(self.llbc, &body);
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::StorageLive(_))
                    | Ok(StmtKind::StorageDead(_))
                    | Ok(StmtKind::PlaceMention(_))
                    | Ok(StmtKind::Borrowck(_)) => {}
                    Ok(StmtKind::Assign(place, Rvalue::Aggregate(kind, operands))) => {
                        // Only a fixed-size `Array` aggregate of integer
                        // literals; a `Repeat` fill or an Adt aggregate is
                        // out of scope, as is a second array definition.
                        let PlaceKind::Local(dst) = place.kind else {
                            return None;
                        };
                        if aggregate_ctor_name(kind) != "Array" || array.is_some() {
                            return None;
                        }
                        let mut vals = Vec::with_capacity(operands.len());
                        for op in operands {
                            let Operand::Const(value) = op else {
                                return None;
                            };
                            let n = match decode_constant(self.llbc, value).ok()? {
                                DecodedConst::Int(n) => n,
                                // Current Charon preserves a byte-string
                                // aggregate's `u8` bank. The RPython
                                // prebuilt ll_array constant uses the same
                                // signed integer literal carrier after the
                                // checked, value-preserving conversion.
                                DecodedConst::UInt(n) => i64::try_from(n).ok()?,
                                _ => return None,
                            };
                            vals.push(n);
                        }
                        array = Some((dst, vals));
                    }
                    Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) => {
                        let (PlaceKind::Local(dst), PlaceKind::Local(source)) =
                            (&place.kind, &source.kind)
                        else {
                            return None;
                        };
                        if borrow.replace((*dst, *source)).is_some() {
                            return None;
                        }
                    }
                    Ok(StmtKind::Assign(place, Rvalue::Use(operand, _)))
                        if matches!(place.kind, PlaceKind::Local(0)) =>
                    {
                        let source = match operand {
                            Operand::Copy(place) | Operand::Move(place) => match place.kind {
                                PlaceKind::Local(source) => source,
                                _ => return None,
                            },
                            Operand::Const(_) => return None,
                        };
                        if return_alias.replace(source).is_some() {
                            return None;
                        }
                    }
                    // Any other statement means the array is computed, or
                    // the borrow escapes through a shape we cannot prove.
                    _ => return None,
                }
            }
            match block.term_ref(self.llbc) {
                Ok(TermKind::Return) | Ok(TermKind::Goto { .. }) => {}
                _ => return None,
            }
        }
        let (array_local, items) = array?;
        match (borrow, return_alias) {
            // Direct fixed-size array constant: `_0 = [..]`.
            (None, None) if array_local == 0 => {}
            // Borrowed byte-string constant: `_borrow = &_array; _0 = _borrow`.
            (Some((borrow_local, borrowed_local)), Some(returned_local))
                if borrowed_local == array_local && returned_local == borrow_local => {}
            _ => return None,
        }
        // The annotator infers the list's element type from the baked
        // literals, so an empty array carries no element type; leave it
        // to the residual path.
        if items.is_empty() {
            return None;
        }
        let mut segments = Vec::with_capacity(items.len() + 1);
        segments.push("__const_int_array".to_string());
        for n in items {
            segments.push(n.to_string());
        }
        Some(OpKind::Call {
            target: CallTarget::function_path(segments),
            args: Vec::new(),
            result_ty: ValueType::Ref(None),
        })
    }

    /// Immutable aggregate `NamedConst` (`find_global` → `const(value)`).
    /// The constant that the linked artefacts share comes first: every read
    /// of it is the one object.
    ///
    /// `Constant.foldable` holds for a value that nothing changes. A use of a
    /// Rust constant is a copy, so a body that writes into a place of the
    /// constant's type may write into that copy, and the one object cannot
    /// stand for it.
    pub(in crate::front::mir) fn eval_named_const_prebuilt_global(
        &self,
        def_id: u64,
        ty: &TyRef,
    ) -> Option<OpKind> {
        if writes_into_type(self.llbc, self.body, ty) {
            return None;
        }
        attached_foldable_lit(self.llbc, def_id)
            .filter(|op| matches!(op, OpKind::ConstPrebuilt { .. }))
            .or_else(|| named_const_prebuilt_op(self.llbc, def_id))
    }

    /// Fold a `NamedConst` global whose initializer is a fixed-size array
    /// of string literals (`SRE_FLAG_NAMES: [&str; 9] = ["re.TEMPLATE", …]`)
    /// into `__const_str_array`. `interp_sre.py FLAG_NAMES` is a prebuilt
    /// list; `repr_w` enumerates it. The residual accessor call has no
    /// registry entry (`SRE_FLAG_NAMES` is a const, not a function).
    ///
    /// Same `_0 = [c0, c1, …]; return` shape as
    /// [`Self::fold_named_const_int_array_global`]. Mixes of non-string
    /// elements, a `::` in a literal (FunctionPath cannot carry it), or a
    /// richer init body stay on the residual accessor.
    pub(in crate::front::mir) fn fold_named_const_str_array_global(
        &self,
        def_id: u64,
    ) -> Option<OpKind> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("NamedConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        let mut array: Option<(u64, Vec<String>)> = None;
        for block in body.body() {
            for stmt in &block.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::StorageLive(_))
                    | Ok(StmtKind::StorageDead(_))
                    | Ok(StmtKind::PlaceMention(_))
                    | Ok(StmtKind::Borrowck(_)) => {}
                    Ok(StmtKind::Assign(place, Rvalue::Aggregate(kind, operands))) => {
                        let PlaceKind::Local(dst) = place.kind else {
                            return None;
                        };
                        if aggregate_ctor_name(kind) != "Array" || array.is_some() {
                            return None;
                        }
                        let mut vals = Vec::with_capacity(operands.len());
                        for op in operands {
                            let Operand::Const(value) = op else {
                                return None;
                            };
                            let DecodedConst::Str(s) = decode_constant(self.llbc, value).ok()?
                            else {
                                return None;
                            };
                            if s.contains("::") {
                                return None;
                            }
                            vals.push(s);
                        }
                        array = Some((dst, vals));
                    }
                    _ => return None,
                }
            }
            match block.term_ref(self.llbc) {
                Ok(TermKind::Return) | Ok(TermKind::Goto { .. }) => {}
                _ => return None,
            }
        }
        let (array_local, items) = array?;
        if array_local != 0 || items.is_empty() {
            return None;
        }
        let mut segments = Vec::with_capacity(items.len() + 1);
        segments.push("__const_str_array".to_string());
        segments.extend(items);
        Some(OpKind::Call {
            target: CallTarget::function_path(segments),
            args: Vec::new(),
            result_ty: ValueType::Ref(None),
        })
    }

    /// A `NamedConst` whose initializer is one call to a const fn that
    /// builds a fixed integer array (`PTWOTABLE = make_ptwotable()`).
    /// `rbigint.py` `ptwotable` is a prebuilt list; the same
    /// `__const_int_array` define-op [`Self::fold_named_const_int_array_global`]
    /// emits for a literal aggregate is what an index read folds against.
    /// A const fn body Charon left as a loop is not that literal shape, so
    /// evaluate it. Anything the evaluator cannot prove stays a residual
    /// accessor.
    pub(in crate::front::mir) fn fold_const_fn_int_array_global(
        &self,
        def_id: u64,
    ) -> Option<OpKind> {
        const_fn_int_array_op(self.llbc, def_id)
    }

    /// Integer items of a `NamedConst` whose init is `&[integer]`.
    ///
    /// `rgc.py copy_struct_item` reads that associated slice's `is_empty`
    /// as the length; empty is a real value (`Some([])`), unlike
    /// [`const_fn_int_array_op`] which drops empty arrays.
    pub(in crate::front::mir) fn eval_named_const_int_array(
        &self,
        def_id: u64,
    ) -> Option<Vec<i64>> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("NamedConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        eval_const_int_array(self.llbc, &self.llbc.fn_by_id(init_id)?.unstructured()?, 0)
    }

    pub(in crate::front::mir) fn static_addr_op(&self, segments: &[String]) -> Option<OpKind> {
        let full = segments.join("::");
        let stripped = strip_crate_prefix(&full);
        for (key, addr) in self.static_addrs.refs {
            if static_key_matches(&full, &stripped, key) {
                return Some(OpKind::ConstRefAddr(*addr));
            }
        }
        None
    }

    /// Refs-row kind of a Global path. `None` when the path has no refs row.
    pub(in crate::front::mir) fn static_ref_kind_of(
        &self,
        segments: &[String],
    ) -> Option<crate::StaticRefKind> {
        let full = segments.join("::");
        let stripped = strip_crate_prefix(&full);
        self.static_addrs.refs.iter().find_map(|(key, _)| {
            static_key_matches(&full, &stripped, key)
                .then_some(self.static_addrs.ref_kind_for_key(key))
        })
    }

    /// An immutable `static` is a prebuilt constant
    /// (`bookkeeper.py immutablevalue`). Host-registered addresses
    /// already won via [`Self::static_addr_op`]; this lane is the
    /// identity of the declaration itself, never a residual
    /// `FunctionPath` of the static's symbolic path.
    pub(in crate::front::mir) fn immutable_static_prebuilt_op(
        &self,
        def_id: u64,
    ) -> Option<OpKind> {
        let g = self.llbc.global_by_id(def_id)?;
        if !immutable_static_is_prebuilt_table(self.llbc, g) {
            return None;
        }
        Some(OpKind::ConstRefAddr(immutable_static_sentinel_addr(def_id)))
    }

    /// Address of an immutable `static`, including interior-mut
    /// `Cell` / `UnsafeCell` / atomic bindings. The value is not a
    /// prebuilt constant (`immutable_static_is_prebuilt_table`); the
    /// address is still the place to load or store through.
    ///
    /// `FnPtrCell<F>` stays off this lane: it has a dedicated
    /// `static_addr_op` arm. `OnceLock<T>` uses this sentinel when no
    /// refs row matches (`cache.py Cache.getorbuild` of a fromcache
    /// singleton that the host table does not register).
    pub(in crate::front::mir) fn immutable_static_addr_op(&self, def_id: u64) -> Option<OpKind> {
        let g = self.llbc.global_by_id(def_id)?;
        if !global_is_immutable_static(g) {
            return None;
        }
        if global_tyref(g).is_some_and(|ty| tyref_is_fnptrcell(&ty, self.llbc)) {
            return None;
        }
        Some(OpKind::ConstRefAddr(immutable_static_sentinel_addr(def_id)))
    }

    /// Peel `Deref` projections to an immutable `static` Global.
    pub(in crate::front::mir) fn place_peels_to_immutable_static_id(
        &self,
        place: &Place,
    ) -> Option<u64> {
        self.place_peels_to_any_immutable_static(place)
            .filter(|&id| {
                self.llbc
                    .global_by_id(id)
                    .is_some_and(|g| immutable_static_is_prebuilt_table(self.llbc, g))
            })
    }

    /// Peel `Deref` projections to any immutable `static`, including
    /// interior-mut `Cell` / `UnsafeCell` / atomic bindings. The value
    /// is not a prebuilt constant; the address is still the place.
    pub(in crate::front::mir) fn place_peels_to_any_immutable_static(
        &self,
        place: &Place,
    ) -> Option<u64> {
        let mut current = place;
        for _ in 0..8 {
            match &current.kind {
                PlaceKind::Global { id, .. } => {
                    let g = self.llbc.global_by_id(*id)?;
                    return global_is_immutable_static(g).then_some(*id);
                }
                PlaceKind::Projection(inner, ProjectionElem::Atom(s)) if s == "Deref" => {
                    current = inner;
                }
                PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                    if v.as_str() == Some("Deref") =>
                {
                    current = inner;
                }
                _ => return None,
            }
        }
        None
    }

    /// Whether `def_id` is an immutable prebuilt instance of a configured
    /// JIT-driver receiver type.
    ///
    /// `GraphTransformConfig::jitdriver_receiver_roots` is the front-to-
    /// codewriter registration of the types whose marker methods are handled
    /// by `jit_marker_key_from_target`.  Match that set against the global's
    /// declared ADT path, not against any particular global binding, so every
    /// driver instance gets the same constant treatment.
    pub(in crate::front::mir) fn is_jitdriver_named_const(&self, def_id: u64, ty: &TyRef) -> bool {
        let Some(global) = self.llbc.global_by_id(def_id) else {
            return false;
        };
        if global.global_kind_str() != Some("NamedConst") {
            return false;
        }
        let Some(type_path) = tyref_node(ty, self.llbc)
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
            .and_then(adt_node_def_id)
            .and_then(|id| self.llbc.type_by_id(id))
            .map(|decl| decl.item_meta.name_path_str())
        else {
            return false;
        };
        let stripped = strip_crate_prefix(&type_path);
        self.jitdriver_receiver_roots
            .iter()
            .any(|root| static_key_matches(&type_path, &stripped, root))
    }

    /// Value of an immutable size `const` baked at build time
    /// (`HostStaticAddrs.int_values`).  The initializer is a
    /// `size_of::<T>()` the front-end cannot evaluate from the LLBC
    /// (Charon leaves the target-dependent layout symbolic), so the
    /// driver captures its compile-time value and the read folds to the
    /// same `ConstInt` an inline integer literal produces — rather than a
    /// 0-arg accessor call no registry resolves.  The value is identical
    /// at the call site (the JIT is native: host target == runtime
    /// target).
    pub(in crate::front::mir) fn static_int_value_op(&self, segments: &[String]) -> Option<OpKind> {
        let full = segments.join("::");
        let stripped = strip_crate_prefix(&full);
        for (key, value) in self.static_addrs.int_values {
            if static_key_matches(&full, &stripped, key) {
                return Some(OpKind::ConstInt(*value));
            }
        }
        None
    }

    /// Address of a `pytypes`-bucket host static — a class singleton
    /// (`&SLICE_TYPE`, `&INT_TYPE`, …).  The `Global` reader lowers these
    /// to a `__cast_instance_intrinsic[<root>]` narrow of the raw address
    /// (a typed instance pointer) rather than the bare `ConstInt` the
    /// `refs` siblings avoid: a class static is the same kind of value
    /// as the `(*obj).ob_type` field-read it is compared against, so it
    /// must type `SomeInstance(<root>)` for `rtype_is_` (pointer
    /// identity) to lower the `ob_type == &TYPE` chain
    /// (`is_slice` / `is_cell` / `is_range`).
    ///
    /// The bucket carries only the address; the root comes from the
    /// static's own declared type at the read site (`tyref_class_root`),
    /// so a host crate whose class root is not pyre's `PyType` — the
    /// `charon-corpus` `CelClass` — narrows to its own root rather than
    /// being stamped with pyre's.
    pub(in crate::front::mir) fn pytype_static_addr(&self, segments: &[String]) -> Option<i64> {
        let full = segments.join("::");
        let stripped = strip_crate_prefix(&full);
        self.static_addrs
            .pytypes
            .iter()
            .find(|(key, _)| static_key_matches(&full, &stripped, key))
            .map(|(_, addr)| *addr)
    }

    /// The class singleton a `PyreClassPyTypeOf::PYTYPE` read names,
    /// resolved through the impl's IDENTITY rather than through its
    /// rendered path.
    ///
    /// `#[pyre_class]` gives one `PyType` address two names — the static,
    /// and this associated const — and Charon renders the const's path
    /// `<module>::<Impl>::PYTYPE`, dropping the impl id
    /// ([`ItemMeta::trait_impl_id`]). That rendering is not injective, so
    /// [`Self::pytype_static_addr`]'s key matching cannot serve this
    /// family: a key that named one class here would name every class in
    /// its module.
    ///
    /// So this never consults a path. It reads the global's own impl id,
    /// takes that impl's `Self` type, and looks the owning ADT up in the
    /// struct-keyed bucket — the translation of
    /// `Bookkeeper.getdesc(Constant(pyobj))`, which resolves a prebuilt by
    /// the object rather than by any spelling of it, and of
    /// `rclass.InstanceRepr.convert_const_exact`, which caches one
    /// prebuilt structure per object in an `identity_dict`. It is the
    /// contract [`crate::translator::rtyper::cutover`] already imitates
    /// for functions, applied to prebuilt data.
    ///
    /// `None` for any global that is not a trait-impl associated const,
    /// whose impl has no resolvable `Self` ADT, or whose ADT owns no
    /// class singleton — each of which leaves the ordinary path-keyed
    /// handling below to answer.
    pub(in crate::front::mir) fn pytype_addr_by_impl_identity(&self, def_id: u64) -> Option<i64> {
        let global = self.llbc.global_by_id(def_id)?;
        let item_path = global.item_meta.name_path_str();
        let impl_id = global.item_meta.trait_impl_id()?;
        let row = self.llbc.trait_impl_by_id(impl_id)?;
        let trait_id = row.get("impl_trait")?.get("id")?.as_u64()?;
        let trait_path = self.llbc.trait_by_id(trait_id)?.item_meta.name_path_str();
        // The impl identity names the OWNER, not which associated item was
        // read.  `PyreClassPyTypeOf` also defines `DESCRIPTOR`, `PYNAME`, and
        // the CPython flag constants; mapping any of those to the owner's
        // PyType address would reinterpret a `PyreClassDescriptor`/scalar as
        // `PyType`.  Select the exact trait item first, then use identity only
        // for the part it actually proves: which class owns that `PYTYPE`.
        if !is_class_pytype_assoc_const(&item_path, &trait_path) {
            return None;
        }
        // `impl_trait.generics.types[0]` is the `Self` of `impl Trait for
        // Self`. Charon puts it first whatever else the trait is generic
        // over, so this is the implementing type, not a trait parameter.
        let self_ty: TyRef = serde_json::from_value(
            row.get("impl_trait")?
                .get("generics")?
                .get("types")?
                .as_array()?
                .first()?
                .clone(),
        )
        .ok()?;
        let node = strip_ty_wrappers(tyref_node(&self_ty, self.llbc)?, self.llbc)?;
        let struct_path = self
            .llbc
            .type_by_id(adt_node_def_id(node)?)?
            .item_meta
            .name_path_str();
        // Compared with [`path_eq_ignoring_raw`], not `==`: this key is
        // spelled by `module_path!()` on the host side and so keeps a
        // raw-identifier `r#`, while the `name_path()` just read is
        // Charon's canonical `DefPath` ident and has dropped it.  A class
        // under `mod r#struct` would otherwise never match.
        let stripped = strip_crate_prefix(&struct_path);
        self.static_addrs
            .pytypes_by_struct
            .iter()
            .find(|(key, _)| {
                path_eq_ignoring_raw(key, &struct_path) || path_eq_ignoring_raw(key, &stripped)
            })
            .map(|(_, addr)| *addr)
    }

    /// Evaluate a global's initializer to its literal when the body is
    /// the trivial `_0 = <literal>; return` shape.  The read then
    /// lowers to the same `Const*` op an inline literal produces —
    /// flow graphs carry module-level constants as `Constant(value)`,
    /// so config bools like `WITHPREBUILTINT` constant-fold their
    /// guarded branches instead of minting a synthetic 0-arg call no
    /// registry can resolve.  Aggregates and any `Call` other than
    /// `core::mem::size_of` / `align_of` return `None` and keep the
    /// Call fallback.
    ///
    /// A defining crate's initializer is absent from a dependent
    /// artefact (`opacity: Foreign`). After the local body and the
    /// `core::num` associated-const lanes fail, fold to the literal
    /// harvested from the crate that owns the const.
    pub(in crate::front::mir) fn const_eval_global(&self, def_id: u64) -> Option<OpKind> {
        let g = self.llbc.global_by_id(def_id)?;
        // Only an immutable, non-thread-local global folds to its init
        // literal.  A `static mut` is written at runtime and a
        // thread-local holds a per-thread value, so a post-init read of
        // either must reach the live accessor, not the initialiser.  (A
        // by-value read carries no address identity, so an immutable
        // `static`'s literal is safe to inline here even when its address
        // is taken elsewhere.)  `global_kind` does not distinguish
        // `static mut` from `static`, so the mutability comes from the
        // `static mut` keyword in Charon's recorded `source_text`.
        if global_is_thread_local(g) {
            return None;
        }
        if global_source_text_is_static_mut(g) {
            return None;
        }
        let local = crate::front::llbc_hints::marker_init_fun_id(g)
            .and_then(|init_id| self.llbc.fn_by_id(init_id))
            .and_then(|fd| {
                if let Some(u) = fd.unstructured() {
                    const_eval_init_body(self.llbc, &u)
                } else {
                    const_eval_core_num_associated_const(self.llbc, def_id)
                        .and_then(const_lit_to_op)
                }
            });
        local.or_else(|| {
            attached_foldable_lit(self.llbc, def_id)
                .filter(|op| !matches!(op, OpKind::ConstPrebuilt { .. }))
        })
    }

    /// Fold a `NamedConst` global whose initializer is exactly
    /// `size_of::<T>()` / `align_of::<T>()` to the concrete byte size /
    /// alignment Charon resolved for `T`'s layout.  The const's value is
    /// a build-time `usize` of the extraction target, so folding it to
    /// a `ConstUInt` removes the residual accessor call the layout-size
    /// consts (`FUNCTION_OBJECT_SIZE`, `W_DICT_OBJECT_SIZE`, …) otherwise
    /// lower to (a `FunctionPath` the rtyper cannot register).
    /// `const_eval_size_align_call` / `const_lit_to_op` already harvest
    /// the same initializer as `ConstUInt`; this lane must match so
    /// `bookkeeper.immutablevalue` / `SomeInteger(unsigned=True)`
    /// (`rarithmetic.py` `r_uint`) agrees with a `usize` FUNC argument.
    ///
    /// Accepts only the *exact* shape — `_0` (the const's value) is written
    /// once, by a single `size_of`/`align_of` call, unconditionally — and
    /// returns `None` for anything richer so it keeps the residual accessor
    /// path, mirroring the strict single-statement acceptance in
    /// [`Self::const_eval_global`].  Rejected:
    ///   * a `Switch` terminator (data-dependent control flow), so the call
    ///     can never be made conditional;
    ///   * any statement that assigns `_0` (a computed value such as
    ///     `size_of::<A>() + size_of::<B>()`, whose `+` writes `_0`);
    ///   * a second `_0`-defining call, or a `_0`-defining call to any
    ///     function other than `size_of`/`align_of`;
    ///   * a body with no `Return`.
    ///     Linear `Goto`s and panic-cleanup terminators (`Abort`,
    ///     `UnwindResume`, `Drop`, `Assert`), plus calls and assignments that
    ///     do *not* write `_0`, are permitted: none of them define the const
    ///     value, so with no `Switch` the single `size_of` call is its
    ///     unconditional sole definer.  Primitive widths (`usize`, `u64`, …),
    ///     thin pointers, tuples, and structs whose Charon offsets did not
    ///     resolve fold through the same lane as an inline `size_of` /
    ///     `align_of` call (`llmemory.sizeof`).
    pub(in crate::front::mir) fn fold_size_const_global(
        &self,
        def_id: u64,
    ) -> Result<Option<OpKind>, LowerError> {
        let Some(gd) = self.llbc.global_by_id(def_id) else {
            return Ok(None);
        };
        if gd.global_kind_str() != Some("NamedConst") {
            return Ok(None);
        }
        let Some(init_id) = crate::front::llbc_hints::marker_init_fun_id(gd) else {
            return Ok(None);
        };
        let Some(body) = self.llbc.fn_by_id(init_id).and_then(|fd| fd.unstructured()) else {
            return Ok(None);
        };

        // The single `size_of`/`align_of` call that defines `_0`, captured
        // as `(want_align, type_argument)`.  `term()`/`stmt_kind()` return
        // owned values, so the type expression is cloned out of the call.
        let mut found: Option<(bool, serde_json::Value)> = None;
        let mut saw_return = false;
        let forward_blocks = forward_reachable_mask(self.llbc, &body);
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::StorageLive(_))
                    | Ok(StmtKind::StorageDead(_))
                    | Ok(StmtKind::PlaceMention(_))
                    | Ok(StmtKind::Borrowck(_)) => {}
                    // A statement writing `_0` means the value is computed,
                    // not the bare `size_of`/`align_of` call result.
                    Ok(StmtKind::Assign(place, _)) if matches!(place.kind, PlaceKind::Local(0)) => {
                        return Ok(None);
                    }
                    // An assignment to a temporary cannot reach `_0` without
                    // an `_0` write we already reject, so it is inert here.
                    Ok(StmtKind::Assign(_, _)) => {}
                    // `Assert` statements and anything unparsed: bail.
                    _ => return Ok(None),
                }
            }
            match block.term_ref(self.llbc) {
                // Data-dependent control flow or an unreadable terminator:
                // the const value would not be the unconditional size_of.
                Ok(TermKind::Switch { .. }) | Ok(TermKind::Unknown) | Err(_) => {
                    return Ok(None);
                }
                Ok(TermKind::Return) => saw_return = true,
                Ok(TermKind::Call { call, .. })
                    if matches!(call.dest.kind, PlaceKind::Local(0)) =>
                {
                    let CallFunc::Regular(reg) = &call.func else {
                        return Ok(None);
                    };
                    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                        return Ok(None);
                    };
                    let Some(fd) = self.llbc.fn_by_id(*id) else {
                        return Ok(None);
                    };
                    let want_align = match fd.item_meta.name_path_str() {
                        "core::mem::size_of" | "std::mem::size_of" => false,
                        "core::mem::align_of" | "std::mem::align_of" => true,
                        // `_0` defined by some other function: not a bare
                        // size_of/align_of const.
                        _ => return Ok(None),
                    };
                    // A second `_0`-defining call makes the value
                    // order-dependent; only a single one is foldable.
                    if found.is_some() {
                        return Ok(None);
                    }
                    let Some(ty) = size_align_call_type_arg(fd, &reg.generics).cloned() else {
                        return Ok(None);
                    };
                    found = Some((want_align, ty));
                }
                // `Goto` / `Abort` / `UnwindResume` / `Drop` / `Assert`, and
                // any call that does not define `_0`: linear continuation or
                // panic cleanup, none of which write the const value.
                Ok(_) => {}
            }
        }
        let Some((want_align, ty)) = found else {
            return Ok(None);
        };
        if !saw_return {
            return Ok(None);
        }
        let Some(n) = self.size_align_const_uint(want_align, &ty)? else {
            return Ok(None);
        };
        Ok(Some(OpKind::ConstUInt(n)))
    }

    /// Fold a `NamedConst` whose initializer computes an integer and wraps
    /// it in a single-field ADT (`from_bits_retain` + `Aggregate`).
    ///
    /// `bitflags!` associated consts (`impl Flags { const NAME: Self =
    /// Self::from_bits_retain(1 << k) }`) compile to that shape. The init
    /// function is a Transparent Unstructured body, so the numeric value
    /// is in the LLBC; [`const_eval_init_body`] follows the wrapper Call
    /// and the Aggregate. Foreign-crate consts whose init is `Opaque`
    /// still miss this lane.
    pub(in crate::front::mir) fn fold_transparent_int_const_global(
        &self,
        def_id: u64,
    ) -> Option<OpKind> {
        let gd = self.llbc.global_by_id(def_id)?;
        if gd.global_kind_str() != Some("NamedConst") {
            return None;
        }
        let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
        let body = self.llbc.fn_by_id(init_id)?.unstructured()?;
        const_eval_init_body(self.llbc, &body)
    }

    /// `size_of` / `align_of` return `usize`. Fold that width as
    /// `ConstUInt` (`const_lit_to_op` of `ConstLit::UInt`; annotator
    /// `SomeInteger(unsigned=True)`).
    pub(in crate::front::mir) fn size_align_const_uint(
        &self,
        want_align: bool,
        ty: &serde_json::Value,
    ) -> Result<Option<u64>, LowerError> {
        let Some(n) = self.size_align_const_from_tyexpr(want_align, ty)? else {
            return Ok(None);
        };
        Ok(u64::try_from(n).ok())
    }

    /// The build-time byte size / alignment of a `size_of` / `align_of`
    /// type argument, shared by [`Self::fold_size_const_global`] (the
    /// NamedConst-initializer form) and the inline `size_of`/`align_of` call
    /// fold in [`Self::lower_call`].
    ///
    /// Mirrors `llmemory.sizeof` (`llmemory.py`): a symbolic constant the
    /// codewriter folds from the type, not a residual call. Delegates to
    /// [`size_align_of_tyexpr`].
    pub(in crate::front::mir) fn size_align_const_from_tyexpr(
        &self,
        want_align: bool,
        ty: &serde_json::Value,
    ) -> Result<Option<i64>, LowerError> {
        // A `cachedgraph` copy (`specialize.py`) is a separate graph whose
        // types are the call's concrete arguments. A generic helper body
        // still spells `align_of::<GcEntries<K, V>>()` with depth-0
        // `TypeVar`s; substitute those so `llmemory.sizeof` folds.
        let substituted = if self.spec_body
            && !(self.spec_types.is_empty() && self.spec_const_generics.is_empty())
        {
            let mut value = ty.clone();
            crate::front::clause_spec::substitute_type_vars(
                &mut value,
                self.llbc,
                self.spec_types,
                self.spec_const_generics,
            );
            Some(value)
        } else {
            None
        };
        let ty = substituted.as_ref().unwrap_or(ty);
        if let Some(adt) = self.resolve_tyexpr_to_adt_def_id(ty) {
            // Read the layout for the build's `TARGET` (empty for the host
            // extraction target), propagating a missing target sidecar error
            // on a graph USE (`size_align_for_target`).
            let target = layout_target();
            if let Some(decl) = self.llbc.type_by_id(adt)
                && let Some((size, align)) = decl.size_align_for_target(self.llbc, target)?
            {
                let value = if want_align { align } else { size };
                if let Some(value) = value {
                    return Ok(i64::try_from(value).ok());
                }
            }
        }
        Ok(size_align_of_tyexpr(self.llbc, want_align, ty).and_then(|v| i64::try_from(v).ok()))
    }
}

const PREBUILT_EVAL_DEPTH: usize = 8;
const PREBUILT_CFG_STEPS: usize = 64;

/// Immutable aggregate `NamedConst` (`find_global` → `const(value)`).
pub(in crate::front::mir) fn eval_named_const_prebuilt_on_llbc(
    llbc: &Llbc,
    def_id: u64,
) -> Option<std::sync::Arc<PrebuiltConst>> {
    eval_named_const_prebuilt_at(llbc, def_id, 0)
}

/// [`eval_named_const_prebuilt_on_llbc`] as the definition of the constant.
fn named_const_prebuilt_op(llbc: &Llbc, def_id: u64) -> Option<OpKind> {
    let value = eval_named_const_prebuilt_on_llbc(llbc, def_id)?;
    Some(OpKind::ConstPrebuilt {
        key: PrebuiltGlobalKey {
            crate_name: llbc.crate_name().to_string(),
            def_id,
        },
        value,
    })
}

/// Whether `body` changes a part of a place of type `ty`: it assigns to a
/// projection of one, or borrows one or a part of one mutably.
fn writes_into_type(llbc: &Llbc, body: &Unstructured, ty: &TyRef) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let is_ty = |place: &Place| {
        tyref_node(&place.ty, llbc)
            .is_some_and(|other| types_equal_after_subst(node, other, &[], llbc))
    };
    let is_inside = |place: &Place| {
        let mut place = place;
        while let PlaceKind::Projection(inner, _) = &place.kind {
            if is_ty(inner) {
                return true;
            }
            place = inner;
        }
        false
    };
    let mut writes = false;
    for_each_assigned_place(llbc, body, |place| writes |= is_inside(place));
    writes
        || mutably_borrowed_places(llbc, body)
            .into_iter()
            .any(|place| is_ty(place) || is_inside(place))
}

/// Whether another artefact reads `value` as this prebuilt constant. A number
/// is a literal, and an array of numbers or strings is what the
/// `__const_int_array` / `__const_str_array` lanes make of it.
fn prebuilt_is_shared(value: &PrebuiltConst) -> bool {
    match value {
        PrebuiltConst::Struct { .. } | PrebuiltConst::Variant { .. } => true,
        PrebuiltConst::List(items) => items.first().is_some_and(prebuilt_is_shared),
        _ => false,
    }
}

fn eval_named_const_prebuilt_at(
    llbc: &Llbc,
    def_id: u64,
    depth: usize,
) -> Option<std::sync::Arc<PrebuiltConst>> {
    if depth >= PREBUILT_EVAL_DEPTH {
        return None;
    }
    let gd = llbc.global_by_id(def_id)?;
    if gd.global_kind_str() != Some("NamedConst") {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
    let init = llbc.fn_by_id(init_id)?;
    let Some(body) = init.unstructured() else {
        return match attached_foldable_lit(llbc, def_id)? {
            OpKind::ConstPrebuilt { value, .. } => Some(value),
            _ => None,
        };
    };
    if !tyref_is_known_immutable_const(&init.signature.output, llbc, 0) {
        return None;
    }
    if let Some(ret) = body.locals.locals.iter().find(|local| local.index == 0)
        && !tyref_is_known_immutable_const(&ret.ty, llbc, 0)
    {
        return None;
    }
    let value = eval_prebuilt_const_body(llbc, &body, prebuilt_locals_buf(&body), depth)?;
    Some(std::sync::Arc::new(value))
}

fn eval_prebuilt_const_body(
    llbc: &Llbc,
    body: &Unstructured,
    mut locals: Vec<Option<PrebuiltConst>>,
    depth: usize,
) -> Option<PrebuiltConst> {
    if depth >= PREBUILT_EVAL_DEPTH {
        return None;
    }
    let mut bb = 0usize;
    for _ in 0..PREBUILT_CFG_STEPS {
        let block = body.body().get(bb)?;
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(_))
                | Ok(StmtKind::StorageDead(_))
                | Ok(StmtKind::PlaceMention(_))
                | Ok(StmtKind::Borrowck(_)) => {}
                Ok(StmtKind::Assign(place, rvalue)) => {
                    let PlaceKind::Local(dst) = place.kind else {
                        return None;
                    };
                    let value = eval_prebuilt_rvalue(llbc, &locals, place, rvalue, depth)?;
                    *prebuilt_local_slot(&mut locals, dst)? = Some(value);
                }
                _ => return None,
            }
        }
        match block.term_ref(llbc) {
            Ok(TermKind::Goto { target }) => bb = *target as usize,
            Ok(TermKind::Return) => return locals.get(0)?.clone(),
            Ok(TermKind::Call { call, target, .. }) => {
                let value = eval_prebuilt_call(llbc, call, &locals, depth)?;
                let PlaceKind::Local(dst) = call.dest.kind else {
                    return None;
                };
                *prebuilt_local_slot(&mut locals, dst)? = Some(value);
                bb = *target as usize;
            }
            Ok(TermKind::Switch { discr, targets }) => {
                let case = match eval_prebuilt_operand(llbc, &locals, discr, depth)? {
                    PrebuiltConst::Bool(flag) => i64::from(flag),
                    PrebuiltConst::Int(n) => n,
                    PrebuiltConst::UInt(n) => n as i64,
                    _ => return None,
                };
                bb = prebuilt_switch_target(targets, case)? as usize;
            }
            _ => return None,
        }
    }
    None
}

fn prebuilt_switch_target(targets: &SwitchTargets, case: i64) -> Option<u64> {
    let (arms, default) = match targets {
        SwitchTargets::If(then_bb, else_bb) => {
            return Some(if case != 0 { *then_bb } else { *else_bb });
        }
        SwitchTargets::SwitchInt(_, arms, default) => (arms, default),
    };
    for (scalar, target) in arms {
        let scalar = scalar.get("Scalar").unwrap_or(scalar);
        if crate::front::llbc_hints::scalar_pair_i64(scalar)? == case {
            return Some(*target);
        }
    }
    Some(*default)
}

fn eval_prebuilt_call(
    llbc: &Llbc,
    call: &CallPayload,
    caller_locals: &[Option<PrebuiltConst>],
    depth: usize,
) -> Option<PrebuiltConst> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let callee = llbc.fn_by_id(*id)?;
    let body = callee.unstructured()?;
    let arg_count = usize::try_from(body.locals.arg_count).ok()?;
    if call.args.len() != arg_count {
        return None;
    }
    let mut callee_locals = prebuilt_locals_buf(&body);
    for (i, arg) in call.args.iter().enumerate() {
        let value = eval_prebuilt_operand(llbc, caller_locals, arg, depth)?;
        let index = u64::try_from(i + 1).ok()?;
        *prebuilt_local_slot(&mut callee_locals, index)? = Some(value);
    }
    eval_prebuilt_const_body(llbc, &body, callee_locals, depth + 1)
}

fn eval_prebuilt_rvalue(
    llbc: &Llbc,
    locals: &[Option<PrebuiltConst>],
    dest: &Place,
    rvalue: &Rvalue,
    depth: usize,
) -> Option<PrebuiltConst> {
    if let Some(op) = rvalue_unsize_operand(rvalue) {
        return eval_prebuilt_operand(llbc, locals, op, depth);
    }
    match rvalue {
        Rvalue::Use(op, _) => eval_prebuilt_operand(llbc, locals, op, depth),
        Rvalue::Ref { place, .. } => {
            let n = place_alias_local(place)?;
            locals.get(n as usize)?.clone()
        }
        Rvalue::RawPtr { .. } => None,
        Rvalue::Discriminant(place) => match eval_prebuilt_place(llbc, locals, place, depth)? {
            PrebuiltConst::Variant { tag, .. } => Some(PrebuiltConst::Int(tag)),
            _ => None,
        },
        Rvalue::Aggregate(kind, operands) => {
            if aggregate_ctor_name(kind) == "Array" {
                let mut items = Vec::with_capacity(operands.len());
                for op in operands {
                    items.push(eval_prebuilt_operand(llbc, locals, op, depth)?);
                }
                return Some(PrebuiltConst::List(items));
            }
            eval_prebuilt_enum_aggregate(llbc, dest, kind, operands, locals, depth)
                .or_else(|| eval_prebuilt_adt_aggregate(llbc, dest, kind, operands, locals, depth))
        }
        _ => None,
    }
}

/// `Some(6)` or `None` of an `Option<i32>`: the instance of the variant class
/// that the same expression constructs in a function (`resolve_aggregate_adt`).
///
/// Only an enum with numbers for all its payloads is an instance in every
/// case. A payload that is itself an enum without payloads is that enum's
/// discriminant integer. One without a payload is `PrebuiltConst::Int` of
/// its discriminant (`aggregate_fieldless_enum_discriminant` /
/// `AggregateShape::Discriminant`), and a pointer, a string or a nonzero
/// integer in an `Option` is the payload word itself.
fn eval_prebuilt_enum_aggregate(
    llbc: &Llbc,
    dest: &Place,
    kind: &serde_json::Value,
    operands: &[Operand],
    locals: &[Option<PrebuiltConst>],
    depth: usize,
) -> Option<PrebuiltConst> {
    let adt = kind.as_object()?.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let head_adt = head.as_object();
    let decl = llbc.type_by_id(match head.as_u64() {
        Some(id) => id,
        None => type_decl_ref_adt_id(head_adt?)?,
    })?;
    let TypeDeclKind::Enum(variants) = &decl.kind else {
        return None;
    };
    let index = adt.get(1)?.as_u64()?;
    let variant = variants.get(usize::try_from(index).ok()?)?;
    if type_decl_is_fieldless_enum(decl, llbc) {
        return eval_prebuilt_fieldless_enum_variant(variant, index);
    }
    let tag = i64::try_from(index).ok()?;
    if variant.fields.len() != operands.len()
        || variant.discriminant_i64().is_some_and(|value| value != tag)
        || tyref_option_fieldless_niche(&dest.ty, llbc).is_some()
    {
        return None;
    }
    let dest_adt = tyref_adt_map(&dest.ty, llbc);
    let instance = concrete_instantiation_adt(head_adt, dest_adt, llbc);
    let owner = instance.map(|adt| serde_json::json!({ "Adt": adt.clone() }));
    let use_site = |key| {
        owner
            .as_ref()
            .map_or(&[][..], |o| adt_use_site_arg_slice(o, key))
    };
    let is_number = |field: &TyRef| {
        let ty = crate::front::clause_spec::subst_tyref(
            field,
            llbc,
            use_site("types"),
            use_site("const_generics"),
        );
        tyref_fieldless_enum_def(&ty, llbc).is_some()
            || (tyref_node(&ty, llbc).is_some_and(|node| json_ty_is_copy_scalar(node, llbc))
                && !tyref_is_char(&ty, llbc))
    };
    if !variants
        .iter()
        .flat_map(|variant| &variant.fields)
        .all(|field| is_number(&field.ty))
    {
        return None;
    }
    let tombstoned = tombstoned_leaves_of(llbc);
    let suffix = instance.and_then(|adt| adt_head_instantiation_suffix(adt, llbc, tombstoned));
    let enum_root = enum_ctor_class_identity(
        decl.item_meta.name_path_str(),
        suffix.as_deref(),
        tombstoned,
    );
    let mut fields = Vec::with_capacity(operands.len());
    for (i, (field, op)) in variant.fields.iter().zip(operands).enumerate() {
        let name = field
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
        fields.push((name, eval_prebuilt_operand(llbc, locals, op, depth)?));
    }
    Some(PrebuiltConst::Variant {
        enum_root,
        variant: variant.name.clone(),
        tag,
        fields,
    })
}

/// Construction of a fieldless-enum variant is the discriminant integer
/// the same expression lowers to (`aggregate_fieldless_enum_discriminant`).
fn eval_prebuilt_fieldless_enum_variant(
    variant: &VariantDecl,
    index: u64,
) -> Option<PrebuiltConst> {
    let tag = variant
        .discriminant_i64()
        .or_else(|| i64::try_from(index).ok())?;
    Some(PrebuiltConst::Int(tag))
}

fn eval_prebuilt_adt_aggregate(
    llbc: &Llbc,
    dest: &Place,
    kind: &serde_json::Value,
    operands: &[Operand],
    locals: &[Option<PrebuiltConst>],
    depth: usize,
) -> Option<PrebuiltConst> {
    let decl = const_adt_aggregate_decl(llbc, kind)?;
    if type_decl_is_closure_env(decl) {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    if operands.len() != fields.len() {
        return None;
    }
    if integer_newtype_inner_field_structural(decl, fields, llbc).is_some() {
        let index = unique_positional_nonzst_field_index(fields, llbc)?;
        return eval_prebuilt_operand(llbc, locals, operands.get(index)?, depth);
    }
    let class_root = tyref_class_root_with(&dest.ty, llbc, tombstoned_leaves_of(llbc))
        .unwrap_or_else(|| {
            class_identity_spelling(decl.item_meta.name_path_str(), tombstoned_leaves_of(llbc))
        });
    let mut out = Vec::with_capacity(fields.len());
    for (i, (field, op)) in fields.iter().zip(operands.iter()).enumerate() {
        if field_is_zst(&field.ty, llbc) {
            continue;
        }
        let name = field
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
        let value = eval_prebuilt_operand(llbc, locals, op, depth)?;
        // A tagged `Option` field is two fields of the struct, not an object.
        if matches!(value, PrebuiltConst::Variant { .. }) {
            return None;
        }
        out.push((name, value));
    }
    Some(PrebuiltConst::Struct {
        class_root,
        fields: out,
    })
}

fn eval_prebuilt_operand(
    llbc: &Llbc,
    locals: &[Option<PrebuiltConst>],
    operand: &Operand,
    depth: usize,
) -> Option<PrebuiltConst> {
    match operand {
        Operand::Const(value) => prebuilt_from_const_expr(llbc, value),
        Operand::Copy(place) | Operand::Move(place) => {
            eval_prebuilt_place(llbc, locals, place, depth)
        }
    }
}

fn eval_prebuilt_place(
    llbc: &Llbc,
    locals: &[Option<PrebuiltConst>],
    place: &Place,
    depth: usize,
) -> Option<PrebuiltConst> {
    match &place.kind {
        PlaceKind::Local(n) => locals.get(*n as usize)?.clone(),
        PlaceKind::Projection(inner, elem) if elem.label() == "Deref" => {
            eval_prebuilt_place(llbc, locals, inner, depth)
        }
        PlaceKind::Projection(inner, elem) => {
            let PrebuiltConst::Variant { tag, fields, .. } =
                eval_prebuilt_place(llbc, locals, inner, depth)?
            else {
                return None;
            };
            let ProjectionElem::Tagged(payload) = elem else {
                return None;
            };
            let field = payload.get("Field")?.as_array()?;
            if field.first()?.as_u64() != u64::try_from(tag).ok() {
                return None;
            }
            let index = usize::try_from(field.get(1)?.as_u64()?).ok()?;
            Some(fields.into_iter().nth(index)?.1)
        }
        PlaceKind::Global { id, .. } => eval_global_const_lit(llbc, *id, depth + 1)
            .and_then(prebuilt_from_const_lit)
            .or_else(|| {
                eval_named_const_prebuilt_at(llbc, *id, depth + 1).map(|value| (*value).clone())
            }),
        _ => None,
    }
}

fn prebuilt_from_const_expr(llbc: &Llbc, value: &serde_json::Value) -> Option<PrebuiltConst> {
    if let Some(kind) = llbc.const_expr_kind(value)
        && let Some(obj) = kind.as_object()
        && (obj.contains_key("Opaque")
            || obj.contains_key("VTableRef")
            || obj.contains_key("TraitConst")
            || obj.contains_key("FnDef")
            || obj.contains_key("Ptr")
            || obj.contains_key("Ref"))
    {
        return None;
    }
    prebuilt_from_decoded(decode_constant(llbc, value).ok()?)
}

fn prebuilt_from_decoded(decoded: DecodedConst) -> Option<PrebuiltConst> {
    match decoded {
        DecodedConst::Int(n) => Some(PrebuiltConst::Int(n)),
        DecodedConst::UInt(n) => Some(PrebuiltConst::UInt(n)),
        DecodedConst::Bool(b) => Some(PrebuiltConst::Bool(b)),
        DecodedConst::Float(bits) => Some(PrebuiltConst::Float(bits)),
        DecodedConst::Str(s) => Some(PrebuiltConst::ByteStr(s.into_bytes())),
        _ => None,
    }
}

fn prebuilt_from_const_lit(lit: ConstLit) -> Option<PrebuiltConst> {
    match lit {
        ConstLit::Int(n) => Some(PrebuiltConst::Int(n)),
        ConstLit::UInt(n) => Some(PrebuiltConst::UInt(n)),
        ConstLit::Bool(b) => Some(PrebuiltConst::Bool(b)),
        ConstLit::Float(bits) => Some(PrebuiltConst::Float(bits)),
        ConstLit::Str(s) => Some(PrebuiltConst::ByteStr(s.into_bytes())),
        _ => None,
    }
}

fn rvalue_unsize_operand(rvalue: &Rvalue) -> Option<&Operand> {
    match rvalue {
        Rvalue::UnaryOp(kind, op) if operator_name(kind) == Some("Cast") => {
            let payload = kind.as_object()?.get("Cast")?;
            if payload.get("Unsize").is_some() || payload.as_str() == Some("Unsize") {
                Some(op)
            } else {
                None
            }
        }
        Rvalue::Cast(kind, op, _)
            if kind.get("Unsize").is_some() || kind.as_str() == Some("Unsize") =>
        {
            Some(op)
        }
        _ => None,
    }
}

fn place_alias_local(place: &Place) -> Option<u64> {
    match &place.kind {
        PlaceKind::Local(n) => Some(*n),
        PlaceKind::Projection(inner, elem) if elem.label() == "Deref" => place_alias_local(inner),
        _ => None,
    }
}

fn prebuilt_locals_buf(body: &Unstructured) -> Vec<Option<PrebuiltConst>> {
    let n = body
        .locals
        .locals
        .iter()
        .map(|local| local.index as usize)
        .max()
        .map(|m| m + 1)
        .unwrap_or(0)
        .max(body.locals.locals.len());
    vec![None; n]
}

fn prebuilt_local_slot(
    locals: &mut Vec<Option<PrebuiltConst>>,
    index: u64,
) -> Option<&mut Option<PrebuiltConst>> {
    let i = usize::try_from(index).ok()?;
    if i >= locals.len() {
        locals.resize(i + 1, None);
    }
    locals.get_mut(i)
}

fn tyref_is_known_immutable_const(ty: &TyRef, llbc: &Llbc, depth: usize) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| json_ty_is_known_immutable_const(node, llbc, depth))
}

fn json_ty_is_known_immutable_const(node: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > PREBUILT_EVAL_DEPTH {
        return false;
    }
    let Some(peeled) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = peeled.as_ref();
    if json_ty_is_copy_scalar(node, llbc) {
        return true;
    }
    let Some(obj) = node.as_object() else {
        return false;
    };
    if let Some(inner) = obj
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
    {
        return json_ty_is_known_immutable_const(inner, llbc, depth + 1);
    }
    if let Some(inner) = obj
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        return json_ty_is_known_immutable_const(inner, llbc, depth + 1);
    }
    if let Some(inner) = obj
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        return json_ty_is_known_immutable_const(inner, llbc, depth + 1);
    }
    if let Some(inner) = obj
        .get("Array")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        return json_ty_is_known_immutable_const(inner, llbc, depth + 1);
    }
    let builtin = obj
        .get("Adt")
        .and_then(|adt| adt.get("builtin"))
        .and_then(serde_json::Value::as_str);
    if builtin == Some("Str") {
        return true;
    }
    if builtin == Some("Tuple") {
        let Some(types) = obj
            .get("Adt")
            .and_then(|adt| adt.get("generics"))
            .and_then(|g| g.get("types"))
            .and_then(serde_json::Value::as_array)
        else {
            return false;
        };
        return types
            .iter()
            .all(|ty| json_ty_is_known_immutable_const(ty, llbc, depth + 1));
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    if adt_path_is_interior_mutable(td.item_meta.name_path_str()) {
        return false;
    }
    // A generic TypeDecl stores field types as TypeVar. The use-site
    // `Adt.generics.types` is the concrete argument.
    let use_types = adt_use_site_arg_slice(node, "types");
    let use_consts = adt_use_site_arg_slice(node, "const_generics");
    let field_ok = |ty: &TyRef| {
        let substituted = crate::front::clause_spec::subst_tyref(ty, llbc, use_types, use_consts);
        tyref_is_known_immutable_const(&substituted, llbc, depth + 1)
    };
    match &td.kind {
        TypeDeclKind::Struct(fields) => fields.iter().all(|field| field_ok(&field.ty)),
        TypeDeclKind::Enum(variants) => variants
            .iter()
            .all(|variant| variant.fields.iter().all(|field| field_ok(&field.ty))),
        TypeDeclKind::Alias(_) | TypeDeclKind::Opaque | TypeDeclKind::Union(_) => false,
        TypeDeclKind::Unknown => false,
    }
}

/// Encode a harvested foldable literal for [`Llbc::register_foldable_const_lit`].
///
/// The first character is the tag; the rest is the payload. A string
/// payload is stored verbatim (`Llbc` keeps `Vec<(u64, String)>` in
/// memory; nothing splits on lines or delimiters), so it may contain
/// any character including newlines and tag letters.
pub(in crate::front::mir) fn encode_foldable_op(op: &OpKind) -> Option<String> {
    match op {
        OpKind::ConstInt(n) => Some(format!("i{n}")),
        OpKind::ConstUInt(n) => Some(format!("u{n}")),
        OpKind::ConstBool(b) => Some(format!("b{}", u8::from(*b))),
        OpKind::ConstFloat(bits) => Some(format!("f{bits}")),
        OpKind::ConstSingleFloat(bits) => Some(format!("s{bits}")),
        OpKind::Call {
            target:
                CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: _,
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
            args,
            result_ty: ValueType::Ref(None),
        } if args.is_empty() && segments.len() == 2 && segments[0] == "__str_const" => {
            Some(format!("t{}", segments[1]))
        }
        OpKind::ConstPrebuilt { key, value } => {
            let encoded = serde_json::to_string(&(key, value.as_ref()));
            Some(format!(
                "p{}",
                encoded.expect("a prebuilt constant serializes")
            ))
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn decode_foldable_op(encoded: &str) -> Option<OpKind> {
    let (tag, rest) = encoded.split_at(encoded.chars().next()?.len_utf8());
    match tag {
        "i" => Some(OpKind::ConstInt(rest.parse().ok()?)),
        "u" => Some(OpKind::ConstUInt(rest.parse().ok()?)),
        "b" => Some(OpKind::ConstBool(rest == "1")),
        "f" => Some(OpKind::ConstFloat(rest.parse().ok()?)),
        "s" => Some(OpKind::ConstSingleFloat(rest.parse().ok()?)),
        "t" => Some(str_const_op(rest)),
        "p" => {
            let (key, value) = serde_json::from_str(rest).ok()?;
            Some(OpKind::ConstPrebuilt {
                key,
                value: std::sync::Arc::new(value),
            })
        }
        _ => None,
    }
}

/// Literal previously written onto this artefact's global `def_id`.
pub(crate) fn attached_foldable_lit(llbc: &Llbc, def_id: u64) -> Option<OpKind> {
    decode_foldable_op(&llbc.foldable_const_lit(def_id)?)
}

pub(in crate::front::mir) fn global_is_thread_local(g: &GlobalDecl) -> bool {
    match g.global_kind {
        majit_charon_reader::GlobalKind::ThreadLocal => true,
        majit_charon_reader::GlobalKind::Static {
            is_thread_local, ..
        } => is_thread_local,
        _ => false,
    }
}

/// An immutable `static` binding: Charon's `Static { is_mut: false }`,
/// not TLS, not a `static mut` source spelling. The interpreter never
/// assigns the binding after init, so a read is a prebuilt constant
/// (`bookkeeper.py immutablevalue`).
pub(in crate::front::mir) fn global_is_immutable_static(g: &GlobalDecl) -> bool {
    g.is_immutable_static() && !global_source_text_is_static_mut(g)
}

/// An immutable `static` whose type is a prebuilt table: every field is
/// a fnptr / `Option<fnptr>` / integer / fieldless enum /
/// `Option<fieldless enum>`, and the type tree has no interior
/// mutability (`UnsafeCell` / `Cell` / `sync::atomic`). `INT_BINOP_SHORTCUTS`
/// is this shape (`bookkeeper.py immutablevalue`). A `static AtomicBool`
/// is still `Static { is_mut: false }` in Charon, so the binding is not
/// the fact; the declared type is.
pub(in crate::front::mir) fn immutable_static_is_prebuilt_table(
    llbc: &Llbc,
    g: &GlobalDecl,
) -> bool {
    if !global_is_immutable_static(g) {
        return false;
    }
    let Some(type_id) = global_decl_adt_id(llbc, g) else {
        return false;
    };
    type_is_prebuilt_table(llbc, type_id)
}

pub(in crate::front::mir) fn type_is_prebuilt_table(llbc: &Llbc, type_id: u64) -> bool {
    if type_has_interior_mutability(llbc, type_id) {
        return false;
    }
    let Some(td) = llbc.type_by_id(type_id) else {
        return false;
    };
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    !fields.is_empty()
        && fields
            .iter()
            .all(|field| field_ty_is_prebuilt_immutable(&field.ty, llbc))
}

pub(in crate::front::mir) fn projection_elem_is_deref(elem: &ProjectionElem) -> bool {
    matches!(elem, ProjectionElem::Atom(s) if s == "Deref")
        || matches!(elem, ProjectionElem::Tagged(v) if v.as_str() == Some("Deref"))
}

/// Non-null sentinel for an immutable `static` that has no host-registered
/// address. Distinct from [`JITDRIVER_NAMEDCONST_SENTINEL_ADDR`]. The
/// identity is the global's `def_id`; a later `HostStaticAddrs.refs` row
/// still wins via [`Lowering::static_addr_op`].
pub(in crate::front::mir) fn immutable_static_sentinel_addr(def_id: u64) -> i64 {
    0x0700_0000_0000 + (def_id as i64 + 1) * 16
}

/// Fold a struct-field read of an immutable static to the initializer
/// value of that field. Function-pointer slots become `__fn_const`
/// (`decoded_const_to_op`); `Option<fn>` `None` is the null function
/// pointer (`ConstInt(0)`). Anything the initializer does not name as a
/// translation-time constant stays a pure getfield of the prebuilt.
pub(in crate::front::mir) fn fold_immutable_static_field(
    llbc: &Llbc,
    def_id: u64,
    field_idx: usize,
) -> Option<OpKind> {
    let fields = immutable_static_struct_fields(llbc, def_id)?;
    fields.into_iter().nth(field_idx).flatten()
}

pub(in crate::front::mir) fn immutable_static_struct_fields(
    llbc: &Llbc,
    def_id: u64,
) -> Option<Vec<Option<OpKind>>> {
    immutable_static_init_tables(llbc, def_id).map(|(fields, _)| fields)
}

pub(in crate::front::mir) fn immutable_static_field_fun_id(
    llbc: &Llbc,
    def_id: u64,
    field_idx: usize,
) -> Option<u64> {
    let (_, funs) = immutable_static_init_tables(llbc, def_id)?;
    funs.into_iter().nth(field_idx).flatten()
}

pub(in crate::front::mir) fn immutable_static_init_tables(
    llbc: &Llbc,
    def_id: u64,
) -> Option<(Vec<Option<OpKind>>, Vec<Option<u64>>)> {
    let g = llbc.global_by_id(def_id)?;
    if !immutable_static_is_prebuilt_table(llbc, g) {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(g)?;
    let body = llbc.fn_by_id(init_id)?.unstructured()?;
    let mut locals: std::collections::HashMap<u64, OpKind> = std::collections::HashMap::new();
    let mut local_funs: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
    let mut struct_fields: Option<Vec<Option<OpKind>>> = None;
    let mut struct_funs: Option<Vec<Option<u64>>> = None;
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dst) = place.kind else {
                continue;
            };
            if let Some(fun_id) = eval_static_init_fun_id(llbc, &rvalue, &local_funs) {
                local_funs.insert(dst, fun_id);
            }
            if let Rvalue::Aggregate(kind, operands) = &rvalue
                && aggregate_kind_is_struct(kind)
            {
                struct_fields = Some(
                    operands
                        .iter()
                        .map(|operand| eval_static_init_operand(llbc, operand, &locals))
                        .collect(),
                );
                struct_funs = Some(
                    operands
                        .iter()
                        .map(|operand| eval_static_init_operand_fun_id(llbc, operand, &local_funs))
                        .collect(),
                );
            }
            if let Some(op) = eval_static_init_rvalue(llbc, &rvalue, &locals) {
                locals.insert(dst, op);
            }
        }
    }
    Some((struct_fields?, struct_funs.unwrap_or_default()))
}

pub(in crate::front::mir) fn aggregate_adt_parts(
    kind: &serde_json::Value,
) -> Option<(u64, Option<u64>)> {
    let adt = kind.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let type_id = head
        .as_u64()
        .or_else(|| head.get("id").and_then(serde_json::Value::as_u64))?;
    let variant = match adt.get(1) {
        Some(v) if v.is_null() => None,
        Some(v) => v.as_u64(),
        None => None,
    };
    Some((type_id, variant))
}

pub(in crate::front::mir) fn type_decl_is_option(llbc: &Llbc, type_id: u64) -> bool {
    llbc.type_by_id(type_id)
        .is_some_and(|td| td.item_meta.name_path() == "core::option::Option")
}

pub(in crate::front::mir) fn aggregate_kind_is_struct(kind: &serde_json::Value) -> bool {
    matches!(aggregate_adt_parts(kind), Some((_, None)))
}

pub(in crate::front::mir) fn eval_static_init_rvalue(
    llbc: &Llbc,
    rvalue: &Rvalue,
    locals: &std::collections::HashMap<u64, OpKind>,
) -> Option<OpKind> {
    match rvalue {
        Rvalue::Use(operand, _) | Rvalue::Cast(_, operand, _) | Rvalue::UnaryOp(_, operand) => {
            eval_static_init_operand(llbc, operand, locals)
        }
        Rvalue::Aggregate(kind, operands) => {
            if let Some((type_id, variant)) = aggregate_adt_parts(kind)
                && type_decl_is_option(llbc, type_id)
            {
                return match (variant, operands.len()) {
                    (Some(0), 0) => Some(OpKind::ConstInt(0)),
                    (Some(1), 1) => eval_static_init_operand(llbc, &operands[0], locals),
                    _ => None,
                };
            }
            None
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
            PlaceKind::Local(id) => locals.get(id).cloned(),
            PlaceKind::Global { id, .. } => eval_prebuilt_static_ref(llbc, *id),
            _ => None,
        },
        _ => None,
    }
}

pub(in crate::front::mir) fn eval_prebuilt_static_ref(llbc: &Llbc, id: u64) -> Option<OpKind> {
    let g = llbc.global_by_id(id)?;
    immutable_static_is_prebuilt_table(llbc, g)
        .then_some(OpKind::ConstRefAddr(immutable_static_sentinel_addr(id)))
}

pub(in crate::front::mir) fn eval_static_init_operand(
    llbc: &Llbc,
    operand: &Operand,
    locals: &std::collections::HashMap<u64, OpKind>,
) -> Option<OpKind> {
    match operand {
        Operand::Const(value) => {
            if let Some(fun_id) = const_fn_def_regular_id(llbc, value)
                && let Some(fd) = llbc.fn_by_id(fun_id)
            {
                let path = registered_path_for_fun_decl(llbc, fd);
                return Some(decoded_const_to_op(DecodedConst::FnPath {
                    segments: path.segments.clone(),
                    resolved: path,
                }));
            }
            decode_constant(llbc, value).ok().map(decoded_const_to_op)
        }
        Operand::Copy(place) | Operand::Move(place) => match &place.kind {
            PlaceKind::Local(id) => locals.get(id).cloned(),
            PlaceKind::Global { id, .. } => eval_prebuilt_static_ref(llbc, *id),
            _ => None,
        },
    }
}

pub(in crate::front::mir) fn eval_static_init_fun_id(
    llbc: &Llbc,
    rvalue: &Rvalue,
    local_funs: &std::collections::HashMap<u64, u64>,
) -> Option<u64> {
    match rvalue {
        Rvalue::Use(operand, _) | Rvalue::Cast(_, operand, _) | Rvalue::UnaryOp(_, operand) => {
            eval_static_init_operand_fun_id(llbc, operand, local_funs)
        }
        Rvalue::Aggregate(kind, operands) => {
            if let Some((type_id, variant)) = aggregate_adt_parts(kind)
                && type_decl_is_option(llbc, type_id)
                && variant == Some(1)
                && operands.len() == 1
            {
                return eval_static_init_operand_fun_id(llbc, &operands[0], local_funs);
            }
            None
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn eval_static_init_operand_fun_id(
    llbc: &Llbc,
    operand: &Operand,
    local_funs: &std::collections::HashMap<u64, u64>,
) -> Option<u64> {
    match operand {
        Operand::Const(value) => const_fn_def_regular_id(llbc, value),
        Operand::Copy(place) | Operand::Move(place) => match &place.kind {
            PlaceKind::Local(id) => local_funs.get(id).copied(),
            _ => None,
        },
    }
}

/// `FnDef` stored in an immutable static field this operand names.
pub(in crate::front::mir) fn folded_fun_id_from_immutable_static(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> Option<u64> {
    let (gid, field_idx) = operand_immutable_static_field(llbc, body, operand, 0)?;
    immutable_static_field_fun_id(llbc, gid, field_idx)
}

pub(in crate::front::mir) fn global_tyref(g: &GlobalDecl) -> Option<TyRef> {
    g.tyref.clone()
}

pub(in crate::front::mir) fn global_decl_adt_id(llbc: &Llbc, g: &GlobalDecl) -> Option<u64> {
    llbc.global_ty_adt_def_id(g)
}

pub(in crate::front::mir) fn operand_immutable_static_field(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
    depth: usize,
) -> Option<(u64, usize)> {
    if depth > 8 {
        return None;
    }
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return None;
    };
    place_immutable_static_field(llbc, body, place, depth)
}

pub(in crate::front::mir) fn place_global_id(place: &Place) -> Option<u64> {
    match &place.kind {
        PlaceKind::Global { id, .. } => Some(*id),
        PlaceKind::Projection(inner, elem) if projection_elem_is_deref(elem) => {
            place_global_id(inner)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn place_immutable_static_field(
    llbc: &Llbc,
    body: &Unstructured,
    place: &Place,
    depth: usize,
) -> Option<(u64, usize)> {
    if depth > 8 {
        return None;
    }
    match &place.kind {
        PlaceKind::Projection(inner, elem) => {
            if projection_elem_is_deref(elem) {
                return place_immutable_static_field(llbc, body, inner, depth + 1);
            }
            if let Some(payload) = elem.field_payload() {
                let (_, field_idx) = indexed_field_parts(payload)?;
                if let Some(gid) = place_global_id(inner) {
                    let g = llbc.global_by_id(gid)?;
                    return immutable_static_is_prebuilt_table(llbc, g).then_some((gid, field_idx));
                }
                // Option payload field: peel to the Option place.
                if let Some(head) = tyref_node(&inner.ty, llbc)
                    .and_then(|n| strip_ty_wrappers(n, llbc))
                    .and_then(adt_node_def_id)
                    && type_decl_is_option(llbc, head)
                {
                    return place_immutable_static_field(llbc, body, inner, depth + 1);
                }
            }
            None
        }
        PlaceKind::Local(index) => {
            let assigned = local_assigned_operand(body, *index)?;
            operand_immutable_static_field(llbc, body, &assigned, depth + 1)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn local_assigned_operand(
    body: &Unstructured,
    local: u64,
) -> Option<Operand> {
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if !matches!(&place.kind, PlaceKind::Local(dst) if *dst == local) {
                continue;
            }
            return match rvalue {
                Rvalue::Use(operand, _)
                | Rvalue::Cast(_, operand, _)
                | Rvalue::UnaryOp(_, operand) => Some(operand.clone()),
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                    Some(Operand::Copy(place.clone()))
                }
                _ => None,
            };
        }
    }
    None
}

pub(in crate::front::mir) fn field_ty_is_prebuilt_immutable(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_option_payload_is_fn_ptr(ty, llbc) || tyref_option_fieldless_niche(ty, llbc).is_some()
    {
        return true;
    }
    if tyref_fieldless_enum_def(ty, llbc).is_some() {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    if type_node_is_fn_ptr(node, llbc) {
        return true;
    }
    node.get("Scalar")
        .is_some_and(|scalar| scalar_value_type(scalar).is_some())
}

/// The type *is* `Cell` / `UnsafeCell` / `Atomic*`, after peeling `Ref`
/// / `RawPtr`. A class that merely *contains* one of those
/// (`PyType` with an atomic field) is not this.
pub(in crate::front::mir) fn tyref_is_interior_mut_constructor(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    if let Some(arr) = node
        .as_object()
        .and_then(|obj| obj.get("RawPtr"))
        .and_then(serde_json::Value::as_array)
        && let Some(inner) = arr.first().and_then(|n| strip_ty_wrappers(n, llbc))
    {
        node = inner;
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    adt_path_is_interior_mut_constructor(&td.item_meta.name_path(), &td.kind)
}

pub(in crate::front::mir) fn type_has_interior_mutability(llbc: &Llbc, type_id: u64) -> bool {
    let mut seen = Vec::new();
    type_id_has_interior_mutability(llbc, type_id, &mut seen)
}

/// Whether `decl` stores a `Cell` / `UnsafeCell` / atomic by value
/// (`TypeIdCell(AtomicU32)`). A borrow of such a cell is its address: the
/// binding is read and written through it
/// ([`Lowering::place_peels_to_any_immutable_static`]). Unlike
/// [`type_has_interior_mutability`] a pointer field is not followed, since
/// what it points at says nothing about the word that holds the pointer.
pub(crate) fn type_decl_stores_interior_mut_cell(decl: &TypeDecl, llbc: &Llbc) -> bool {
    fn walk(decl: &TypeDecl, llbc: &Llbc, depth: usize) -> bool {
        if adt_path_is_interior_mut_constructor(&decl.item_meta.name_path(), &decl.kind) {
            return true;
        }
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            return false;
        };
        depth < 24
            && fields.iter().any(|field| {
                tyref_node(&field.ty, llbc)
                    .and_then(|node| strip_ty_indirections(node, llbc))
                    .and_then(adt_node_def_id)
                    .and_then(|id| llbc.type_by_id(id))
                    .is_some_and(|inner| walk(inner, llbc, depth + 1))
            })
    }
    walk(decl, llbc, 0)
}

pub(in crate::front::mir) fn type_node_has_interior_mutability(
    node: &serde_json::Value,
    llbc: &Llbc,
    seen: &mut Vec<u64>,
) -> bool {
    if seen.len() > 64 {
        return false;
    }
    let Some(node) = strip_ty_wrappers(node, llbc) else {
        return false;
    };
    let Some(obj) = node.as_object() else {
        return false;
    };
    if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
        return arr
            .first()
            .is_some_and(|inner| type_node_has_interior_mutability(inner, llbc, seen));
    }
    if let Some(arr) = obj.get("Array").and_then(serde_json::Value::as_array) {
        return arr
            .first()
            .is_some_and(|inner| type_node_has_interior_mutability(inner, llbc, seen));
    }
    if let Some(arr) = obj.get("Slice").and_then(serde_json::Value::as_array) {
        return arr
            .first()
            .is_some_and(|inner| type_node_has_interior_mutability(inner, llbc, seen));
    }
    if let Some(arr) = obj.get("Tuple").and_then(serde_json::Value::as_array) {
        return arr
            .iter()
            .any(|inner| type_node_has_interior_mutability(inner, llbc, seen));
    }
    if let Some(adt) = obj.get("Adt") {
        if let Some(types) = adt
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            && types
                .iter()
                .any(|inner| type_node_has_interior_mutability(inner, llbc, seen))
        {
            return true;
        }
        if let Some(id) = adt_node_def_id(node) {
            return type_id_has_interior_mutability(llbc, id, seen);
        }
    }
    false
}

pub(in crate::front::mir) fn type_id_has_interior_mutability(
    llbc: &Llbc,
    type_id: u64,
    seen: &mut Vec<u64>,
) -> bool {
    if seen.contains(&type_id) {
        return false;
    }
    seen.push(type_id);
    let Some(td) = llbc.type_by_id(type_id) else {
        return false;
    };
    if adt_path_is_interior_mut_constructor(&td.item_meta.name_path(), &td.kind) {
        return true;
    }
    match &td.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => fields
            .iter()
            .any(|field| tyref_node_interior_mut(&field.ty, llbc, seen)),
        TypeDeclKind::Enum(variants) => variants.iter().any(|variant| {
            variant
                .fields
                .iter()
                .any(|field| tyref_node_interior_mut(&field.ty, llbc, seen))
        }),
        TypeDeclKind::Alias(aliased) => type_node_has_interior_mutability(aliased, llbc, seen),
        TypeDeclKind::Opaque | TypeDeclKind::Unknown => false,
    }
}

pub(in crate::front::mir) fn tyref_node_interior_mut(
    ty: &TyRef,
    llbc: &Llbc,
    seen: &mut Vec<u64>,
) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| type_node_has_interior_mutability(node, llbc, seen))
}

/// Type constructors that *are* interior mutability, identified by the
/// declaration path. `AtomicBool` is a struct in `sync::atomic`;
/// `Ordering` in the same module is a fieldless enum and is not.
pub(in crate::front::mir) fn adt_path_is_interior_mut_constructor(
    path: &str,
    kind: &TypeDeclKind,
) -> bool {
    if path == "core::cell::UnsafeCell" || path.ends_with("::UnsafeCell") {
        return true;
    }
    if path == "core::cell::Cell" || path == "std::cell::Cell" || path.ends_with("::cell::Cell") {
        return true;
    }
    if path.contains("::sync::atomic::") {
        return matches!(
            kind,
            TypeDeclKind::Struct(_) | TypeDeclKind::Opaque | TypeDeclKind::Unknown
        );
    }
    false
}

pub(in crate::front::mir) fn global_source_text_is_static_mut(g: &GlobalDecl) -> bool {
    g.item_meta
        .source_text
        .as_deref()
        .is_some_and(|s| s.contains("static mut"))
}

/// Harvest foldable const literals from one artefact.
///
/// A global whose initializer Charon kept as a body folds under the
/// same gates as [`Lowering::const_eval_global`]: not a `ThreadLocal`,
/// not a `static mut`, body present, and [`const_eval_init_body_lit`]
/// succeeds — including a `size_of` / `align_of` Call, which is the
/// only Call shape that evaluator will fold. A folded `&str` is
/// harvested as `__str_const` ([`str_const_op`]) so a later crate's
/// `opacity: Foreign` read folds it (`flowcontext.py`
/// `FlowContext.find_global`). Dependency artefacts record the same
/// item as `opacity: Foreign` with no body; the defining crate's
/// harvest is what a later lowering consults for those reads.
///
/// `item_meta.name_path()` renders every trait-impl segment as
/// `"<Impl>"`, so two associated consts in one module share a path
/// (`::<Impl>::CPYTHON_IMMUTABLETYPE`) and can fold to different
/// values. A path that names more than one global in this artefact is
/// not an identity, so it is left unharvested rather than folded or
/// asserted.
pub(crate) fn discover_foldable_const_lits(llbc: &Llbc) -> Vec<(String, OpKind)> {
    let mut paths: Vec<String> = llbc
        .iter_global_decls()
        .map(|g| g.item_meta.name_path())
        .collect();
    paths.sort();
    let mut ambiguous: Vec<String> = Vec::new();
    for pair in paths.windows(2) {
        if pair[0] == pair[1] && ambiguous.last() != Some(&pair[0]) {
            ambiguous.push(pair[0].clone());
        }
    }
    let mut discovered = Vec::new();
    for g in llbc.iter_global_decls() {
        if global_is_thread_local(g) || global_source_text_is_static_mut(g) {
            continue;
        }
        let path = g.item_meta.name_path();
        if ambiguous.binary_search(&path).is_ok() {
            continue;
        }
        let Some(init_id) = crate::front::llbc_hints::marker_init_fun_id(g) else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(init_id) else {
            continue;
        };
        let Some(u) = fd.unstructured() else {
            continue;
        };
        let op = const_eval_init_body(llbc, &u).or_else(|| {
            named_const_prebuilt_op(llbc, g.def_id).filter(
                |op| matches!(op, OpKind::ConstPrebuilt { value, .. } if prebuilt_is_shared(value)),
            )
        });
        let Some(op) = op else {
            continue;
        };
        discovered.push((path, op));
    }
    discovered
}

/// Impl associated consts share one `name_path` (`<Impl>`). Register each
/// by its defining global's `def_id` instead of that path.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn register_ambiguous_impl_foldable_const_lits(llbc: &Llbc) {
    let mut paths: Vec<String> = llbc
        .iter_global_decls()
        .map(|g| g.item_meta.name_path())
        .collect();
    paths.sort();
    let mut ambiguous: Vec<String> = Vec::new();
    for pair in paths.windows(2) {
        if pair[0] == pair[1] && ambiguous.last() != Some(&pair[0]) {
            ambiguous.push(pair[0].clone());
        }
    }
    for g in llbc.iter_global_decls() {
        let path = g.item_meta.name_path();
        if !path.contains('<') || ambiguous.binary_search(&path).is_err() {
            continue;
        }
        if global_is_thread_local(g) || global_source_text_is_static_mut(g) {
            continue;
        }
        let Some(init_id) = crate::front::llbc_hints::marker_init_fun_id(g) else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(init_id) else {
            continue;
        };
        let Some(u) = fd.unstructured() else {
            continue;
        };
        let Some(op) = const_eval_init_body(llbc, &u) else {
            continue;
        };
        let Some(encoded) = encode_foldable_op(&op) else {
            continue;
        };
        llbc.register_foldable_const_lit(g.def_id, encoded);
    }
}

/// Merge foldable literals that share an injective path.
///
/// A path containing `<` is not an identity (`name_path` renders every
/// trait impl as `<Impl>`). Callers keep those on the defining global's
/// decl id and do not pass them here. Two artefacts that fold one
/// injective path to different values is a bug, not a silent winner.
pub(crate) fn register_foldable_const_lits(
    entries: impl IntoIterator<Item = (String, OpKind)>,
) -> Vec<(String, OpKind)> {
    let mut lits: Vec<(String, OpKind)> = Vec::new();
    for (path, lit) in entries {
        match lits.binary_search_by(|(known, _)| known.cmp(&path)) {
            Ok(index) => match (&lits[index].1, &lit) {
                // Every artefact with the initializer evaluates it; the key of
                // the first one is that of the constant.
                (
                    OpKind::ConstPrebuilt { value: known, .. },
                    OpKind::ConstPrebuilt { value, .. },
                ) if known == value => {}
                (known, lit) => assert_eq!(
                    known, lit,
                    "foldable const {path} has inconsistent linked definitions"
                ),
            },
            Err(index) => lits.insert(index, (path, lit)),
        }
    }
    lits
}

/// Write each harvested literal onto the global in `llbc` whose
/// `name_path` matches, stored under that global's decl id.
pub(crate) fn attach_foldable_const_lits(llbc: &Llbc, entries: &[(String, OpKind)]) {
    if entries.is_empty() {
        return;
    }
    let mut entries = entries.to_vec();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    for g in llbc.iter_global_decls() {
        let path = g.item_meta.name_path_str();
        let Ok(index) = entries.binary_search_by(|(known, _)| known.as_str().cmp(path)) else {
            continue;
        };
        let Some(encoded) = encode_foldable_op(&entries[index].1) else {
            continue;
        };
        llbc.register_foldable_const_lit(g.def_id, encoded);
    }
}

/// Link complete transparent-scalar declarations to opaque dependency views.
///
/// Charon keeps `repr(transparent)` in an external declaration's layout but
/// omits its private field type. The defining crate's LLBC contains that field;
/// both declarations share the same qualified Rust path. RPython translates a
/// linked type universe, so collect that one register-bank fact before lowering
/// any body and publish it to every artefact in the same translation input.
pub(crate) fn discover_transparent_scalar_kinds(
    llbc: &Llbc,
) -> Vec<(String, majit_charon_reader::TransparentScalarKind)> {
    let mut discovered = Vec::new();
    let empty_gc = std::collections::HashSet::new();
    for decl in llbc.iter_type_decls() {
        if decl.published_struct_copy {
            continue;
        }
        // The anchor is the frame reference in a JIT graph, not its host depth word (`front/frame_anchor.rs`).
        if super::frame_anchor::is_anchor_path(decl.item_meta.name_path_str()) {
            continue;
        }
        // Only the defining crate's field list defines the linked kind.
        if !decl.item_meta.is_local {
            continue;
        }
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            continue;
        };
        let field_ty = if let Some(inner) =
            transparent_integer_newtype_inner_field(decl, fields, llbc, &empty_gc)
        {
            inner
        } else {
            if !decl.is_repr_transparent() {
                continue;
            }
            let Some((index, _)) = transparent_nonzst_field(decl, llbc) else {
                continue;
            };
            let Some(field) = fields.get(index) else {
                continue;
            };
            &field.ty
        };
        let inner = tyref_to_value_type(field_ty, llbc);
        // A transparent scalar retains the inner repr, including unsigned
        // machine words (`rint.py IntegerRepr`). Sharing the JIT's int kind
        // with Address does not make a stored usize a signed integer.
        let kind = match inner {
            ValueType::Int => majit_charon_reader::TransparentScalarKind::Signed,
            ValueType::Unsigned => majit_charon_reader::TransparentScalarKind::Unsigned,
            ValueType::Bool => majit_charon_reader::TransparentScalarKind::Bool,
            ValueType::Float => majit_charon_reader::TransparentScalarKind::Float,
            _ => continue,
        };
        discovered.extend(
            transparent_scalar_name_keys(&decl.item_meta.name_path())
                .into_iter()
                .map(|key| (key, kind)),
        );
    }
    // The defining crate is outside the extraction set, so the `u32` field
    // is known from `bitflags!` — the same knowledge [`code_flags_const`]'s
    // bit table already encodes. Keyed by the same crate, module, and type.
    for (path, kind) in external_transparent_scalar_kinds() {
        discovered.extend(
            transparent_scalar_name_keys(&path)
                .into_iter()
                .map(|key| (key, kind)),
        );
    }
    discovered
}

/// Full path and, when it still names a module, the crate-stripped path.
/// Interned class_roots use the stripped spelling (`bytecode::CodeFlags`);
/// `Llbc::transparent_scalar_kind` is an exact key match. A two-segment
/// path strips to the leaf (`bitflags::InternalBitFlags`); those leaves
/// collide across crates, so they stay off the register.
fn transparent_scalar_name_keys(path: &str) -> Vec<String> {
    let stripped = strip_crate_prefix(path);
    if stripped != path && stripped.contains("::") {
        vec![path.to_string(), stripped]
    } else {
        vec![path.to_string()]
    }
}

/// By-value raw structs in this artefact. An `Opaque` dependent has no
/// field list; the path is that missing layout so `getkind` of the raw
/// `Ptr` stays `'int'` after [`link_transparent_scalar_types`].
///
/// `gc_struct_ids` is the linked `DeclaredGcFacts` field-0 fixpoint
/// (`GcType` impl / first-field ancestor). `adt_def_is_raw_storage`
/// is the rest of that pointee-decl rule: a type absent from the set
/// is raw when every field is a raw word. Evaluate against the whole
/// linked input so a GC owner in a dependent crate is not published
/// as an address.
pub(crate) fn discover_raw_struct_paths(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Vec<String> {
    let mut paths = Vec::new();
    for decl in llbc.iter_type_decls() {
        if !matches!(decl.kind, TypeDeclKind::Struct(_)) {
            continue;
        }
        // One-field wrappers peel through `transparent_scalar_kind`.
        // This set is the multi-field all-raw remainder.
        if decl.is_repr_transparent() {
            continue;
        }
        let mut stack = Vec::new();
        if adt_def_is_raw_storage(
            decl.def_id,
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            &mut stack,
        ) {
            paths.push(decl.item_meta.name_path());
        }
    }
    paths
}

/// Structs and enums of this artefact that are raw storage, the pointees of
/// an address word (`history.py` `getkind` of a raw `Ptr`).
///
/// Wider than [`discover_raw_struct_paths`]: an enum by value is its
/// discriminant or its payload, but a pointer to it is one address either way.
pub(crate) fn discover_raw_pointee_paths(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Vec<String> {
    llbc.iter_type_decls()
        .filter(|decl| {
            matches!(decl.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_))
                && llbc
                    .transparent_scalar_kind(decl.item_meta.name_path_str())
                    .is_none()
                && type_decl_is_raw_word_owner(
                    decl,
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                )
        })
        .map(|decl| decl.item_meta.name_path())
        .collect()
}

/// Path, register-bank kind, and inner width of a transparent scalar whose
/// defining crate is outside the extraction set.
///
/// `rustpython_compiler_core::bytecode::CodeFlags` is the `bitflags!`
/// `repr(transparent)` `u32` wrapper. No other external type is listed.
/// Width is the inner scalar (`u32` → 4): Charon's foreign Opaque view
/// omits the field type and may leave `repr.transparent` false, so the
/// assembler (`tyref_transparent_inner_value_type`) and `get_type_flag`
/// both read this row rather than a second name table.
const EXTERNAL_TRANSPARENT_SCALARS: &[(&str, majit_charon_reader::TransparentScalarKind, usize)] =
    &[(
        "rustpython_compiler_core::bytecode::CodeFlags",
        majit_charon_reader::TransparentScalarKind::Unsigned,
        4,
    )];

/// Transparent scalars whose defining crate is not in the extraction set.
pub(crate) fn external_transparent_scalar_kinds()
-> Vec<(String, majit_charon_reader::TransparentScalarKind)> {
    EXTERNAL_TRANSPARENT_SCALARS
        .iter()
        .map(|(path, kind, _size)| ((*path).to_string(), *kind))
        .collect()
}

fn type_str_matches_external_transparent_path(type_str: &str, path: &str) -> bool {
    let stripped = strip_crate_prefix(path);
    static_key_matches(path, stripped.as_str(), type_str)
        || path_has_suffix_ignoring_raw(type_str, path)
        || path_has_suffix_ignoring_raw(type_str, stripped.as_str())
}

/// Inner width of a linked external scalar, when Charon's layout row is
/// missing (`size_align_for_target` on a foreign Opaque).
pub(in crate::front::mir) fn external_transparent_scalar_size(path: &str) -> Option<u64> {
    for (registered, _kind, size) in EXTERNAL_TRANSPARENT_SCALARS {
        if type_str_matches_external_transparent_path(path, registered) {
            return Some(*size as u64);
        }
    }
    None
}

/// `descr.py get_type_flag` for a field whose type spelling is a linked
/// transparent scalar rather than the peeled `u32` / `i64` / … form.
///
/// Same table the assembler peels through `llbc.transparent_scalar_kind`.
pub(crate) fn type_flag_for_external_transparent_scalar(
    type_str: &str,
) -> Option<(majit_ir::descr::ArrayFlag, majit_ir::value::Type, usize)> {
    for (path, kind, size) in EXTERNAL_TRANSPARENT_SCALARS {
        if type_str_matches_external_transparent_path(type_str, path) {
            return Some(transparent_scalar_kind_type_flag(*kind, *size as u64));
        }
    }
    None
}

/// Linked scalar kind for `path`: the exact `Llbc` row first, then the
/// same suffix walk `get_type_flag` uses for `bytecode::CodeFlags` /
/// `CodeFlags` against the crate-qualified table row.
pub(in crate::front::mir) fn transparent_scalar_kind_for_path(
    path: &str,
    llbc: &Llbc,
) -> Option<majit_charon_reader::TransparentScalarKind> {
    if let Some(kind) = llbc.transparent_scalar_kind(path) {
        return Some(kind);
    }
    for (registered, kind, _size) in EXTERNAL_TRANSPARENT_SCALARS {
        if type_str_matches_external_transparent_path(path, registered) {
            return Some(*kind);
        }
    }
    None
}

/// Inner `ValueType` of a linked transparent scalar, including an
/// external wrapper whose path spelling is a suffix of the table row.
///
/// `Llbc::transparent_scalar_kind` is the exact-path half (the kinds
/// `link_transparent_scalar_types` published). The suffix walk is the
/// same match `get_type_flag` uses when the field type is spelled
/// `bytecode::CodeFlags` rather than the crate-qualified row.
pub(crate) fn transparent_scalar_inner_value_for_path(
    path: &str,
    llbc: &Llbc,
) -> Option<ValueType> {
    Some(transparent_scalar_value_type(
        transparent_scalar_kind_for_path(path, llbc)?,
    ))
}

/// Layout spelling `get_type_flag` already classifies (`u32`, `i64`, …).
pub(in crate::front::mir) fn transparent_scalar_kind_spelling(
    kind: majit_charon_reader::TransparentScalarKind,
    size: u64,
) -> String {
    match (kind, size) {
        (majit_charon_reader::TransparentScalarKind::Signed, 1) => "i8".to_string(),
        (majit_charon_reader::TransparentScalarKind::Signed, 2) => "i16".to_string(),
        (majit_charon_reader::TransparentScalarKind::Signed, 4) => "i32".to_string(),
        (majit_charon_reader::TransparentScalarKind::Signed, _) => "i64".to_string(),
        (majit_charon_reader::TransparentScalarKind::Unsigned, 1) => "u8".to_string(),
        (majit_charon_reader::TransparentScalarKind::Unsigned, 2) => "u16".to_string(),
        (majit_charon_reader::TransparentScalarKind::Unsigned, 4) => "u32".to_string(),
        (majit_charon_reader::TransparentScalarKind::Unsigned, _) => "u64".to_string(),
        (majit_charon_reader::TransparentScalarKind::Bool, _) => "bool".to_string(),
        (majit_charon_reader::TransparentScalarKind::Float, 4) => "f32".to_string(),
        (majit_charon_reader::TransparentScalarKind::Float, _) => "f64".to_string(),
    }
}

fn transparent_scalar_kind_type_flag(
    kind: majit_charon_reader::TransparentScalarKind,
    size: u64,
) -> (majit_ir::descr::ArrayFlag, majit_ir::value::Type, usize) {
    use majit_ir::descr::ArrayFlag;
    match (kind, size) {
        (majit_charon_reader::TransparentScalarKind::Signed, 1) => {
            (ArrayFlag::Signed, majit_ir::value::Type::Int, 1)
        }
        (majit_charon_reader::TransparentScalarKind::Signed, 2) => {
            (ArrayFlag::Signed, majit_ir::value::Type::Int, 2)
        }
        (majit_charon_reader::TransparentScalarKind::Signed, 4) => {
            (ArrayFlag::Signed, majit_ir::value::Type::Int, 4)
        }
        (majit_charon_reader::TransparentScalarKind::Signed, _) => {
            (ArrayFlag::Signed, majit_ir::value::Type::Int, 8)
        }
        (majit_charon_reader::TransparentScalarKind::Unsigned, 1) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 1)
        }
        (majit_charon_reader::TransparentScalarKind::Unsigned, 2) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 2)
        }
        (majit_charon_reader::TransparentScalarKind::Unsigned, 4) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 4)
        }
        (majit_charon_reader::TransparentScalarKind::Unsigned, _) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 8)
        }
        (majit_charon_reader::TransparentScalarKind::Bool, _) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 1)
        }
        // `get_type_flag("f32")`: SingleFloat is FLAG_UNSIGNED, int-banked.
        (majit_charon_reader::TransparentScalarKind::Float, 4) => {
            (ArrayFlag::Unsigned, majit_ir::value::Type::Int, 4)
        }
        (majit_charon_reader::TransparentScalarKind::Float, _) => {
            (ArrayFlag::Float, majit_ir::value::Type::Float, 8)
        }
    }
}

/// Publish the transparent scalars and the raw struct and pointee paths of the linked
/// input on every artefact.
///
/// The scalars go first. A raw struct may hold a transparent word another
/// artefact declares (`CPyTypeObject.tp_flags`); that field is an `Opaque`
/// type here, and its registered kind is what makes it a raw word.
pub(crate) fn link_raw_struct_paths(
    llbcs: &[&Llbc],
    transparent_scalars: &[(String, majit_charon_reader::TransparentScalarKind)],
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) {
    for llbc in llbcs {
        llbc.register_transparent_scalar_kinds(transparent_scalars.iter().cloned());
    }
    let linked = |discover: fn(&Llbc, &_, &_, &_) -> Vec<String>| {
        let mut paths: Vec<String> = llbcs
            .iter()
            .flat_map(|llbc| {
                discover(
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                )
            })
            .collect();
        paths.sort();
        paths.dedup();
        paths
    };
    let raw_structs = linked(discover_raw_struct_paths);
    let raw_pointees = linked(discover_raw_pointee_paths);
    for llbc in llbcs {
        llbc.register_raw_struct_paths(raw_structs.iter().cloned());
        llbc.register_raw_pointee_paths(raw_pointees.iter().cloned());
    }
}

pub fn link_transparent_scalar_types<L: std::borrow::Borrow<Llbc>>(llbcs: &[L]) {
    let llbc_refs: Vec<&Llbc> = llbcs.iter().map(std::borrow::Borrow::borrow).collect();
    let llbcs: &[&Llbc] = &llbc_refs;
    let mut declared_gc = DeclaredGcFacts::default();
    for llbc in llbcs {
        declared_gc.absorb(harvest_declared_gc_facts(llbc));
    }
    let gc_struct_ids = declared_gc.gc_struct_ids();
    let mut discovered = Vec::new();
    let mut immutable_fields = ImmutableFieldsTable::new();
    let mut raw_alloc = Vec::new();
    let mut foldable_cross = Vec::new();
    let mut foldable_impl: Vec<Vec<(String, OpKind)>> = Vec::new();
    for llbc in llbcs {
        raw_alloc.extend(
            crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(
                *llbc,
            )),
        );
    }
    raw_alloc.sort();
    raw_alloc.dedup();
    let raw_alloc_set: std::collections::HashSet<String> = raw_alloc.iter().cloned().collect();
    for llbc in llbcs {
        discovered.extend(discover_transparent_scalar_kinds(llbc));
        for (name, fields) in crate::front::llbc_hints::harvest_immutable_fields_from_llbcs(
            std::slice::from_ref(*llbc),
        ) {
            immutable_fields.entry(name).or_insert(fields);
        }
        // An initializer may read a constant of an earlier artefact.
        attach_foldable_const_lits(llbc, &register_foldable_const_lits(foldable_cross.clone()));
        let mut impl_folds = Vec::new();
        for (path, op) in discover_foldable_const_lits(llbc) {
            if path.contains('<') {
                impl_folds.push((path, op));
            } else {
                foldable_cross.push((path, op));
            }
        }
        foldable_impl.push(impl_folds);
    }
    discovered.sort_by(|a, b| a.0.cmp(&b.0));
    discovered.dedup();
    raw_alloc.sort();
    raw_alloc.dedup();
    let foldable_cross = register_foldable_const_lits(foldable_cross);
    link_raw_struct_paths(
        llbcs,
        &discovered,
        &gc_struct_ids,
        &immutable_fields,
        &raw_alloc_set,
    );
    for (llbc, impl_folds) in llbcs.iter().zip(foldable_impl) {
        llbc.register_raw_alloc_flavor_paths(raw_alloc.iter().cloned());
        attach_foldable_const_lits(llbc, &foldable_cross);
        attach_foldable_const_lits(llbc, &impl_folds);
    }
}

/// Whether an impl-owned global is exactly
/// `PyreClassPyTypeOf::PYTYPE`.
///
/// The associated-item name selects the value; the trait path selects the
/// namespace that gives that name its meaning.  The impl id deliberately does
/// neither — it identifies only the implementing `Self` type.  Keeping these
/// three axes separate mirrors RPython's prebuilt lookup: object identity
/// chooses the owner while the attribute lookup still chooses one field of
/// that object.
pub(in crate::front::mir) fn is_class_pytype_assoc_const(
    item_path: &str,
    trait_path: &str,
) -> bool {
    item_path.rsplit("::").next() == Some("PYTYPE")
        && path_ends_with_segments(trait_path, "pyre_object::lltype::PyreClassPyTypeOf")
}

pub(in crate::front::mir) fn static_key_matches(full: &str, stripped: &str, key: &str) -> bool {
    path_eq_ignoring_raw(full, key)
        || path_eq_ignoring_raw(stripped, key)
        || path_has_suffix_ignoring_raw(full, key)
        || path_has_suffix_ignoring_raw(stripped, key)
}

/// Path segments of a Global place, including the Ident disambiguator
/// Charon records as `Ident [name, n]`.
///
/// Function-local statics reuse a leaf (`OWNER` inside `method_owner`), so
/// the key keeps `n`. `n == 0` stays the bare ident so module-level table
/// keys keep matching; `n > 0` is spelled `name#n`, as
/// `item_meta.name_path()` spells it. Other segments
/// still render as `<Variant>` — a label, recovered by
/// `item_meta.trait_impl_id()` when identity is required.
pub(in crate::front::mir) fn static_key_segments(name: &[NameSeg]) -> Vec<String> {
    name.iter().map(static_key_segment).collect()
}

pub(in crate::front::mir) fn static_key_segment(seg: &NameSeg) -> String {
    match seg {
        NameSeg::Ident {
            ident: (s, disambiguator),
        } => {
            if *disambiguator > 0 {
                format!("{s}#{disambiguator}")
            } else {
                s.clone()
            }
        }
        other => {
            if let Some(label) = majit_charon_reader::ullbc::builtin_path_label(other) {
                return label;
            }
            format!("<{}>", other.first_key_label())
        }
    }
}

/// Supply the value of a primitive `f64` associated constant whose
/// initializer Charon records as an `Opaque` body — `core` defines
/// `f64::INFINITY` as `1.0_f64 / 0.0_f64` and `f64::NAN` as
/// `0.0_f64 / 0.0_f64`, so no in-LLBC init survives for
/// [`Lowering::const_eval_global`] to evaluate.  The value is a
/// fixed IEEE-754 bit pattern the host (rustc) already computed, so
/// emit it as the same by-value `ConstFloat` an inline float literal
/// lowers to (mirroring `rfloat.INFINITY` reaching the flow graph as a
/// float `Constant`).  Matches on the `f64::<Impl>::<NAME>` tail so a
/// `core`- or `std`-rooted path resolves identically.
///
/// `f64::consts::<NAME>` reaches the same dead end for the same reason:
/// the `NamedConst` has no address and its initializer lives in `core`,
/// which is outside the extraction set, so `fold_named_const_global`
/// finds nothing to fold and the read would otherwise become a nullary
/// residual call on the constant's own path.  `math.pi` is a float
/// `Constant` in the flow graph upstream, and so is this.
pub(in crate::front::mir) fn primitive_float_const(segments: &[String]) -> Option<OpKind> {
    let tail: Vec<&str> = segments
        .iter()
        .rev()
        .take(3)
        .rev()
        .map(String::as_str)
        .collect();
    let bits = match tail.as_slice() {
        ["f64", "<Impl>", name] => primitive_f64_assoc_bits(name)?,
        ["f64", "consts", name] => float_consts_value(name)?.to_bits(),
        _ => return None,
    };
    Some(OpKind::ConstFloat(bits))
}

/// IEEE-754 bits of `f64::<NAME>` associated constants.  Integer-valued
/// siblings (`RADIX`, `MANTISSA_DIGITS`, the `*_EXP` family) are not
/// floats and stay residual.
pub(in crate::front::mir) fn primitive_f64_assoc_bits(name: &str) -> Option<u64> {
    Some(match name {
        "INFINITY" => f64::INFINITY.to_bits(),
        "NEG_INFINITY" => f64::NEG_INFINITY.to_bits(),
        "NAN" => f64::NAN.to_bits(),
        "EPSILON" => f64::EPSILON.to_bits(),
        "MIN" => f64::MIN.to_bits(),
        "MAX" => f64::MAX.to_bits(),
        "MIN_POSITIVE" => f64::MIN_POSITIVE.to_bits(),
        _ => return None,
    })
}

/// The value `core::f64::consts::<NAME>` holds.  Spelled through the host's
/// own definitions so the bit pattern is the one rustc would have inlined at
/// the use site.
pub(in crate::front::mir) fn float_consts_value(name: &str) -> Option<f64> {
    use std::f64::consts;
    Some(match name {
        "PI" => consts::PI,
        "TAU" => consts::TAU,
        "E" => consts::E,
        "SQRT_2" => consts::SQRT_2,
        "LN_2" => consts::LN_2,
        "LN_10" => consts::LN_10,
        "LOG2_E" => consts::LOG2_E,
        "LOG10_E" => consts::LOG10_E,
        "LOG2_10" => consts::LOG2_10,
        "LOG10_2" => consts::LOG10_2,
        "FRAC_1_PI" => consts::FRAC_1_PI,
        "FRAC_2_PI" => consts::FRAC_2_PI,
        "FRAC_1_SQRT_2" => consts::FRAC_1_SQRT_2,
        "FRAC_2_SQRT_PI" => consts::FRAC_2_SQRT_PI,
        "FRAC_PI_2" => consts::FRAC_PI_2,
        "FRAC_PI_3" => consts::FRAC_PI_3,
        "FRAC_PI_4" => consts::FRAC_PI_4,
        "FRAC_PI_6" => consts::FRAC_PI_6,
        "FRAC_PI_8" => consts::FRAC_PI_8,
        _ => return None,
    })
}

/// Target-layout value of the scalar GcArray's items offset.  Charon leaves
/// Rust's `offset_of!(TypedItemsBlock, items)` initializer opaque, but the
/// translated lltype fixes the same layout structurally: a length header
/// followed inline by the `GcArray(Signed|Float)` items
/// (`get_itemarray_lowleveltype`, `rlist.py`).
///
/// The derivation is `align_of::<i64>()` padding of that header, not "one
/// target word": the Rust body is `#[repr(C)] { capacity: usize, items:
/// [i64; 0] }` (`majit/majit-rlib/src/lltypesystem/rlist.rs:165-171`), whose
/// 8-byte item alignment rounds a 4- or 8-byte header up to the same 8.  The
/// offset is therefore width-independent, which is why reading `word` from
/// [`crate::layout::target_word_size`] here rather than from Charon's
/// `target_pointer_size` cannot change the answer.
///
/// This is the front-end counterpart of `CallControl::array_items_base`; it
/// derives the target value instead of importing a host-runtime constant or
/// registering a fake residual getter.
pub(in crate::front::mir) fn known_array_layout_const(segments: &[String]) -> Option<OpKind> {
    let path = segments.join("::");
    // `{capacity: usize, items: [T; 0]}`: the items start after the one-word
    // length header, at `T`'s alignment.
    let header = crate::layout::target_word_size();
    let items_offset = if path_ends_with_segments(&path, "rlist::TYPED_ITEMS_BLOCK_ITEMS_OFFSET") {
        header.next_multiple_of(align_of::<u64>())
    } else if path_ends_with_segments(&path, "object_array::ITEMS_BLOCK_ITEMS_OFFSET")
        || path_ends_with_segments(&path, "bytesobject::BYTES_BLOCK_CHARS_OFFSET")
    {
        header
    } else {
        return None;
    };
    Some(OpKind::ConstInt(items_offset as i64))
}

/// `GcRef::NULL` is the null GC reference (`GcRef(0)`).
///
/// The associated const's initializer is outside the extracted crates, so
/// the read would otherwise stay a nullary call to
/// `majit_ir::value::<Impl>::NULL`. Emit [`OpKind::ConstRefNull`], the
/// same sentinel `lltype.nullptr` lowers to.
pub(in crate::front::mir) fn gc_ref_null_const(segments: &[String]) -> Option<OpKind> {
    let [crate_name, module, impl_seg, leaf] = segments else {
        return None;
    };
    if crate_name.as_str() == "majit_ir"
        && module.as_str() == "value"
        && impl_seg.as_str() == "<Impl>"
        && leaf.as_str() == "NULL"
    {
        Some(OpKind::ConstRefNull)
    } else {
        None
    }
}

/// Supply the value of `bitflags::traits::Bits::EMPTY`.
///
/// Charon records the associated const's initializer as an `Opaque`
/// body: the impl lives in `bitflags`, which is outside the extraction
/// set, so [`Lowering::const_eval_global`] finds nothing to evaluate.
/// Every primitive `Bits` impl defines `EMPTY` as `0` (`impl_bits!`),
/// so emit that `0` as the same by-value `ConstInt` an inline integer
/// literal lowers to.  The crate + trait-module + associated-item leaf
/// select the value; the impl identity is unused, because every
/// primitive `Bits` impl holds the same `0` and Charon renders every
/// one as `<Impl>`.
///
/// `Bits::ALL` is type-width-specific (`u8::MAX` vs `u64::MAX`) under
/// the same non-injective path, so it stays residual.
pub(in crate::front::mir) fn bitflags_trait_empty_const(segments: &[String]) -> Option<OpKind> {
    // `Bits::EMPTY` is the impl's own initializer (`impl_bits!`), keyed by
    // the concrete Self type the way `fold_size_const_global` keys a layout.
    // Charon renders every impl as `<Impl>` and leaves the external impl
    // body opaque, so a leaf match cannot see that Self. Leave the read
    // residual; a defining initializer still folds through `const_eval_global`.
    let _ = segments;
    None
}

/// Supply the value of a `CodeFlags` associated constant. `bitflags!`
/// generates each flag as an `impl CodeFlags { const NAME: Self }` whose
/// initializer Charon records as an `Opaque` body (the `<Impl>` segment
/// anonymizes to `_`), so [`Lowering::const_eval_global`] finds no
/// in-LLBC init to evaluate and the read stays a `not registered` Call.
/// The value is a fixed compile-time `u32` bitmask, so emit it by-value
/// as the same `ConstUInt` an inline unsigned integer literal lowers to —
/// a `flags.contains(CodeFlags::VARARGS)` test then folds to the integer
/// bit-and the `bitflags` `.contains` inlines to. Mirrors
/// [`primitive_float_const`] for `f64::INFINITY`.
/// `rustpython_common::encodings::<codec>::ENCODING_NAME` is a `&str`
/// constant in another crate. Charon leaves the initializer opaque, so
/// the global read is the literal the codec module publishes.
pub(in crate::front::mir) fn encoding_name_const(segments: &[String]) -> Option<OpKind> {
    if !segments.iter().any(|segment| segment == "encodings") {
        return None;
    }
    let module = segments.get(segments.len().wrapping_sub(2))?.as_str();
    let leaf = segments.last()?.as_str();
    let text = match (module, leaf) {
        ("utf8", "ENCODING_NAME") => "utf-8",
        ("latin_1", "ENCODING_NAME") => "latin-1",
        ("ascii", "ENCODING_NAME") => "ascii",
        ("unicode_escape", "ENCODING_NAME") => "unicodeescape",
        ("raw_unicode_escape", "ENCODING_NAME") => "rawunicodeescape",
        ("utf7", "ENCODING_NAME") => "utf-7",
        ("utf16", "ENCODING_NAME") => "utf-16",
        ("utf16", "ENCODING_NAME_LE") => "utf-16-le",
        ("utf16", "ENCODING_NAME_BE") => "utf-16-be",
        ("utf32", "ENCODING_NAME") => "utf-32",
        ("utf32", "ENCODING_NAME_LE") => "utf-32-le",
        ("utf32", "ENCODING_NAME_BE") => "utf-32-be",
        _ => return None,
    };
    Some(OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: vec!["__str_const".to_string(), text.to_string()],
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![]),
        result_ty: ValueType::Ref(None),
    })
}

pub(in crate::front::mir) fn code_flags_const(segments: &[String]) -> Option<OpKind> {
    let [first, second, .., impl_seg, leaf] = segments else {
        return None;
    };
    if first.as_str() != "rustpython_compiler_core"
        || second.as_str() != "bytecode"
        || impl_seg.as_str() != "<Impl>"
    {
        return None;
    }
    let bits: u32 = match leaf.as_str() {
        "OPTIMIZED" => 0x0001,
        "NEWLOCALS" => 0x0002,
        "VARARGS" => 0x0004,
        "VARKEYWORDS" => 0x0008,
        "NESTED" => 0x0010,
        "GENERATOR" => 0x0020,
        "COROUTINE" => 0x0080,
        "ITERABLE_COROUTINE" => 0x0100,
        "ASYNC_GENERATOR" => 0x0200,
        "FUTURE_DIVISION" => 0x20000,
        "FUTURE_ABSOLUTE_IMPORT" => 0x40000,
        "FUTURE_WITH_STATEMENT" => 0x80000,
        "FUTURE_PRINT_FUNCTION" => 0x100000,
        "FUTURE_UNICODE_LITERALS" => 0x200000,
        "FUTURE_BARRY_AS_BDFL" => 0x400000,
        "FUTURE_GENERATOR_STOP" => 0x800000,
        "FUTURE_ANNOTATIONS" => 0x1000000,
        "HAS_DOCSTRING" => 0x4000000,
        "METHOD" => 0x8000000,
        _ => return None,
    };
    Some(OpKind::ConstUInt(u64::from(bits)))
}

/// `pub const CO_FAST_CELL: u8 = CoFastFlags::from_element(CoFastFlag::Cell).bits()`
/// lives in `rustpython_compiler_core`, outside the extraction set. Charon
/// records the initializer as Opaque, so the global read is a 0-arg
/// FunctionPath that later fails `not registered in CallRegistry`.
/// `from_element` shifts 1 by the flag discriminant (`CoFastFlag::Cell = 6`
/// → `0x40`). Emit the same `ConstUInt` an in-LLBC harvest would.
pub(in crate::front::mir) fn co_fast_flags_const(segments: &[String]) -> Option<OpKind> {
    match segments {
        [first, second, leaf]
            if first.as_str() == "rustpython_compiler_core" && second.as_str() == "bytecode" =>
        {
            let bits: u8 = match leaf.as_str() {
                "CO_FAST_ARG_POS" => 0x02,
                "CO_FAST_ARG_KW" => 0x04,
                "CO_FAST_ARG_VAR" => 0x08,
                "CO_FAST_ARG" => 0x0E,
                "CO_FAST_HIDDEN" => 0x10,
                "CO_FAST_LOCAL" => 0x20,
                "CO_FAST_CELL" => 0x40,
                "CO_FAST_FREE" => 0x80,
                _ => return None,
            };
            Some(OpKind::ConstUInt(u64::from(bits)))
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn place_kind_label(k: &PlaceKind) -> &'static str {
    match k {
        PlaceKind::Local(_) => "Local",
        PlaceKind::Projection(_, _) => "Projection",
        PlaceKind::Global { .. } => "Global",
        PlaceKind::Unknown => "Unknown",
    }
}

pub(in crate::front::mir) fn rvalue_variant_name(rv: &Rvalue) -> &'static str {
    match rv {
        Rvalue::Use(_, _) => "Use",
        Rvalue::BinaryOp(..) => "BinaryOp",
        Rvalue::UnaryOp(..) => "UnaryOp",
        Rvalue::Ref { .. } => "Ref",
        Rvalue::Aggregate(..) => "Aggregate",
        Rvalue::Discriminant(_) => "Discriminant",
        Rvalue::Cast(..) => "Cast",
        Rvalue::Len(_) => "Len",
        Rvalue::Repeat { .. } => "Repeat",
        Rvalue::RawPtr { .. } => "RawPtr",
        Rvalue::NullaryOp(..) => "NullaryOp",
        Rvalue::ShallowInitBox(..) => "ShallowInitBox",
        Rvalue::Unknown => "Unknown",
    }
}

/// Subset of MIR constant kinds the driver currently knows how to
/// emit. Widen as the corpus grows past `straight_line_add`.
pub(in crate::front::mir) enum DecodedConst {
    Int(i64),
    UInt(u64),
    Int128(i128),
    UInt128(u128),
    Bool(bool),
    Float(u64),
    /// An `f32` literal, as its f32 bit pattern.  Charon records the
    /// width on the constant (`{"Float": {"value": "...", "ty": "F32"}}`),
    /// and parsing both widths into an f64 bit pattern is what erased it.
    SingleFloat(u32),
    /// String / byte-string literals. The IR has no dedicated string
    /// constant opkind; the codewriter treats these as opaque pointer-typed
    /// values. We carry the textual representation as a unique-string
    /// `ConstValue` so the generated IR is stable across runs.
    Str(String),
    /// A Rust `char` literal: one Unicode scalar
    /// (`bookkeeper.py` `immutablevalue` `SomeUnicodeCodePoint`).
    UniChar(u32),
    /// Constant function pointer (`FnDef`). Encoded as a synthetic
    /// `FunctionPath` so it shares the existing `Call` lowering path
    /// when threaded into an indirect call site. `segments` are the
    /// harvest display spelling; `resolved` is the FunDecl identity
    /// (`registered_path_for_fun_decl` / spec leaf), the stand-in for
    /// the function object (`bookkeeper.py Bookkeeper.getdesc`).
    FnPath {
        segments: Vec<String>,
        resolved: crate::parse::CallPath,
    },
}

/// Unresolved `Opaque` / `VTableRef` / `TraitConst` share the
/// `__str_const` path with a real string literal. `getkind` of that
/// word is `'r'`, so `CallControl.getcalldescr` rejects a `usize`
/// parameter and the template stays `dont_look_inside`. A real rstr
/// piece stays `Str` (`emit_str_const` / `rstr.py` `StringRepr`).
pub(in crate::front::mir) fn is_unresolved_const_sentinel(text: &str) -> bool {
    text == "__trait_const" || text == "__vtable_ref" || text.starts_with("opaque:")
}

pub(in crate::front::mir) fn str_const_call_result_ty(text: &str) -> ValueType {
    if is_unresolved_const_sentinel(text) {
        ValueType::Ref(None)
    } else {
        ValueType::Str
    }
}

/// The op `build_rvalue` emits for an `Operand::Const`. A PromotedConst
/// body that copies that constant and returns a borrow of it folds to
/// the same op (`flowspace` `Constant`). A Unicode scalar in a const
/// initializer is the code-point int (`getkind` of UniChar); the rvalue
/// path emits `unichr` in [`Lowering::emit_decoded_const`].
pub(in crate::front::mir) fn decoded_const_to_op(decoded: DecodedConst) -> OpKind {
    match decoded {
        DecodedConst::Int(n) => OpKind::ConstInt(n),
        DecodedConst::UInt(n) => OpKind::ConstUInt(n),
        DecodedConst::Int128(n) => OpKind::ConstInt128(n),
        DecodedConst::UInt128(n) => OpKind::ConstUInt128(n),
        DecodedConst::Bool(b) => OpKind::ConstBool(b),
        DecodedConst::Float(bits) => OpKind::ConstFloat(bits),
        DecodedConst::SingleFloat(bits) => OpKind::ConstSingleFloat(bits),
        DecodedConst::UniChar(code) => OpKind::ConstInt(i64::from(code)),
        // String / byte-string constants — no ConstStr opkind exists;
        // synthesise a 0-arg `Call` whose path encodes the literal text
        // so the IR stays stable. A `&str` / `&[u8]` literal lowers to
        // `Ptr(STR)` (getkind `r`). The `__str_const` path is never
        // registered: the flowspace adapter pre-folds it to
        // `Constant('text')` (`flowspace_adapter.rs::is_str_const_define`).
        // A real rstr piece stamps `ValueType::Str` / `STRPTR`; an
        // unresolved sentinel stamps `Ref` (`CallControl.getcalldescr`).
        DecodedConst::Str(s) => {
            let result_ty = str_const_call_result_ty(&s);
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__str_const".to_string(), s],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty,
            }
        }
        // A function item used as a *value* rather than called. Upstream
        // materialises `Constant(funcptr)` of lltype `Ptr(FuncType)`
        // (`rtyper.getcallable`); `FuncType._gckind` is `raw`, so
        // `getkind` maps that pointer to `int`.
        DecodedConst::FnPath { segments, resolved } => {
            let mut synthetic = Vec::with_capacity(segments.len() + 1);
            synthetic.push(crate::model::FN_CONST_HEAD.to_string());
            synthetic.extend(segments);
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: synthetic,
                    resolved_path: Some(resolved),
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Int,
            }
        }
    }
}

/// Literal value tracked by [`const_eval_init_body`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum ConstLit {
    Int(i64),
    /// See [`DecodedConst::SingleFloat`].
    SingleFloat(u32),
    /// Unsigned integer bits.  Keeping this distinct is required while
    /// evaluating const initializers: `(1_u64 << 63) - 1` cannot be
    /// evaluated correctly after prematurely reinterpreting the first
    /// shift result as a negative `i64`.
    UInt(u64),
    Bool(bool),
    Float(u64),
    /// `*Checked` binop result `(value, overflowed)`; read back via
    /// `Field[Tuple 2, 0|1]` projections.
    Checked(i64, bool),
    CheckedUInt(u64, bool),
    /// Fieldless enum discriminant. Intermediate for `bitflagset`'s
    /// `from_element` (`element as u8`). As a const's result it is the
    /// by-value fieldless-enum constant: `tyref_to_value_type` colors
    /// that type `Int`, and the constructor folds to `ConstInt`.
    EnumDisc(u64),
    /// `1 << disc` from an opaque `from_element`. `bits` reads the word back.
    BitflagBits(u64),
    /// A `&str` / `str` literal. The IR has no dedicated string
    /// `OpKind`; [`const_lit_to_op`] emits the same synthetic
    /// `__str_const` [`fold_named_const_on_llbc`] uses for a named
    /// `const NAME: &str = "..."`.
    Str(String),
    /// A `char` code point. A scalar `as` cast reads it as integer bits;
    /// [`const_lit_to_op`] emits it as `ConstInt`, which
    /// `emit_const_op_for_place` turns back into a UniChar for a `char`
    /// place. An aggregate field never carries it (the aggregate's place
    /// type is not `char`).
    Char(u32),
}

thread_local! {
    static NAMED_CONST_FOLDS: std::cell::RefCell<
        std::collections::HashMap<String, Option<OpKind>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
    /// Crates whose folds the table already holds, so a repeat can be
    /// told from the next crate of the same invocation.
    static NAMED_CONST_CRATES: std::cell::RefCell<
        std::collections::HashSet<String>,
    > = std::cell::RefCell::new(std::collections::HashSet::new());
}

pub(in crate::front::mir) struct NamedConstFoldsGuard {
    pub(in crate::front::mir) previous: std::collections::HashMap<String, Option<OpKind>>,
    pub(in crate::front::mir) previous_crates: std::collections::HashSet<String>,
}

impl NamedConstFoldsGuard {
    pub(in crate::front::mir) fn push(
        folds: std::collections::HashMap<String, Option<OpKind>>,
    ) -> Self {
        let previous =
            NAMED_CONST_FOLDS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), folds));
        let previous_crates =
            NAMED_CONST_CRATES.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
        Self {
            previous,
            previous_crates,
        }
    }
}

impl Drop for NamedConstFoldsGuard {
    fn drop(&mut self) {
        NAMED_CONST_FOLDS.with(|slot| {
            *slot.borrow_mut() = std::mem::take(&mut self.previous);
        });
        NAMED_CONST_CRATES.with(|slot| {
            *slot.borrow_mut() = std::mem::take(&mut self.previous_crates);
        });
    }
}

/// Install `folds` as this invocation's defining-crate NamedConst table
/// until the returned guard drops.
///
/// The production frontend parses one crate at a time (holding every
/// tree with the merged program blew a 12 GB container), so a
/// cross-crate read sees only the caller's `Opaque` initializer.  This
/// table is the defining crate's already-folded value, seeded per
/// pipeline invocation the same way [`crate::local_crates`] is: thread-
/// local because one translate run stays on one thread.
pub(crate) fn push_named_const_folds(
    folds: std::collections::HashMap<String, Option<OpKind>>,
) -> impl Drop {
    NamedConstFoldsGuard::push(folds)
}

pub(in crate::front::mir) fn named_const_fold_for_path(path: &str) -> Option<OpKind> {
    NAMED_CONST_FOLDS.with(|slot| slot.borrow().get(path).cloned().flatten())
}

/// Merge one harvested named-const entry into `table`.
///
/// An absent key is inserted as-is.  A present key becomes `None` when
/// either side is already `None` or the two `Some` values differ.
pub(in crate::front::mir) fn merge_named_const_fold_entry(
    table: &mut std::collections::HashMap<String, Option<OpKind>>,
    key: String,
    value: Option<OpKind>,
) {
    match table.get(&key) {
        None => {
            table.insert(key, value);
        }
        Some(existing) if existing.is_none() || value.is_none() || *existing != value => {
            table.insert(key, None);
        }
        Some(_) => {}
    }
}

/// Add one crate's folds to the table, restarting it when `crate_name`
/// repeats.
///
/// One frontend invocation loads each artefact once, so a crate that is
/// harvested a second time means a new invocation began.  Without the
/// restart the table would keep the previous invocation's entries, and a
/// later partial build could fold an Opaque foreign declaration with a
/// value harvested from unrelated input.
pub(in crate::front::mir) fn merge_named_const_folds(
    crate_name: &str,
    folds: std::collections::HashMap<String, Option<OpKind>>,
) {
    let restart = NAMED_CONST_CRATES.with(|slot| {
        let mut seen = slot.borrow_mut();
        if seen.insert(crate_name.to_string()) {
            return false;
        }
        seen.clear();
        seen.insert(crate_name.to_string());
        true
    });
    NAMED_CONST_FOLDS.with(|slot| {
        let mut table = slot.borrow_mut();
        if restart {
            table.clear();
        }
        for (key, value) in folds {
            merge_named_const_fold_entry(&mut table, key, value);
        }
    });
}

/// Fold every `NamedConst` whose initializer this LLBC actually
/// carries (a literal assign, or a computed body [`const_eval_init_body`]
/// can evaluate).  A foreign decl whose init Charon left `Opaque` has
/// nothing to fold.  An `--include`d foreign NamedConst with a
/// translated initializer is harvested the same as a local one; the
/// defining crate need not be extracted.  Values are the extraction
/// host's, as the use-site fold in the same artifact already reads them
/// (`libc::unix::bsd::apple::EAGAIN` is 35 on a darwin extraction).
/// A single declaration at a path is `Some(op)` when it folds and is
/// omitted when it does not, so a lone opaque foreign decl cannot poison
/// a value the defining crate's artefact may still supply.
/// Distinct declarations sharing a normalized path (inherent `<Impl>`
/// associated consts) keep `Some(op)` only when every decl folds to the
/// same value, otherwise the key is `None`, as
/// `harden_duplicate_leaf_metadata` withdraws a non-injective leaf; the
/// use site then evaluates the exact declaration.
/// A `None` entry poisons that path across artefacts so a later merge
/// cannot keep another crate's folded value for an ambiguous name.
pub(crate) fn harvest_named_const_folds(
    llbc: &Llbc,
) -> std::collections::HashMap<String, Option<OpKind>> {
    let mut by_path: std::collections::HashMap<String, Vec<Option<OpKind>>> =
        std::collections::HashMap::new();
    for gd in llbc.iter_global_decls() {
        if gd.global_kind_str() != Some("NamedConst") {
            continue;
        }
        let op = fold_named_const_on_llbc(llbc, gd.def_id)
            .or_else(|| {
                let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
                const_eval_init_body(llbc, &llbc.fn_by_id(init_id)?.unstructured()?)
            })
            .or_else(|| const_fn_int_array_op(llbc, gd.def_id))
            // Keep the variant and its fields together, as in
            // discover_foldable_const_lits (flowcontext.py LOAD_GLOBAL).
            .or_else(|| {
                named_const_prebuilt_op(llbc, gd.def_id).filter(|op| {
                    matches!(op, OpKind::ConstPrebuilt { value, .. }
                        if matches!(value.as_ref(), PrebuiltConst::Variant { .. }))
                })
            });
        by_path
            .entry(gd.item_meta.name_path())
            .or_default()
            .push(op);
    }
    let mut out = std::collections::HashMap::new();
    for (key, folds) in by_path {
        if folds.len() == 1 {
            if let Some(op) = folds.into_iter().next().flatten() {
                out.insert(key, Some(op));
            }
            continue;
        }
        let all_equal_folds =
            folds.iter().all(Option::is_some) && folds.windows(2).all(|pair| pair[0] == pair[1]);
        if all_equal_folds {
            out.insert(key, folds.into_iter().next().flatten());
        } else {
            out.insert(key, None);
        }
    }
    out
}

/// An `AnonConst` whose init copies one `NamedConst` (promoted `&FLAT`).
/// The named const still has no address.
pub(in crate::front::mir) fn named_const_promoted_in_anon(llbc: &Llbc, def_id: u64) -> Option<u64> {
    let g = llbc.global_by_id(def_id)?;
    if g.global_kind_str() != Some("AnonConst") {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(g)?;
    let u = llbc.fn_by_id(init_id)?.unstructured()?;
    let mut named = None;
    for bb in u.body() {
        for st in &bb.statements {
            let Ok(StmtKind::Assign(_, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            let Rvalue::Use(op, _) = rvalue else {
                continue;
            };
            let (Operand::Copy(place) | Operand::Move(place)) = op else {
                continue;
            };
            let PlaceKind::Global { id, .. } = place.kind else {
                continue;
            };
            let inner = llbc.global_by_id(id)?;
            if inner.global_kind_str() != Some("NamedConst") {
                continue;
            }
            if named.is_some() {
                return None;
            }
            named = Some(id);
        }
    }
    named
}

/// An `AnonConst` / promoted const whose init is `RangeInclusive::new`
/// of two integer constants.  rustc lifts `(a..=b)` out of the function;
/// Charon records the init as a 3-BB Call+Ref-return+Unwind, which
/// `promoted_init_from_body` will not splice.  The bounds are the live
/// host values RPython would already have at translation time.
pub(in crate::front::mir) fn promoted_int_range_inclusive_bounds(
    llbc: &Llbc,
    def_id: u64,
) -> Option<(i64, i64)> {
    let g = llbc.global_by_id(def_id)?;
    if g.global_kind_str() != Some("AnonConst") {
        return None;
    }
    let leaf = g.item_meta.name_path_str().rsplit("::").next()?.to_string();
    if !majit_charon_reader::ullbc::is_const_initializer_leaf(&leaf) {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(g)?;
    let u = llbc.fn_by_id(init_id)?.unstructured()?;
    let mut bounds = None;
    for bb in u.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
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
        let Some((owner, leaf)) = impl_method_owner_for_fundecl(llbc, fd) else {
            continue;
        };
        if leaf != "new"
            || !owner
                .rsplit("::")
                .next()
                .is_some_and(|s| s == "RangeInclusive")
        {
            continue;
        }
        if call.args.len() != 2 {
            return None;
        }
        let lo = operand_as_signed_int(llbc, &call.args[0])?;
        let hi = operand_as_signed_int(llbc, &call.args[1])?;
        if bounds.is_some() {
            return None;
        }
        bounds = Some((lo, hi));
    }
    bounds
}

/// Integer constant carried by a `RangeInclusive::new` operand: a
/// literal, or a `NamedConst` global (`KIND_PRIM_CHAR` / `KIND_PRIM_COMPLEX`).
pub(in crate::front::mir) fn operand_as_signed_int(llbc: &Llbc, op: &Operand) -> Option<i64> {
    match op {
        Operand::Const(value) => match decode_constant(llbc, value).ok()? {
            DecodedConst::Int(n) => Some(n),
            DecodedConst::UInt(n) => i64::try_from(n).ok(),
            DecodedConst::Int128(n) => i64::try_from(n).ok(),
            DecodedConst::UInt128(n) => i64::try_from(n).ok(),
            DecodedConst::UniChar(code) => Some(i64::from(code)),
            _ => None,
        },
        Operand::Copy(place) | Operand::Move(place) => {
            let PlaceKind::Global { id, .. } = &place.kind else {
                return None;
            };
            global_signed_int(llbc, *id)
        }
    }
}

pub(in crate::front::mir) fn global_signed_int(llbc: &Llbc, def_id: u64) -> Option<i64> {
    match fold_named_const_on_llbc(llbc, def_id).or_else(|| {
        let g = llbc.global_by_id(def_id)?;
        let init_id = crate::front::llbc_hints::marker_init_fun_id(g)?;
        const_eval_init_body(llbc, &llbc.fn_by_id(init_id)?.unstructured()?)
    })? {
        OpKind::ConstInt(n) => Some(n),
        OpKind::ConstUInt(n) => i64::try_from(n).ok(),
        _ => None,
    }
}

/// Fold a `NamedConst` whose initializer is the trivial
/// `_0 = const <lit>; return` shape in `llbc`.  `None` when the
/// initializer is missing, `Opaque`, or any non-literal assign.
/// A `char` stays the integer code point for const-eval
/// (`const_lit_from_decoded`); value emit goes through
/// [`Lowering::emit_decoded_const`].
pub(in crate::front::mir) fn decoded_named_const_on_llbc(
    llbc: &Llbc,
    def_id: u64,
) -> Option<DecodedConst> {
    let gd = llbc.global_by_id(def_id)?;
    if gd.global_kind_str() != Some("NamedConst") {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
    let init = llbc.fn_by_id(init_id)?;
    let body = init.unstructured()?;
    // The initializer must be exactly one literal assignment to the
    // return local (`_0 = const <lit>`); anything else (arithmetic,
    // calls, multiple assigns) is a computed const left to the
    // accessor path.
    let mut found: Option<serde_json::Value> = None;
    let forward_blocks = forward_reachable_mask(llbc, &body);
    for (bb_idx, blk) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &blk.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            let is_local0 = matches!(place.kind, PlaceKind::Local(0));
            let lit = match &rvalue {
                Rvalue::Use(Operand::Const(c), _) => llbc.const_expr_literal(c),
                _ => None,
            };
            match lit {
                Some(l) if is_local0 => {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(l);
                }
                // A non-literal write to _0 (computed const) — bail.
                _ if is_local0 => return None,
                _ => {}
            }
        }
    }
    decode_literal(&found?).ok()
}

pub(in crate::front::mir) fn fold_named_const_on_llbc(llbc: &Llbc, def_id: u64) -> Option<OpKind> {
    Some(decoded_const_to_op(decoded_named_const_on_llbc(
        llbc, def_id,
    )?))
}

/// Discriminant of a fieldless enum variant aggregate. The unit variant of
/// an enum with payloads (`None` of `Option<i32>`) is an instance of its
/// class like the others, not a number.
///
/// `{"Adt": [type, variant_index, null]}` with no operands. The index is
/// the variant's position, not the bit `from_element` shifts by.
pub(in crate::front::mir) fn unit_enum_discriminant(
    llbc: &Llbc,
    kind: &serde_json::Value,
) -> Option<u64> {
    let adt = kind.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let id = head
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| head.as_u64())?;
    let variant = usize::try_from(adt.get(1)?.as_u64()?).ok()?;
    let td = llbc.type_by_id(id)?;
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    if !type_decl_is_fieldless_enum(td, llbc) {
        return None;
    }
    let variant = variants.get(variant)?;
    if !variant.fields.is_empty() {
        return None;
    }
    u64::try_from(variant.discriminant_i64()?).ok()
}

/// A shared borrow of a flag carrier is the carrier. A promoted `&FLAG`
/// copies the NamedConst and borrows it; the transparent wrapper has
/// already peeled to the integer word, so that word is the same carrier.
/// Other borrows stay residual so a pointer-identity initializer is not
/// folded as an integer.
pub(in crate::front::mir) fn const_eval_borrowed_flag(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ConstLit>,
    place: &Place,
) -> Option<ConstLit> {
    let lit = match &place.kind {
        PlaceKind::Local(n) => locals.get(n).cloned()?,
        PlaceKind::Projection(inner, elem) if elem.label() == "Deref" => {
            const_eval_borrowed_flag(llbc, locals, inner)?
        }
        _ => return None,
    };
    match lit {
        v @ (ConstLit::EnumDisc(_) | ConstLit::BitflagBits(_)) => Some(v),
        // The peeled flag word lives in an ADT local (`CodeFlags`). A
        // primitive integer (or `&i64`) is a pointer-identity borrow.
        v @ (ConstLit::Int(_) | ConstLit::UInt(_)) if const_ty_peels_to_adt(llbc, &place.ty) => {
            Some(v)
        }
        _ => None,
    }
}

/// Shared borrow of a string constant. A `const NAME: &str = if cfg! {..}`
/// initializer assigns `_0 = &Global(anon_str)` after a Switch; the
/// AnonConst holds the text (`const_expr` or a trivial init body).
/// Flag-carrier borrows stay in [`const_eval_borrowed_flag`].
pub(in crate::front::mir) fn const_eval_borrowed_str(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ConstLit>,
    place: &Place,
    depth: usize,
) -> Option<ConstLit> {
    match &place.kind {
        PlaceKind::Local(n) => match locals.get(n)? {
            ConstLit::Str(s) => Some(ConstLit::Str(s.clone())),
            _ => None,
        },
        PlaceKind::Global { id, .. } => match eval_global_const_lit(llbc, *id, depth + 1)? {
            ConstLit::Str(s) => Some(ConstLit::Str(s)),
            _ => None,
        },
        PlaceKind::Projection(inner, elem) if elem.label() == "Deref" => {
            const_eval_borrowed_str(llbc, locals, inner, depth)
        }
        _ => None,
    }
}

/// Literal of an immutable `NamedConst` / `AnonConst`. An AnonConst
/// rustc promoted from a `&str` literal often stores the text on the
/// GlobalDecl (`const_expr`) rather than in an init FunDecl.
pub(in crate::front::mir) fn eval_global_const_lit(
    llbc: &Llbc,
    def_id: u64,
    depth: usize,
) -> Option<ConstLit> {
    if depth > 32 {
        return None;
    }
    let global = llbc.global_by_id(def_id)?;
    if !global.is_const_value() {
        return None;
    }
    if let Some(init_id) = crate::front::llbc_hints::marker_init_fun_id(global) {
        if let Some(init) = llbc.fn_by_id(init_id) {
            if let Some(body) = init.unstructured() {
                if let Some(lit) = const_eval_init_body_lit(llbc, &body, depth) {
                    return Some(lit);
                }
            } else {
                return const_eval_core_num_associated_const(llbc, def_id)
                    .or_else(|| attached_const_lit(llbc, global))
                    .or_else(|| primitive_float_const_lit(global));
            }
        }
    }
    if let Some(expr) = global.const_expr() {
        if let Some(lit) = decode_const_lit(llbc, expr) {
            return Some(lit);
        }
    }
    const_eval_core_num_associated_const(llbc, def_id).or_else(|| primitive_float_const_lit(global))
}

/// [`primitive_float_const`] as a [`ConstLit`] for an initializer that
/// reads `f64::<NAME>` / `f64::consts::<NAME>`. The path is the global's
/// `item_meta` (`flowcontext.py` `find_global`); the table is not copied.
fn primitive_float_const_lit(global: &GlobalDecl) -> Option<ConstLit> {
    match primitive_float_const(&static_key_segments(&global.item_meta.name))? {
        OpKind::ConstFloat(bits) => Some(ConstLit::Float(bits)),
        OpKind::ConstSingleFloat(bits) => Some(ConstLit::SingleFloat(bits)),
        _ => None,
    }
}

/// The literal another artefact evaluated for `global`, whose initializer is
/// not in this one. An operation does not tell a `char` or the discriminant
/// of an enum from an integer; the declared type does.
fn attached_const_lit(llbc: &Llbc, global: &GlobalDecl) -> Option<ConstLit> {
    let op = attached_foldable_lit(llbc, global.def_id)?;
    let ty = global.tyref.as_ref()?;
    match op {
        OpKind::ConstInt(n) if tyref_is_char(ty, llbc) => {
            Some(ConstLit::Char(u32::try_from(n).ok()?))
        }
        OpKind::ConstInt(n) if !json_ty_is_copy_scalar(tyref_node(ty, llbc)?, llbc) => {
            Some(ConstLit::EnumDisc(u64::try_from(n).ok()?))
        }
        OpKind::ConstInt(n) => Some(ConstLit::Int(n)),
        OpKind::ConstUInt(n) => Some(ConstLit::UInt(n)),
        OpKind::ConstBool(b) => Some(ConstLit::Bool(b)),
        OpKind::ConstFloat(bits) => Some(ConstLit::Float(bits)),
        OpKind::ConstSingleFloat(bits) => Some(ConstLit::SingleFloat(bits)),
        OpKind::Call {
            target: CallTarget::FunctionPath { mut segments, .. },
            ..
        } => Some(ConstLit::Str(segments.pop()?)),
        _ => None,
    }
}

/// Peel `Ref` / `RawPtr` / hash-cons wrappers and report whether the
/// pointee is an ADT. Used to tell a transparent flag wrapper from a
/// primitive integer the same borrow evaluator must not fold.
pub(in crate::front::mir) fn const_ty_peels_to_adt(llbc: &Llbc, ty: &TyRef) -> bool {
    let mut v: &serde_json::Value = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
        TyRef::Dedup { id } => match llbc.dedup_body(*id) {
            Some(body) => body,
            None => return false,
        },
    };
    loop {
        let Some(obj) = v.as_object() else {
            return false;
        };
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = match llbc.dedup_body(id) {
                Some(body) => body,
                None => return false,
            };
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            match arr.get(1) {
                Some(inner) => {
                    v = inner;
                    continue;
                }
                None => return false,
            }
        }
        if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            match arr.first() {
                Some(inner) => {
                    v = inner;
                    continue;
                }
                None => return false,
            }
        }
        return obj.contains_key("Adt");
    }
}

/// BinOp name for `core::intrinsics::{add,sub,mul}_with_overflow`.
/// Debug-MIR writes those as Calls; the product is the same scalar a
/// `MulChecked` BinaryOp lowers to (`operation.rs` `canonical_binop_label`).
pub(in crate::front::mir) fn overflow_intrinsic_binop(path: &str) -> Option<&'static str> {
    match path {
        "core::intrinsics::add_with_overflow" => Some("add"),
        "core::intrinsics::sub_with_overflow" => Some("sub"),
        "core::intrinsics::mul_with_overflow" => Some("mul"),
        _ => None,
    }
}

/// Debug-MIR overflow intrinsic a const initializer uses for
/// `N * WORD` / `a + b` (`core::intrinsics::mul_with_overflow` and
/// the add/sub twins).  rustc already const-checked the initializer, so
/// the overflow flag is false; the pair is the same `Checked` /
/// `CheckedUInt` a `MulChecked` BinaryOp folds to.
pub(in crate::front::mir) fn const_eval_overflow_intrinsic(
    llbc: &Llbc,
    fun_id: u64,
    args: &[ConstLit],
) -> Option<ConstLit> {
    let path = llbc.fn_by_id(fun_id)?.item_meta.name_path();
    let op = match overflow_intrinsic_binop(&path) {
        Some("add") => "AddChecked",
        Some("sub") => "SubChecked",
        Some("mul") => "MulChecked",
        _ => return None,
    };
    let [lhs, rhs] = args else {
        return None;
    };
    const_eval_binop(
        &serde_json::Value::String(op.to_string()),
        lhs.clone(),
        rhs.clone(),
    )
}

/// Opaque `from_element` / `bits` from `bitflagset`.
///
/// `from_element` is `(1 as repr) << (element as u8)`. `bits` returns that
/// word. Both callees are `Opaque` in the extraction (the crate is outside
/// the LLBC set), so the initializer would otherwise lower to a nullary
/// call on the const's own path.
pub(in crate::front::mir) fn const_eval_opaque_bitflag_call(
    llbc: &Llbc,
    fun_id: u64,
    args: &[ConstLit],
) -> Option<ConstLit> {
    let fd = llbc.fn_by_id(fun_id)?;
    if fd.has_unstructured_body() {
        return None;
    }
    let leaf = fd.item_meta.name_path_str();
    let leaf = leaf.rsplit("::").next()?;
    match (leaf, args) {
        ("from_element", [ConstLit::EnumDisc(disc)]) => {
            let shift = u8::try_from(*disc).ok()?;
            let mask = 1u64.checked_shl(u32::from(shift))?;
            Some(ConstLit::BitflagBits(mask))
        }
        ("bits", [ConstLit::BitflagBits(mask)]) => Some(ConstLit::UInt(*mask)),
        _ => None,
    }
}

/// Evaluate a global's single-value init body over literal locals.
///
/// Upstream needs no analog: RPython constants are live host values at
/// translation time, so a computed constant like `-(1i64 << 62)`
/// reaches the annotator already folded (flowspace constant folding).
/// ULLBC instead carries the unevaluated init MIR — in the dev profile
/// a shift or negation drags an overflow-assert diamond along — so fold
/// it here: execute literal assigns, follow each `Assert` whose
/// condition evaluates to its `expected` value (rustc already
/// const-checked the initializer), fold a `core::mem::size_of` /
/// `align_of` Call terminator to the target layout width, and bail to
/// the residual `Call` lowering on any other shape.
pub(in crate::front::mir) fn const_eval_init_body(llbc: &Llbc, u: &Unstructured) -> Option<OpKind> {
    match const_eval_init_body_lit(llbc, u, 0) {
        Some(lit) => const_lit_to_op(lit),
        None => const_eval_init_body_number(llbc, u),
    }
}

/// A number that the initializer takes out of another constant:
/// `match cConfig::RUSAGE_SELF { Some(v) => v, None => 0 }`.
fn const_eval_init_body_number(llbc: &Llbc, u: &Unstructured) -> Option<OpKind> {
    let ret = u.locals.locals.iter().find(|local| local.index == 0)?;
    if !json_ty_is_copy_scalar(tyref_node(&ret.ty, llbc)?, llbc) {
        return None;
    }
    match eval_prebuilt_const_body(llbc, u, prebuilt_locals_buf(u), 0)? {
        PrebuiltConst::Int(n) => Some(OpKind::ConstInt(n)),
        PrebuiltConst::UInt(n) => Some(OpKind::ConstUInt(n)),
        PrebuiltConst::Bool(b) => Some(OpKind::ConstBool(b)),
        PrebuiltConst::Float(bits) => Some(OpKind::ConstFloat(bits)),
        _ => None,
    }
}

/// Fold a `NamedConst` whose init is a const fn returning `[i64; N]` /
/// `[u8; N]` (or that array directly) into `__const_int_array`.
///
/// `rbigint.py` `ptwotable` is a prebuilt list read by `_x_mul`. The Rust
/// const is `PTWOTABLE = make_ptwotable()`, a loop Charon keeps as MIR, so
/// the literal-aggregate lane never sees the elements. Evaluating that
/// const fn is the translation-time value RPython already has.
pub(in crate::front::mir) fn const_fn_int_array_op(llbc: &Llbc, def_id: u64) -> Option<OpKind> {
    let gd = llbc.global_by_id(def_id)?;
    if gd.global_kind_str() != Some("NamedConst") {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
    let items = eval_const_int_array(llbc, &llbc.fn_by_id(init_id)?.unstructured()?, 0)?;
    if items.is_empty() {
        return None;
    }
    let mut segments = Vec::with_capacity(items.len() + 1);
    segments.push("__const_int_array".to_string());
    for n in items {
        segments.push(n.to_string());
    }
    Some(OpKind::Call {
        target: CallTarget::function_path(segments),
        args: Vec::new(),
        result_ty: ValueType::Ref(None),
    })
}

#[derive(Clone)]
pub(in crate::front::mir) enum ArrVal {
    Lit(ConstLit),
    Arr(Vec<i64>),
    /// Shared borrow of the local that holds the array.
    RefOf(u64),
    /// Unsized slice of that same array (`slice::len`'s receiver).
    SliceOf(u64),
}

pub(in crate::front::mir) fn eval_const_int_array(
    llbc: &Llbc,
    u: &Unstructured,
    depth: usize,
) -> Option<Vec<i64>> {
    if depth > 4 {
        return None;
    }
    let mut locals: std::collections::HashMap<u64, ArrVal> = std::collections::HashMap::new();
    let mut bb = 0usize;
    for _ in 0..8192 {
        let block = u.body().get(bb)?;
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(_))
                | Ok(StmtKind::StorageDead(_))
                | Ok(StmtKind::PlaceMention(_))
                | Ok(StmtKind::Borrowck(_)) => {}
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let Some((arr_local, index_op)) = array_index_place(place) {
                        let index = arr_index(llbc, &locals, &index_op)?;
                        let value = arr_as_i64(&eval_arr_rvalue(llbc, &locals, rvalue, depth)?)?;
                        let ArrVal::Arr(items) = locals.get_mut(&arr_local)? else {
                            return None;
                        };
                        let slot = items.get_mut(index)?;
                        *slot = value;
                        continue;
                    }
                    let PlaceKind::Local(dst) = place.kind else {
                        return None;
                    };
                    let value = eval_arr_rvalue(llbc, &locals, rvalue, depth)?;
                    locals.insert(dst, value);
                }
                _ => return None,
            }
        }
        match block.term_ref(llbc).ok()? {
            TermKind::Return => {
                return arr_items_of(&locals, locals.get(&0)?).map(|items| items.to_vec());
            }
            TermKind::Goto { target } => bb = *target as usize,
            TermKind::Assert { assert, target, .. } => {
                let ArrVal::Lit(ConstLit::Bool(cond)) =
                    eval_arr_operand(llbc, &locals, &assert.cond)?
                else {
                    return None;
                };
                if cond != assert.expected {
                    return None;
                }
                bb = *target as usize;
            }
            TermKind::Switch { discr, targets } => {
                let ArrVal::Lit(ConstLit::Bool(cond)) = eval_arr_operand(llbc, &locals, discr)?
                else {
                    return None;
                };
                let SwitchTargets::If(then_bb, else_bb) = targets else {
                    return None;
                };
                bb = *(if cond { then_bb } else { else_bb }) as usize;
            }
            TermKind::Call { call, target, .. } => {
                let PlaceKind::Local(dst) = call.dest.kind else {
                    return None;
                };
                locals.insert(dst, eval_arr_call(llbc, &locals, call, depth)?);
                bb = *target as usize;
            }
            TermKind::UnwindResume
            | TermKind::UnwindTerminate
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::UndefinedBehavior => return None,
            _ => return None,
        }
    }
    None
}

pub(in crate::front::mir) fn eval_arr_call(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ArrVal>,
    call: &CallPayload,
    depth: usize,
) -> Option<ArrVal> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let path = llbc.fn_by_id(*id)?.item_meta.name_path_str();
    if path.ends_with("::len") && call.args.len() == 1 {
        let ArrVal::SliceOf(arr_local) = eval_arr_operand(llbc, locals, &call.args[0])? else {
            return None;
        };
        let ArrVal::Arr(items) = locals.get(&arr_local)? else {
            return None;
        };
        return Some(ArrVal::Lit(ConstLit::UInt(items.len() as u64)));
    }
    if !call.args.is_empty() {
        return None;
    }
    let body = llbc.fn_by_id(*id)?.unstructured()?;
    Some(ArrVal::Arr(eval_const_int_array(llbc, &body, depth + 1)?))
}

pub(in crate::front::mir) fn eval_arr_rvalue(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ArrVal>,
    rvalue: &Rvalue,
    _depth: usize,
) -> Option<ArrVal> {
    match rvalue {
        Rvalue::Use(op, _) => eval_arr_operand(llbc, locals, op),
        Rvalue::Repeat {
            operand: op, count, ..
        } => {
            let fill = arr_as_i64(&eval_arr_operand(llbc, locals, op)?)?;
            let n = match decode_constant(llbc, count)
                .ok()
                .and_then(const_lit_from_decoded)
            {
                Some(ConstLit::UInt(n)) => n,
                Some(ConstLit::Int(n)) if n >= 0 => n as u64,
                _ => return None,
            };
            let n = usize::try_from(n).ok()?;
            if n == 0 || n > 4096 {
                return None;
            }
            Some(ArrVal::Arr(vec![fill; n]))
        }
        Rvalue::Aggregate(kind, operands) if kind.get("Array").is_some() => {
            if operands.len() > 4096 {
                return None;
            }
            let mut items = Vec::with_capacity(operands.len());
            for op in operands {
                items.push(arr_as_i64(&eval_arr_operand(llbc, locals, op)?)?);
            }
            Some(ArrVal::Arr(items))
        }
        Rvalue::Ref { place, .. } => {
            let local = match &place.kind {
                PlaceKind::Local(n) => *n,
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                    let PlaceKind::Local(n) = inner.kind else {
                        return None;
                    };
                    n
                }
                _ => return None,
            };
            Some(ArrVal::RefOf(arr_backing_local(locals, local)?))
        }
        Rvalue::UnaryOp(kind, op) => {
            if operator_name(kind) == Some("Cast")
                && kind
                    .as_object()
                    .and_then(|m| m.get("Cast"))
                    .and_then(|c| c.get("Unsize"))
                    .is_some()
            {
                let ArrVal::RefOf(n) = eval_arr_operand(llbc, locals, op)? else {
                    return None;
                };
                return Some(ArrVal::SliceOf(n));
            }
            let ArrVal::Lit(lit) = eval_arr_operand(llbc, locals, op)? else {
                return None;
            };
            Some(ArrVal::Lit(const_eval_unop(kind, lit)?))
        }
        Rvalue::BinaryOp(kind, lhs, rhs) => {
            let ArrVal::Lit(l) = eval_arr_operand(llbc, locals, lhs)? else {
                return None;
            };
            let ArrVal::Lit(r) = eval_arr_operand(llbc, locals, rhs)? else {
                return None;
            };
            Some(ArrVal::Lit(const_eval_binop(kind, l, r)?))
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn eval_arr_operand(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ArrVal>,
    op: &Operand,
) -> Option<ArrVal> {
    match op {
        Operand::Const(value) => Some(ArrVal::Lit(
            decode_constant(llbc, value)
                .ok()
                .and_then(const_lit_from_decoded)?,
        )),
        Operand::Copy(place) | Operand::Move(place) => match &place.kind {
            PlaceKind::Local(n) => locals.get(n).cloned(),
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                let PlaceKind::Local(n) = inner.kind else {
                    return None;
                };
                match locals.get(&n) {
                    Some(ArrVal::RefOf(m) | ArrVal::SliceOf(m)) => locals.get(m).cloned(),
                    Some(other) => Some(other.clone()),
                    None => None,
                }
            }
            PlaceKind::Projection(inner, elem) => {
                let PlaceKind::Local(n) = inner.kind else {
                    return None;
                };
                let idx = const_tuple_field_index(elem)?;
                match locals.get(&n)? {
                    ArrVal::Lit(ConstLit::Checked(v, _)) if idx == 0 => {
                        Some(ArrVal::Lit(ConstLit::Int(*v)))
                    }
                    ArrVal::Lit(ConstLit::Checked(_, o)) if idx == 1 => {
                        Some(ArrVal::Lit(ConstLit::Bool(*o)))
                    }
                    ArrVal::Lit(ConstLit::CheckedUInt(v, _)) if idx == 0 => {
                        Some(ArrVal::Lit(ConstLit::UInt(*v)))
                    }
                    ArrVal::Lit(ConstLit::CheckedUInt(_, o)) if idx == 1 => {
                        Some(ArrVal::Lit(ConstLit::Bool(*o)))
                    }
                    _ => None,
                }
            }
            _ => None,
        },
    }
}

pub(in crate::front::mir) fn array_index_place(place: &Place) -> Option<(u64, Operand)> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let PlaceKind::Local(arr_local) = inner.kind else {
        return None;
    };
    let ProjectionElem::Tagged(v) = elem else {
        return None;
    };
    let offset = v.as_object()?.get("Index")?.get("offset")?.clone();
    let op = serde_json::from_value(offset).ok()?;
    Some((arr_local, op))
}

pub(in crate::front::mir) fn arr_index(
    llbc: &Llbc,
    locals: &std::collections::HashMap<u64, ArrVal>,
    op: &Operand,
) -> Option<usize> {
    let ArrVal::Lit(lit) = eval_arr_operand(llbc, locals, op)? else {
        return None;
    };
    let n = match lit {
        ConstLit::UInt(n) => n,
        ConstLit::Int(n) if n >= 0 => n as u64,
        _ => return None,
    };
    usize::try_from(n).ok()
}

pub(in crate::front::mir) fn arr_as_i64(val: &ArrVal) -> Option<i64> {
    match val {
        ArrVal::Lit(ConstLit::Int(n)) => Some(*n),
        ArrVal::Lit(ConstLit::UInt(n)) => i64::try_from(*n).ok(),
        _ => None,
    }
}

fn arr_backing_local(locals: &std::collections::HashMap<u64, ArrVal>, local: u64) -> Option<u64> {
    match locals.get(&local)? {
        ArrVal::Arr(_) => Some(local),
        ArrVal::RefOf(n) | ArrVal::SliceOf(n) => Some(*n),
        _ => None,
    }
}

fn arr_items_of<'a>(
    locals: &'a std::collections::HashMap<u64, ArrVal>,
    val: &'a ArrVal,
) -> Option<&'a [i64]> {
    match val {
        ArrVal::Arr(items) => Some(items),
        ArrVal::SliceOf(n) | ArrVal::RefOf(n) => match locals.get(n)? {
            ArrVal::Arr(items) => Some(items),
            _ => None,
        },
        _ => None,
    }
}

pub(in crate::front::mir) fn projection_is_named_field(elem: &ProjectionElem) -> bool {
    matches!(
        elem,
        ProjectionElem::Tagged(payload)
            if payload.as_object().is_some_and(|map| map.contains_key("Field"))
    )
}

/// `local.field` or a nested field of it, without a deref in the chain.
pub(in crate::front::mir) fn place_is_field_projection_of_local(
    place: &Place,
    dest: usize,
) -> bool {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return false;
    };
    if !projection_is_named_field(elem) {
        return false;
    }
    match &inner.kind {
        PlaceKind::Local(i) => *i as usize == dest,
        PlaceKind::Projection(_, _) => place_is_field_projection_of_local(inner, dest),
        _ => false,
    }
}

pub(in crate::front::mir) enum ConstStructUse {
    None,
    FieldRead,
    Other,
}

pub(in crate::front::mir) fn operand_const_struct_use(
    op: &Operand,
    aliases: &std::collections::HashSet<usize>,
) -> ConstStructUse {
    let (Operand::Copy(place) | Operand::Move(place)) = op else {
        return ConstStructUse::None;
    };
    if aliases
        .iter()
        .any(|&d| place_is_field_projection_of_local(place, d))
    {
        ConstStructUse::FieldRead
    } else if aliases.iter().any(|&d| place_references_local(place, d)) {
        ConstStructUse::Other
    } else {
        ConstStructUse::None
    }
}

pub(in crate::front::mir) fn bump_const_struct_use(
    use_kind: ConstStructUse,
    fields: &mut usize,
    other: &mut usize,
) {
    match use_kind {
        ConstStructUse::FieldRead => *fields += 1,
        ConstStructUse::Other => *other += 1,
        ConstStructUse::None => {}
    }
}

pub(in crate::front::mir) fn place_is_const_struct_alias(
    place: &Place,
    aliases: &std::collections::HashSet<usize>,
) -> bool {
    aliases
        .iter()
        .any(|&d| place_is_field_projection_of_local(place, d) || place_references_local(place, d))
}

pub(in crate::front::mir) fn rvalue_is_const_struct_alias_copy(
    rvalue: &Rvalue,
    place: &Place,
    aliases: &std::collections::HashSet<usize>,
) -> bool {
    matches!(place.kind, PlaceKind::Local(j) if j != 0 && aliases.contains(&(j as usize)))
        && matches!(
            rvalue,
            Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _)
                if matches!(src.kind, PlaceKind::Local(i) if aliases.contains(&(i as usize)))
        )
}

pub(in crate::front::mir) fn scan_rvalue_const_struct(
    rvalue: &Rvalue,
    aliases: &std::collections::HashSet<usize>,
    fields: &mut usize,
    other: &mut usize,
) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => {
            bump_const_struct_use(operand_const_struct_use(op, aliases), fields, other);
        }
        Rvalue::BinaryOp(_, lhs, rhs) => {
            bump_const_struct_use(operand_const_struct_use(lhs, aliases), fields, other);
            bump_const_struct_use(operand_const_struct_use(rhs, aliases), fields, other);
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            if aliases.iter().any(|&d| place_references_local(place, d)) {
                *other += 1;
            }
        }
        Rvalue::Len(place) | Rvalue::Discriminant(place) => {
            if aliases
                .iter()
                .any(|&d| place_is_field_projection_of_local(place, d))
            {
                *fields += 1;
            } else if aliases.iter().any(|&d| place_references_local(place, d)) {
                *other += 1;
            }
        }
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                bump_const_struct_use(operand_const_struct_use(op, aliases), fields, other);
            }
        }
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
}

pub(in crate::front::mir) fn local_assignment_counts(
    llbc: &Llbc,
    body: &Unstructured,
) -> Vec<usize> {
    let mut counts = vec![0usize; body.locals.locals.len()];
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                && let PlaceKind::Local(i) = place.kind
                && let Some(count) = counts.get_mut(i as usize)
            {
                *count += 1;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(i) = call.dest.kind
            && let Some(count) = counts.get_mut(i as usize)
        {
            *count += 1;
        }
    }
    counts
}

/// Whole-local copies of `dest` that are themselves single-assignment.
/// The return place is a whole-value consumer and is never an alias.
pub(in crate::front::mir) fn const_struct_copy_aliases(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> std::collections::HashSet<usize> {
    use std::collections::HashSet;
    let counts = local_assignment_counts(llbc, body);
    let forward_blocks = forward_reachable_mask(llbc, body);
    let mut aliases = HashSet::from([dest]);
    let mut grew = true;
    while grew {
        grew = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(j) = place.kind else {
                    continue;
                };
                let j = j as usize;
                if j == 0 || aliases.contains(&j) || counts.get(j).copied() != Some(1) {
                    continue;
                }
                let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
                    continue;
                };
                let PlaceKind::Local(i) = src.kind else {
                    continue;
                };
                if aliases.contains(&(i as usize)) {
                    aliases.insert(j);
                    grew = true;
                }
            }
        }
    }
    aliases
}

/// `fold_op_list` keeps any operation it cannot prove safe. Fold a
/// const-struct local only when every use is a field read, including
/// through single-assignment whole-local copies: a projected store,
/// address-taking, or whole-value consumer leaves the aggregate.
pub(in crate::front::mir) fn const_struct_uses_are_field_reads(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    if dest == 0 {
        return false;
    }
    let aliases = const_struct_copy_aliases(llbc, body, dest);
    let mut fields = 0usize;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if rvalue_is_const_struct_alias_copy(rvalue, place, &aliases) {
                        continue;
                    }
                    scan_rvalue_const_struct(rvalue, &aliases, &mut fields, &mut other);
                    if matches!(place.kind, PlaceKind::Local(i) if aliases.contains(&(i as usize)))
                    {
                    } else if place_is_const_struct_alias(place, &aliases) {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(assert)) => bump_const_struct_use(
                    operand_const_struct_use(&assert.cond, &aliases),
                    &mut fields,
                    &mut other,
                ),
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Switch { discr, .. }) => bump_const_struct_use(
                operand_const_struct_use(discr, &aliases),
                &mut fields,
                &mut other,
            ),
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func {
                    bump_const_struct_use(
                        operand_const_struct_use(op, &aliases),
                        &mut fields,
                        &mut other,
                    );
                }
                for arg in &call.args {
                    bump_const_struct_use(
                        operand_const_struct_use(arg, &aliases),
                        &mut fields,
                        &mut other,
                    );
                }
                if matches!(call.dest.kind, PlaceKind::Local(i) if aliases.contains(&(i as usize)))
                {
                } else if place_is_const_struct_alias(&call.dest, &aliases) {
                    other += 1;
                }
            }
            Ok(TermKind::Assert { assert, .. }) => bump_const_struct_use(
                operand_const_struct_use(&assert.cond, &aliases),
                &mut fields,
                &mut other,
            ),
            _ => {}
        }
    }
    other == 0
}

/// Integer fields of a `NamedConst` whose initializer builds one
/// multi-field aggregate of integer literals (`ArrayToken { base_size,
/// item_size, len_offset }`). A whole-struct read of that const is an
/// unregistered nullary call; each field is the literal the aggregate stored.
///
/// `None` keeps today's call. A variant payload, a one-field aggregate, or
/// any operand [`const_eval_init_body_lit`] cannot reduce refuses the const.
pub(in crate::front::mir) fn const_struct_field_lits(
    llbc: &Llbc,
    global_id: u64,
) -> Option<Vec<u64>> {
    let global = llbc.global_by_id(global_id)?;
    if global.global_kind_str() != Some("NamedConst") {
        return None;
    }
    let init_id = crate::front::llbc_hints::marker_init_fun_id(global)?;
    let body = llbc.fn_by_id(init_id)?.unstructured()?;
    eval_const_struct_init(llbc, &body)
}

/// A struct aggregate, not an array or a tuple. An array const such as
/// `RBigInt::pow`'s `JMAPPING` is a value the edge has to carry; only a
/// nominal struct's fields are substituted one word at a time.
pub(in crate::front::mir) fn aggregate_is_nominal_adt(kind: &serde_json::Value) -> bool {
    let Some(adt) = kind.get("Adt").and_then(serde_json::Value::as_array) else {
        return false;
    };
    if adt.get(1).is_some_and(|variant| !variant.is_null()) {
        return false;
    }
    let Some(head) = adt.first() else {
        return false;
    };
    if head.as_u64().is_some() {
        return true;
    }
    match head.get("builtin") {
        None => head.get("id").is_some(),
        Some(builtin) => builtin.is_null(),
    }
}

pub(in crate::front::mir) fn eval_const_struct_init(
    llbc: &Llbc,
    u: &Unstructured,
) -> Option<Vec<u64>> {
    let n = u.locals.locals.len();
    let mut lits = vec![None; n];
    let mut structs: Vec<Option<Vec<u64>>> = vec![None; n];
    let mut bb = 0usize;
    for _ in 0..64 {
        let block = u.body().get(bb)?;
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(_))
                | Ok(StmtKind::StorageDead(_))
                | Ok(StmtKind::PlaceMention(_))
                | Ok(StmtKind::Borrowck(_)) => {}
                Ok(StmtKind::Assign(place, rvalue)) => {
                    let PlaceKind::Local(dst) = place.kind else {
                        return None;
                    };
                    let dst = usize::try_from(dst).ok()?;
                    if dst >= n {
                        return None;
                    }
                    match rvalue {
                        Rvalue::Use(op, _) => {
                            lits[dst] = Some(const_eval_struct_use_lit(llbc, &lits, op)?);
                            structs[dst] = None;
                        }
                        Rvalue::Aggregate(kind, operands)
                            if operands.len() >= 2 && aggregate_is_nominal_adt(kind) =>
                        {
                            let mut fields = Vec::with_capacity(operands.len());
                            for op in operands {
                                fields
                                    .push(lit_as_u64(const_eval_struct_use_lit(llbc, &lits, op)?)?);
                            }
                            structs[dst] = Some(fields);
                            lits[dst] = None;
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        match block.term_ref(llbc).ok()? {
            TermKind::Return => {
                let fields = structs.first()?.clone()?;
                return (fields.len() >= 2).then_some(fields);
            }
            TermKind::Goto { target } => bb = *target as usize,
            TermKind::Call { call, target, .. } => {
                let PlaceKind::Local(dst) = call.dest.kind else {
                    return None;
                };
                let dst = usize::try_from(dst).ok()?;
                if dst >= n {
                    return None;
                }
                lits[dst] = Some(const_eval_size_align_call(llbc, call)?);
                structs[dst] = None;
                bb = *target as usize;
            }
            _ => return None,
        }
    }
    None
}

pub(in crate::front::mir) fn const_eval_struct_use_lit(
    llbc: &Llbc,
    lits: &[Option<ConstLit>],
    op: &Operand,
) -> Option<ConstLit> {
    match op {
        Operand::Const(value) => decode_const_lit(llbc, value),
        Operand::Copy(place) | Operand::Move(place) => match &place.kind {
            PlaceKind::Local(n) => lits.get(*n as usize).cloned().flatten(),
            PlaceKind::Global { id, .. } => eval_global_const_lit(llbc, *id, 0),
            _ => None,
        },
    }
}

pub(in crate::front::mir) fn lit_as_u64(lit: ConstLit) -> Option<u64> {
    match lit {
        ConstLit::UInt(n) | ConstLit::EnumDisc(n) | ConstLit::BitflagBits(n) => Some(n),
        ConstLit::Int(n) if n >= 0 => u64::try_from(n).ok(),
        ConstLit::Bool(value) => Some(u64::from(value)),
        _ => None,
    }
}

pub(in crate::front::mir) fn const_eval_init_body_lit(
    llbc: &Llbc,
    u: &Unstructured,
    depth: usize,
) -> Option<ConstLit> {
    const_eval_init_body_with_locals(llbc, u, depth, std::collections::HashMap::new())
}

pub(in crate::front::mir) fn const_eval_init_body_with_locals(
    llbc: &Llbc,
    u: &Unstructured,
    depth: usize,
    mut locals: std::collections::HashMap<u64, ConstLit>,
) -> Option<ConstLit> {
    if depth > 32 {
        return None;
    }
    let eval_operand =
        |locals: &std::collections::HashMap<u64, ConstLit>, op: &Operand| -> Option<ConstLit> {
            match op {
                Operand::Copy(place) | Operand::Move(place) => match &place.kind {
                    PlaceKind::Local(n) => locals.get(n).cloned(),
                    // RPython hands already-folded module constants to the
                    // flowspace.  Charon instead leaves a `Place::Global`
                    // inside computed const MIR (`MASK = (1 << SHIFT) - 1`).
                    // Evaluate an immutable NamedConst / AnonConst initializer
                    // recursively so the resulting flow graph still carries
                    // one literal Constant rather than a synthetic accessor
                    // call. AnonConst is rustc's promoted use of a const
                    // (`PathElem::Builtin(PromotedConst)`).
                    PlaceKind::Global { id, .. } => eval_global_const_lit(llbc, *id, depth + 1),
                    // `checked_pair.0` / `.1` — the only projection an
                    // init body needs (`(1i64 << 62) - 1` reads its
                    // `SubChecked` result back field-wise).
                    PlaceKind::Projection(inner, elem) => {
                        if elem.label() == "Deref" {
                            return const_eval_borrowed_flag(llbc, locals, inner)
                                .or_else(|| const_eval_borrowed_str(llbc, locals, inner, depth));
                        }
                        if let Some((field, _)) = tyref_transparent_nonzst_field(&inner.ty, llbc)
                            && const_tuple_field_index(elem) == Some(field as u64)
                        {
                            return const_eval_borrowed_flag(llbc, locals, inner);
                        }
                        let PlaceKind::Local(n) = inner.kind else {
                            return None;
                        };
                        match (locals.get(&n)?, const_tuple_field_index(elem)?) {
                            (ConstLit::Checked(v, _), 0) => Some(ConstLit::Int(*v)),
                            (ConstLit::Checked(_, o), 1) => Some(ConstLit::Bool(*o)),
                            (ConstLit::CheckedUInt(v, _), 0) => Some(ConstLit::UInt(*v)),
                            (ConstLit::CheckedUInt(_, o), 1) => Some(ConstLit::Bool(*o)),
                            _ => None,
                        }
                    }
                    _ => None,
                },
                Operand::Const(value) => decode_const_lit(llbc, value),
            }
        };
    let mut bb = 0usize;
    // A genuine init body is a short assert-diamond chain; the step cap
    // only guards against cycles.
    for _ in 0..64 {
        let block = u.body().get(bb)?;
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(_))
                | Ok(StmtKind::StorageDead(_))
                | Ok(StmtKind::PlaceMention(_))
                | Ok(StmtKind::Borrowck(_)) => {}
                Ok(StmtKind::Assign(place, rvalue)) => {
                    let PlaceKind::Local(dst) = place.kind else {
                        return None;
                    };
                    let value = match &rvalue {
                        Rvalue::Use(op, _) => eval_operand(&locals, op)?,
                        Rvalue::UnaryOp(kind, op) => const_eval_unop_to(
                            kind,
                            eval_operand(&locals, op)?,
                            const_literal_ty(llbc, &place.ty),
                        )?,
                        Rvalue::Cast(kind, op, dest_ty) if cast_payload_is_transmute(kind) => {
                            const_eval_equal_width_float_int_transmute(
                                eval_operand(&locals, op)?,
                                const_literal_ty(llbc, dest_ty),
                            )?
                        }
                        Rvalue::Discriminant(place) => {
                            let PlaceKind::Local(local) = place.kind else {
                                return None;
                            };
                            let ConstLit::EnumDisc(value) = locals.get(&local)? else {
                                return None;
                            };
                            ConstLit::UInt(*value)
                        }
                        Rvalue::BinaryOp(kind, lhs, rhs) => const_eval_binop(
                            kind,
                            eval_operand(&locals, lhs)?,
                            eval_operand(&locals, rhs)?,
                        )?,
                        // A `repr(transparent)` struct is its one sized
                        // field. A fieldless variant is its discriminant:
                        // `bitflagset`'s `from_element` shifts by that value
                        // (`CoFastFlag::Cell` is 6, so the mask is `1 << 6`).
                        // `bitflags!` `from_bits_retain` also Aggregates a
                        // public wrapper that is a one-field Rust struct
                        // (`repr.transparent` false on that wrapper).
                        Rvalue::Aggregate(kind, operands) => {
                            if operands.is_empty()
                                && let Some(disc) = unit_enum_discriminant(llbc, kind)
                            {
                                ConstLit::EnumDisc(disc)
                            } else {
                                let index = const_transparent_aggregate_field(llbc, kind).or_else(
                                    || const_single_field_adt_aggregate_index(llbc, kind),
                                )?;
                                let field = eval_operand(&locals, operands.get(index)?)?;
                                // The aggregate's place is not `char`, so a char field cannot be emitted as its UniChar.
                                if matches!(field, ConstLit::Char(_)) {
                                    return None;
                                }
                                field
                            }
                        }
                        // Shared borrow of the flag word while `.bits()`
                        // reborrows it. Only the flag carriers propagate;
                        // any other borrow still refuses the initializer.
                        Rvalue::Ref { place, .. } => const_eval_borrowed_flag(llbc, &locals, place)
                            .or_else(|| const_eval_borrowed_str(llbc, &locals, place, depth))?,
                        _ => return None,
                    };
                    // rustc computes each assignment at the destination's
                    // width; re-narrow so a `Shl` that shifted bits out does
                    // not bake a too-wide constant.
                    locals.insert(
                        dst,
                        const_narrow_to_target(const_literal_ty(llbc, &place.ty), value),
                    );
                }
                _ => return None,
            }
        }
        match block.term_ref(llbc).ok()? {
            TermKind::Return => return locals.get(&0).cloned(),
            TermKind::Goto { target } => bb = *target as usize,
            TermKind::Switch { discr, targets } => {
                let ConstLit::Bool(cond) = eval_operand(&locals, discr)? else {
                    return None;
                };
                let SwitchTargets::If(then_bb, else_bb) = targets else {
                    return None;
                };
                bb = *(if cond { then_bb } else { else_bb }) as usize;
            }
            TermKind::Assert { assert, target, .. } => {
                let ConstLit::Bool(cond) = eval_operand(&locals, &assert.cond)? else {
                    return None;
                };
                if cond != assert.expected {
                    return None;
                }
                bb = *target as usize;
            }
            TermKind::Call { call, target, .. } => {
                let PlaceKind::Local(dst) = call.dest.kind else {
                    return None;
                };
                let value = match const_eval_size_align_call(llbc, call) {
                    Some(value) => value,
                    None => {
                        let args = call
                            .args
                            .iter()
                            .map(|arg| eval_operand(&locals, arg))
                            .collect::<Option<Vec<_>>>()?;
                        const_eval_const_fn_call(llbc, call, &args, depth)?
                    }
                };
                locals.insert(dst, value);
                bb = *target as usize;
            }
            _ => return None,
        }
    }
    None
}

/// Evaluate a call a const initializer makes to a `const fn` whose body
/// this LLBC carries, over literal arguments.
///
/// Only a `const fn` can be called from a const context, so the callee is
/// one rustc already evaluated to build the constant; running its body over
/// the same literals gives the host value RPython's flowspace would receive
/// as a prebuilt Constant.  A generic callee, a callee without a body, and
/// any body shape [`const_eval_init_body_with_locals`] cannot evaluate stay
/// unharvested.  Opaque `bitflagset` `from_element` / `bits` fold without a
/// body.
pub(in crate::front::mir) fn const_eval_const_fn_call(
    llbc: &Llbc,
    call: &CallPayload,
    args: &[ConstLit],
    depth: usize,
) -> Option<ConstLit> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    if let Some(lit) = const_eval_opaque_bitflag_call(llbc, *id, args) {
        return Some(const_narrow_to_target(
            const_literal_ty(llbc, &call.dest.ty),
            lit,
        ));
    }
    // Debug-MIR `N * WORD` NamedConst inits (`25 * WORD`) are a
    // `mul_with_overflow` Call plus overflow Assert, not a BinaryOp.
    // Fold the intrinsic here so an `--include`d foreign initializer
    // harvests; the generic-types gate below would otherwise refuse it.
    if let Some(lit) = const_eval_overflow_intrinsic(llbc, *id, args) {
        return Some(lit);
    }
    // `f64::from_bits` / `to_bits` (and f32) are Opaque in the artefact:
    // core is outside the extraction set, so there is no body to run.
    // Identify them by the resolved core/std path, as `size_of` does.
    if !llbc.fn_by_id(*id)?.has_unstructured_body()
        && let Some(lit) = const_eval_float_bits_call(llbc, *id, args)
    {
        return Some(const_narrow_to_target(
            const_literal_ty(llbc, &call.dest.ty),
            lit,
        ));
    }
    if reg
        .generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|types| !types.is_empty())
    {
        return None;
    }
    let body = llbc.fn_by_id(*id)?.unstructured()?;
    if body.locals.arg_count as usize != args.len() {
        return None;
    }
    let callee_locals = args
        .iter()
        .enumerate()
        .map(|(index, value)| (index as u64 + 1, value.clone()))
        .collect();
    let value = const_eval_init_body_with_locals(llbc, &body, depth + 1, callee_locals)?;
    Some(const_narrow_to_target(
        const_literal_ty(llbc, &call.dest.ty),
        value,
    ))
}

/// The operand index that is the value of a `repr(transparent)` struct
/// aggregate: its one sized field.  `None` for any other aggregate.
pub(in crate::front::mir) fn const_transparent_aggregate_field(
    llbc: &Llbc,
    kind: &serde_json::Value,
) -> Option<usize> {
    const_adt_aggregate_decl(llbc, kind)
        .and_then(|decl| transparent_nonzst_field(decl, llbc).map(|(index, _)| index))
}

/// Operand index of a single-field ADT aggregate, including a `bitflags!`
/// public wrapper whose layout records `transparent: false`.
///
/// `from_bits_retain` builds `Self` as `Aggregate` of the bits word, then
/// of an inner `InternalBitFlags` carrier. [`const_transparent_aggregate_field`]
/// only accepts `repr(transparent)` / the transparent-scalar registry;
/// the public wrapper is a one-field Rust struct of that carrier.
pub(in crate::front::mir) fn const_single_field_adt_aggregate_index(
    llbc: &Llbc,
    kind: &serde_json::Value,
) -> Option<usize> {
    let decl = const_adt_aggregate_decl(llbc, kind)?;
    if type_decl_is_closure_env(decl) {
        return None;
    }
    unique_nonzst_field(decl, llbc).map(|(index, _)| index)
}

fn const_adt_aggregate_decl<'a>(llbc: &'a Llbc, kind: &serde_json::Value) -> Option<&'a TypeDecl> {
    let adt = kind.as_object()?.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let type_id = match head.as_u64() {
        Some(id) => id,
        None => type_decl_ref_adt_id(head.as_object()?)?,
    };
    if adt.get(1).is_some_and(|variant| !variant.is_null()) {
        return None;
    }
    llbc.type_by_id(type_id)
}

/// Fold a const-init `Call` terminator only when it is nullary
/// `core::mem::size_of` / `align_of`. Any other callee stays unharvested:
/// that refusal is the fail-closed default
/// [`const_eval_init_body_lit`] used before this exemption.
pub(in crate::front::mir) fn const_eval_size_align_call(
    llbc: &Llbc,
    call: &CallPayload,
) -> Option<ConstLit> {
    if !call.args.is_empty() {
        return None;
    }
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let want_align = match fd.item_meta.name_path_str() {
        "core::mem::size_of" | "std::mem::size_of" => false,
        "core::mem::align_of" | "std::mem::align_of" => true,
        _ => return None,
    };
    let ty = size_align_call_type_arg(fd, &reg.generics)?;
    let bytes = size_align_of_tyexpr(llbc, want_align, ty)?;
    Some(const_narrow_to_target(
        const_literal_ty(llbc, &call.dest.ty),
        ConstLit::UInt(bytes),
    ))
}

/// `core::f64::<Impl>::from_bits` / `to_bits` (and f32 / `std::`).
///
/// The artefact records these as Opaque `const fn`s, so
/// [`const_eval_const_fn_call`] cannot run a body. The host already
/// knows the bitcast (`longlong2float` / `float2longlong` at run time);
/// a const initializer needs the bits as a `Constant`.
fn const_eval_float_bits_call(llbc: &Llbc, fun_id: u64, args: &[ConstLit]) -> Option<ConstLit> {
    let path = llbc.fn_by_id(fun_id)?.item_meta.name_path_str();
    let (method, width) = core_float_bits_method(path)?;
    match (method, width, args) {
        ("from_bits", 64, [ConstLit::UInt(bits)]) => Some(ConstLit::Float(*bits)),
        ("from_bits", 64, [ConstLit::Int(n)]) => Some(ConstLit::Float(*n as u64)),
        ("from_bits", 32, [ConstLit::UInt(bits)]) => Some(ConstLit::SingleFloat(*bits as u32)),
        ("from_bits", 32, [ConstLit::Int(n)]) => Some(ConstLit::SingleFloat(*n as u32)),
        ("to_bits", 64, [ConstLit::Float(bits)]) => Some(ConstLit::UInt(*bits)),
        ("to_bits", 32, [ConstLit::SingleFloat(bits)]) => Some(ConstLit::UInt(u64::from(*bits))),
        _ => None,
    }
}

/// Leaf `from_bits` / `to_bits` on a primitive float impl in `core` / `std`.
/// Longer prefixes (`f64::<Impl>::`) are tried first so a last-segment
/// match cannot accept `position_from_bits` / bitflags `from_bits`.
fn core_float_bits_method(path: &str) -> Option<(&'static str, u32)> {
    const PREFIXES: &[(&str, u32)] = &[
        ("core::f64::<Impl>::", 64),
        ("std::f64::<Impl>::", 64),
        ("core::f32::<Impl>::", 32),
        ("std::f32::<Impl>::", 32),
        ("core::f64::", 64),
        ("std::f64::", 64),
        ("core::f32::", 32),
        ("std::f32::", 32),
    ];
    for (prefix, width) in PREFIXES {
        let Some(leaf) = path.strip_prefix(prefix) else {
            continue;
        };
        if leaf.contains("::") {
            continue;
        }
        let method = match leaf {
            "from_bits" => "from_bits",
            "to_bits" => "to_bits",
            _ => continue,
        };
        return Some((method, *width));
    }
    None
}

fn cast_payload_is_transmute(kind: &serde_json::Value) -> bool {
    kind.as_str() == Some("Transmute")
        || kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("Transmute"))
}

/// Float↔integer transmute of equal width: the body of core's
/// `from_bits` / `to_bits` when the artefact keeps it (`mem::transmute`).
fn const_eval_equal_width_float_int_transmute(
    v: ConstLit,
    dest: Option<&serde_json::Value>,
) -> Option<ConstLit> {
    let dest_float = dest.and_then(|d| d.get("Float").and_then(serde_json::Value::as_str));
    match (v, dest_float) {
        (ConstLit::Float(bits), None) => Some(ConstLit::UInt(bits)),
        (ConstLit::SingleFloat(bits), None) => Some(ConstLit::UInt(u64::from(bits))),
        (ConstLit::UInt(bits), Some("F64")) | (ConstLit::UInt(bits), None) => {
            Some(ConstLit::Float(bits))
        }
        (ConstLit::Int(n), Some("F64")) | (ConstLit::Int(n), None) => {
            Some(ConstLit::Float(n as u64))
        }
        (ConstLit::UInt(bits), Some("F32")) => Some(ConstLit::SingleFloat(bits as u32)),
        (ConstLit::Int(n), Some("F32")) => Some(ConstLit::SingleFloat(n as u32)),
        _ => None,
    }
}

/// Byte size / alignment of a `size_of` / `align_of` type argument.
///
/// Primitive widths (including `usize` / `isize`) come from the
/// translation target, not from the host `size_of::<usize>()` and not
/// from the artefact's extraction-host `target_pointer_size`. Harvest
/// runs inside the translation pipeline
/// (`discover_foldable_const_lits` via
/// `build_semantic_program_via_active_frontend` and the prepass), once
/// per TARGET. `layout::target_word_size` reads
/// `CARGO_CFG_TARGET_POINTER_WIDTH` — Cargo sets that to the crate
/// target even in a build.rs running on a wider host — and only falls
/// back to the host width when that cfg is unset (the host *is* the
/// target). A wasm32 prepass therefore harvests 4, not the host's 8.
///
/// This is `llmemory.sizeof` (`llmemory.py`): a thin pointer, `Box` of a
/// sized pointee, or `fn` pointer is one address word; a fat pointer is
/// two. A tuple or a struct whose Charon field offsets did not resolve
/// still folds from its field types — alignment is the max of the
/// fields (`ItemOffset` of a `lltype.Struct`).
pub(in crate::front::mir) fn tyexpr_body<'a>(
    llbc: &'a Llbc,
    ty: &'a serde_json::Value,
) -> Option<&'a serde_json::Value> {
    if let Some(arr) = ty.get("Value").and_then(serde_json::Value::as_array) {
        return arr.get(1);
    }
    if let Some(id) = ty.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc.dedup_body(id);
    }
    Some(ty)
}

pub(in crate::front::mir) fn size_align_of_tyexpr(
    llbc: &Llbc,
    want_align: bool,
    ty: &serde_json::Value,
) -> Option<u64> {
    size_align_of_tyexpr_depth(llbc, want_align, ty, 0)
}

/// Type argument of a `size_of` / `align_of` call.
///
/// A generic call carries `T` in `Call.generics.types`. A monomorphized
/// FunDecl (`name_path` still `core::mem::align_of`) stores `T` on the
/// `Instantiated` name segment (`ItemMeta::instantiation`); the call
/// site generics are then empty.
pub(in crate::front::mir) fn size_align_call_type_arg<'a>(
    fd: &'a FunDecl,
    call_generics: &'a serde_json::Value,
) -> Option<&'a serde_json::Value> {
    call_generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
        .or_else(|| {
            fd.item_meta
                .instantiation()?
                .get("types")
                .and_then(serde_json::Value::as_array)
                .and_then(|types| types.first())
        })
}

pub(in crate::front::mir) fn size_align_of_tyexpr_depth(
    llbc: &Llbc,
    want_align: bool,
    ty: &serde_json::Value,
    depth: u8,
) -> Option<u64> {
    if depth > 24 {
        return None;
    }
    let body = strip_ty_indirections(ty, llbc)?;
    if let Some(lit) = body.get("Scalar") {
        return primitive_size_align(want_align, lit);
    }
    if matches!(body.as_str(), Some("Never")) {
        return Some(if want_align { 1 } else { 0 });
    }
    let word = crate::layout::target_word_size() as u64;
    if body.get("FnPtr").is_some() {
        return Some(word);
    }
    if let Some(pointee) = type_node_box_pointee(body, llbc) {
        // `Box<T>` of a sized `T` is one word; `Box<[T]>` / `Box<str>` /
        // `Box<dyn Trait>` is a fat pointer (two words, word aligned).
        if json_ty_is_statically_sized(pointee, llbc) {
            return Some(word);
        }
        return Some(if want_align {
            word
        } else {
            word.checked_mul(2)?
        });
    }
    if let Some(pointee) = raw_ptr_or_ref_pointee(body) {
        let pointee = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
        // A nominal ADT is thin only with ptr_metadata "None"
        // (`lltypelayout.py` `get_fixed_size`). Length / VTable /
        // InheritFrom stays unharvested so `size_of` remains a Call.
        if let Some(adt) = pointee.get("Adt")
            && adt.get("builtin").is_none_or(serde_json::Value::is_null)
        {
            if !nominal_adt_pointee(llbc, pointee) {
                return None;
            }
            return Some(word);
        }
        // Unsized pointee: a fat pointer is two words, word aligned.
        if !json_ty_is_statically_sized(pointee, llbc) {
            return Some(if want_align {
                word
            } else {
                word.checked_mul(2)?
            });
        }
        return Some(word);
    }
    if let Some(array) = body.get("Array").and_then(serde_json::Value::as_array)
        && array.len() >= 2
    {
        let elem_align = size_align_of_tyexpr_depth(llbc, true, &array[0], depth + 1)?;
        if want_align {
            return Some(elem_align);
        }
        let len = charon_array_len_to_string(&array[1], llbc)
            .parse::<u64>()
            .ok()?;
        let elem_size = size_align_of_tyexpr_depth(llbc, false, &array[0], depth + 1)?;
        return elem_size.checked_mul(len);
    }
    if let Some(slice) = body.get("Slice").and_then(serde_json::Value::as_array)
        && let Some(elem) = slice.first()
    {
        // `[T]` is unsized. Alignment is the element's (`ItemOffset` of
        // an array); size is not a translation-time constant.
        if want_align {
            return size_align_of_tyexpr_depth(llbc, true, elem, depth + 1);
        }
        return None;
    }
    // `C::Name` on `CodeObject<C>` (`w_code_const`'s
    // `align_of::<CodeObject<ConstantData>>()`). The unique impl binds
    // the projection (`llmemory.sizeof` after specialize).
    if let Some(arr) = body.get("TraitType").and_then(serde_json::Value::as_array)
        && arr.len() >= 2
        && let Some(resolved) = resolve_trait_assoc_type_value(&arr[0], &arr[1], llbc)
    {
        return size_align_of_tyexpr_depth(llbc, want_align, resolved, depth + 1);
    }
    // A leftover TypeVar is not a layout. Spec copies substitute first
    // (`size_align_const_from_tyexpr`).
    if body.get("TypeVar").is_some() {
        return None;
    }
    let adt = body.get("Adt")?.as_object()?;
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Str") {
        // `str` is unsized; `align_of::<str>()` is 1.
        return want_align.then_some(1);
    }
    let id = adt.get("id")?.as_u64()?;
    let decl = llbc.type_by_id(id)?;
    if let TypeDeclKind::Alias(aliased) = &decl.kind {
        return size_align_of_tyexpr_depth(llbc, want_align, aliased, depth + 1);
    }
    let target = layout_target();
    // Const-init harvest enumerates size_of/align_of arguments. AbsentOnTarget
    // is no layout (same as unresolved); a graph USE goes through
    // `size_align_const_from_tyexpr` / `size_align_for_target`.
    if let Some((size, align)) = harvest_size_align_for_target(decl, llbc, target) {
        let value = if want_align { align } else { size };
        if let Some(value) = value {
            return Some(value);
        }
    }
    // Charon leaves `bytecode::CodeObject` offsets unresolved (`chosen`
    // null). `llmemory.sizeof` still has the host/wasm probe.
    let canonical = strip_crate_prefix(&decl.item_meta.name_path());
    if let Some(exact) = crate::codeobject_layout::exact_layout_for(&canonical) {
        let value = if want_align { exact.align } else { exact.size };
        if let Some(value) = value {
            return Some(value);
        }
    }
    if let Some(layout) = harvest_layout_for_target(decl, llbc, &target) {
        let value = if want_align {
            layout.align
        } else {
            layout.size
        };
        if let Some(value) = value {
            return Some(value);
        }
    }
    adt_size_align_from_fields(llbc, decl, body, want_align, depth + 1)
}

pub(in crate::front::mir) fn raw_ptr_or_ref_pointee(
    body: &serde_json::Value,
) -> Option<&serde_json::Value> {
    let obj = body.as_object()?;
    if let Some(raw) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
        return raw.first();
    }
    obj.get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|parts| parts.get(1))
}

pub(in crate::front::mir) fn adt_size_align_from_fields(
    llbc: &Llbc,
    decl: &TypeDecl,
    owner: &serde_json::Value,
    want_align: bool,
    depth: u8,
) -> Option<u64> {
    let mut field_tys: Vec<TyRef> = Vec::new();
    match &decl.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            for field in fields {
                field_tys.push(size_align_subst_field(field, owner, llbc)?);
            }
        }
        TypeDeclKind::Enum(variants) => {
            for variant in variants {
                for field in &variant.fields {
                    field_tys.push(size_align_subst_field(field, owner, llbc)?);
                }
            }
        }
        TypeDeclKind::Alias(_) | TypeDeclKind::Opaque | TypeDeclKind::Unknown => return None,
    }
    let mut align = 1u64;
    let mut off = 0u64;
    let mut size_known = true;
    for field_ty in &field_tys {
        let field_node = tyref_node(field_ty, llbc)?;
        let stripped = strip_ty_indirections(field_node, llbc)?;
        let field_node = if let Some(arr) = stripped
            .get("TraitType")
            .and_then(serde_json::Value::as_array)
        {
            size_align_trait_type_from_owner(llbc, arr, owner).unwrap_or(stripped)
        } else {
            stripped
        };
        let field_align = size_align_of_tyexpr_depth(llbc, true, field_node, depth)?;
        align = align.max(field_align);
        if size_known {
            if let Some(field_size) = size_align_of_tyexpr_depth(llbc, false, field_node, depth) {
                off = align_up(off, field_align)?.checked_add(field_size)?;
            } else {
                size_known = false;
            }
        }
    }
    if want_align {
        Some(align)
    } else if size_known {
        align_up(off, align)
    } else {
        None
    }
}

/// `true` when `pointee` is a nominal ADT (`"builtin": null`) whose
/// declaration's `ptr_metadata` is `"None"` — a thin `lltype.Ptr`, one
/// word (`lltypelayout.py` `get_fixed_size`). A missing decl is unsized.
pub(in crate::front::mir) fn nominal_adt_pointee(llbc: &Llbc, pointee: &serde_json::Value) -> bool {
    let Some(adt) = pointee.get("Adt") else {
        return false;
    };
    match adt.get("builtin") {
        None => {}
        Some(builtin) if builtin.is_null() => {}
        Some(_) => return false,
    }
    let Some(id) = inline_adt_def_id(pointee) else {
        return false;
    };
    llbc.type_by_id(id)
        .is_some_and(|decl| decl.ptr_metadata.as_str() == Some("None"))
}

/// Field type with the owner's generic arguments substituted.
///
/// `substitute_spill_typevars` walks every Deduplicated id through the
/// type table, so a `[T; 0]` field whose length lives in the const table
/// declines. Size/align only need the element type (`llmemory.sizeof` of
/// an array is `n * sizeof(T)` / `alignof(T)`), so a Deduplicated id that
/// is not a type body is left in place.
pub(in crate::front::mir) fn size_align_subst_field(
    field: &majit_charon_reader::ullbc::FieldDecl,
    owner: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    let node = tyref_node(&field.ty, llbc)?;
    let value = size_align_subst_value(node, owner, llbc, 0)?;
    Some(TyRef::Other(value.into()))
}

pub(in crate::front::mir) fn size_align_subst_value(
    node: &serde_json::Value,
    owner: &serde_json::Value,
    llbc: &Llbc,
    depth: u8,
) -> Option<serde_json::Value> {
    if depth > 24 {
        return None;
    }
    if let Some(id) = node.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return match llbc.dedup_body(id) {
            Some(body) => size_align_subst_value(body, owner, llbc, depth + 1),
            None => Some(node.clone()),
        };
    }
    if node.get("TypeVar").is_some() {
        // `clause_spec::type_var_index`: depth-0 `Bound[0, i]` or `Free i`.
        // Charon type_decls spell the struct's own parameters both ways;
        // `llmemory.sizeof` of an instantiated `GcEntries<K, V>` must
        // read the owner's `generics.types[i]` for either spelling.
        let index = crate::front::clause_spec::type_var_index(node)?;
        let arg = type_decl_ref_generics(owner.get("Adt")?.as_object()?, llbc)?
            .get("types")?
            .as_array()?
            .get(index)?;
        return Some(arg.clone());
    }
    if let Some(items) = node.as_array() {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(size_align_subst_value(item, owner, llbc, depth + 1)?);
        }
        return Some(serde_json::Value::Array(out));
    }
    if let Some(obj) = node.as_object() {
        let mut out = serde_json::Map::new();
        for (key, value) in obj {
            out.insert(
                key.clone(),
                size_align_subst_value(value, owner, llbc, depth + 1)?,
            );
        }
        return Some(serde_json::Value::Object(out));
    }
    Some(node.clone())
}

/// `C::Name` on an instantiated ADT: a `Clause Bound[0, i]` is that
/// Adt's `trait_refs[i]` (`specialize.py` cachedgraph). The unique impl
/// is the fallback when the owner has no binding.
pub(in crate::front::mir) fn size_align_trait_type_from_owner<'a>(
    llbc: &'a Llbc,
    projection: &'a [serde_json::Value],
    owner: &'a serde_json::Value,
) -> Option<&'a serde_json::Value> {
    if projection.len() < 2 {
        return None;
    }
    if let Some(index) = traitref_clause_bound0_index(&projection[0], llbc)
        && let Some(tr) = type_decl_ref_generics(owner.get("Adt")?.as_object()?, llbc)?
            .get("trait_refs")?
            .as_array()?
            .get(index)
        && let Some(impl_id) = traitref_impl_id(tr, llbc, 0)
        && let Some(value) = trait_impl_assoc_value(llbc, impl_id, &projection[1])
    {
        return Some(value);
    }
    resolve_trait_assoc_type_value(&projection[0], &projection[1], llbc)
}

pub(in crate::front::mir) fn traitref_clause_bound0_index(
    v: &serde_json::Value,
    llbc: &Llbc,
) -> Option<usize> {
    let obj = traitref_unwrap(v, llbc, 0)?;
    let bound = obj.get("kind")?.get("Clause")?.get("Bound")?.as_array()?;
    if bound.first()?.as_u64()? != 0 {
        return None;
    }
    Some(bound.get(1)?.as_u64()? as usize)
}

pub(in crate::front::mir) fn align_up(offset: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return Some(offset);
    }
    let rem = offset % align;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

pub(in crate::front::mir) fn primitive_size_align(
    want_align: bool,
    lit: &serde_json::Value,
) -> Option<u64> {
    let word = crate::layout::target_word_size() as u64;
    if matches!(lit.as_str(), Some("Bool") | Some("Char")) {
        return Some(if lit.as_str() == Some("Char") { 4 } else { 1 });
    }
    let int_width = lit.get("Integer").and_then(|int| {
        int.get("Unsigned")
            .or_else(|| int.get("Signed"))
            .and_then(serde_json::Value::as_str)
    });
    let (size, align) = if let Some(width) = int_width {
        match width {
            "U8" | "I8" => (1, 1),
            "U16" | "I16" => (2, 2),
            "U32" | "I32" => (4, 4),
            "U64" | "I64" => (8, 8),
            "U128" | "I128" => (16, 16),
            "Usize" | "Isize" => (word, word),
            _ => return None,
        }
    } else if let Some(width) = lit.get("Float").and_then(serde_json::Value::as_str) {
        match width {
            "F32" => (4, 4),
            "F64" => (8, 8),
            _ => return None,
        }
    } else if lit.get("Bool").is_some() {
        (1, 1)
    } else {
        return None;
    };
    Some(if want_align { align } else { size })
}

/// Decode a `ConstantExpr` literal into a [`ConstLit`].
///
/// A `char` literal decodes to its code point (`bookkeeper.py`
/// `immutablevalue` of an integer after `ord`).
pub(in crate::front::mir) fn decode_const_lit(
    llbc: &Llbc,
    value: &serde_json::Value,
) -> Option<ConstLit> {
    let literal = llbc.const_expr_literal(value)?;
    if let Some(scalar) = literal.get("Scalar").and_then(serde_json::Value::as_object)
        && let Some((kind, payload)) = scalar.into_iter().next()
    {
        let pair = payload.as_array()?;
        let text = pair.get(1)?.as_str()?;
        return match kind.as_str() {
            "Signed" | "Isize" => text.parse::<i64>().ok().map(ConstLit::Int),
            "Unsigned" | "Usize" => text.parse::<u64>().ok().map(ConstLit::UInt),
            _ => None,
        };
    }
    if let Some(value) = literal.get("Bool").and_then(serde_json::Value::as_bool) {
        return Some(ConstLit::Bool(value));
    }
    if let Some(float) = literal.get("Float")
        && let Some(value) = float
            .get("value")
            .and_then(serde_json::Value::as_str)
            .and_then(|text| text.parse::<f64>().ok())
    {
        // See [`decode_literal_constant`]: the width rides beside the
        // value, and an `f32` keeps its own carrier.
        return Some(
            if float.get("ty").and_then(serde_json::Value::as_str) == Some("F32") {
                ConstLit::SingleFloat((value as f32).to_bits())
            } else {
                ConstLit::Float(value.to_bits())
            },
        );
    }
    if literal.get("Char").is_some() {
        return match decode_literal(&literal) {
            Ok(decoded @ DecodedConst::UniChar(_)) => const_lit_from_decoded(decoded),
            _ => None,
        };
    }
    if let Some(s) = literal.get("Str").and_then(serde_json::Value::as_str) {
        return Some(ConstLit::Str(s.to_string()));
    }
    None
}

/// Evaluate the integer `MIN` / `MAX` associated constants declared by
/// `core::num`.
///
/// Charon records foreign standard-library bodies as `Opaque`, including the
/// initializer behind `i64::MAX`. RPython's flowspace receives module
/// constants as live host values, so an expression such as pyre's
/// `MASK: Signed = i64::MAX` must likewise become one literal Constant in the
/// translated graph. Restrict this recovery to the exact `core::num::<Impl>`
/// owner, the `MIN` / `MAX` / `BITS` leaves, and a primitive integer type.
/// Target-width `isize` / `usize` fold to `sys.maxint` (`BITS`:
/// `rarithmetic.LONG_BIT`) of the extraction target. `BITS` is declared
/// `u32` whatever its owner, so its width is the impl's `Self` type.
pub(in crate::front::mir) fn const_eval_core_num_associated_const(
    llbc: &Llbc,
    def_id: u64,
) -> Option<ConstLit> {
    let global = llbc.global_by_id(def_id)?;
    if global.global_kind_str() != Some("NamedConst") {
        return None;
    }
    let path = global.item_meta.name_path_str();
    let leaf = path.rsplit("::").next()?;
    if !path.starts_with("core::num::<Impl>::") || !matches!(leaf, "MIN" | "MAX" | "BITS") {
        return None;
    }
    if leaf == "BITS" {
        let owner = global
            .item_meta
            .name
            .iter()
            .find_map(|seg| seg.impl_ty_skip_binder())?;
        tyexpr_body(llbc, owner)?.get("Scalar")?.get("Integer")?;
        return Some(ConstLit::UInt(
            8 * size_align_of_tyexpr(llbc, false, owner)?,
        ));
    }

    match &global.ty {
        Some(majit_charon_reader::GlobalTy::Signed(width)) => {
            core_num_minmax_lit(llbc, leaf, true, width)
        }
        Some(majit_charon_reader::GlobalTy::Unsigned(width)) => {
            core_num_minmax_lit(llbc, leaf, false, width)
        }
        Some(majit_charon_reader::GlobalTy::Dedup(id)) => {
            let ty = llbc.dedup_body(*id)?;
            let literal = ty.get("Scalar")?.as_object()?;
            let literal = literal
                .get("Integer")
                .and_then(serde_json::Value::as_object)
                .unwrap_or(literal);
            if let Some(width) = literal.get("Signed").and_then(serde_json::Value::as_str) {
                core_num_minmax_lit(llbc, leaf, true, width)
            } else if let Some(width) = literal.get("Unsigned").and_then(serde_json::Value::as_str)
            {
                core_num_minmax_lit(llbc, leaf, false, width)
            } else {
                None
            }
        }
        Some(majit_charon_reader::GlobalTy::Adt(_)) => None,
        None => None,
    }
}

fn core_num_minmax_lit(llbc: &Llbc, leaf: &str, signed: bool, width: &str) -> Option<ConstLit> {
    if signed {
        let (min, max) = match width {
            "I8" => (i8::MIN as i64, i8::MAX as i64),
            "I16" => (i16::MIN as i64, i16::MAX as i64),
            "I32" => (i32::MIN as i64, i32::MAX as i64),
            "I64" => (i64::MIN, i64::MAX),
            "Isize" => match llbc.target_pointer_size()? {
                8 => (i64::MIN, i64::MAX),
                4 => (i32::MIN as i64, i32::MAX as i64),
                _ => return None,
            },
            _ => return None,
        };
        Some(ConstLit::Int(if leaf == "MIN" { min } else { max }))
    } else {
        let max = match width {
            "U8" => u8::MAX as u64,
            "U16" => u16::MAX as u64,
            "U32" => u32::MAX as u64,
            "U64" => u64::MAX,
            "Usize" => match llbc.target_pointer_size()? {
                8 => u64::MAX,
                4 => u32::MAX as u64,
                _ => return None,
            },
            _ => return None,
        };
        Some(ConstLit::UInt(if leaf == "MIN" { 0 } else { max }))
    }
}

pub(in crate::front::mir) fn str_const_op(text: impl Into<String>) -> OpKind {
    OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: vec!["__str_const".to_string(), text.into()],
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![]),
        result_ty: ValueType::Ref(None),
    }
}

pub(in crate::front::mir) fn const_lit_to_op(value: ConstLit) -> Option<OpKind> {
    match value {
        ConstLit::Int(n) => Some(OpKind::ConstInt(n)),
        ConstLit::UInt(n) => Some(OpKind::ConstUInt(n)),
        ConstLit::Bool(b) => Some(OpKind::ConstBool(b)),
        ConstLit::Float(bits) => Some(OpKind::ConstFloat(bits)),
        ConstLit::SingleFloat(bits) => Some(OpKind::ConstSingleFloat(bits)),
        ConstLit::EnumDisc(n) => i64::try_from(n).ok().map(OpKind::ConstInt),
        ConstLit::Str(s) => Some(str_const_op(s)),
        ConstLit::Char(c) => Some(OpKind::ConstInt(i64::from(c))),
        ConstLit::Checked(..) | ConstLit::CheckedUInt(..) | ConstLit::BitflagBits(_) => None,
    }
}

/// Charon serializes an operator as an atom string (`"Add"`) or a
/// one-key object whose key is the operator and whose value is the
/// overflow mode (`{"Shl": "Wrap"}`) or cast payload.
pub(in crate::front::mir) fn operator_name(kind: &serde_json::Value) -> Option<&str> {
    if let Some(s) = kind.as_str() {
        return Some(s);
    }
    let obj = kind.as_object()?;
    if obj.len() == 1 {
        obj.keys().next().map(String::as_str)
    } else {
        None
    }
}

/// The overflow mode string of an operator object (`{"Add": "Wrap"}` →
/// `Some("Wrap")`). Atom operators (`"Add"`) and payloads that are not a
/// bare string (cast targets, multi-key objects) yield `None`.
pub(in crate::front::mir) fn operator_mode(kind: &serde_json::Value) -> Option<&str> {
    let obj = kind.as_object()?;
    if obj.len() != 1 {
        return None;
    }
    obj.values().next()?.as_str()
}

/// Decode a variant-less `Field` projection — `{"Field": [null, idx]}` —
/// to its element index.  A downcast (`[variant, idx]`) is an enum field,
/// never a tuple element.
pub(in crate::front::mir) fn const_tuple_field_index(elem: &ProjectionElem) -> Option<u64> {
    let ProjectionElem::Tagged(v) = elem else {
        return None;
    };
    let payload = v.as_object()?.get("Field")?.as_array()?;
    if payload.len() != 2 || !payload[0].is_null() {
        return None;
    }
    payload[1].as_u64()
}

pub(in crate::front::mir) fn const_lit_from_decoded(value: DecodedConst) -> Option<ConstLit> {
    match value {
        DecodedConst::Int(n) => Some(ConstLit::Int(n)),
        DecodedConst::UInt(n) => Some(ConstLit::UInt(n)),
        DecodedConst::Bool(b) => Some(ConstLit::Bool(b)),
        DecodedConst::Float(bits) => Some(ConstLit::Float(bits)),
        DecodedConst::SingleFloat(bits) => Some(ConstLit::SingleFloat(bits)),
        DecodedConst::UniChar(code) => Some(ConstLit::Char(code)),
        DecodedConst::Str(s) => Some(ConstLit::Str(s)),
        _ => None,
    }
}

pub(in crate::front::mir) fn const_eval_unop(
    kind: &serde_json::Value,
    v: ConstLit,
) -> Option<ConstLit> {
    const_eval_unop_to(kind, v, None)
}

fn const_eval_unop_to(
    kind: &serde_json::Value,
    v: ConstLit,
    dest: Option<&serde_json::Value>,
) -> Option<ConstLit> {
    let name = operator_name(kind)?;
    if name == "Cast" {
        let payload = kind.as_object()?.get("Cast")?;
        if cast_payload_is_transmute(payload) {
            return const_eval_equal_width_float_int_transmute(v, dest);
        }
    }
    // A scalar int→int cast reads the operand's bits, and the two integer
    // carriers hold the same bits, so one evaluation serves both spellings
    // (`b'v' as i64` starts from an unsigned literal).  The destination's
    // own signedness is restored by `const_narrow_to_target`.
    let cast_bits = match v {
        ConstLit::Int(n) => Some(n),
        ConstLit::UInt(n) => Some(n as i64),
        ConstLit::Char(c) => Some(i64::from(c)),
        _ => None,
    };
    if let ("Cast", Some(bits)) = (name, cast_bits) {
        // Truncate / re-extend to the dest width so `expr as uN` folds
        // exactly. `CastKind::Scalar` is dest-only (`ScalarTy`); the
        // source type is the operand's (`Remove the target types of casts`).
        let dest = kind.as_object()?.get("Cast")?.get("Scalar")?;
        return const_cast_int(bits, dest).map(ConstLit::Int);
    }
    match (name, v) {
        ("Neg", ConstLit::Int(n)) => n.checked_neg().map(ConstLit::Int),
        ("Neg", ConstLit::Float(bits)) => Some(ConstLit::Float((-f64::from_bits(bits)).to_bits())),
        ("Neg", ConstLit::SingleFloat(bits)) => {
            Some(ConstLit::SingleFloat((-f32::from_bits(bits)).to_bits()))
        }
        ("Not", ConstLit::Bool(b)) => Some(ConstLit::Bool(!b)),
        ("Not", ConstLit::Int(n)) => Some(ConstLit::Int(!n)),
        ("Not", ConstLit::UInt(n)) => Some(ConstLit::UInt(!n)),
        _ => None,
    }
}

pub(in crate::front::mir) fn const_cast_int(n: i64, target: &serde_json::Value) -> Option<i64> {
    const_cast_int_with_word(n, target, crate::layout::target_word_size())
}

/// Truncate / re-extend to `target` (`lltype.py` `cast_primitive`).
/// `Isize`/`Usize` width is the target word, not a hard-coded 64.
pub(in crate::front::mir) fn const_cast_int_with_word(
    n: i64,
    target: &serde_json::Value,
    word: usize,
) -> Option<i64> {
    let int = target
        .get("Integer")
        .and_then(serde_json::Value::as_object)?;
    let (signed, width) = if let Some(w) = int.get("Signed") {
        (true, w.as_str()?)
    } else {
        let w = int.get("Unsigned")?;
        (false, w.as_str()?)
    };
    let bits: u32 = match width {
        "I8" | "U8" => 8,
        "I16" | "U16" => 16,
        "I32" | "U32" => 32,
        "I64" | "U64" => 64,
        "Isize" | "Usize" => (word * 8) as u32,
        // 128-bit targets exceed the i64 carrier.
        _ => return None,
    };
    Some(if bits == 64 {
        n
    } else if signed {
        let shift = 64 - bits;
        (n << shift) >> shift
    } else {
        n & ((1i64 << bits) - 1)
    })
}

/// Resolve a Charon type reference to its `Scalar` payload, following
/// `Deduplicated` / `Value` the same way [`Lowering::tyref_literal_int_atom`]
/// does.
pub(in crate::front::mir) fn const_literal_ty<'t>(
    llbc: &'t Llbc,
    tyref: &'t TyRef,
) -> Option<&'t serde_json::Value> {
    let value = match tyref {
        TyRef::Inline { value: (_, v) } => v,
        TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    value.as_object()?.get("Scalar")
}

/// Re-narrow a folded literal to the width and signedness of the local it
/// is assigned to.
///
/// The `ConstLit` carrier is 64-bit, so an operation whose true result is
/// computed at a narrower width can come out too wide — `Shl` is the live
/// case, because Rust does *not* count shifted-out bits as an overflow
/// (`200u8 << 1` is a legal const equal to 144, while the u64 carrier says
/// 400).  rustc truncates to the destination type, so doing the same here
/// keeps the fold bit-exact instead of baking a too-wide constant.  This is
/// the same width reasoning the `Add`/`Sub`/`Mul` `Wrap` arms use to decline
/// outright; with the destination type in hand the value can be corrected
/// rather than residualized.
///
/// Only integer destinations narrow: a `Bool`/`Float` destination, a
/// non-literal one (the tuple a `*Checked` pair is assigned to), or a
/// 128-bit width leaves the value untouched.
pub(in crate::front::mir) fn const_narrow_to_target(
    target: Option<&serde_json::Value>,
    v: ConstLit,
) -> ConstLit {
    let Some(target) = target else {
        return v;
    };
    let raw = match v {
        ConstLit::Int(n) => n,
        ConstLit::UInt(n) => n as i64,
        _ => return v,
    };
    let Some(narrowed) = const_cast_int(raw, target) else {
        return v;
    };
    if target
        .get("Integer")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|int| int.contains_key("Unsigned"))
    {
        ConstLit::UInt(narrowed as u64)
    } else {
        ConstLit::Int(narrowed)
    }
}

pub(in crate::front::mir) fn const_eval_binop(
    kind: &serde_json::Value,
    lhs: ConstLit,
    rhs: ConstLit,
) -> Option<ConstLit> {
    let name = operator_name(kind)?;
    // A mixed-signedness pair is not an ambiguous fold for every operator.
    // Charon emits one for two shapes that are exactly determined once the
    // signed side is non-negative, because then both carriers agree on the
    // mathematical value:
    //   * a shift, whose RHS is a bit *count* and not a value in the LHS's
    //     domain — `1u32 << 31` records `Unsigned(U32, 1)` against
    //     `Signed(I32, 31)` because an unsuffixed shift amount defaults to
    //     `i32`;
    //   * a comparison, where a `Cast` upstream dropped one side's
    //     signedness into the other carrier (`31i32 as u32 < 32u32`, the
    //     shift-overflow assert Charon plants ahead of the shift itself).
    // Arithmetic is deliberately excluded: its result *type* is what the
    // mixed pair leaves undetermined, and Rust needs an explicit cast to
    // write it, so it does not occur in a real initializer.
    let mixed = match (&lhs, &rhs) {
        (ConstLit::UInt(a), ConstLit::Int(b)) if *b >= 0 => Some((*a, *b as u64)),
        (ConstLit::Int(a), ConstLit::UInt(b)) if *a >= 0 => Some((*a as u64, *b)),
        _ => None,
    };
    if let Some((a, b)) = mixed {
        return match name {
            "Shl" => u32::try_from(b)
                .ok()
                .and_then(|shift| a.checked_shl(shift))
                .map(ConstLit::UInt),
            "Shr" => u32::try_from(b)
                .ok()
                .and_then(|shift| a.checked_shr(shift))
                .map(ConstLit::UInt),
            "Lt" => Some(ConstLit::Bool(a < b)),
            "Le" => Some(ConstLit::Bool(a <= b)),
            "Gt" => Some(ConstLit::Bool(a > b)),
            "Ge" => Some(ConstLit::Bool(a >= b)),
            "Eq" => Some(ConstLit::Bool(a == b)),
            "Ne" => Some(ConstLit::Bool(a != b)),
            _ => None,
        };
    }
    match (lhs, rhs) {
        (ConstLit::Int(a), ConstLit::Int(b)) => match name {
            // Wrapping Add/Sub/Mul: the correct result depends on the
            // operand width the i64 carrier has dropped (`255u8 + 1`
            // wraps to 0, not 256), so residualize instead of folding
            // at 64-bit width. Non-wrapping (panic-checked) forms reach
            // the arms below, where checked_* is exact because a valid
            // const initializer never overflows.
            "Add" | "Sub" | "Mul" if operator_mode(kind) == Some("Wrap") => None,
            "Add" => a.checked_add(b).map(ConstLit::Int),
            "Sub" => a.checked_sub(b).map(ConstLit::Int),
            "Mul" => a.checked_mul(b).map(ConstLit::Int),
            "Div" => a.checked_div(b).map(ConstLit::Int),
            "Rem" => a.checked_rem(b).map(ConstLit::Int),
            "Shl" => u32::try_from(b)
                .ok()
                .and_then(|s| a.checked_shl(s))
                .map(ConstLit::Int),
            // Right shift: the carrier lost the operand's signedness, so
            // a negative `a` is ambiguous between a signed value (which
            // wants an arithmetic shift) and an unsigned value past
            // i64::MAX (which wants a logical shift). Fold only for
            // `a >= 0`, where both shifts agree; residualize otherwise.
            "Shr" if a < 0 => None,
            "Shr" => u32::try_from(b)
                .ok()
                .and_then(|s| a.checked_shr(s))
                .map(ConstLit::Int),
            "BitAnd" => Some(ConstLit::Int(a & b)),
            "BitOr" => Some(ConstLit::Int(a | b)),
            "BitXor" => Some(ConstLit::Int(a ^ b)),
            // i64-width overflow flags: exact for I64 operands; a
            // narrower-width divergence would need an overflow the
            // initializer cannot contain (rustc const-checked it).
            "AddChecked" => {
                let (v, o) = a.overflowing_add(b);
                Some(ConstLit::Checked(v, o))
            }
            "SubChecked" => {
                let (v, o) = a.overflowing_sub(b);
                Some(ConstLit::Checked(v, o))
            }
            "MulChecked" => {
                let (v, o) = a.overflowing_mul(b);
                Some(ConstLit::Checked(v, o))
            }
            "Lt" => Some(ConstLit::Bool(a < b)),
            "Le" => Some(ConstLit::Bool(a <= b)),
            "Gt" => Some(ConstLit::Bool(a > b)),
            "Ge" => Some(ConstLit::Bool(a >= b)),
            "Eq" => Some(ConstLit::Bool(a == b)),
            "Ne" => Some(ConstLit::Bool(a != b)),
            _ => None,
        },
        (ConstLit::UInt(a), ConstLit::UInt(b)) => match name {
            // Width is intentionally not flattened to signedness, but the
            // literal carrier does not retain whether this was u8/u16/u32.
            // Rust's checked forms are only exact at u64 width, while plain
            // non-wrapping operations in a valid const initializer are exact
            // whenever they do not overflow u64.
            "Add" | "Sub" | "Mul" if operator_mode(kind) == Some("Wrap") => None,
            "Add" => a.checked_add(b).map(ConstLit::UInt),
            "Sub" => a.checked_sub(b).map(ConstLit::UInt),
            "Mul" => a.checked_mul(b).map(ConstLit::UInt),
            "Div" => a.checked_div(b).map(ConstLit::UInt),
            "Rem" => a.checked_rem(b).map(ConstLit::UInt),
            "Shl" => u32::try_from(b)
                .ok()
                .and_then(|shift| a.checked_shl(shift))
                .map(ConstLit::UInt),
            "Shr" => u32::try_from(b)
                .ok()
                .and_then(|shift| a.checked_shr(shift))
                .map(ConstLit::UInt),
            "BitAnd" => Some(ConstLit::UInt(a & b)),
            "BitOr" => Some(ConstLit::UInt(a | b)),
            "BitXor" => Some(ConstLit::UInt(a ^ b)),
            "AddChecked" => {
                let (value, overflow) = a.overflowing_add(b);
                Some(ConstLit::CheckedUInt(value, overflow))
            }
            "SubChecked" => {
                let (value, overflow) = a.overflowing_sub(b);
                Some(ConstLit::CheckedUInt(value, overflow))
            }
            "MulChecked" => {
                let (value, overflow) = a.overflowing_mul(b);
                Some(ConstLit::CheckedUInt(value, overflow))
            }
            "Lt" => Some(ConstLit::Bool(a < b)),
            "Le" => Some(ConstLit::Bool(a <= b)),
            "Gt" => Some(ConstLit::Bool(a > b)),
            "Ge" => Some(ConstLit::Bool(a >= b)),
            "Eq" => Some(ConstLit::Bool(a == b)),
            "Ne" => Some(ConstLit::Bool(a != b)),
            _ => None,
        },
        (ConstLit::Bool(a), ConstLit::Bool(b)) => match name {
            "Eq" => Some(ConstLit::Bool(a == b)),
            "Ne" => Some(ConstLit::Bool(a != b)),
            "BitAnd" => Some(ConstLit::Bool(a & b)),
            "BitOr" => Some(ConstLit::Bool(a | b)),
            _ => None,
        },
        // IEEE arithmetic, including inf and NaN: a module global such as
        // `INF = 1e200 * 1e200` is already a host `Constant` in
        // `flowcontext.py` `find_global`. Wrap / UB modes still fold; the
        // bits carrier does not drop a width the way the integer one does.
        (ConstLit::Float(a), ConstLit::Float(b)) => {
            const_eval_f64_binop(name, f64::from_bits(a), f64::from_bits(b))
        }
        (ConstLit::SingleFloat(a), ConstLit::SingleFloat(b)) => {
            const_eval_f32_binop(name, f32::from_bits(a), f32::from_bits(b))
        }
        _ => None,
    }
}

fn const_eval_f64_binop(name: &str, a: f64, b: f64) -> Option<ConstLit> {
    match name {
        "Add" => Some(ConstLit::Float((a + b).to_bits())),
        "Sub" => Some(ConstLit::Float((a - b).to_bits())),
        "Mul" => Some(ConstLit::Float((a * b).to_bits())),
        "Div" => Some(ConstLit::Float((a / b).to_bits())),
        "Rem" => Some(ConstLit::Float((a % b).to_bits())),
        "Lt" => Some(ConstLit::Bool(a < b)),
        "Le" => Some(ConstLit::Bool(a <= b)),
        "Gt" => Some(ConstLit::Bool(a > b)),
        "Ge" => Some(ConstLit::Bool(a >= b)),
        "Eq" => Some(ConstLit::Bool(a == b)),
        "Ne" => Some(ConstLit::Bool(a != b)),
        _ => None,
    }
}

fn const_eval_f32_binop(name: &str, a: f32, b: f32) -> Option<ConstLit> {
    match name {
        "Add" => Some(ConstLit::SingleFloat((a + b).to_bits())),
        "Sub" => Some(ConstLit::SingleFloat((a - b).to_bits())),
        "Mul" => Some(ConstLit::SingleFloat((a * b).to_bits())),
        "Div" => Some(ConstLit::SingleFloat((a / b).to_bits())),
        "Rem" => Some(ConstLit::SingleFloat((a % b).to_bits())),
        "Lt" => Some(ConstLit::Bool(a < b)),
        "Le" => Some(ConstLit::Bool(a <= b)),
        "Gt" => Some(ConstLit::Bool(a > b)),
        "Ge" => Some(ConstLit::Bool(a >= b)),
        "Eq" => Some(ConstLit::Bool(a == b)),
        "Ne" => Some(ConstLit::Bool(a != b)),
        _ => None,
    }
}

/// Decode `Operand::Const`'s value field, a `ConstantExpr` `[kind, ty]`
/// (inline, `{"Value": [id, [kind, ty]]}`, or `{"Deduplicated": id}`).
/// `kind` shapes:
///   - `{Integer: {Signed|Unsigned: [width, "v"]}}`
///   - `{Bool: bool}` / `{Char: "c"}` / `{Float: {value: "v", ty: "F32|F64"}}`
///   - `{Str: "..."}` / `{ByteStr: "..."}`
///   - `{FnDef: {kind: {Fun: id}, generics: ...}}`
///   - `{Opaque: "..."}` / `{VTableRef: ...}` / `{TraitConst: ...}`
pub(in crate::front::mir) fn decode_constant(
    llbc: &Llbc,
    value: &serde_json::Value,
) -> Result<DecodedConst, LowerError> {
    if let Some(literal) = llbc.const_expr_literal(value) {
        return decode_literal(&literal);
    }
    let kind = llbc
        .const_expr_kind(value)
        .and_then(|kind| kind.as_object().cloned())
        .ok_or_else(|| {
            LowerError::Unsupported(format!("Operand::Const value missing object kind: {value}"))
        })?;
    // `Opaque "<reason>"` — Charon itself bailed on the constant.
    // Forward the reason so it ends up in the synthetic path; the
    // codewriter sees a 0-arg Call it can ignore for analysis.
    if let Some(reason) = kind.get("Opaque").and_then(Value::as_str) {
        return Ok(DecodedConst::Str(format!("opaque:{reason}")));
    }
    // `VTableRef { ... }` — vtable pointer for dynamic dispatch.
    // Treat as an opaque pointer-typed value; covering it faithfully
    // requires the trait dispatch widening.
    if kind.contains_key("VTableRef") {
        return Ok(DecodedConst::Str("__vtable_ref".to_string()));
    }
    // `TraitConst` — trait-associated const. Opaque for now; covering
    // it faithfully requires trait/impl resolution.
    if kind.contains_key("TraitConst") {
        return Ok(DecodedConst::Str("__trait_const".to_string()));
    }
    if let Some(fn_def) = kind.get("FnDef") {
        return decode_fn_def_const(llbc, fn_def);
    }
    // `offset_of!` / `size_of` / `align_of` survive in MIR as constant
    // operands (`OffsetOf` / `SizeOf` / `AlignOf`), not as calls, once
    // rustc has const-promoted them. A generic struct's Charon layout
    // stays symbolic; the instantiation's type arguments are on the
    // constant. The byte count is the declaration-order walk of those
    // fields when the recorded repr keeps that order, and a decline
    // otherwise (`mem_size_align` / `eval_offset_of` return `None`).
    if let Some(off) = kind.get("OffsetOf") {
        let n = eval_offset_of(llbc, off).ok_or_else(|| {
            LowerError::Unsupported(format!("OffsetOf not a concrete layout: {off}"))
        })?;
        return Ok(DecodedConst::UInt(n));
    }
    if let Some(ty) = kind.get("SizeOf") {
        let (n, _) = mem_size_align(llbc, ty, &[], 0).ok_or_else(|| {
            LowerError::Unsupported(format!("SizeOf not a concrete layout: {ty}"))
        })?;
        return Ok(DecodedConst::UInt(n));
    }
    if let Some(ty) = kind.get("AlignOf") {
        let (_, n) = mem_size_align(llbc, ty, &[], 0).ok_or_else(|| {
            LowerError::Unsupported(format!("AlignOf not a concrete layout: {ty}"))
        })?;
        return Ok(DecodedConst::UInt(n));
    }
    // `ConstantExprKind::Cast(expr, CastKind)`.  Upstream
    // `lltype.cast_primitive` / `rint.IntegerRepr.convert_const` convert
    // to the target type; identity-folding the inner drops that cast.
    if let Some(cast) = kind.get("Cast") {
        return fold_cast_constant(llbc, cast);
    }
    // `ConstantExprKind::Ptr` is a raw pointer.  10.04 `decode_constant`
    // (e6797c) had no Ptr arm; `Llbc::const_expr_literal` is Integer /
    // Bool / Char / Float / Str / ByteStr only.  Upstream
    // `rptr.PtrRepr.convert_const` keeps a pointer.  Peeling the
    // pointee would turn `*const u8` of 7 into the integer 7.  Reject.
    if kind.get("Ptr").is_some() {
        return Err(LowerError::Unsupported(format!(
            "raw pointer constant: {value}"
        )));
    }
    // `ConstantExprKind::Ref` is a shared reference.  10.04
    // `decode_constant` had no Ref arm either, so `&T` constants never
    // decoded to the pointee.  Keep that convention; do not peel.
    if kind.get("Ref").is_some() {
        return Err(LowerError::Unsupported(format!(
            "reference constant: {value}"
        )));
    }
    Err(LowerError::Unsupported(format!(
        "Operand::Const kind not yet handled: {value}"
    )))
}

/// Fold `ConstantExprKind::Cast(expr, CastKind)`.
///
/// Integer `Scalar` targets go through `const_cast_int` (same width /
/// signedness rule as `const_narrow_to_target`).  Same-width float
/// `Scalar` (`Float`↔F64, `SingleFloat`↔F32) is identity.  Everything
/// else — int↔float, float width change, 128-bit, Bool, RawPtr, FnPtr,
/// Unsize, Transmute, unknown — is `Unsupported`; no silent identity.
pub(in crate::front::mir) fn fold_cast_constant(
    llbc: &Llbc,
    cast: &Value,
) -> Result<DecodedConst, LowerError> {
    let arr = cast.as_array().ok_or_else(|| {
        LowerError::Unsupported(format!("Cast constant missing inner expr: {cast}"))
    })?;
    let inner = arr.first().ok_or_else(|| {
        LowerError::Unsupported(format!("Cast constant missing inner expr: {cast}"))
    })?;
    let cast_kind = arr
        .get(1)
        .ok_or_else(|| LowerError::Unsupported(format!("Cast constant not folded: {cast}")))?;
    let decoded = decode_constant(llbc, inner)?;
    if let Some(target) = cast_kind.get("Scalar") {
        if target.get("Integer").is_some() {
            let raw = match decoded {
                DecodedConst::Int(n) => n,
                DecodedConst::UInt(n) => n as i64,
                _ => {
                    return Err(LowerError::Unsupported(format!(
                        "Cast constant not folded: {cast}"
                    )));
                }
            };
            let narrowed = const_cast_int(raw, target).ok_or_else(|| {
                LowerError::Unsupported(format!("Cast constant not folded: {cast}"))
            })?;
            let unsigned = target
                .get("Integer")
                .and_then(Value::as_object)
                .is_some_and(|int| int.contains_key("Unsigned"));
            return Ok(if unsigned {
                DecodedConst::UInt(narrowed as u64)
            } else {
                DecodedConst::Int(narrowed)
            });
        }
        let float_width = target.get("Float").and_then(Value::as_str);
        match (&decoded, float_width) {
            (DecodedConst::Float(_), Some("F64")) => return Ok(decoded),
            (DecodedConst::SingleFloat(_), Some("F32")) => return Ok(decoded),
            _ => {}
        }
    }
    Err(LowerError::Unsupported(format!(
        "Cast constant not folded: {cast}"
    )))
}

pub(in crate::front::mir) fn tyref_json(ty: &TyRef) -> serde_json::Value {
    match ty {
        TyRef::Dedup { id } => serde_json::json!({"Deduplicated": id}),
        TyRef::Inline { value: (id, body) } => serde_json::json!({"Value": [id, body]}),
        TyRef::Other(v) => (*v.0).clone(),
    }
}

/// Index of a depth-0 type parameter. `None` when `body` is not a type
/// variable. A non-zero de Bruijn depth is `Some(usize::MAX)` so the
/// caller fails closed instead of substituting the wrong binder.
pub(in crate::front::mir) fn typevar_slot(body: &serde_json::Value) -> Option<usize> {
    let bound = body.get("TypeVar")?.get("Bound")?.as_array()?;
    let depth = bound.first()?.as_u64()?;
    let idx = bound.get(1)?.as_u64()? as usize;
    if depth != 0 {
        return Some(usize::MAX);
    }
    Some(idx)
}

pub(in crate::front::mir) fn align_up_bytes(offset: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    offset.checked_add(mask).map(|n| n & !mask)
}

/// Declaration order is the in-memory field order only when the recorded
/// repr fixes it. `ReprOptions::guarantees_fixed_field_order` is
/// `repr_algo == C`. `transparent` is a single-field wrapper whose layout
/// is that field. A missing repr, `repr(Rust)`, or a non-null
/// `align_modif` (pack or an explicit align) declines: the caller then
/// returns `None`.
pub(in crate::front::mir) fn decl_repr_keeps_declaration_order(
    decl: &TypeDecl,
    target: &str,
) -> bool {
    let Some(raw) = decl.layout.as_ref() else {
        return false;
    };
    let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(raw.get()) else {
        return false;
    };
    let entry = if let Some(found) = entries
        .iter()
        .find(|entry| entry.get("key").and_then(serde_json::Value::as_str) == Some(target))
    {
        found
    } else if entries.len() == 1 {
        &entries[0]
    } else {
        return false;
    };
    let Some(repr) = entry.get("value").and_then(|value| value.get("repr")) else {
        return false;
    };
    if !repr
        .get("align_modif")
        .is_none_or(serde_json::Value::is_null)
    {
        return false;
    }
    if repr
        .get("transparent")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        return true;
    }
    repr.get("repr_algo").and_then(serde_json::Value::as_str) == Some("C")
}

/// Byte size and alignment of `ty`. `subst` replaces depth-0 type
/// parameters (an `OffsetOf` / `SizeOf` instantiation). A concrete
/// `layout_for_target` wins. A generic struct walks its fields in
/// declaration order only when [`decl_repr_keeps_declaration_order`]
/// accepts the recorded repr; otherwise the walk declines.
pub(in crate::front::mir) fn mem_size_align(
    llbc: &Llbc,
    ty: &serde_json::Value,
    subst: &[serde_json::Value],
    depth: u8,
) -> Option<(u64, u64)> {
    if depth > 32 {
        return None;
    }
    let body = strip_ty_indirections(ty, llbc)?;
    if let Some(slot) = typevar_slot(body) {
        let repl = subst.get(slot)?;
        return mem_size_align(llbc, repl, &[], depth + 1);
    }
    if let Some(lit) = body.get("Scalar") {
        let size = primitive_size_align(false, lit)?;
        let align = primitive_size_align(true, lit)?;
        return Some((size, align));
    }
    if body.get("Ref").is_some() || body.get("RawPtr").is_some() {
        // `llmemory.sizeof` reads a recorded layout. A `Ref` / `RawPtr`
        // whose pointee is unsized (`Slice`, builtin `Str`, `Dyn` /
        // trait object, or a nominal DST ADT) is two words; guessing one
        // word is worse than leaving `size_of` residual. Thin pointees
        // stay one target word.
        if let Some(pointee) = ref_or_rawptr_pointee(body)
            && json_ty_pointee_is_unsized(llbc, pointee, subst, 0)
        {
            return None;
        }
        let word = crate::layout::target_word_size() as u64;
        return Some((word, word));
    }
    if let Some(arr) = body.get("Array").and_then(serde_json::Value::as_array) {
        let elem = arr.first()?;
        let (elem_size, elem_align) = mem_size_align(llbc, elem, subst, depth + 1)?;
        let len: u64 = charon_array_len_to_string(arr.get(1)?, llbc).parse().ok()?;
        let size = elem_size.checked_mul(len)?;
        return Some((size, elem_align.max(1)));
    }
    let adt = body.get("Adt").unwrap_or(body);
    let id = adt.get("id")?.as_u64()?;
    let args = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .map(|arg| subst_type_args(llbc, arg, subst))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let decl = llbc.type_by_id(id)?;
    let target = layout_target();
    if args.is_empty()
        && let Some(layout) = harvest_layout_for_target(decl, llbc, &target)
        && let (Some(size), Some(align)) = (layout.size, layout.align)
    {
        return Some((size, align));
    }
    if !decl_repr_keeps_declaration_order(decl, &target) {
        return None;
    }
    let fields: &[majit_charon_reader::ullbc::FieldDecl] = match &decl.kind {
        TypeDeclKind::Struct(fields) => fields,
        TypeDeclKind::Union(fields) => {
            let mut size = 0u64;
            let mut align = 1u64;
            for field in fields {
                let (fs, fa) = mem_size_align(llbc, &tyref_json(&field.ty), &args, depth + 1)?;
                size = size.max(fs);
                align = align.max(fa);
            }
            let size = align_up_bytes(size, align)?;
            return Some((size, align));
        }
        _ => return None,
    };
    let mut offset = 0u64;
    let mut max_align = 1u64;
    for field in fields {
        let (fs, fa) = mem_size_align(llbc, &tyref_json(&field.ty), &args, depth + 1)?;
        let fa = fa.max(1);
        offset = align_up_bytes(offset, fa)?;
        offset = offset.checked_add(fs)?;
        max_align = max_align.max(fa);
    }
    Some((align_up_bytes(offset, max_align)?, max_align))
}

/// Pointee of a `Ref` (`[region, ty, mut]`) or `RawPtr` (`[ty, mut]`) node.
fn ref_or_rawptr_pointee(body: &serde_json::Value) -> Option<&serde_json::Value> {
    body.get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.get(1))
        .or_else(|| {
            body.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|a| a.first())
        })
}

/// True when `ty` is an unsized pointee: `[T]` (`Slice`), builtin `str`,
/// a `dyn` / trait object, or a nominal DST ADT whose Charon
/// `TypeDecl.ptr_metadata` resolves to non-`None` (`"Length"`, `VTable`,
/// or `InheritFrom` of an unsized type). A guessed fat-pointer size is
/// worse than a residual (`llmemory.sizeof` reads a recorded layout).
fn json_ty_pointee_is_unsized(
    llbc: &Llbc,
    ty: &serde_json::Value,
    subst: &[serde_json::Value],
    depth: u8,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(body) = tyexpr_body(llbc, ty) else {
        return false;
    };
    if let Some(slot) = typevar_slot(body) {
        return subst
            .get(slot)
            .is_some_and(|repl| json_ty_pointee_is_unsized(llbc, repl, &[], depth + 1));
    }
    if body.get("Slice").is_some()
        || body.get("Dyn").is_some()
        || body.get("DynTrait").is_some()
        || body.get("TraitObject").is_some()
    {
        return true;
    }
    let Some(adt) = body.get("Adt") else {
        return false;
    };
    let builtin = adt.get("builtin").and_then(serde_json::Value::as_str);
    if matches!(builtin, Some("Str" | "Slice")) {
        return true;
    }
    let resolve_adt_args = || -> Vec<serde_json::Value> {
        adt.get("generics")
            .and_then(|g| g.get("types"))
            .and_then(serde_json::Value::as_array)
            .map(|args| {
                if subst.is_empty() {
                    args.clone()
                } else {
                    args.iter()
                        .map(|arg| {
                            let substituted = crate::front::clause_spec::subst_tyref(
                                &TyRef::Other(arg.clone().into()),
                                llbc,
                                subst,
                                &[],
                            );
                            tyref_json(&substituted)
                        })
                        .collect()
                }
            })
            .unwrap_or_default()
    };
    if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64)
        && let Some(decl) = llbc.type_by_id(id)
    {
        if let TypeDeclKind::Alias(aliased) = &decl.kind {
            let target_ty = aliased.get("aliased_ty").unwrap_or(aliased);
            let inner_args = resolve_adt_args();
            return json_ty_pointee_is_unsized(llbc, target_ty, &inner_args, depth + 1);
        }
        return match &decl.ptr_metadata {
            serde_json::Value::Null => false,
            serde_json::Value::String(s) => s != "None",
            serde_json::Value::Object(map) => {
                if let Some(inherited) = map.get("InheritFrom") {
                    let inner_args = resolve_adt_args();
                    json_ty_pointee_is_unsized(llbc, inherited, &inner_args, depth + 1)
                } else {
                    // `VTable`, `Length`, or any other non-`None` pointer metadata.
                    true
                }
            }
            _ => false,
        };
    }
    if builtin == Some("Tuple") {
        let inner_args = resolve_adt_args();
        return inner_args
            .last()
            .is_some_and(|last| json_ty_pointee_is_unsized(llbc, last, &[], depth + 1));
    }
    false
}

/// True when `ty` occupies two pointer words in the field's own storage.
/// A `Ref` / `RawPtr` whose pointee is unsized ([`json_ty_pointee_is_unsized`]),
/// or `Box<T>` for an unsized `T` ([`type_node_box_pointee`]). `&&[T]` and
/// `&&Dst` are one pointer word: the pointee `&[T]` / `&Dst` is sized
/// (`symbolic.py` `get_size`).
pub(in crate::front::mir) fn tyref_is_fat_pointer_storage(ty: &TyRef, llbc: &Llbc) -> bool {
    let json = tyref_json(ty);
    let Some(body) = type_node_peel_aliases(&json, llbc) else {
        return false;
    };
    if let Some(pointee) = ref_or_rawptr_pointee(body) {
        return json_ty_pointee_is_unsized(llbc, pointee, &[], 0);
    }
    type_node_box_pointee(body, llbc)
        .is_some_and(|pointee| json_ty_pointee_is_unsized(llbc, pointee, &[], 0))
}

/// `Align(n)` from the recorded `repr`, if any. `Pack` is not an Align.
pub(in crate::front::mir) fn decl_repr_align_bytes(decl: &TypeDecl, target: &str) -> Option<u64> {
    let raw = decl.layout.as_ref()?;
    let entries: Vec<serde_json::Value> = serde_json::from_str(raw.get()).ok()?;
    let entry = if let Some(found) = entries
        .iter()
        .find(|entry| entry.get("key").and_then(serde_json::Value::as_str) == Some(target))
    {
        found
    } else if entries.len() == 1 {
        &entries[0]
    } else {
        return None;
    };
    entry
        .get("value")?
        .get("repr")?
        .get("align_modif")?
        .get("Align")?
        .as_u64()
}

pub(in crate::front::mir) fn subst_type_args(
    llbc: &Llbc,
    ty: &serde_json::Value,
    subst: &[serde_json::Value],
) -> serde_json::Value {
    let Some(body) = strip_ty_indirections(ty, llbc) else {
        return ty.clone();
    };
    if let Some(slot) = typevar_slot(body) {
        if slot == usize::MAX {
            return body.clone();
        }
        return subst.get(slot).cloned().unwrap_or_else(|| body.clone());
    }
    body.clone()
}

/// True when field offsets follow declaration order of `repr(C)`.
/// `Pack` changes offsets and is declined. An `Align` modifier does not
/// (`ReprOptions::guarantees_fixed_field_order` is `repr_algo == C`).
pub(in crate::front::mir) fn decl_repr_c_field_offsets(decl: &TypeDecl, target: &str) -> bool {
    let Some(raw) = decl.layout.as_ref() else {
        return false;
    };
    let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(raw.get()) else {
        return false;
    };
    let entry = if let Some(found) = entries
        .iter()
        .find(|entry| entry.get("key").and_then(serde_json::Value::as_str) == Some(target))
    {
        found
    } else if entries.len() == 1 {
        &entries[0]
    } else {
        return false;
    };
    let Some(repr) = entry.get("value").and_then(|value| value.get("repr")) else {
        return false;
    };
    if repr
        .get("align_modif")
        .is_some_and(|modif| modif.get("Pack").is_some())
    {
        return false;
    }
    repr.get("repr_algo").and_then(serde_json::Value::as_str) == Some("C")
}

/// Depth-0 `Clause` index of a trait ref (`Bound[0, i]`), object or
/// array Charon form. Used to substitute an ADT's `trait_refs` into a
/// field type's `TraitType` projection.
pub(in crate::front::mir) fn clause_bound0_index(
    traitref: &serde_json::Value,
    llbc: &Llbc,
) -> Option<usize> {
    let node = traitref_unwrap(traitref, llbc, 0)?;
    let clause = node.get("kind")?.get("Clause")?;
    let bound = if let Some(arr) = clause.as_array() {
        arr.first()?.get("Bound")?
    } else {
        clause.get("Bound")?
    };
    let pair = bound.as_array()?;
    if pair.first()?.as_u64()? != 0 {
        return None;
    }
    Some(pair.get(1)?.as_u64()? as usize)
}

/// Byte size and alignment of an instantiated field type.
///
/// `layout_for_target` refuses a layout whose field offsets are still
/// Deduplicated (`json_ty_byte_size`). [`TypeDecl::size_align_for_target`]
/// still yields the two words. A `repr(C)` wrapper whose `Align`
/// modifier made [`mem_size_align`] decline walks declaration order
/// (`llmemory.offsetof`); unknown size or align declines.
///
/// A `TraitType` projection (`T::AtomicInner` on a `repr(C)` count
/// word) is the selected impl's binding
/// ([`resolve_trait_assoc_type_value`]); a depth-0 `Clause` uses the
/// ADT node's `trait_refs`. `clauses` is that list from the enclosing
/// instantiation; an Adt node with its own nonempty `trait_refs`
/// replaces it.
pub(in crate::front::mir) fn instantiated_field_size_align(
    llbc: &Llbc,
    ty: &serde_json::Value,
    subst: &[serde_json::Value],
    clauses: &[serde_json::Value],
    depth: u8,
) -> Option<(u64, u64)> {
    if depth > 32 {
        return None;
    }
    if let Some(sa) = mem_size_align(llbc, ty, subst, depth) {
        return Some(sa);
    }
    let substituted = subst_type_args(llbc, ty, subst);
    let body = strip_ty_indirections(&substituted, llbc)?;
    if let Some(slot) = typevar_slot(body) {
        let repl = subst.get(slot)?;
        return instantiated_field_size_align(llbc, repl, &[], clauses, depth + 1);
    }
    if let Some(arr) = trait_type_projection_args(body) {
        let value = clause_bound0_index(&arr[0], llbc)
            .and_then(|i| clauses.get(i))
            .and_then(|traitref| resolve_trait_assoc_type_value(traitref, &arr[1], llbc))
            .or_else(|| resolve_trait_assoc_type_value(&arr[0], &arr[1], llbc))?;
        return instantiated_field_size_align(llbc, value, subst, clauses, depth + 1);
    }
    // `Atomic<T>` is layout-identical to `T` (`tyref_atomic_inner_value_type`).
    // The TypeDecl stays Opaque: including it peels `length_cell` to the
    // inner integer and `getattr("value")` panics (`getfield_raw_r`).
    {
        let tyref = TyRef::Other(body.clone().into());
        if let Some(arg) = tyref_atomic_arg(&tyref, llbc) {
            return instantiated_field_size_align(llbc, arg, subst, clauses, depth + 1);
        }
    }
    let adt = body.get("Adt").unwrap_or(body);
    let id = adt.get("id")?.as_u64()?;
    let decl = llbc.type_by_id(id)?;
    let target = layout_target();
    if let Some((size, align)) = harvest_size_align_for_target(decl, llbc, &target)
        && let (Some(s), Some(a)) = (size, align)
    {
        return Some((s, a));
    }
    let args = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .map(|arg| subst_type_args(llbc, arg, subst))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let own_clauses = adt
        .get("generics")
        .and_then(|g| g.get("trait_refs"))
        .and_then(serde_json::Value::as_array);
    let nested_clauses: &[serde_json::Value] = match own_clauses {
        Some(own) if !own.is_empty() => own,
        _ => clauses,
    };
    if let Some((index, _)) = transparent_nonzst_field(decl, llbc) {
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            return None;
        };
        let field = fields.get(index)?;
        return instantiated_field_size_align(
            llbc,
            &tyref_json(&field.ty),
            &args,
            nested_clauses,
            depth + 1,
        );
    }
    if !decl_repr_c_field_offsets(decl, &target) {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let mut offset = 0u64;
    let mut max_align = 1u64;
    for field in fields {
        let (fs, fa) = instantiated_field_size_align(
            llbc,
            &tyref_json(&field.ty),
            &args,
            nested_clauses,
            depth + 1,
        )?;
        let fa = fa.max(1);
        offset = align_up_bytes(offset, fa)?;
        offset = offset.checked_add(fs)?;
        max_align = max_align.max(fa);
    }
    // `ReprOptions` `Align(n)` does not change field offsets
    // (`decl_repr_c_field_offsets` accepts it) but the C size / stride
    // rounds up to at least n (`llmemory.sizeof` of a padded STRUCT).
    if let Some(n) = decl_repr_align_bytes(decl, &target) {
        max_align = max_align.max(n);
    }
    Some((align_up_bytes(offset, max_align)?, max_align))
}

/// Build-script `TARGET`. Empty when unset (host / sole-entry Charon).
pub(in crate::front::mir) fn layout_target() -> &'static str {
    static TARGET: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TARGET
        .get_or_init(|| std::env::var("TARGET").unwrap_or_default())
        .as_str()
}

/// Byte offset of field `field_idx` of a `repr(C)` struct at `subst`.
///
/// A resolved `layout_for_target` row is `llmemory.offsetof` (the
/// recorded C layout, no `ll2ctypes`). A generic instantiation whose
/// offsets are still Deduplicated walks declaration order: each field
/// starts at the previous end rounded up to its alignment, using
/// [`instantiated_field_size_align`] of the instantiated field type.
/// Unknown size or align declines.
pub(in crate::front::mir) fn repr_c_struct_field_offset(
    llbc: &Llbc,
    decl: &TypeDecl,
    subst: &[serde_json::Value],
    field_idx: usize,
) -> Option<u64> {
    let target = layout_target();
    if let Some(layout) = harvest_layout_for_target(decl, llbc, &target)
        && let Some(n) = layout.struct_field_offset(field_idx)
        && n != u64::MAX
    {
        return Some(n);
    }
    if !decl_repr_c_field_offsets(decl, &target) {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = fields.get(field_idx)?;
    let mut offset = 0u64;
    for prior in fields.iter().take(field_idx) {
        let (fs, fa) = instantiated_field_size_align(llbc, &tyref_json(&prior.ty), subst, &[], 0)?;
        offset = align_up_bytes(offset, fa.max(1))?;
        offset = offset.checked_add(fs)?;
    }
    let (_, fa) = instantiated_field_size_align(llbc, &tyref_json(&field.ty), subst, &[], 0)?;
    align_up_bytes(offset, fa.max(1))
}

/// Bind the specialized Field place type into a still-open TypeVar slot.
///
/// `adt_node_type_subst` reads `generics.types` off the owner node.
/// A `TyRef::Dedup` of a generic `repr(C)` template (`ArcInner<T>` /
/// `RcInner<T>`) resolves through the shared table, so slot 0 is still
/// the interned TypeVar. `substituted_unstructured` has already replaced
/// the Field place's own type (the payload). That instantiated type is
/// `llmemory.sizeof` of the field `llmemory.offsetof` needs.
pub(in crate::front::mir) fn subst_bind_projected_field(
    llbc: &Llbc,
    owner: &TypeDecl,
    subst: &[serde_json::Value],
    field_idx: usize,
    instantiated_field_ty: &serde_json::Value,
) -> Vec<serde_json::Value> {
    let mut subst = subst.to_vec();
    let TypeDeclKind::Struct(fields) = &owner.kind else {
        return subst;
    };
    let Some(field) = fields.get(field_idx) else {
        return subst;
    };
    let field_ty = tyref_json(&field.ty);
    let Some(body) = strip_ty_indirections(&field_ty, llbc) else {
        return subst;
    };
    let Some(slot) = typevar_slot(body) else {
        return subst;
    };
    if slot == usize::MAX {
        return subst;
    }
    let slot_is_open = match subst.get(slot) {
        None => true,
        Some(ty) => {
            strip_ty_indirections(ty, llbc).is_some_and(|body| typevar_slot(body).is_some())
        }
    };
    if slot_is_open {
        if subst.len() <= slot {
            subst.resize(slot + 1, serde_json::Value::Null);
        }
        subst[slot] = instantiated_field_ty.clone();
    }
    subst
}

/// `OffsetOf([TypeDeclRef, variant, field])` → byte offset.
pub(in crate::front::mir) fn eval_offset_of(llbc: &Llbc, off: &serde_json::Value) -> Option<u64> {
    let arr = off.as_array()?;
    let declref = arr.first()?;
    let variant = arr.get(1).and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
    let field_idx = arr.get(2)?.as_u64()? as usize;
    let id = declref.get("id")?.as_u64()?;
    let args = declref
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let decl = llbc.type_by_id(id)?;
    let target = layout_target();
    if args.is_empty()
        && let Some(layout) = harvest_layout_for_target(decl, llbc, target)
        && let Some(n) = layout.field_offset(variant, field_idx)
        && n != u64::MAX
    {
        return Some(n);
    }
    if variant != 0 {
        return None;
    }
    if !decl_repr_keeps_declaration_order(decl, &target) {
        return None;
    }
    let fields = match &decl.kind {
        TypeDeclKind::Struct(fields) => fields,
        _ => return None,
    };
    let field = fields.get(field_idx)?;
    // Offset of this field is the declaration-order cursor before it.
    let mut offset = 0u64;
    for prior in fields.iter().take(field_idx) {
        let (fs, fa) = mem_size_align(llbc, &tyref_json(&prior.ty), &args, 0)?;
        offset = align_up_bytes(offset, fa.max(1))?;
        offset = offset.checked_add(fs)?;
    }
    let (_, fa) = mem_size_align(llbc, &tyref_json(&field.ty), &args, 0)?;
    align_up_bytes(offset, fa.max(1))
}

/// Harvest display plus FunDecl identity of a function-item constant.
/// `segments` keep `spec_segments` (display); `resolved` is the graph key
/// (`identity_path_for_fun_decl` with that leaf).
pub(in crate::front::mir) fn decoded_fn_item_const(
    llbc: &Llbc,
    fd: &FunDecl,
    segments: Vec<String>,
) -> DecodedConst {
    let leaf = segments
        .last()
        .cloned()
        .unwrap_or_else(|| registered_leaf(llbc, fd));
    let resolved =
        identity_path_for_fun_decl(llbc, fd, &leaf, crate::parse::GraphSpecialization::Regular);
    DecodedConst::FnPath { segments, resolved }
}

/// `FnDef { kind: Fun(id), generics }` — a constant function item.
pub(in crate::front::mir) fn decode_fn_def_const(
    llbc: &Llbc,
    fn_def: &serde_json::Value,
) -> Result<DecodedConst, LowerError> {
    let inner = fn_def
        .as_object()
        .and_then(|m| m.get("kind"))
        .and_then(|m| m.get("Fun"))
        .and_then(Value::as_u64)
        .ok_or_else(|| LowerError::Unsupported(format!("FnDef shape not yet handled: {fn_def}")))?;
    let fd = llbc.fn_by_id(inner).ok_or_else(|| {
        LowerError::Schema(format!(
            "FnDef constant references unknown FunDecl id {inner}"
        ))
    })?;
    // Harvest `fundecl_fn_item_segments` is display (`spec_segments` /
    // `name_path`). The FunDecl identity (`registered_path_for_fun_decl`)
    // is the function object (`bookkeeper.py Bookkeeper.getdesc`) and
    // the graph key a direct call stamps on `FunctionPath.resolved_path`.
    //
    // A generic fn item used as a value is not this template path:
    // `Lowering::fn_item_const_segments` enqueues `FunctionDesc.cachedgraph`
    // of the instantiation (`description.py` `getuniquegraph` / `specialize`).
    Ok(decoded_fn_item_const(
        llbc,
        fd,
        fundecl_fn_item_segments(llbc, fd),
    ))
}

pub(in crate::front::mir) fn decode_literal(
    lit: &serde_json::Value,
) -> Result<DecodedConst, LowerError> {
    let lit_obj = lit
        .as_object()
        .ok_or_else(|| LowerError::Schema(format!("Literal not object: {lit}")))?;
    if let Some(scalar_obj) = lit_obj.get("Scalar").and_then(Value::as_object) {
        for (k, payload) in scalar_obj {
            let arr = payload.as_array().ok_or_else(|| {
                LowerError::Schema(format!("Scalar {k}: payload not array: {payload}"))
            })?;
            if arr.len() != 2 {
                continue;
            }
            let v_str = arr[1].as_str().ok_or_else(|| {
                LowerError::Schema(format!("Scalar {k}: value not a string: {payload}"))
            })?;
            let width = arr[0].as_str().unwrap_or_default();
            return Ok(match k.as_str() {
                "Signed" if width == "I128" => DecodedConst::Int128(
                    v_str
                        .parse()
                        .map_err(|e| LowerError::Schema(format!("Scalar I128 parse: {e}")))?,
                ),
                "Unsigned" if width == "U128" => DecodedConst::UInt128(
                    v_str
                        .parse()
                        .map_err(|e| LowerError::Schema(format!("Scalar U128 parse: {e}")))?,
                ),
                "Signed" | "Isize" => DecodedConst::Int(
                    v_str
                        .parse()
                        .map_err(|e| LowerError::Schema(format!("Scalar Signed parse: {e}")))?,
                ),
                "Unsigned" | "Usize" => DecodedConst::UInt(
                    v_str
                        .parse::<u64>()
                        .map_err(|e| LowerError::Schema(format!("Scalar Unsigned parse: {e}")))?,
                ),
                _ => {
                    return Err(LowerError::Unsupported(format!(
                        "Scalar kind {k} not yet decoded"
                    )));
                }
            });
        }
    }
    if let Some(b) = lit_obj.get("Bool").and_then(Value::as_bool) {
        return Ok(DecodedConst::Bool(b));
    }
    if let Some(f) = lit_obj.get("Float") {
        if let Some(obj) = f.as_object()
            && let Some(s) = obj.get("value").and_then(Value::as_str)
            && let Ok(v) = s.parse::<f64>()
        {
            // The width is carried beside the value, and an `f32` keeps
            // its own carrier: narrowing to `f32` here is the conversion
            // rustc already applied to the literal, and the f64 bit
            // pattern of the same number is a different value.
            return Ok(if obj.get("ty").and_then(Value::as_str) == Some("F32") {
                DecodedConst::SingleFloat((v as f32).to_bits())
            } else {
                DecodedConst::Float(v.to_bits())
            });
        }
        return Err(LowerError::Schema(format!("Float shape: {f}")));
    }
    if let Some(s) = lit_obj.get("Str").and_then(Value::as_str) {
        return Ok(DecodedConst::Str(s.to_string()));
    }
    // A `char` is one Unicode scalar (`bookkeeper.py` `immutablevalue`
    // `SomeUnicodeCodePoint`). SwitchInt arms are the same length-1
    // unicode (`AbstractUniCharRepr.convert_const`).
    if let Some(s) = lit_obj.get("Char").and_then(Value::as_str) {
        let mut chars = s.chars();
        return match (chars.next(), chars.next()) {
            (Some(c), None) => Ok(DecodedConst::UniChar(u32::from(c))),
            _ => Err(LowerError::Schema(format!(
                "Char literal is not one code point: {lit}"
            ))),
        };
    }
    if let Some(s) = lit_obj.get("ByteStr").and_then(Value::as_str) {
        return Ok(DecodedConst::Str(s.to_string()));
    }
    Err(LowerError::Unsupported(format!(
        "Literal shape not yet decoded: {lit}"
    )))
}

pub(in crate::front::mir) fn scalar_to_const_value(
    v: &serde_json::Value,
    llbc: &Llbc,
) -> Option<ConstValue> {
    if let Some(id) = v.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        let body = llbc.dedup_const_body(id)?;
        return scalar_to_const_value(body.as_array()?.first()?, llbc);
    }
    let obj = v.as_object()?;
    if let Some(int) = obj.get("Integer") {
        return scalar_to_const_value(&serde_json::json!({"Scalar": int}), llbc);
    }
    // `{Scalar: {Signed|Unsigned|Isize|Usize: [ty, value]}}`
    // Charon also emits `{Scalar: {Char: ["Char", "97"]}}` for a `char`
    // SwitchInt arm; `AbstractUniCharRepr.convert_const` wants a length-1
    // unicode, not the code-point integer.
    if let Some(scalar) = obj.get("Scalar").and_then(Value::as_object) {
        for (k, payload) in scalar {
            let arr = payload.as_array()?;
            if arr.len() != 2 {
                continue;
            }
            return Some(match k.as_str() {
                "Char" => {
                    let n = u32::try_from(scalar_value_to_i64(&arr[1])?).ok()?;
                    ConstValue::UniStr(char::from_u32(n)?.to_string())
                }
                "Unsigned" | "Usize" => ConstValue::UInt(scalar_value_to_u64(&arr[1])?),
                _ => ConstValue::Int(scalar_value_to_i64(&arr[1])?),
            });
        }
    }
    // `{Char: "c"}` — character matched as a SwitchInt arm.
    // `AbstractUniCharRepr.convert_const` (`rstr.py`) accepts a length-1
    // unicode; the UniChar register bank is still `getkind == 'int'`.
    if let Some(c) = obj.get("Char").and_then(Value::as_str) {
        let mut chars = c.chars();
        let ch = chars.next()?;
        if chars.next().is_some() {
            return None;
        }
        return Some(ConstValue::UniStr(ch.to_string()));
    }
    // `{Bool: true}` — boolean matched as a SwitchInt arm.
    if let Some(b) = obj.get("Bool").and_then(Value::as_bool) {
        return Some(ConstValue::Int(b as i64));
    }
    // One-arm pointer/vtable `Ref` is the `Some` (1) case of a niche
    // `Option` switch; `lower_niche_option_switch` turns it into `If`.
    if obj.contains_key("Ref") {
        return Some(ConstValue::Int(1));
    }
    None
}

/// Extract a scalar value as `i64`. Accepts both string ("0") and
/// JSON-numeric (0) representations: Charon emits `["Char", "97"]`
/// for `'a'` but `["Bool", true]` for boolean discriminants.
pub(in crate::front::mir) fn scalar_value_to_i64(v: &serde_json::Value) -> Option<i64> {
    if let Some(s) = v.as_str() {
        return s.parse().ok();
    }
    if let Some(b) = v.as_bool() {
        return Some(b as i64);
    }
    if let Some(n) = v.as_i64() {
        return Some(n);
    }
    if let Some(n) = v.as_u64() {
        return Some(n as i64);
    }
    None
}

pub(in crate::front::mir) fn scalar_value_to_u64(v: &serde_json::Value) -> Option<u64> {
    if let Some(s) = v.as_str() {
        return s.parse().ok();
    }
    if let Some(b) = v.as_bool() {
        return Some(u64::from(b));
    }
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(n) = v.as_i64() {
        return u64::try_from(n).ok();
    }
    None
}

#[cfg(test)]
pub(crate) mod tests;
