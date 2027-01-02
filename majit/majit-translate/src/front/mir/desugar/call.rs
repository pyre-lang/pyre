//! Hand lowering of individual call sites (`lower_call` … `impl_method_owner`).

use super::std_call::{
    AtomicClass, DerefCast, interior_deref_root_local, is_char_from_u32_unchecked,
    rewrite_interior_index_slots,
};
use super::*;
use crate::front::std_identity::is_std_cell_module_path;

/// `Cell<T>` method that is a field op of the containing struct when the
/// receiver borrows a field place.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::front::mir) enum CellMethod {
    Get,
    Set,
    Replace,
}

/// `Cell<T>` is `#[repr(transparent)]` over `T`, so `get` / `set` /
/// `replace` of a field place is that field's own `getfield` /
/// `setfield`. `core::cell::Cell` only. Charon sometimes drops the
/// `core::` crate prefix, emitting `cell::Cell::get` — the same
/// spelling `FOREIGN_STDLIB_EXTERNALS` keys. User and nestedscope
/// `Cell::get` keep a crate prefix (`fixture::Cell::get`,
/// `pyre_object::nestedscope`) and stay residual. `RefCell` /
/// `OnceCell` / `UnsafeCell` / `LazyCell` do not match: `OnceCell::get`
/// returns `Option<&T>`. The stored value of `set` has to be a primitive
/// scalar or a thin pointer, the word `replace` returns a primitive scalar.
///
/// [`Lowering::lower_call`] folds the call, and
/// [`collect_function_scope_spill_cells`] plans no cell for it.
pub(in crate::front::mir) fn cell_method_of_call(
    llbc: &Llbc,
    reg: &RegularCall,
    n_args: usize,
    value_ty: Option<&TyRef>,
    dest_ty: &TyRef,
) -> Option<CellMethod> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let path = fd.item_meta.name_path_str();
    if !is_std_cell_module_path(path) {
        return None;
    }
    let owner_is_cell = |owner: &str| owner == "Cell" || owner.ends_with("::Cell");
    let is_cell_method = |method: &str| {
        path.rsplit_once("::")
            .is_some_and(|(owner, leaf)| leaf == method && owner_is_cell(owner))
            || impl_method_owner_for_fundecl(llbc, fd)
                .is_some_and(|(owner, leaf)| leaf == method && owner_is_cell(&owner))
    };
    match n_args {
        1 if is_cell_method("get") => Some(CellMethod::Get),
        2 if is_cell_method("set")
            && value_ty.is_some_and(|ty| {
                tyref_is_primitive_scalar(ty, llbc) || tyref_is_copy_scalar_or_thin_ptr(ty, llbc)
            }) =>
        {
            Some(CellMethod::Set)
        }
        2 if is_cell_method("replace") && tyref_is_primitive_scalar(dest_ty, llbc) => {
            Some(CellMethod::Replace)
        }
        _ => None,
    }
}

impl<'a> Lowering<'a> {
    /// Wrap arguments of a stored fn-ptr call the way RPython source
    /// writes the conversion at the call site (`annlowlevel.py`).
    ///
    /// `fn_ptr_tyref_to_lltype` of the operand place type is the formal
    /// this site can see (`lltype.py` `SomePtr.call`, `FuncType.ARGS`).
    /// `GCREF` is `cast_instance_to_gcref`. `OBJECTPTR` of a class-backed
    /// pointer is `cast_instance_to_base_ptr`
    /// (`CastObjectToPtrEntry.specialize_call` turns a `NoneRepr`
    /// argument into `lltype.nullptr(PTR.TO)`). A `STRPTR` formal stays
    /// uncast: `llstr` (`annlowlevel.py` `LLStrEntry`) is right for a
    /// high-level string and wrong for a raw `SomePtr(Ptr(STR))` field
    /// word that never went through `hlstr` (`HLStrEntry`). Both are a
    /// one-level pointer to the rstr layout, so the operand type does
    /// not say which.
    pub(in crate::front::mir) fn wrap_stored_fn_ptr_call_args(
        &mut self,
        mir_bb: usize,
        args: Vec<Variable>,
        arg_operands: &[Operand],
        call_arg_tys: &[Option<TyRef>],
    ) -> Vec<Variable> {
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        let bb_id = self.emit_bb(mir_bb);
        let mut wrapped = Vec::with_capacity(args.len());
        for (i, arg) in args.into_iter().enumerate() {
            let ty = call_arg_tys
                .get(i)
                .and_then(|t| t.as_ref())
                .cloned()
                .or_else(|| {
                    arg_operands
                        .get(i)
                        .and_then(|op| const_operand_tyref(op, self.llbc))
                });
            let Some(ty) = ty else {
                wrapped.push(arg);
                continue;
            };
            let ll = fn_ptr_tyref_to_lltype(
                &ty,
                self.llbc,
                self.static_addrs.error_carrier,
                self.struct_fields,
            );
            if ll == *STRPTR {
                wrapped.push(arg);
                continue;
            }
            if ll == *GCREF {
                let (kind, res) = self.recast_instance_to_gcref(&arg);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind,
                });
                wrapped.push(res);
                continue;
            }
            if ll == *OBJECTPTR
                && tyref_is_class_backed_fn_ptr_arg(&ty, self.llbc, self.tombstoned_leaves)
            {
                wrapped.push(
                    self.graph
                        .push_op_var(
                            bb_id,
                            crate::model::cast_instance_to_base_ptr_call(arg),
                            true,
                        )
                        .expect("cast_instance_to_base_ptr defines a result"),
                );
                continue;
            }
            wrapped.push(arg);
        }
        wrapped
    }

    /// Residual / looked-inside callee formal is by-value `Vec` of object
    /// pointers (`w_tuple_new`, `w_list_new`, …). Jitcode intern of that
    /// list is a length-prefixed object GcArray (`rlist.py` `ll_copy`
    /// source). Native ABI is a `RustVecRepr` header (`ptr::read` then
    /// `raw_free` in `helper_arg_from_i64`). Copy once here, the same
    /// adapter `<[T]>::to_vec` of an object GcArray already uses.
    ///
    /// A native header already produced (`note_object_vec_header` of
    /// a marshal helper / `ll_copy`) is left alone. Skip is that
    /// note, not the rust `Vec` type: a Vec-typed interned list-row
    /// is still a Ref operand. An Int-bank actual that is not noted
    /// is a residual `Vec` word (`Box::into_raw`); repack it to a
    /// `write_raw_owned_header` CHAR header. A Ref actual is the
    /// GcArray intern.
    ///
    /// The copy writes GC pointers into malloc the collector does not
    /// scan. The collecting callee (`w_tuple_new` allocates) runs as the
    /// next residual, so the source GcArray would otherwise be dead at
    /// that call (`liveness.py` `compute_liveness`). Returned owners are
    /// `keepalive_until_here` after the callee (`rbuiltin.py`
    /// `rtype_keepalive_until_here`; `get_raw_address_of_string` uses
    /// the same keep across a raw window). That holds for every by-value
    /// object Vec formal: a Ref actual is always that GcArray intern.
    /// An Int actual has no GcArray owner.
    fn marshal_by_value_object_vec_args(
        &mut self,
        mir_bb: usize,
        fun_decl_id: Option<u64>,
        args: &mut [Variable],
    ) -> Vec<Variable> {
        let Some(id) = fun_decl_id else {
            return Vec::new();
        };
        let Some(fd) = self.llbc.fn_by_id(id) else {
            return Vec::new();
        };
        let inputs = &fd.signature.inputs;
        if inputs.len() != args.len() {
            return Vec::new();
        }
        let mut keep = Vec::new();
        for i in 0..args.len() {
            if !tyref_is_by_value_object_pointer_vec(&inputs[i], self.llbc) {
                continue;
            }
            if self.var_is_object_vec_header(&args[i]) {
                continue;
            }
            let is_int = var_jitcode_kind_is_int(&args[i]);
            if !is_int {
                keep.push(args[i].clone());
            }
            let (helper, arg) = if is_int {
                // `rust_vec_header_to_raw_owned(word: usize)` expects `r_uint`
                // (`SomeInteger(unsigned=true)`). `args[i]` may be `Ptr(RustVec)`
                // (`SomeRustVec`) or `Signed`; cast pointer -> `Signed` via
                // `lltype.cast_ptr_to_int` (`raw_pointer_word`) and
                // wrap in `r_uint` (`rarithmetic_mask`) so `mergeinputargs`
                // matches `word: usize` without `RustVec ∪ Integer` or `int ∪ r_uint`.
                let bb_id = self.emit_bb(mir_bb);
                let signed = raw_pointer_word(&mut self.graph, bb_id, &args[i]);
                let word = if matches!(
                    signed.concretetype(),
                    Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Unsigned)
                ) {
                    signed
                } else {
                    let uint_var = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(uint_var.clone()),
                        kind: rarithmetic_mask("r_uint", signed, ValueType::Unsigned),
                    });
                    uint_var
                };
                (
                    "majit_rlib::lltypesystem::rffi::rust_vec_header_to_raw_owned",
                    word,
                )
            } else {
                (
                    "majit_rlib::lltypesystem::rffi::object_gcarray_to_raw_vec_header",
                    args[i].clone(),
                )
            };
            let copied = self.emit_path_call(mir_bb, helper, vec![arg], ValueType::Int);
            args[i] = self.object_vec_header_of_word(mir_bb, copied, &inputs[i]);
        }
        keep
    }

    /// The `usize` header address a native copy helper returns, as the
    /// `Vec` it is (`lltype.py` `cast_int_to_ptr`). A callee formal is
    /// `SomeRustVec`; the integer has no `len`.
    fn object_vec_header_of_word(
        &mut self,
        mir_bb: usize,
        word: Variable,
        vec_ty: &TyRef,
    ) -> Variable {
        let header = match tyref_rust_vec_projection(vec_ty, self.llbc) {
            Some(proj) => {
                let root = format!("Vec<{}>", proj.annotation_item);
                let cast = self.cast_ref_word(mir_bb, word, &root);
                cast.set_concretetype(Some(rust_vec_header_lltype(
                    proj.kind,
                    Some(&proj.annotation_item),
                    self.struct_fields,
                    &self.struct_layouts,
                )));
                cast
            }
            None => {
                stamp_rust_vec_header(
                    &word,
                    vec_ty,
                    self.llbc,
                    self.struct_fields,
                    &self.struct_layouts,
                );
                word
            }
        };
        self.note_object_vec_header(&header);
        header
    }

    /// `TO.OF` of `<*T>::add` (`lltype.py` `direct_ptradd`). A GcArray-item
    /// STRUCT (`rordereddict.py` `get_ll_dict` `DICTENTRY`) whose
    /// `llmemory.sizeof` matches the pointee is that named item.
    fn ptr_add_item_lltype(
        &self,
        first_arg_ty: Option<&TyRef>,
        pointee_size: i64,
    ) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
        let Some(ty) = first_arg_ty else {
            return item_lltype_for_size(pointee_size);
        };
        let Some(spelling) =
            instantiated_struct_item_spelling(ty, self.llbc, self.tombstoned_leaves)
        else {
            return item_lltype_for_size(pointee_size);
        };
        ptradd_item_lltype(
            self.struct_fields,
            &spelling,
            &spelling,
            pointee_size,
            &self.struct_layouts,
        )
    }

    pub(in crate::front::mir) fn lower_call(
        &mut self,
        mir_bb: usize,
        call: CallPayload,
        target: usize,
        on_unwind: usize,
    ) -> Result<(), LowerError> {
        if let Some(direct) = self.fn_item_call_once_direct_call(&call) {
            return self.lower_call(mir_bb, direct, target, on_unwind);
        }
        if let Some(direct) = self.fn_ptr_call_once_direct_call(&call) {
            return self.lower_call(mir_bb, direct, target, on_unwind);
        }
        if let Some(direct) = self.closure_call_once_direct_call(&call) {
            return self.lower_call(mir_bb, direct, target, on_unwind);
        }
        let mut bb_id = self.emit_bb(mir_bb);
        let callee_pin_gcref_arg = match &call.func {
            CallFunc::Regular(reg) => regular_call_name_path(reg, self.llbc)
                .as_deref()
                .is_some_and(gc_root_pin_path),
            _ => false,
        };
        let callee_gc_identity = match &call.func {
            CallFunc::Regular(reg) => regular_call_name_path(reg, self.llbc)
                .as_deref()
                .is_some_and(gc_identity_path),
            _ => false,
        };

        // Destination must be a plain `Local(i)` — projection-typed
        // destinations are not produced for monomorphized calls in any
        // body we extract today; fail-loud if Charon surfaces one.
        let dest_local = match &call.dest.kind {
            PlaceKind::Local(i) => *i as usize,
            _ => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: Call with projection-destination not supported"
                )));
            }
        };
        self.require_gcarray_item_ptr_producer(
            mir_bb,
            &call.dest.ty,
            GcArrayItemPtrProducer::Call(&call),
        )?;
        self.clear_atomic_slots(dest_local);
        self.open_assigned_cell(dest_local);
        if self.is_raw_struct_cell_local(dest_local) && call_is_mem_zeroed(self.llbc, &call) {
            // The cell malloc already zeroed the STRUCT (`lltype.py`
            // `scoped_alloc` with `zero=True`). The `mem::zeroed` call
            // is that allocation; emit nothing.
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        // `FromResidual::from_residual` of remaining-pointer
        // `Option<&mut V>` is `None` (`option.rs` `from_residual`).
        // None is `lltype.nullptr` of `InteriorPtrRepr.lowleveltype`
        // (`ann_cast_int_to_ptr`).
        if self
            .try_lower_remaining_pointer_option_from_residual(mir_bb, &call, dest_local, target)?
        {
            return Ok(());
        }
        // A declared-Never callee (`assert_failed`, `panic_fmt`, a
        // `-> !` helper) is a Rust abort. Upstream that is `ll_assert`
        // / `fatalerror`: the same implicit AssertionError raise
        // `TermKind::Abort` already closes a block with. Do not
        // register a stub body for the panicking helper.
        if let CallFunc::Regular(reg) = &call.func
            && regular_call_is_panicking_abort(reg, self.llbc)
        {
            self.graph.set_raise_implicit(bb_id, "AssertionError");
            // `removeassert.py` `remove_asserts` / `kill_assertion_link`:
            // the abort is an implicit AssertionError (`ll_assert` with a
            // constant message). Melt the format operands rustc evaluated
            // before `panic_fmt` / `assert_failed`.
            melt_abort_message_chain(&mut self.graph, bb_id);
            return Ok(());
        }
        // `null_mut()` of a scalar `_arrayfld` GcArray (`*mut TypedItemsBlock`)
        // is `lltype.nullptr(GcArray(ITEM))`. Residual `ptr_null_constant`
        // is a classdef-less Instance; dest recast is skipped when the
        // Call dest already names that root. Runs before the raw/spelled-GC
        // `null_mut` arms because a declared scalar flexible GcArray dest
        // is also a spelled GC root.
        if self.try_lower_gcarray_ptr_null(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        // `jit_publish_residual_error` is `rpyexc_raise`: the residual
        // ABI's garbage result is never read (`exceptiontransform.py`
        // `transform_jump_to_except_block` returns `error_constant`).
        // Close the block on `exceptblock` so flatten emits the raise
        // rather than a residual CALL to an unpublished path hash.
        if let CallFunc::Regular(reg) = &call.func
            && regular_call_name_path(reg, self.llbc)
                .as_deref()
                .is_some_and(is_residual_error_publisher)
        {
            let Some(arg) = call.args.first().cloned() else {
                return Err(LowerError::Unsupported(
                    "residual-error publisher with no carrier argument".into(),
                ));
            };
            let carrier = self.resolve_operand(mir_bb, arg)?;
            crate::front::exc_from_raise::set_raise_from_instance(&mut self.graph, bb_id, carrier);
            return Ok(());
        }
        // `null_mut::<T>()` / `null::<T>()` of a Raw pointee is
        // `lltype.nullptr(T)` (`null_raw`). The generic call-result
        // `__cast_instance_intrinsic` tail below would recast a GC
        // `null_mut` onto that root (`rtype_cast_instance_intrinsic`).
        if self.try_lower_raw_adt_ptr_null(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        // `null_mut()` of an rstr `STR` pointer (`*mut Utf8Str`) is
        // `lltype.nullptr(STR)`. Residual `ptr_null_constant` is a
        // classdef-less Instance; dest-Str restore makes
        // `SomeString(can_be_None=True)` so the live STR arm unions
        // (`annmodel.SomeString.noneify`).
        if self.try_lower_str_family_ptr_null(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        // A bracket [`RootBracketPlan`] erased: the opener, the pin, the
        // `base()` and the read-back all leave the jitcode here, before any
        // operand is resolved -- the guard and its borrow bind no Variable,
        // so resolving the receiver would fail.
        if self.lower_erased_root_bracket_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_erased_owner_root_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_owner_root_guard_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_erased_gc_root_registration_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_erased_gc_root_mem_drop(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_frame_anchor_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        self.refuse_unresolved_rbigint_gc_root(mir_bb, &call)?;
        if self.lower_rbigint_gc_root_call(mir_bb, &call, dest_local, target, on_unwind)? {
            return Ok(());
        }
        // `core::array::from_fn::<T, N, F>(f)` is `[f(0), …, f(N-1)]`.
        // The helper has no unstructured body, so a residual call of a
        // handle-containing destination would escape.
        if self.try_lower_array_from_fn(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.try_lower_as_chunks(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.try_lower_align_to_bytes(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.try_lower_slice_iter_enumerate_alias(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.try_lower_iterator_fold(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        self.refuse_residual_owner_root_guard(mir_bb, &call)?;
        self.refuse_residual_frame_anchor(mir_bb, &call)?;
        self.refuse_residual_rbigint_gc_root(mir_bb, &call)?;
        if self.lower_global_initializer_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        if self.lower_item_addr_call(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        // `Option<fn>::is_some` / `is_none` (`rnone.py` `rtype_is_None`).
        // `is_some` is `flowcontext.py` `cmp_is_not`: `not_` / `guessbool`
        // forks on `is_(opt, null_fn)` and each link carries the constant
        // `not` of that exit. `is_none` stays `cmp_is` (the `is_` value).
        if self.lower_fn_niche_option_predicate(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        // Whole-list `Vec<PyObjectRef>` views (`&vec`, `&mut vec`, `&vec[..]`,
        // `&mut vec[..]`) are one `SomeList` word. Take that arm before
        // `is_pair_call`: an object-pointer `&mut [T]` dest would otherwise
        // become a `{ptr, len}` pair, and a later one-word use
        // (`shadow_stack_copy_range`, a reborrow) declines with
        // `pair-slice local read as one word`. Slice methods on the mut
        // view (`rotate_right`) still take `is_pair_call`, which splits
        // the header.
        //
        // A shared RangeFrom / RangeTo / Range subslice of the same Vec
        // is that whole-list GcArray plus `rlist.py` `rtype_getslice`
        // (`ll_listslice_startonly` / `ll_listslice_rangeto` /
        // `ll_listslice_startstop`). Emit the marker here so a residual
        // `alloc::vec::<Impl>::index` never reaches
        // `rewire_one_slice_index_site`. `&mut` dests stay
        // `pair_subslice`.
        if let CallFunc::Regular(reg) = &call.func {
            if self.try_lower_object_vec_whole_list_view(mir_bb, &call, dest_local, target, reg)? {
                return Ok(());
            }
            if self.try_lower_object_vec_shared_subslice(mir_bb, &call, dest_local, target, reg)? {
                return Ok(());
            }
        }
        // Leftover-F1 dest of `UnsafeCell<Box<[T]>>::deref` is the field
        // `{data, len}` (`rtuple.py` `TupleRepr.getitem_internal`). Take
        // that arm before `is_pair_call` residualizes the Deref.
        if let CallFunc::Regular(reg) = &call.func {
            let first_arg_ty = call.args.first().and_then(operand_tyref);
            let arg_locals: Vec<Option<usize>> =
                call.args.iter().map(|op| operand_local(Some(op))).collect();
            if call.args.len() == 1
                && self.try_lower_unsafecell_slice_deref(
                    mir_bb,
                    reg,
                    &arg_locals,
                    first_arg_ty,
                    &call.dest.ty,
                    dest_local,
                    target,
                )?
            {
                return Ok(());
            }
        }
        if let CallFunc::Regular(reg) = &call.func
            && self.try_lower_object_vec_rangefrom(mir_bb, &call, dest_local, target, reg)?
        {
            return Ok(());
        }
        if self.is_pair_call(&call, dest_local) {
            return self.lower_pair_call(mir_bb, call, dest_local, target);
        }
        // `Enumerate::next` of a Repeat object array is `IterMut::next`
        // of the slice-iterator index (`ListIteratorRepr`). The generic
        // recorder would treat the original target as `Enumerate::next`
        // and store the `(usize, item)` tuple.
        if self.try_lower_repeat_enumerate_next(mir_bb, &call, dest_local, target)? {
            return Ok(());
        }
        let slice_next = self.slice_iter_next_value(&call);
        // Consumed at the block close below, after the producer call op.
        self.owner_root_reroot = self.owner_root_reroot_call(mir_bb, &call, dest_local)?;
        let rerooted = self.owner_root_reroot.is_some();

        // The call result kind is `FUNC.RESULT` (`call.py getcalldescr`): the
        // callee FunDecl output after substitution (`dest_class_ty`).
        // An unused dest can be the unit dummy while the callee still
        // returns `usize`; RPython still carries a typed `op.result`
        // (`jtransform.py handle_regular_call` `reskind =
        // getkind(op.result.concretetype)[0]`). Unit is the FunDecl
        // output (`is_unit_type` on that type); a non-unit output stamps
        // a result Variable through `valuetype_to_concrete_for_legacy`.
        //
        // A `-> ()` callee's graph reports a void result kind (its
        // `Return` lowers via `set_return(None)`), and
        // [`tyref_to_value_type`] paints unit `Void` so the call
        // site's `FUNC.RESULT` matches (`call.rs`,
        // `ExecutionContext.force_all_frames`).
        //
        // A raw pointer to a scalar is the address word.
        // `history.py` `getkind` banks every raw `Ptr` as `int`,
        // including `*mut u8` (`rffi.CCHARP`), and
        // [`pygraph_initial_block`] already records that parameter as
        // `Int`. The call that produced the pointer uses the same bank.
        // `std::alloc::alloc` / `alloc_zeroed` is that same Address
        // (`llmemory.raw_malloc`); its `*mut u8` dest is CCHARP, not
        // a GC reference. A raw byte pointer is the int-kinded address
        // of [`tyref_to_value_type_with`]. A reference
        // stays an address. Naming its pointee here would retype a
        // call-returned `&T` to the scalar, and `*dest` is
        // `rewrite_op_raw_load`.
        //
        // [`is_typed_array_base_adapter`] spells that same `*mut i64` /
        // `*mut f64`, then [`is_items_block_base_ptr_add`] collapses the
        // body onto the GC block header. `getkind` of a GC pointer is
        // `ref`, so the call keeps the `Ref` [`tyref_to_value_type_with`]
        // already recorded for that header.
        let callee_path = match &call.func {
            CallFunc::Regular(reg) => regular_call_name_path(reg, self.llbc),
            _ => None,
        };
        let callee_returns_gc_block = callee_path.as_deref().is_some_and(|p| {
            is_typed_array_base_adapter(p) || items_block_accessor_returns_its_block(p)
        });
        // `std::alloc::alloc` / `alloc_zeroed` is `llmemory.raw_malloc`
        // (`rbuiltin.py` `rtype_raw_malloc` / `rtype_std_alloc_raw`).
        // The result is Address / CCHARP; `history.py` `getkind` is `'int'`.
        let callee_is_std_alloc_raw = callee_path
            .as_deref()
            .is_some_and(is_std_alloc_raw_name_path);
        // The destination place sometimes carries a bare `Option` type_id
        // with no generics. The callee `FunDecl` output still names the
        // concrete instantiation (`Option<usize>`, `Option<*mut PyObject>`),
        // which is the ClassDef the producer and the match must share
        // (`bookkeeper.py` `getuniqueclassdef(cls)`).
        let callee_fd = match &call.func {
            CallFunc::Regular(reg) => {
                regular_call_fun_decl_id(&reg.kind).and_then(|id| self.llbc.fn_by_id(id))
            }
            _ => None,
        };
        let fd_output = callee_fd.map(|fd| clone_tyref(&fd.signature.output));
        // `rtyper.py` `setconcretetype` writes `FUNC.RESULT` from the
        // callee binding. Substitute `T` on the FunDecl output so a
        // generic `Option<&T>` dest is already Address when `T` is raw.
        // `substitute_field_typevars` reads `owner.Adt.generics`, the
        // same wrapper `instantiate_adt_field_ty` uses.
        let substituted_output = match &call.func {
            CallFunc::Regular(reg) => fd_output.as_ref().and_then(|out| {
                let generics = self.instantiate_call_generics(&reg.generics);
                substitute_fun_output_typevars(out, &generics, self.llbc).or_else(|| {
                    regular_call_fun_decl_id(&reg.kind)
                        .and_then(|id| self.llbc.fn_by_id(id))
                        .and_then(|fd| fd.item_meta.instantiation().cloned())
                        .and_then(|inst| substitute_fun_output_typevars(out, &inst, self.llbc))
                })
            }),
            _ => None,
        };
        let dest_class_owned: TyRef = {
            let candidate = substituted_output.as_ref().or(fd_output.as_ref());
            match candidate {
                Some(out)
                    if !self.tyref_output_is_unsubstituted(out)
                        && (tyref_enum_instantiation_suffix(
                            &call.dest.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                        )
                        .is_empty()
                            || !tyref_enum_instantiation_suffix(
                                out,
                                self.llbc,
                                self.tombstoned_leaves,
                            )
                            .is_empty()) =>
                {
                    clone_tyref(out)
                }
                _ => clone_tyref(&call.dest.ty),
            }
        };
        let dest_class_ty = &dest_class_owned;
        // Body identity is `Ptr(STR)` (`rstr.py` `StringRepr.lowleveltype`)
        // whether or not the JIT enters. Residual native ABI is still
        // rust-heap `String`; `handle_residual_call` converts once
        // (`lowlevel_string.rs` `jit_ll_str_from_rust_string`).
        let callee_returns_ll_str = callee_fd.is_some_and(|fd| {
            fun_decl_string_return_is_ll_str_identity(
                self.llbc,
                fd,
                self.static_addrs.error_carrier,
                self.dont_look_inside,
                self.string_return_classes,
            )
        });
        let string_return_is_ll_str =
            callee_returns_ll_str && tyref_is_rust_heap_string(dest_class_ty, self.llbc);
        // Declared `&str` / `Option<&str>` is one `Ptr(STR)` word
        // (`rstr.py` `StringRepr.lowleveltype`). Stamp from the dest
        // type, not from whether the Call later inlines: `InlineCall`
        // has no `result_ty`, so leftover `str` reads the dest lltype.
        let dest_is_rstr_str = string_return_is_ll_str
            || tyref_is_w1_str(dest_class_ty, self.llbc)
            || dont_look_inside_return_is_str(
                dest_class_ty,
                self.llbc,
                self.static_addrs.error_carrier,
            );
        let mut arg_locals: Vec<Option<usize>> = call
            .args
            .iter()
            .map(|op| match op {
                Operand::Copy(p) | Operand::Move(p) => match p.kind {
                    PlaceKind::Local(i) => Some(i as usize),
                    _ => None,
                },
                Operand::Const(_) => None,
            })
            .collect();
        let arg_operands = call.args.clone();
        let result_ty = if is_unit_type(dest_class_ty, self.llbc) {
            ValueType::Void
        } else if callee_is_std_alloc_raw {
            ValueType::Int
        } else if callee_returns_gc_block {
            // Collapsed items-base / typed-array `base()` is the GC
            // block header (`l.items`). `history.py` `getkind` of a GC
            // pointer is `ref`. The dest spelling `*mut u8` / `*mut i64`
            // is the interior address `rffi.cast` produces after this
            // call (`ann_direct_ptradd`). `Ref(None)` so
            // `result_narrow_root` does not emit a class cast.
            ValueType::Ref(None)
        } else if graph_is_items_block_base_accessor(&self.graph.name)
            && raw_scalar_address_value_type(dest_class_ty, self.llbc).is_some()
        {
            // Host null/offset calls in a normalized `ll_items` body carry
            // the same GcArray repr as the accessor's caller-facing result.
            ValueType::Ref(None)
        } else if !graph_is_items_block_base_accessor(&self.graph.name)
            && let Some(ccharp) = raw_u8_ccharp_bank(dest_class_ty, self.llbc)
        {
            // `rffi.py` `CCHARP`. Int-banked so overlay Signed keeps the stamp.
            // The items-block accessor body (`rlist.py` `ll_items`) keeps
            // `*mut u8` as the GC header so `null_mut` stays ConstRefNull.
            ccharp
        } else if !callee_returns_gc_block
            && let Some(voidp) = raw_c_void_ptr_bank(dest_class_ty, self.llbc)
                .or_else(|| {
                    crate::front::result_exc::tyref_result_ok(dest_class_ty, self.llbc)
                        .or_else(|| {
                            crate::front::result_exc::tyref_result_ok(&call.dest.ty, self.llbc)
                        })
                        .and_then(|ok| raw_c_void_ptr_bank(&ok, self.llbc))
                })
                .or_else(|| raw_c_void_ptr_bank(&call.dest.ty, self.llbc))
        {
            // FunDecl output after substitution, same as CCHARP. Result dest
            // is the Ok payload (`rffi.py` VOIDP). Kind stays Int
            // (`history.py` getkind of a raw Ptr).
            voidp
        } else if !graph_is_items_block_base_accessor(&self.graph.name)
            && let Some(raw) = raw_scalar_address_value_type(dest_class_ty, self.llbc)
        {
            raw
        } else if dest_is_rstr_str {
            ValueType::Str
        } else {
            let painted = self.value_type_of(dest_class_ty);
            // Residual FUNC.RESULT is `dont_look_inside_return_token`
            // (`call.py getcalldescr`); RegularCall dest is the same
            // `tyref_to_value_type_with` painter as main.
            // Transparent raw wrapper (`RootScope` → usize): the peel
            // paints Unsigned and [`tyref_call_signature_raw_value`]
            // misses the wrapper (`strip_ty_indirections`). `history.py`
            // `getkind` of that word is `'int'`. FUNC.RESULT still
            // spells `u64`.
            match painted {
                ValueType::Unsigned
                    if tyref_transparent_inner_value_type(
                        dest_class_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some() =>
                {
                    ValueType::Int
                }
                other => other,
            }
        };
        let result_ty_for_vec_stamp = result_ty.clone();
        // A typed `Ref(Some(root))` already carries the intern key
        // (`tyref_to_value_type` paints a payload-carrying enum this way).
        // `__cast_instance_intrinsic` then intern's that root through
        // `getuniqueclassdef_for_struct_root` so the call result is
        // `SomeInstance(classdef)` rather than the classdef-less shell
        // `valuetype_to_someshell(Ref)` would seed.
        //
        // A call returning `*mut <registered ADT>` now carries
        // `Ref(Some(pointee))` from `tyref_to_value_type_with`. Recast
        // only when the target root differs from that declared pointee
        // (a downcast). Identity at jitcode
        // (`__cast_instance_intrinsic` → `cast_pointer` → `same_as`)
        // when the roots already match.
        //
        // `tupleobject.py wraptuple` length 2 unpacks `list_w` through
        // `specialisedtupleobject.py makespecialisedtuple` (`w_arg1, w_arg2 =
        // list_w`). Those reads are `rlist.py ll_getitem_fast` —
        // `getarrayitem` of `GcArray(OBJECTPTR)`. An items-block base
        // accessor (`is_object_items_block_base_accessor`: `l.items`)
        // residualizes as a HostObject whose result is a classdef-less
        // instance, so `ArrayRead` → flowspace `getitem` rewrites to
        // `getattr("__getitem__")` (`getitem_SomeInstance`). Narrow through
        // the `[Class]` list spelling brick 3 already uses for
        // `*base.add(idx)` (`object_ref_items_list_root`).
        // `tuple_items_base` returns `*mut PyObjectRef`. Charon expands
        // `type PyObjectRef = *mut PyObject` one level, so dest.ty is
        // `*mut PyObject` and [`object_ref_items_list_root`] (which wants
        // `*mut *mut Class`) misses. The FunDecl is still the items-base
        // accessor (`regular_call_is_items_block_accessor`); brick 3's
        // `[PyObject]` list spelling is that ARRAY's identity.
        let items_block_items_list_root = match &call.func {
            CallFunc::Regular(reg) if regular_call_is_items_block_accessor(reg, self.llbc) => {
                object_ref_items_list_root(&call.dest.ty, self.llbc)
                    .or_else(|| object_ref_items_list_root(dest_class_ty, self.llbc))
                    .or_else(|| Some("[PyObject]".to_string()))
            }
            _ => None,
        };
        let has_items_block_list_root = items_block_items_list_root.is_some();
        let result_narrow_root: Option<String> = match &result_ty {
            // A producer's graph returns the rbigint its handle roots
            // ([`OwnerRootPlan`]), the instance `RBigInt::clone` narrows to.
            _ if self.owner_root.erases(dest_local) || rerooted => Some("RBigInt".to_string()),
            _ if items_block_items_list_root.is_some() => items_block_items_list_root,
            ValueType::Ref(Some(root)) => {
                // A pointer-niche Option is `SomeInstance(payload)`, not the
                // Option enum class, even when `tyref_to_value_type` names
                // a split-eligible instantiation. Prefer the payload class
                // the niche arm below already uses.
                //
                // A string/list niche has no instance ClassDef
                // (`option_niche_payload_class_root` is `None`); keep the
                // split `Option<String>` / `Option<Vec<_>>` spelling so
                // `project_struct_field_type` unions the payload with
                // `s_None` (`Bookkeeper.project_struct_field_type` Option
                // arm, `model.py` `noneify`). Dropping the cast left a
                // residual host call as a classdef-less instance, and
                // `if let Some(s)` then could not return a `SomeString`.
                if self.tyref_is_niche_option_ptr(dest_class_ty) {
                    tyref_option_gc_mut_ref_cell_root(
                        dest_class_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .or_else(|| self.option_niche_payload_class_root(dest_class_ty))
                    .or_else(|| {
                        self.option_niche_null_cast(dest_class_ty)
                            .is_some()
                            .then(|| root.clone())
                    })
                } else if crate::front::result_exc::tyref_lowers_as_result_exc(
                    &call.dest.ty,
                    self.llbc,
                    self.static_addrs.error_carrier,
                ) || crate::front::result_exc::tyref_lowers_as_result_exc(
                    dest_class_ty,
                    self.llbc,
                    self.static_addrs.error_carrier,
                ) {
                    // `result_exc` erases Result-of-carrier to `T` plus
                    // exception links. A recast here would be the last op,
                    // and checkgraph refuses that result on the exception
                    // link (`simplify.py`).
                    None
                } else {
                    Some(root.clone())
                }
            }
            ValueType::Ref(None) => tyref_node(dest_class_ty, self.llbc)
                .and_then(|n| strip_ty_wrappers(n, self.llbc))
                .and_then(|n| raw_ptr_pointee_class_root_with(n, self.llbc, self.tombstoned_leaves))
                // A `*mut` of a non-GC `GcArray` ITEM (`rordereddict.py`
                // `DICTENTRY` / `lltype.py` `Struct` inlined in `GcArray`)
                // stays SomePtr (`llannotation.py` `lltype_to_annotation`).
                // Recasting onto that ITEM intern's SomeInstance beside
                // dest's SomePtr (`mergeinputargs` Instance ∪ Ptr on
                // `RDict::entry_at` after `ptr::add` / `entry_ptr`).
                // GCREF erasure still recasts (`llmemory.py` `GCREF`).
                .filter(|root| {
                    !self.struct_fields.is_some_and(|reg| {
                        crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(
                            reg, root,
                        )
                    })
                })
                // `Option<&mut RegisteredStruct>` is a nullable pointer
                // niche, not a boxed Option object. RPython represents it as
                // `SomeInstance(Struct, can_be_None=True)`: narrow to the
                // payload class directly so a generated gateway wrapper's
                // successful match arm can dispatch `self.method()`.
                // A GC `&mut T` payload is the MutRef cell, not `T`.
                // A remaining-pointer payload is `InteriorPtrRepr`
                // (`rptr.py` `InteriorPtrRepr.__init__`).
                .or_else(|| {
                    tyref_option_gc_mut_ref_cell_root(
                        dest_class_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .or_else(|| self.option_niche_payload_class_root(dest_class_ty))
                })
                // A `dont_look_inside` residual returning `Option<*mut T>`
                // whose dest type is the `Option<…>` ADT, not a bare raw
                // pointer, misses `raw_ptr_pointee_class_root`. Narrow it
                // to the per-instantiation `Option` enum root a constructed
                // `Some(..)`/`None` of the same instantiation mints, so the
                // caller's `if let Some(x) = ..` (`Discriminant` →
                // `__discriminant` read, then the Some-arm `__pos_0`
                // payload) resolves against the Option classdef.
                .or_else(|| self.option_residual_narrow_root(dest_class_ty))
                // A tuple/array returned across a call boundary has the same
                // synthetic positional layout as one built in the caller,
                // but `tyref_to_value_type` still classifies those
                // non-scalars as `Ref(None)`.  Recover the exact shaped owner
                // here so the caller's `.N` reads see the TupleRepr fields
                // registered from the callee's aggregate construction.
                .or_else(|| tyref_positional_aggregate_root(&call.dest.ty, self.llbc))
                // A by-value `RBigInt` (and `&RBigInt`) return is the instance
                // `annotationoftype` builds via `getuniqueclassdef`. The
                // register kind is still `Ref(None)`, so
                // `valuetype_to_someshell` would mint
                // `SomeInstance(classdef=None)` and
                // `SomeInstance.getattr("_digits")` (`unaryop.py`) cannot
                // see the field. Narrow with the same cast a raw-pointer
                // pointee uses above. `RBigInt::clone` in `live_rbigint` is
                // the producer that feeds `RBigIntGcRoot::new`.
                .or_else(|| self.rbigint_result_class_root(&call.dest.ty))
                .or_else(|| {
                    let root =
                        tyref_class_root_with(&call.dest.ty, self.llbc, self.tombstoned_leaves)?;
                    root.rsplit("::")
                        .next()
                        .is_some_and(|leaf| {
                            matches!(
                                leaf,
                                "ClassDictStrategy"
                                    | "SysState"
                                    | "TypedItemsBlock"
                                    | "ModuleDictStrategy"
                            )
                        })
                        .then_some(root)
                })
                // Residual `Vec::from_raw_parts` (`rffi.mallocfn` /
                // `rstr.mallocstr`) dest is `Vec<u8>`: `tyref_to_value_type`
                // paints `Ref(None)` and `valuetype_to_someshell` seeds a
                // classdef-less instance, so setattr `__pos_0` of
                // `Result<Vec<u8>, MemoryError>::Ok` dies (`rlist.py`).
                // Intern the list spelling `derive_subject_inputcells`
                // already uses for a `Vec<T>` param
                // (`is_list_container_spelling`). One-word-item `Vec` is
                // Int-banked (`RustVecRepr`) and never reaches this arm.
                // Slice `from_raw_parts` dests stay the pointer identity
                // (`ann_direct_ptradd`).
                .or_else(|| {
                    [&call.dest.ty, dest_class_ty].into_iter().find_map(|ty| {
                        let spelling = tyref_to_ast_string(ty, self.llbc);
                        let stripped = spelling
                            .trim()
                            .trim_start_matches('&')
                            .trim_start_matches("mut ")
                            .trim_start_matches("*const ")
                            .trim_start_matches("*mut ")
                            .trim();
                        (majit_ir::descr::is_list_container_spelling(&spelling)
                            && (stripped.starts_with("Vec<") || stripped.starts_with("VecDeque<")))
                        .then_some(spelling)
                    })
                }),
            _ => None,
        };
        // Fieldless enums are ints. Same gate as `instance_narrow_for_type`:
        // the bookkeeper pre-mints variant classdefs for inheritance
        // numbering; that classdef is not the value (`rclass.py`
        // `cast_instance` requires a pointer).
        // `callee_returns_gc_block` is the collapsed header (`l.items`):
        // skip a class cast of the block itself. The items-base list
        // spelling is the ARRAY identity of that header, and wraptuple's
        // `*base` / `*base.add(1)` reads need it (`getitem` of
        // `GcArray(OBJECTPTR)`). Keep that narrow when it fired.
        let result_narrow_root = if callee_returns_gc_block && !has_items_block_list_root {
            None
        } else {
            result_narrow_root
                .filter(|_| tyref_fieldless_enum_pointee(dest_class_ty, self.llbc).is_none())
        };
        // The Call dest is already `SomeInstance(root)` when `result_ty`
        // names that root, except `ptr::null_mut` / `null`:
        // `ptr_null_constant` is classdef-less regardless of `result_ty`
        // (`lltype.nullptr(T)` still needs the `NoneRepr`→`InstanceRepr`
        // convert `rnone.py` does). Recast that null onto the pointee;
        // skip only producers whose dest is already interned. Keep
        // `result_narrow_root` for the ARRAY layout stamp
        // (`do_fixed_newlist` `op.result.concretetype.TO`) and for an
        // array-item recast whose getarrayitem dest is still GCREF.
        //
        // Residual `w_module_dict_get_strategy` is
        // `*mut ModuleDictStrategy` (`dictmultiobject.py`
        // `W_ModuleDictObject.get_strategy`). `tyref_to_value_type`
        // paints `Ref(Some(root))`, but `valuetype_to_someshell(Ref)`
        // still seeds a classdef-less instance, so getattr
        // `getitem_str` / `getdictvalue_no_unwrapping` / `length`
        // dies (`celldict.py`). Intern that Call dest. Identity CAST
        // of `*mut PyObject` stays omitted (`rclass.py`
        // `getinstancerepr`). A residual `Vec<T>` dest is the same
        // classdef-less hole: intern the list spelling even when the
        // declared pointee already names it
        // (`__cast_instance_intrinsic` list arm).
        let mut recast_result_root = match (&result_ty, result_narrow_root.as_ref()) {
            (ValueType::Ref(Some(declared)), Some(narrowed))
                if declared == narrowed
                    && narrowed.rsplit("::").next() != Some("ModuleDictStrategy")
                    && !majit_ir::descr::is_list_container_spelling(narrowed)
                    // `valuetype_to_someshell(Ref)` is classdef-less, and a
                    // looked-into getter of a `RefCell<Vec<_>>` field can
                    // return `SomeRustVec`. Identity recast intern's the
                    // cell class so `RefCell::borrow` FieldRead of `value`
                    // (`std_identity.rs`) resolves. Same helper as the
                    // value / attr / Input paint.
                    && tyref_std_cell_class_root(
                        dest_class_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.struct_fields,
                    )
                    .is_none() =>
            {
                let producer_is_untyped_null = match &call.func {
                    CallFunc::Regular(reg) => regular_call_name_path(reg, self.llbc)
                        .as_deref()
                        .is_some_and(is_core_ptr_null_fun_path),
                    _ => false,
                };
                if producer_is_untyped_null {
                    Some(narrowed.clone())
                } else {
                    None
                }
            }
            (_, other) => other.cloned(),
        };
        if string_return_is_ll_str {
            recast_result_root = None;
        }
        // Set when the call is `SomePtr.call` (`lltype.py`): its result is
        // the low-level `FUNC.RESULT`.
        let mut lowlevel_call_result = false;

        // Resolve arguments before deciding the call shape so receiver
        // resolution and `dyn` operand handling share the same path.
        // `arg_locals` / `arg_operands` were captured above for the
        // `as_ref` dest stamp.
        let mut args: Vec<Variable> = Vec::with_capacity(call.args.len());
        // STR/list views converted to `(data, len)` for this call
        // (`emit_str_to_window` / `emit_list_view_to_window`). Keepalive
        // after the last use of that raw `char *` (`keepalive_until_here`).
        let mut converted_window_owners: Vec<Variable> = Vec::new();
        let call_bindings = self.binding_key_of_call_args(&call.func, &arg_locals)?;
        let shared_gc_field_address_callee =
            self.refuse_residual_interior_scalar_ptr(mir_bb, &call.func, &arg_locals)?;
        // Every argument's place type, captured before the operands are
        // consumed. A residual `fn f<T>(x: &T)` keeps `T` as a `TypeVar`
        // on the declaration (`monomorphize:false`); the place type is the
        // type the call actually passes.
        let call_arg_tys: Vec<Option<TyRef>> = call
            .args
            .iter()
            .map(|op| operand_tyref(op).map(clone_tyref))
            .collect();
        // First argument's MIR-declared type, captured before the
        // operands are consumed — `reflexive_into_alias` compares it
        // against the destination type.
        let first_arg_ty: Option<TyRef> = call.args.first().and_then(|op| match op {
            Operand::Copy(p) | Operand::Move(p) => Some(clone_tyref(&p.ty)),
            Operand::Const(_) => None,
        });
        // Look-inside dest is `binding(getreturnvar())` (`recursivecall`)
        // for every CallKind that names a lowerable graph
        // (`FunctionsPBCRepr.call` / `getrresult`). No graph is residual
        // (`find_all_graphs`). A declared return with no reference or
        // pointer is `One` by type and skips callee lowering.
        let look_inside_fds = self.look_inside_call_fun_decls(&call.func, first_arg_ty.as_ref());
        // Callee formals, captured before `call.func` moves into the
        // call-shape match. A resolved trait call has the selected impl's
        // FunDecl here; an unresolved multi-target or function-pointer call
        // has no single formal list and keeps the place-type ABI.
        let call_formals: Vec<TyRef> = if look_inside_fds.len() == 1 {
            look_inside_fds[0].signature.inputs.clone()
        } else {
            match &call.func {
                CallFunc::Regular(RegularCall {
                    kind: CallKind::Fun(FunId::Regular { id }),
                    ..
                }) => self
                    .llbc
                    .fn_by_id(*id)
                    .map(|fd| fd.signature.inputs.clone())
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        // `FunctionDesc.cachedgraph` specialize key: a Trait call's type
        // args live on the impl (`trait_impl_method`), not the empty
        // Call.generics the fixture (and Charon) often leaves behind.
        let specialize_generics = match &call.func {
            CallFunc::Regular(reg) => match &reg.kind {
                CallKind::Trait(v) => {
                    crate::front::clause_spec::trait_impl_method(v, None, self.llbc)
                        .map(|(_, impl_g)| merge_impl_and_method_generics(&impl_g, &reg.generics))
                        .or_else(|| Some((*reg.generics).clone()))
                }
                _ => Some((*reg.generics).clone()),
            },
            _ => None,
        };
        let need_callee_graph =
            !call_bindings.is_all_one() || !tyref_return_is_one_by_type(&call.dest.ty, self.llbc);
        let callee_return_binding = if !look_inside_fds.is_empty() {
            if need_callee_graph {
                self.union_look_inside_return_bindings(
                    &look_inside_fds,
                    &call_bindings,
                    specialize_generics.as_ref(),
                )?
            } else {
                Some(crate::model::GraphReturnBinding::One)
            }
        } else if self.call_names_defining_crate_body(&call.func) {
            if need_callee_graph {
                self.defining_crate_return_binding(
                    &call.func,
                    &call_bindings,
                    specialize_generics.as_ref(),
                )?
            } else {
                Some(crate::model::GraphReturnBinding::One)
            }
        } else {
            None
        };
        // One graph decision (`find_all_graphs` / `callparse`): BindingKey
        // graph vs residual. Address preservation and the Call postfix
        // follow this key; dest rewrite still reads `callee_return_binding`.
        let spec_bindings = self.binding_graph_key_of_call(
            &call.func,
            &look_inside_fds,
            callee_return_binding.as_ref(),
            &call_bindings,
        );
        // Captured before `call.args` is consumed. A constant word
        // (`RBigInt::from(1)`) has no place type; its `ty` is what the
        // constructor residual below classifies.
        let const_arg_ty = call
            .args
            .first()
            .and_then(|op| const_operand_tyref(op, self.llbc));
        // Captured before `call.args` is consumed: `slice::len` on
        // `Copy(*byte_view)` must see the mark `Rvalue::Len` already follows.
        // Second argument's MIR-declared type. Captured before the operands
        // are consumed so later classifiers (slice index, `FnDef` identity,
        // combinator env) can read it.
        let second_arg_ty: Option<TyRef> = call.args.get(1).and_then(|op| match op {
            Operand::Copy(p) | Operand::Move(p) => Some(clone_tyref(&p.ty)),
            Operand::Const(_) => None,
        });
        let first_arg_is_string_byte_view = call
            .args
            .first()
            .is_some_and(|op| self.operand_is_string_byte_view(op));
        let first_arg_is_list_view = call
            .args
            .first()
            .is_some_and(|op| self.operand_is_list_view(op));
        let second_arg_is_string_byte_view = call
            .args
            .get(1)
            .is_some_and(|op| self.operand_is_string_byte_view(op));
        // A constant word (`vb.int_eq(1)`) has no place type. Its declared
        // `ty` is what the int-comparison residual classifies, the same way
        // `RBigInt::from(1)` uses `const_arg_ty`.
        let second_const_arg_ty = call
            .args
            .get(1)
            .and_then(|op| const_operand_tyref(op, self.llbc));
        // Function-item identity of arg #1, captured before `call.args` is
        // consumed.  `Option::map(opt, named_fn)` passes a function item
        // (`bookkeeper.py` `immutablevalue`); `operand_fn_item_decoded` /
        // `operand_fn_item_call` accept a `FnDef` constant, a Const whose
        // type is a function item, or a Copy/Move of a `FnDef`-typed local.
        let second_arg_fn_item = match call.args.get(1) {
            Some(op) => match self.operand_fn_item_decoded(op)? {
                Some(DecodedConst::FnPath { segments, .. }) if !segments.is_empty() => {
                    Some(segments)
                }
                _ => None,
            },
            None => None,
        };
        let second_arg_fn_decl =
            operand_fn_item_call(self.llbc, call.args.get(1)).and_then(|reg| match reg.kind {
                CallKind::Fun(FunId::Regular { id }) => self.llbc.fn_by_id(id),
                _ => None,
            });
        // Third argument's MIR-declared type. Captured before the operands
        // are consumed so a 3-arg Regular call (`items_block_set_ref`,
        // `copy_nonoverlapping`) can classify that operand after `call.args`
        // is moved.
        let third_arg_ty: Option<TyRef> = call.args.get(2).and_then(|op| match op {
            Operand::Copy(p) | Operand::Move(p) => Some(clone_tyref(&p.ty)),
            Operand::Const(_) => None,
        });
        // A literal scalar index (`slice.get(1)`) has no Place type to retain
        // in `second_arg_ty`.  Charon still records the method's `I` type in
        // the regular-call generics, so classify the `get` before consuming
        // `call.func`.  This is the same two-source type test used for
        // `SliceIndex::index` below and keeps Range* implementations on the
        // separate getslice lowering.
        let (
            slice_get_index_is_scalar,
            slice_get_element,
            slice_get_packed_size,
            slice_first_element,
            slice_object_array_type_id,
        ) = match &call.func {
            CallFunc::Regular(reg) => {
                let scalar = self.is_slice_get_scalar_call(reg, second_arg_ty.as_ref());
                let is_get_mut = self.is_slice_get_mut_call(reg);
                let element = scalar
                    .then(|| self.slice_get_element(reg))
                    .flatten()
                    .filter(|(_, array_type_id)| {
                        crate::front::slice_get::slice_get_element_may_record(
                            is_get_mut,
                            array_type_id.as_ref(),
                        )
                    });
                // Packed Copy C-repr `T` (`CodeUnit`): `get` returns
                // `Option<&T>`, so the Some payload is the element
                // ADDRESS. `first`/`last` still `ArrayRead` a value
                // and stay off this proof. `get_mut` stays residual.
                let packed = (scalar && !is_get_mut && element.is_none())
                    .then(|| self.slice_get_packed_element(reg))
                    .flatten();
                // `first` / `last` share `get`'s `T` generic; the same
                // ARRAY identity / thin-pointer proof feeds their
                // `ArrayRead`. RangeFrom `get(start..)` uses that
                // identity to stamp the getslice marker, so the walk
                // also runs for `<[T]>::get`.
                let first_element = (self.is_slice_first_or_last_call(reg)
                    || self.is_slice_get_call(reg))
                .then(|| self.slice_get_element(reg))
                .flatten();
                // `arraylen_gc` only for an object-pointer receiver. The
                // element-read identity above is a different value: a
                // `[u8]` slice is length-prefixed and still not the GC
                // array object `bh_arraylen_gc` reads.
                let object_array_type_id = self.slice_object_array_type_id(reg);
                (scalar, element, packed, first_element, object_array_type_id)
            }
            _ => (false, None, None, None, None),
        };
        // A void ZST stays in `Call.args`. The callee's `Input` still
        // lists that parameter, and the annotator counts it. The
        // codewriter drops it later, on both sides, where `FUNC.ARGS`
        // has already filtered `Void`. Dropping it here makes
        // `Arg<T>::get` lose `args[0]` and a `dont_look_inside` host
        // see one argument fewer than its signature.
        // A pair slice argument is its pointer here; its length joins the
        // argument list only in the call built for it below.
        // `call.args` is moved just below. An explicit `drop(move local)`
        // still needs that place so it can run the same drop as a
        // `TermKind::Drop` of it.
        let moved_local_arg = match call.args.first() {
            Some(Operand::Move(place)) if matches!(place.kind, PlaceKind::Local(_)) => {
                Some(place.clone())
            }
            _ => None,
        };
        // A monomorphic `&[T]` / `&[u8]` / fat `&dyn Trait` FunDecl takes
        // the two-word ABI (`rtuple.py` `TupleRepr`; `rclass.py`
        // `ClassRepr.getvtable`). A generic translation subject is
        // substituted with the call's `generics.types` (`hash_of<Q>` with
        // `Q = [u8]` → `&[u8]`). Generic `core::slice::<Impl>::get` is
        // opaque (no unstructured body) and still spells `&[T]`: a leftover
        // F1 slice passes both words there (`pair_callee_decl` reads the
        // formal at the call's type arguments), and so does a u8 window
        // read by item; any other u8 window receiver is the data word. A trait-method receiver is the data word
        // even when the call-site operand is fat dyn: the vtable word
        // selects the function (`MethodsPBCRepr` / `indirect_call`).
        //
        // The window *return* ABI (`SLICE_LEN_SLOT` + CCHARP) is the
        // instantiated dest, not the FunDecl output. An Opaque generic
        // `from_raw_parts_mut` still spells `&mut [T]`; `pair_item_kind_of_node`
        // maps a TypeVar item to Ref, so `pair_or_window_fun_inputs` would
        // mark that output as a pair. `ensure_window_ccharp` then stored
        // CCHARP into `Tuple<[u8],…>::__pos_0`, whose field getkind is ref.
        let dest_is_fat_dyn = tyref_is_fat_dyn(&call.dest.ty, self.llbc);
        let dest_is_leftover_f1 = tyref_is_leftover_f1_slice_value(&call.dest.ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(&call.dest.ty, self.llbc)
            || tyref_result_ok_is_leftover_f1(
                &call.dest.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            );
        let call_has_f1_pair = dest_is_leftover_f1
            || call_arg_tys
                .iter()
                .flatten()
                .any(|ty| self.is_f1_slice_or_option(ty));
        let callee_decl = match &call.func {
            CallFunc::Regular(reg) => regular_call_fun_decl_id(&reg.kind)
                .and_then(|id| self.llbc.fn_by_id(id))
                .map(|fd| (fd, &reg.generics)),
            _ => None,
        };
        let (pair_input_is_pair_or_window, callee_output_is_pair): (Vec<bool>, bool) = callee_decl
            .map(|(fd, generics)| {
                let (inputs, output) = self.pair_or_window_fun_inputs(fd, generics);
                let output_is_pair = if dest_is_fat_dyn || dest_is_leftover_f1 {
                    output
                } else {
                    tyref_is_u8_window(&call.dest.ty, self.llbc)
                };
                (
                    inputs,
                    output_is_pair
                        && fd.is_global_initializer().is_none()
                        && !fundecl_is_promoted_const(fd),
                )
            })
            .unwrap_or_default();
        let ret_len_callee = callee_decl
            .map(|(fd, _)| fd)
            .filter(|_| callee_output_is_pair);
        let callee_output_is_fat_dyn = callee_output_is_pair && dest_is_fat_dyn;
        // Leftover F1 `{data, len}` is not a CCHARP window
        // (`callparse.py` `getrresult` from the callee signature).
        let callee_output_is_f1_pair = callee_output_is_pair && dest_is_leftover_f1;
        let tagged_option_inputs: Vec<bool> = match &call.func {
            CallFunc::Regular(reg) => regular_call_fun_decl_id(&reg.kind)
                .and_then(|id| self.llbc.fn_by_id(id))
                .map(|fd| self.tagged_raw_option_fun_inputs(fd, &reg.generics))
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let mut pair_lens: Vec<(usize, Variable)> = Vec::new();
        let mut tagged_discs: Vec<(usize, Variable)> = Vec::new();
        let from_bytes_identity = match &call.func {
            CallFunc::Regular(reg) => self.is_wtf8_from_bytes_identity(reg, &call.dest.ty),
            _ => false,
        };
        // Len / index / to_vec / a list-view dest keep the list
        // (`rlist.py` `ll_length` / `ll_getitem_nonneg` / `ll_copy`).
        let keep_list_view_arg = match &call.func {
            CallFunc::Regular(reg) => {
                self.is_slice_len(reg)
                    || self.is_slice_is_empty(reg)
                    || self.is_slice_scalar_index_call(reg, second_arg_ty.as_ref())
                    || regular_call_is_slice_to_vec(reg, self.llbc)
                    || self.list_view_locals.contains(&dest_local)
            }
            _ => false,
        };
        // Opaque `core::slice::<Impl>::len` / `is_empty` consume the
        // in-frame length word (`rffi.get_nonmovingbuffer`), and so does the
        // bound of an item read (`first` / `last` / a scalar `get`).
        let consumes_length_word = match &call.func {
            CallFunc::Regular(reg) => {
                self.is_slice_len(reg)
                    || self.is_slice_is_empty(reg)
                    || self.is_slice_item_option_call(reg, second_arg_ty.as_ref())
            }
            _ => false,
        };
        let host_dict = match &call.func {
            CallFunc::Regular(reg) => is_rdict_host_rewritten_call(reg, self.llbc),
            _ => false,
        };
        let host_dict_name = match &call.func {
            CallFunc::Regular(reg) if host_dict => {
                regular_call_name_path(reg, self.llbc).unwrap_or_else(|| "RDict".to_string())
            }
            _ => String::new(),
        };
        // `<[u8]>::to_vec` of a STR view copies the STR itself
        // (`ll_str2uintlist`), so its receiver stays the one-word STR.
        let call_is_slice_to_vec = matches!(
            &call.func,
            CallFunc::Regular(reg) if regular_call_is_slice_to_vec(reg, self.llbc)
        );
        if let CallFunc::Regular(reg) = &call.func
            && let Some(negate) = self.u8_window_eq_call(reg, &call.args)
        {
            self.lower_u8_window_eq(mir_bb, &call.args, negate, dest_local)?;
            let bb_id = self.emit_bb(mir_bb);
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        // A resolved trait call has no FunDecl id in its kind; its one
        // candidate declares the formals.
        let trait_inputs_are_pairs: Vec<bool> = match (&call.func, look_inside_fds.as_slice()) {
            (CallFunc::Regular(reg), [fd]) if matches!(reg.kind, CallKind::Trait(_)) => {
                let generics = specialize_generics.as_ref().unwrap_or(&reg.generics);
                self.pair_or_window_fun_inputs(fd, generics).0
            }
            _ => Vec::new(),
        };
        for (mir_i, op) in call.args.into_iter().enumerate() {
            let index = mir_i;
            let ref_to_window = operand_tyref(&op)
                .is_some_and(|ty| tyref_is_shared_ref_to_u8_window(ty, self.llbc));
            let decl_wants_pair = pair_input_is_pair_or_window
                .get(mir_i)
                .copied()
                .unwrap_or(false)
                || (ref_to_window && trait_inputs_are_pairs.get(mir_i).copied().unwrap_or(false));
            let decl_wants_tagged = tagged_option_inputs.get(mir_i).copied().unwrap_or(false);
            // A one-word `&mut [u8]` formal is the list header. Pair-consuming
            // calls (`as_mut_ptr` / `copy_from_slice`) take `lower_pair_call`
            // before this loop.
            if !decl_wants_pair && let Some(local) = self.mut_u8_pair_operand_local(&op) {
                args.push(self.one_word_of_mut_u8_pair(mir_bb, local)?);
                continue;
            }
            if ref_to_window
                && !decl_wants_pair
                && self.operand_is_pair_shadowed_nested_slice_ref(&op)
            {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: &&[T] one-word dest of a pair-shadowed &&[T] local"
                )));
            }
            if let Some((ptr, len)) = self.pair_or_window_operand(mir_bb, &op)? {
                if host_dict && index != 0 {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: window argument of {host_dict_name}"
                    )));
                }
                let src_is_window =
                    operand_tyref(&op).is_some_and(|ty| tyref_is_u8_window(ty, self.llbc));
                // `callparse.py` `getrinputs` converts every argument to
                // the callee's own Repr. The length travels with the
                // pointer unless this front lowers the callee from the
                // data word, so `pair_callee_decl` refuses a callee that
                // declares no pair here: a generic `&[T]` is one word
                // for every `T`. A callee with a body (`Option::map`) takes
                // the data word of such a slice, and the policy does not
                // look inside this caller.
                let lowered_from_data_word = matches!(
                    &call.func,
                    CallFunc::Regular(reg)
                        if self.f1_callee_lowers_from_data_word(reg, operand_tyref(&op))
                );
                let body_takes_data_word = !decl_wants_pair
                    && !lowered_from_data_word
                    && !src_is_window
                    && !consumes_length_word
                    && callee_decl.is_some_and(|(fd, _)| {
                        crate::front::clause_spec::decl_has_unstructured_body(fd)
                            || self.takes_the_generic_body(fd)
                    });
                if body_takes_data_word {
                    self.note_address_pair_without_repr();
                }
                if decl_wants_pair
                    || consumes_length_word
                    || !(src_is_window || lowered_from_data_word || body_takes_data_word)
                {
                    pair_lens.push((index, len));
                }
                let ptr = if src_is_window {
                    self.ensure_window_ccharp(mir_bb, ptr)
                } else {
                    ptr
                };
                args.push(ptr);
                continue;
            }
            // Fat dyn is a pair only when this FunDecl formal is a
            // registered fat dyn. A trait-method receiver (Dynamic /
            // thin `&self` impl) is the data word (`ClassRepr.getvtable`;
            // `MethodsPBCRepr`). An unregistered formal stays one word.
            if decl_wants_pair
                && operand_tyref(&op).is_some_and(|ty| tyref_is_fat_dyn(ty, self.llbc))
                && let Some((ptr, len)) = self.pair_value_operand(mir_bb, &op)?
            {
                pair_lens.push((index, len));
                args.push(ptr);
                continue;
            }
            if !host_dict
                && decl_wants_pair
                && self.operand_is_string_byte_view(&op)
                && !call_is_slice_to_vec
                && !from_bytes_identity
                && !tyref_is_u8_window(&call.dest.ty, self.llbc)
                && !tyref_is_string_value(&call.dest.ty, self.llbc)
            {
                let var = self.resolve_operand(mir_bb, op.clone())?;
                converted_window_owners.push(var.clone());
                let (ptr, len) = self.owner_to_window(mir_bb, var, operand_tyref(&op))?;
                pair_lens.push((index, len));
                args.push(self.ensure_window_ccharp(mir_bb, ptr));
                continue;
            }
            if !host_dict
                && decl_wants_pair
                && self.operand_is_list_view(&op)
                && !keep_list_view_arg
            {
                let var = self.resolve_operand(mir_bb, op)?;
                converted_window_owners.push(var.clone());
                let (ptr, len) = self.emit_list_view_to_window(mir_bb, var)?;
                pair_lens.push((index, len));
                args.push(self.ensure_window_ccharp(mir_bb, ptr));
                continue;
            }
            if decl_wants_tagged {
                let operand = self.resolve_operand(mir_bb, op)?;
                let bb = self.emit_bb(mir_bb);
                let disc = emit_niche_some_tag(&mut self.graph, bb, operand.clone(), None, &None);
                tagged_discs.push((mir_i, disc));
                args.push(operand);
                continue;
            }
            // Look-inside BindingKey args are `bindinputargs` words
            // (`InteriorPtrRepr` parent / ScalarAddress address). Escape
            // deref (`scalar_address_escape_value`) is residual only.
            if !spec_bindings.is_all_one()
                && let Some(local) = operand_local(Some(&op))
                && !matches!(
                    self.param_binding_of_local(local)?,
                    crate::front::repr_binding::ParamBinding::One
                )
            {
                args.push(self.defined_local(mir_bb, local)?);
                continue;
            }
            if !decl_wants_pair && self.operand_is_pair_shadowed_nested_slice_ref(&op) {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: &&[T] one-word dest of a pair-shadowed &&[T] local"
                )));
            }
            if ref_to_window && decl_wants_pair {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: &&[u8] argument {index} without a length word"
                )));
            }
            let var = self.resolve_operand(mir_bb, op)?;
            if let Some(ty) = call_arg_tys.get(index).and_then(|ty| ty.as_ref())
                && self.shared_interior_borrow_is_value_copy(&var, ty)
            {
                // Look-inside already passed `defined_local`
                // (`LowLevelAnnotatorPolicy.lowlevelspecialize`).
                // A residual function has no body to specialize.
                // `typeOf` rejects a bare interior pointer, and
                // `ann_cast_ptr_to_adr` rejects `SomeInteriorPtr`.
                let callee = match &call.func {
                    CallFunc::Regular(reg) => regular_call_name_path(reg, self.llbc)
                        .unwrap_or_else(|| "<regular>".to_string()),
                    _ => "<non-regular>".to_string(),
                };
                return Err(LowerError::Unsupported(format!(
                    "graph {} cannot pass a shared interior word to residual callee {callee} arg {index}",
                    self.graph.name
                )));
            }
            args.push(var);
        }
        // A pair-slice Index argument forks the emit cursor
        // (`fork_in_bounds`); later ops and the close belong on that tail.
        bb_id = self.emit_bb(mir_bb);
        // Rust inserts an implicit `Deref<Target = str>` when a rust-heap
        // `String` actual is passed to an `&str` formal. In the RPython
        // value model that is the same conversion explicit `as_str` /
        // `deref` uses: `Repr.rtype_str` copies the `{cap, ptr, len}` header
        // into StringRepr. This is the call-boundary counterpart of
        // `HighLevelOp.convertvar`: decide from the declared formal and
        // whether the SSA value already has StringRepr, without a callee-name
        // or source-container special case.
        for (index, formal) in call_formals.iter().enumerate() {
            // Only a str formal accepts String's implicit deref. Other
            // StringRepr formals (such as &Wtf8) already receive an rstr
            // word, even when FrameState.copy has renamed the producer.
            // HighLevelOp.convertvar keeps that word when the reprs agree.
            if tyref_strips_to_str(formal, self.llbc)
                && let Some(actual) = args.get(index)
                && self.var_is_str_repr(actual)
                && !self.var_producer_has_str_value_type(actual)
            {
                let result = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                stamp_as_rstr_str(&result);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(result.clone()),
                    kind: OpKind::UnaryOp {
                        op: "str".to_string(),
                        operand: actual.clone(),
                        result_ty: ValueType::Str,
                    },
                });
                args[index] = result;
            }
        }
        // A mutable object-Vec view stays the header word inside its caller:
        // slice operations and write-through helpers use that identity. At a
        // declared object-slice formal, however, it is the destination list
        // repr. This is the call-edge `convertvar` performed by
        // `pairtype(AbstractBaseListRepr, AbstractBaseListRepr).convert_from_to`:
        // the pointer is unchanged, while annotation of the value passed to
        // `FunctionDesc.pycall` is `SomeList`, never `SomeRustVec`.
        for (index, formal) in call_formals.iter().enumerate() {
            let Some(list_root) = object_pointer_slice_list_root(formal, self.llbc) else {
                continue;
            };
            let Some(actual) = args.get(index) else {
                continue;
            };
            if !self.var_is_object_vec_header(actual) {
                continue;
            }
            let converted = self.narrow_value_to_instance_root(
                bb_id,
                crate::model::LinkArg::Value(actual.clone()),
                &list_root,
            );
            args[index] = converted
                .as_variable()
                .expect("cast_instance of a Variable stays a Variable")
                .clone();
        }
        // A whole-`Vec` view is the item address (`Vec::deref` with no
        // length slot). `iter` already walks the header
        // (`vec_header_of_whole_slice_view`); a one-word slice formal is
        // the same list (`AbstractBaseListRepr`). Passing the address
        // annotates the parameter as Integer and `next` cannot
        // `getanyitem` it.
        for (index, formal) in call_formals.iter().enumerate() {
            if pair_lens.iter().any(|(i, _)| *i == index) {
                continue;
            }
            if object_pointer_slice_list_root(formal, self.llbc).is_some()
                || slice_ty_item_is_object_pointer(formal, self.llbc)
            {
                continue;
            }
            if tyref_is_u8_window(formal, self.llbc)
                || tyref_is_shared_ref_to_u8_window(formal, self.llbc)
            {
                continue;
            }
            if !tyref_is_fat_slice(formal, self.llbc) {
                continue;
            }
            let Some(local) = arg_locals.get(index).copied().flatten() else {
                continue;
            };
            let Some(header) = self.vec_header_of_whole_slice_view(bb_id, local) else {
                continue;
            };
            args[index] = header;
        }
        // `pairtype(Repr, GCRefRepr).convert_from_to` (`rgcref.py`):
        // a residual GCREF formal (`llmemory.GCREF`) recasts at the
        // call edge (`cast_instance_to_gcref` /
        // `lltype.py` `ann_cast_opaque_ptr`). The formal list is the
        // FunDecl signature (`call_formals`); a stored fn-ptr /
        // harvested field family has none and keeps the source
        // annotation until `FunctionReprBase.call` (`rpbc.py`). A
        // GCREF-typed place can still intern as a classed GC pointer,
        // so the recast keys off the formal, not the actual's place
        // type. `HighLevelOp.convertvar` (`rtyper.py`) / `rmodel.py`
        // returns the variable unchanged when from-repr equals
        // to-repr: an actual interned as `llmemory.GCREF`
        // (`src_word_is_gcref` on the intern, not the declared
        // spelling) gets no op.
        for (index, formal) in call_formals.iter().enumerate() {
            if !tyref_is_gcref_spelling(formal, self.llbc) {
                continue;
            }
            let Some(actual) = args.get(index).cloned() else {
                continue;
            };
            if self.src_word_is_gcref(None, &actual) {
                continue;
            }
            let (kind, res) = self.recast_instance_to_gcref(&actual);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind,
            });
            args[index] = res;
        }
        let resolved_call_args = args.clone();
        // Unit dest + unique `&mut` IntegerRepr argument: callee returns
        // that word (`rint.py` `IntegerRepr`); every caller rebinds.
        // Operand type may stay `&mut H` (`TypeVar`); the look-inside
        // FunDecl is the specialized hasher (`ll_hash_int`).
        let inout_hasher_index = if pair_lens.is_empty()
            && tagged_discs.is_empty()
            && is_unit_type(&call.dest.ty, self.llbc)
        {
            unique_mut_integer_newtype_arg_index(self.llbc, &call_arg_tys)
                .or_else(|| {
                    unique_mut_integer_newtype_arg_index_from_inputs(self.llbc, &call_formals)
                })
                .or_else(|| {
                    (look_inside_fds.len() == 1).then_some(()).and_then(|_| {
                        let fd = look_inside_fds[0];
                        fd.unstructured_locals().and_then(|locals| {
                            mut_integer_newtype_inout_local(self.llbc, fd, &locals)
                                .and_then(|local| local.checked_sub(1))
                        })
                    })
                })
        } else {
            None
        };
        self.pass_by_value_multiword_as_addr(mir_bb, &call.func, &mut args);
        let gc_mut_ref_sig = self.gc_mut_ref_signature(&call.func, &call_arg_tys);
        // Captured before `call.func` moves into the call-shape match.
        // BindingKey ScalarAddress / FieldInterior args already pass
        // `defined_local` (`bindinputargs`). Residual cell spills stay
        // (`raw_scalar_borrow_spills`).
        let spliced_arg_positions = spliced_param_positions(arg_locals.len(), &pair_lens);
        let mut raw_scalar_spills = Vec::new();
        // An all-One specialization keeps every residual cell spill.
        // Otherwise a local actual keeps its spill only as `One`; a
        // ScalarAddress / FieldInterior actual already supplies storage
        // (`rewrite_look_inside_binding_args`).
        for spill in self.raw_scalar_borrow_spills(&call.func, &call_arg_tys, &arg_locals) {
            let keep = if spec_bindings.is_all_one() {
                true
            } else if let Some(local) = arg_locals.get(spill.index).copied().flatten() {
                matches!(
                    self.param_binding_of_local(local)?,
                    crate::front::repr_binding::ParamBinding::One
                )
            } else {
                true
            };
            if keep {
                raw_scalar_spills.push(spill);
            }
        }
        let class = call.func.classify();
        // A STR view is one word, so `pair_lens` is empty. Rewrite to
        // `same_as` after Result-scope / combinator capture so identity
        // shares that tail; a true W3 window copies with `charpsize2str`.
        let from_bytes_one_word = from_bytes_identity && args.len() == 1 && pair_lens.is_empty();
        let from_bytes_window_len = if from_bytes_identity {
            pair_lens
                .iter()
                .find(|(index, _)| *index == 0)
                .map(|(_, len)| len.clone())
        } else {
            None
        };
        let window_recv_len = pair_lens
            .iter()
            .find(|(index, _)| *index == 0)
            .map(|(_, len)| len.clone());
        // `first` / `last` / `get` of a leftover F1 receiver or of a byte
        // window is `(data, len, ..)`. Their recorded diamonds bound by that
        // length.
        let f1_recv_words = usize::from(
            window_recv_len.is_some()
                && first_arg_ty.as_ref().is_some_and(|ty| {
                    tyref_is_leftover_f1_slice_value(ty, self.llbc)
                        || tyref_is_u8_window(ty, self.llbc)
                }),
        );
        // Their item is read at the descr of `T` (`rffi.py` `CArrayPtr`).
        // Only a scalar is read: the referent of a cell or an atomic stays a
        // place, so its call stays residual and returns the item address.
        let f1_raw_item = first_arg_ty
            .as_ref()
            .filter(|_| f1_recv_words == 1)
            .and_then(|ty| tyref_slice_elem(ty, self.llbc))
            .and_then(|elem| {
                primitive_scalar_cell_descr(
                    &TyRef::Other(elem.clone().into()),
                    self.llbc,
                    self.gc_struct_ids,
                )
            })
            .map(
                |(item_ty, itemsize, is_item_signed)| crate::model::RawWordDescr {
                    item_ty,
                    itemsize,
                    is_item_signed,
                },
            );
        // Full `name_path()` of a `CallKind::Fun` callee, captured for the
        // `Result<T, PyError>` scope decision at the `?`-diamond capture
        // site below: the built `CallTarget::Method` keeps only the leaf,
        // losing the module path the scope predicate keys on.  It is the
        // same string the callee-side gate sees (`fd.item_meta.name_path()`,
        // `lower_fun_decl_with_static_addrs`), so caller and callee agree on
        // whether a given callee is scoped.
        let mut callee_name_path: Option<String> = None;
        // `build_list_from_refs` / `build_tuple_from_refs` residual ABI is
        // the `(ptr, len)` pair (`build_list_from_refs_jit_abi`). The
        // graph's `&[PyObjectRef]` is the length-prefixed GcArray; expand
        // it the same way `Vec::extend_from_slice` splices `ll_extend`.
        if let CallFunc::Regular(reg) = &call.func
            && regular_call_name_path(reg, self.llbc)
                .as_deref()
                .is_some_and(path_is_build_refs_pair_abi)
            && pair_lens.is_empty()
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_object_pointer_slice(ty, self.llbc))
        {
            let (items, length) =
                self.expand_object_gcarray_header_to_items_len(mir_bb, args[0].clone());
            args = vec![items, length];
        }
        // `v.extend_from_slice(s)` on a pair-spliced `&[T]` is
        // `ll_extend` from the pair (`rlist.py ll_extend` /
        // `rrustvec.rs` `VecOp::ExtendFromSlice`). An object-pointer
        // `&[PyObjectRef]` is the length-prefixed GcArray word, not a
        // pair: that case is `vec_extend_gcarray_kind` below
        // (`rlist.py ll_extend` with `l2` the GcArray).
        let vec_extend_kind = match &call.func {
            CallFunc::Regular(reg)
                if regular_call_name_path(reg, self.llbc)
                    .as_deref()
                    .is_some_and(path_is_vec_extend_from_slice)
                    && matches!(pair_lens.as_slice(), [(1, _)]) =>
            {
                first_arg_ty
                    .as_ref()
                    .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
            }
            _ => None,
        };
        // `v.extend_from_slice(s)` of a one-word object slice is
        // `rlist.ll_extend` with `l2` the GcArray word.
        let vec_extend_gcarray_kind = match &call.func {
            CallFunc::Regular(reg)
                if pair_lens.is_empty()
                    && args.len() == 2
                    && regular_call_name_path(reg, self.llbc).as_deref()
                        == Some("alloc::vec::<Impl>::extend_from_slice")
                    && second_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_object_pointer_slice(ty, self.llbc)) =>
            {
                first_arg_ty
                    .as_ref()
                    .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                    .filter(|&kind| kind == majit_ir::rvec::VecItemKind::Ref)
            }
            _ => None,
        };
        // `v.extend(src)` when `src` is a concrete `Vec<T>` of the same
        // one-word item kind is `rlist.py` `ll_extend` /
        // `AbstractListRepr.rtype_method_extend`. Project `(items, length)`
        // with `pair_of_vec` and emit `ll_vec_extend_from_slice_*`. A Trait
        // `Extend::extend` and the FunDecl identity spelling
        // `vec::Vec::<impl Extend<Vec<v0,v1>,v0>>::extend` both match;
        // `regular_call_name_path` is `None` for Trait and the pair-slice
        // bridges key on `extend_from_slice`. An iterator `I` stays residual.
        let vec_extend_from_vec_kind = match &call.func {
            CallFunc::Regular(_)
                if pair_lens.is_empty()
                    && args.len() == 2
                    && matches!(class, CallClass::Direct | CallClass::Trait) =>
            {
                regular_call_vec_extend_same_item_kind(
                    &call.func,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    self.llbc,
                )
            }
            _ => None,
        };
        if let Some(kind) = vec_extend_from_vec_kind {
            let src = args[1].clone();
            let (items, len) = self.pair_of_vec(mir_bb, kind, src.clone());
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: rust_vec_helper_segments(
                            majit_ir::rvec::VecOp::ExtendFromSlice,
                            kind,
                        ),
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![args[0].clone(), items, len]),
                    result_ty: ValueType::Void,
                },
            });
            // std `Extend<Vec<T>>` consumes `src`. Items have no drop glue
            // (`ll_arraycopy` of raw words; GC refs stay untraced in the
            // buffer). The leftover obligation is the header and buffer.
            // `ll_vec_free_*` is only valid for a header this graph allocated
            // (`emit_rust_vec_drop_if_allocated`); a function input or call
            // result keeps its owner's Drop glue. A borrowed `&Vec` is not
            // consumed.
            if second_arg_ty
                .as_ref()
                .is_some_and(|ty| !tyref_ptr_pointee_is_vec(ty, self.llbc))
                && crate::front::mir::rust_vec_header_allocated_in_graph(&self.graph, &src)
            {
                crate::front::mir::emit_rust_vec_drop_if_allocated(
                    &mut self.graph,
                    bb_id,
                    &src,
                    kind,
                );
            }
            self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        // `<[T]>::to_vec` into a one-word `Vec<T>` header is `rlist.py`
        // `ll_copy`. Pair slices already take `lower_pair_call`. A Vec
        // header projects `(items, length)` into `ll_slice_to_vec_*`. A
        // one-word object GcArray calls the native slice-copy adapter;
        // its word denotes an array, not a CCHARP window.
        if let CallFunc::Regular(reg) = &call.func
            && args.len() == 1
            && regular_call_is_slice_to_vec(reg, self.llbc)
            && let Some(kind) = tyref_rust_vec_item_kind(&call.dest.ty, self.llbc)
        {
            let src = args[0].clone();
            let src_is_rust_vec = first_arg_ty
                .as_ref()
                .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                .is_some();
            if kind == majit_ir::rvec::VecItemKind::Ref
                && window_recv_len.is_none()
                && !src_is_rust_vec
            {
                // Preserve the native copy and its ownership contract;
                // `Transformer.handle_residual_call` supplies its fnaddr.
                let word = self.emit_path_call(
                    mir_bb,
                    "majit_rlib::lltypesystem::rffi::object_gcarray_to_raw_vec_header",
                    vec![src],
                    ValueType::Int,
                );
                let result = self.object_vec_header_of_word(mir_bb, word, &call.dest.ty);
                let bb_id = self.emit_bb(mir_bb);
                self.local_var[dest_local] = Some(LocalValue::One(result));
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
            let (items, len) = if let Some(len) = window_recv_len.clone() {
                (src, len)
            } else if src_is_rust_vec {
                self.pair_of_vec(mir_bb, kind, src)
            } else if kind == majit_ir::rvec::VecItemKind::Float
                && let Some(len) = self.array_view_logical_len_for_var(&src)
            {
                // A `[f64]` view is one word (`PAIR_SLICE_ITEM_KINDS` has no
                // Float) and its `ll_length` is recorded beside it. The word
                // of `FloatArray::as_slice` is the `ll_items` GcArray, so
                // `ll_arraycopy` starts at `itemoffsetof(items, 0)`; the word
                // of `Vec::deref` is already that address.
                let bb_id = self.emit_bb(mir_bb);
                let len = self.bind_array_view_len_in_block(bb_id, len);
                let items = if var_jitcode_kind_is_int(&src) {
                    src
                } else {
                    self.items_block_item_address(
                        mir_bb,
                        src,
                        &[
                            "majit_rlib",
                            "lltypesystem",
                            "rlist",
                            "TYPED_ITEMS_BLOCK_ITEMS_OFFSET",
                        ],
                    )
                };
                (items, len)
            } else {
                // Int/Float one-word leftover: a CCHARP window is
                // `rgc.nonmoving_raw_ptr_for_resizable_list` of a char
                // list, not `ll_items` of a word array.
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: to_vec: one-word rust-vec dest with a non-vec source"
                )));
            };
            let item = tyref_rust_vec_item_spelling(&call.dest.ty, self.llbc);
            let signed_word = matches!(item.as_deref(), Some("isize" | "i64"));
            let result = self.emit_path_call(
                mir_bb,
                majit_ir::rvec::slice_to_vec_helper_path(kind, signed_word),
                vec![items, len],
                self.value_type_of(&call.dest.ty),
            );
            stamp_rust_vec_header(
                &result,
                &call.dest.ty,
                self.llbc,
                self.struct_fields,
                &self.struct_layouts,
            );
            self.local_var[dest_local] = Some(LocalValue::One(result));
            let bb_id = self.emit_bb(mir_bb);
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        // An indirect call through a fn pointer or a vtable slot passes each
        // pair slice as its two words, the way the callee's signature
        // spells a `&[T]` parameter.
        let passes_pairs_indirectly = matches!(
            (&class, &call.func),
            (CallClass::Dynamic, CallFunc::Dynamic(..))
        );
        // `<[u8]>::to_vec` by representation, before the pair-ABI match: a
        // W3 window copies through `ll_charpsize2uintlist`, not a pair call
        // of `to_vec`.
        if let CallFunc::Regular(reg) = &call.func
            && args.len() == 1
            && regular_call_is_slice_to_vec(reg, self.llbc)
            && tyref_rust_vec_item_kind(&call.dest.ty, self.llbc).is_none()
        {
            let recv_is_w1 = first_arg_is_string_byte_view
                || arg_locals
                    .first()
                    .copied()
                    .flatten()
                    .is_some_and(|local| self.local_holds_str_view(local))
                || args.first().is_some_and(|v| self.var_is_str_repr(v));
            if recv_is_w1 {
                let dest = self.emit_ll_str_to_u8_list(bb_id, args[0].clone());
                self.local_var[dest_local] = Some(LocalValue::One(dest));
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
            let recv_is_w2 = first_arg_is_list_view
                || first_arg_ty
                    .as_ref()
                    .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc));
            if !recv_is_w2 {
                let mut window_parts = if let Some(op) = arg_operands.first() {
                    self.window_operand(mir_bb, op)?
                } else {
                    None
                };
                if window_parts.is_none()
                    && first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc))
                    && let (Some(data), Some(len)) = (args.first(), window_recv_len.as_ref())
                {
                    window_parts = Some((data.clone(), len.clone()));
                }
                if let Some((data, len)) = window_parts {
                    let dest = self.emit_ll_charpsize2uintlist(mir_bb, data, len);
                    self.local_var[dest_local] = Some(LocalValue::One(dest));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                let unclassified_u8 = first_arg_ty.as_ref().is_some_and(|ty| {
                    tyref_is_u8_window(ty, self.llbc)
                        || tyref_is_u8_list(ty, self.llbc)
                        || tyref_is_bare_u8_slice(ty, self.llbc)
                });
                if unclassified_u8 {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: to_vec: unclassified [u8] receiver"
                    )));
                }
            }
        }
        // The whole-body interior-field proof recovered the GC array header from this
        // address-only producer, including whole-entry aliases of the later `ptr::add`,
        // and the header is recoverable at that add (`struct_field_ptr_add_will_lower`).
        // PyPy's source has no call here: it carries the array object directly into
        // `getinteriorfield` (`rewrite_op_getinteriorfield`).
        if self
            .interior_pointer_alias_calls
            .get(dest_local)
            .copied()
            .unwrap_or(false)
        {
            let source = args.first().cloned().ok_or_else(|| {
                LowerError::Schema(format!(
                    "bb{mir_bb}: interior pointer alias call has no source operand"
                ))
            })?;
            self.alias_dest_to_arg0_inherit(dest_local, source, &arg_locals);
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }

        // `v.extend_from_slice(window)` onto a CHAR list is `rlist.py`
        // `ll_extend_with_str`: grow the dest and `ll_setitem_fast` from
        // the CCHARP items. A pair-ABI splice would residualize the
        // three words; intercept before that, the same place
        // `<[u8]>::to_vec` of a window becomes `ll_charpsize2uintlist`.
        if let CallFunc::Regular(reg) = &call.func
            && args.len() == 2
            && regular_call_name_path(reg, self.llbc).as_deref()
                == Some("alloc::vec::<Impl>::extend_from_slice")
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
        {
            let src_is_window = second_arg_ty.as_ref().is_some_and(|ty| {
                tyref_is_u8_window(ty, self.llbc) || tyref_is_mut_u8_slice(ty, self.llbc)
            });
            if src_is_window
                && let Some(src_len) = pair_lens
                    .iter()
                    .find(|(at, _)| *at == 1)
                    .map(|(_, len)| len.clone())
                    .or_else(|| self.window_len_companion(&args[1]))
            {
                self.emit_ll_extend_with_charp(mir_bb, args[0].clone(), args[1].clone(), src_len);
                // `rffi.py` `get_raw_address_of_string`: the CCHARP is valid
                // only while the owner lives. The normal call path emits
                // these keepalives after the residual call.
                self.emit_converted_window_owner_keepalives(mir_bb, converted_window_owners);
                let bb_id = self.emit_bb(mir_bb);
                self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
        }

        let op_kind = match (class, call.func.clone()) {
            (CallClass::Direct | CallClass::Trait, CallFunc::Regular(_))
                if let Some(kind) = vec_extend_kind =>
            {
                let args = if matches!(pair_lens.as_slice(), [(1, _)]) {
                    splice_call_arg_words(args, pair_lens, tagged_discs.clone())
                } else {
                    self.expand_object_gcarray_to_items_len(mir_bb, args)
                };
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        // `ll_extend` from the `(items, length)` pair
                        // (`rlist.py` `ll_extend` /
                        // `AbstractListRepr.rtype_method_extend`).
                        segments: rust_vec_helper_segments(
                            majit_ir::rvec::VecOp::ExtendFromSlice,
                            kind,
                        ),
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(args),
                    result_ty: ValueType::Void,
                }
            }
            (CallClass::Direct | CallClass::Trait, CallFunc::Regular(_))
                if let Some(kind) = vec_extend_gcarray_kind =>
            {
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: majit_ir::rvec::vec_helper_path(
                            majit_ir::rvec::VecOp::Extend,
                            kind,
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
                    args: crate::model::call_args(args),
                    result_ty: ValueType::Void,
                }
            }
            // A call passing pair slices is the plain call of a callee that
            // declares them, with each length after its pointer.
            // `<[u8]>::to_vec` of a window is `ll_charpsize2uintlist`, not
            // the pair-ABI residual of `to_vec` itself (`is_slice_to_vec`).
            // A leftover F1 receiver has no such helper and passes its two
            // words (`callparse.py` `getrinputs`).
            (CallClass::Direct | CallClass::Trait, CallFunc::Regular(reg))
                if !pair_lens.is_empty()
                    && !from_bytes_identity
                    && (f1_recv_words == 1 || !regular_call_is_slice_to_vec(&reg, self.llbc)) =>
            {
                // A pair slice's `.len()` / `.is_empty()` is its length
                // word (`Rvalue::Len`). A string-byte-view window planted
                // that word as `ll_strlen`; an object-list view keeps
                // `array_view_logical_len`. Residualizing `slice::len` as
                // a two-arg FunDecl call annotates `len` with two
                // receivers.
                if args.len() == 1
                    && (self.is_slice_len(&reg) || self.is_slice_is_empty(&reg))
                    && let Some(len_var) = pair_lens
                        .iter()
                        .find(|(index, _)| *index == 0)
                        .map(|(_, len)| len.clone())
                {
                    let len = if let Some(logical) = self.array_view_logical_len_for_var(&args[0]) {
                        self.bind_array_view_len_in_block(bb_id, logical)
                    } else {
                        len_var
                    };
                    if self.is_slice_is_empty(&reg) {
                        self.emit_int_eq_zero(bb_id, dest_local, len);
                    } else {
                        self.local_var[dest_local] = Some(LocalValue::One(len));
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Checked `Wtf8::from_bytes(&[u8])` is the window pair
                // (`rutf8.py check_utf8` / `unicodehelper.py str_decode_utf8`).
                // `String::from_utf8_lossy(&[u8])` is the same window
                // (`unicodehelper.py str_decode_utf8` replace / U+FFFD).
                if self.is_wtf8_from_bytes_checked(&reg, &call.dest.ty)
                    || self.is_string_from_utf8_lossy(&reg, &call.dest.ty)
                {
                    let spliced = splice_call_arg_words(
                        args.clone(),
                        pair_lens.clone(),
                        tagged_discs.clone(),
                    );
                    if self.try_lower_wtf8_from_bytes_checked(
                        mir_bb,
                        &reg,
                        &spliced,
                        dest_local,
                        &call.dest.ty,
                        target,
                    )? {
                        return Ok(());
                    }
                    if self.try_lower_from_utf8_lossy(
                        mir_bb,
                        &reg,
                        &spliced,
                        dest_local,
                        &call.dest.ty,
                        target,
                    )? {
                        return Ok(());
                    }
                }
                // `String::from_utf8_lossy(&[u8])` of a CCHARP window is
                // `unicodehelper.py str_decode_utf8` replace, not a residual
                // 2-arg host `from_utf8_lossy` (`try_lower_from_utf8_lossy`).
                if self.is_string_from_utf8_lossy(&reg, &call.dest.ty) {
                    let spliced = splice_call_arg_words(
                        args.clone(),
                        pair_lens.clone(),
                        tagged_discs.clone(),
                    );
                    if self.try_lower_from_utf8_lossy(
                        mir_bb,
                        &reg,
                        &spliced,
                        dest_local,
                        &call.dest.ty,
                        target,
                    )? {
                        return Ok(());
                    }
                }
                // `CStr` / `OsStr` / `Path::to_string_lossy` of a window
                // pair (`unicodehelper.py str_decode_utf8` replace).
                if self.is_ffi_to_string_lossy(&reg, &call.dest.ty) {
                    let spliced = splice_call_arg_words(
                        args.clone(),
                        pair_lens.clone(),
                        tagged_discs.clone(),
                    );
                    if self.try_lower_to_string_lossy(
                        mir_bb,
                        &reg,
                        &spliced,
                        dest_local,
                        &call.dest.ty,
                        target,
                    )? {
                        return Ok(());
                    }
                }
                // `rpbc.py MethodsPBCRepr`: a method of a known class is the
                // direct call of that class's function, so a resolved trait
                // call names the selected impl's FunDecl and its formals.
                let reg = match (&reg.kind, look_inside_fds.as_slice()) {
                    (CallKind::Trait(_), [fd]) => RegularCall {
                        kind: CallKind::Fun(FunId::Regular { id: fd.def_id }),
                        generics: specialize_generics
                            .clone()
                            .map_or_else(|| reg.generics.clone(), Into::into),
                    },
                    _ => reg,
                };
                let name = regular_call_name_path(&reg, self.llbc).unwrap_or_default();
                self.pair_callee_decl(
                    mir_bb,
                    &reg,
                    &name,
                    &pair_lens,
                    callee_output_is_pair,
                    call_has_f1_pair,
                )?;
                // The `?`-site capture below keys the callee's scope on it.
                callee_name_path = Some(name);
                let target =
                    self.pair_call_target(mir_bb, &reg, &args, &pair_lens, &spec_bindings)?;
                // Stamp before splice so FunDecl input indices still match.
                let args = self.coerce_ccharp_call_args(mir_bb, &reg, args, &call_arg_tys);
                let args = splice_call_arg_words(args, pair_lens, tagged_discs.clone());
                OpKind::Call {
                    target,
                    args: crate::model::call_args(args),
                    result_ty: result_ty.clone(),
                }
            }
            _ if !pair_lens.is_empty() && !passes_pairs_indirectly && !from_bytes_identity => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: pair slice through a dynamic call"
                )));
            }
            (CallClass::Direct, CallFunc::Regular(reg))
            | (CallClass::Trait, CallFunc::Regular(reg)) => {
                // One-word STR view `*as_ptr().add(i)` is `ll_stritem_nonneg`.
                // Coerce to CCHARP first would `rffi.cast` the header
                // (`coerce_ccharp_call_args`) and plant the marker on int-kind.
                if self.try_lower_byte_view_ptr_add(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    arg_operands.get(1),
                    first_arg_ty.as_ref(),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // `(block as *mut u8).add(ITEMS_BLOCK_ITEMS_OFFSET)` inside
                // an items-base accessor — the JIT items base is the header
                // (`rlist.py` `ll_items`). Collapse before
                // `coerce_ccharp_call_args`: the skip of `as *mut u8`
                // aliases dest to the GC Input, and ForceCast of that
                // Input would stamp CCHARP on the offset arm.
                if args.len() == 2 && self.is_items_block_base_ptr_add(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                let mut args = self.coerce_ccharp_call_args(mir_bb, &reg, args, &call_arg_tys);
                // A boundary the consumer declared as one scalar field
                // store ([`crate::ScalarFieldStore`]).  Emit the
                // `setfield_gc_<bank>` its body performs instead of
                // descending into the `&mut i64/f64` borrow the body takes
                // into that field, which has no pointer-to-primitive repr
                // here, or rebuilding the container around a field that is
                // inline.  The owner/id are the same keys
                // `derive_program_metadata` installs from Charon's layouts,
                // so the write carries the descr an ordinary
                // `target.field = value` assignment would.
                if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                    && let Some(store) = self
                        .static_addrs
                        .scalar_field_stores
                        .iter()
                        .find(|store| fd.item_meta.name_path_str() == store.function_path)
                {
                    if args.len() != 2 {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: {} expects target and scalar",
                            store.function_path
                        )));
                    }
                    let field_ty = match store.bank {
                        crate::ScalarBank::Int => ValueType::Int,
                        crate::ScalarBank::Float => ValueType::Float,
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::FieldWrite {
                            base: args[0].clone(),
                            field: FieldDescriptor::new(
                                store.field,
                                Some(store.owner_root.to_string()),
                            )
                            .with_owner_id(Some(
                                majit_ir::descr::StructId::from_canonical(store.owner_root),
                            )),
                            value: args[1].clone().into(),
                            ty: field_ty,
                        },
                    });
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::mem::replace(&mut place, new)` is `old = place; place = new`
                // (`getarrayitem_gc`/`setarrayitem_gc` or `getfield_gc`/`setfield_gc`).
                // The borrowed place is on `atomic_ref_place` (or `index_elem_alias`
                // when the reference is an `index_mut`).  No place: leave the call.
                if self.try_lower_mem_exchange(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_option_take(
                    mir_bb,
                    &reg,
                    &arg_locals,
                    &arg_operands,
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_option_insert(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    &arg_operands,
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // `lltype.nullptr` of a raw Ptr (`rbuiltin.py`
                // `rtype_const_result`, `rnone.py` `rtype_is_None`):
                // Address `NULL` in the int bank. `null_mut()` annotates
                // as a classdef-less `SomeInstance` (`ptr_null_constant`)
                // and cannot union with a `RustVec` header word
                // (`rrustvec.rs` `rust_vec_lltype`, `history.py` `getkind`
                // `'int'`). FunDecl identity, dest already stamped Int.
                if args.is_empty()
                    && matches!(result_ty, ValueType::Int | ValueType::Unsigned)
                    && self.is_ptr_null_mut(&reg)
                {
                    let null = self.graph.push_address_null(bb_id);
                    self.local_var[dest_local] = Some(LocalValue::One(null));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Fold an inline `core::mem::size_of::<T>()` /
                // `align_of::<T>()` call to its build-time byte size /
                // alignment — the same constant `fold_size_const_global`
                // produces for the NamedConst-initializer form, applied here
                // to the inline call shape (`gc_alloc_storage_box`'s
                // `try_gc_alloc_stable_raw(tid, size_of::<T>())`, and
                // `Layout::from_size_align(_, align_of::<usize>())`).
                // Removes the residual `<host std.mem.size_of>` /
                // `align_of` call the rtyper cannot register. A thin
                // pointer is one address word (`llmemory.sizeof(Address)`);
                // a tuple or a struct whose Charon offsets did not resolve
                // still folds from its field types.
                if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                {
                    let want_align = match fd.item_meta.name_path_str() {
                        "core::mem::size_of" | "std::mem::size_of" => Some(false),
                        "core::mem::align_of" | "std::mem::align_of" => Some(true),
                        _ => None,
                    };
                    if let Some(want_align) = want_align
                        && let Some(ty) = size_align_call_type_arg(fd, &reg.generics)
                    {
                        if let Some(size) = self.size_align_const_uint(want_align, ty)? {
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(res.clone()),
                                kind: OpKind::ConstUInt(size),
                            });
                            self.local_var[dest_local] = Some(LocalValue::One(res));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        } else if std::env::var_os("MAJIT_MIR_FRONTEND_DEBUG").is_some() {
                            eprintln!(
                                "[mir-frontend] size_align fold miss graph={} want_align={} ty={}",
                                self.graph.name, want_align, ty
                            );
                        }
                    }
                }
                // `Layout::new::<T>()` is `size_of::<T>()` plus `align_of::<T>()`
                // (`Layout::from_size_align` with those constants, which a sized
                // `T` always satisfies).  The grow `unwrap_or_else` abort
                // closure (`object_array::grow_*_items_block` `call_once`)
                // residualised it as `["alloc", "layout", "Layout", "new"]`,
                // which `CallRegistry` cannot type.  Fold to the same
                // virtualized `{size, align}` aggregate
                // `from_size_align` already emits (`build_layout_aggregate`).
                if self.try_lower_layout_new(mir_bb, &reg, dest_local, &call.dest.ty, target)? {
                    return Ok(());
                }
                // Rust exposes RPython's generated shadow-stack publication as
                // a normal `pin_root(PyObjectRef)` / `pin_roots(&[…])` call.
                // The last pointer argument is actually `llmemory.GCREF`,
                // irrespective of the source pointer's external repr, so cast
                // it the way `gct_gc_identityhash` casts a GC helper's pointer
                // argument (`framework.py`) — before FunctionDesc
                // propagation, so strings, W_Root instances, and other GC
                // pointers do not union at the helper's single input cell.
                //
                // The pointer is the LAST argument: the `RootScope` method form
                // `gc_root_pin_path` also admits passes `&self` first, and
                // gating on `args.len() == 1` skipped it entirely, leaving the
                // definition-side stamp and the call site disagreeing about the
                // same callee.
                if callee_pin_gcref_arg && let Some(last) = args.len().checked_sub(1) {
                    args[last] = self
                        .narrow_value_to_instance_root(
                            bb_id,
                            LinkArg::Value(args[last].clone()),
                            "GCREF",
                        )
                        .as_variable()
                        .expect("a materialized GC root stays a Variable")
                        .clone();
                }
                // `rarithmetic.r_uint`: the unique graph's `usize` input is
                // Unsigned. `cast_ptr_to_int` callers otherwise merge
                // `r_uint ∪ int` (`annrpython.py` `mergeinputargs`).
                if callee_gc_identity && let Some(arg) = args.first().cloned() {
                    args[0] = push_r_uint(&mut self.graph, bb_id, arg);
                }
                // `core::intrinsics::transmute::<A, B>(x)` is a bitwise
                // move.  `f64 ↔ i64` is `float2longlong` /
                // `longlong2float`.  Any other pair of equal-size
                // same-bank types is the bank's ordinary copy (`same_as`),
                // including `u8 -> #[repr(u8)]` fieldless enums: the enum
                // is already modelled as its integer tag by
                // `tyref_to_value_type`, and its `TypeDecl` layout supplies
                // the matching one-byte size.  A bank crossing or an unknown
                // / unequal size keeps the existing residual call.
                if args.len() == 1
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                    && matches!(
                        fd.item_meta.name_path_str(),
                        "core::intrinsics::transmute" | "core::mem::transmute"
                    )
                {
                    if first_arg_ty.as_ref().is_some_and(|src| {
                        self.tyref_literal_float_atom(src) == Some("F64")
                            && self.tyref_literal_int_atom(&call.dest.ty) == Some("I64")
                    }) {
                        return self.emit_float_bytes_llop(
                            mir_bb,
                            dest_local,
                            target,
                            args[0].clone(),
                            false,
                        );
                    }
                    if first_arg_ty.as_ref().is_some_and(|src| {
                        self.tyref_literal_int_atom(src) == Some("I64")
                            && self.tyref_literal_float_atom(&call.dest.ty) == Some("F64")
                    }) {
                        return self.emit_float_bytes_llop(
                            mir_bb,
                            dest_local,
                            target,
                            args[0].clone(),
                            true,
                        );
                    }
                    if first_arg_ty.as_ref().is_some_and(|src_ty| {
                        transmute_is_same_layout_bank(
                            src_ty,
                            &call.dest.ty,
                            self.llbc,
                            self.struct_fields,
                        )
                    }) {
                        let src_vt = self.value_type_of(
                            first_arg_ty.as_ref().expect("same-bank transmute has src"),
                        );
                        if let Some(raw) = self.emit_dest_overlay_cast(
                            bb_id,
                            Some(&src_vt),
                            first_arg_ty.as_ref(),
                            args[0].clone(),
                            &call.dest.ty,
                        ) {
                            self.local_var[dest_local] = Some(LocalValue::One(raw));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        // Same bank and same size: the destination local is
                        // the argument. `remove_same_as` deletes this copy.
                        // A pair of different signedness is `rarithmetic.intmask`
                        // / `r_uint`.
                        let dest_vt = self.value_type_of(&call.dest.ty);
                        if matches!(
                            (&src_vt, &dest_vt),
                            (ValueType::Unsigned, ValueType::Int)
                                | (ValueType::Int, ValueType::Unsigned)
                        ) {
                            let (kind, result) = signedness_retype_op(
                                &mut self.graph,
                                args[0].clone(),
                                matches!(dest_vt, ValueType::Int),
                            );
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(result.clone()),
                                kind,
                            });
                            self.local_var[dest_local] = Some(LocalValue::One(result));
                        } else {
                            self.alias_dest_to_arg0_inherit(
                                dest_local,
                                args[0].clone(),
                                &arg_locals,
                            );
                        }
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // Equal-size pointer TYPE ↔ machine-word integer, or a
                    // data pointer ↔ `fn` pointer (`_cffi_backend::cglob`
                    // transmutes `*mut u8` to `unsafe extern "C" fn`).
                    // `history.getkind` banks a pointer to a GC container as
                    // `ref` and a pointer to a raw container (and
                    // `Ptr(FuncType)`) as `int`. The origin is the Charon
                    // `TyKind` (`RawPtr` / `Ref` / `FnPtr`), not that bank:
                    // a non-transparent struct also sits in the ref bank.
                    // Residual `transmute` is not in CallRegistry;
                    // `rbuiltin.py` `rtype_cast_ptr_to_int` /
                    // `rtype_cast_int_to_ptr` accept
                    // `lltype.cast_ptr_to_int` / `lltype.cast_int_to_ptr`.
                    if let Some(src_ty) = first_arg_ty.as_ref()
                        && let Some((op, result_ty)) =
                            transmute_ptr_int_host_cast(src_ty, &call.dest.ty, self.llbc)
                    {
                        if op == "cast_int_to_ptr" {
                            let src_vt = self.value_type_of(src_ty);
                            if let Some(raw) = self.emit_dest_overlay_cast(
                                bb_id,
                                Some(&src_vt),
                                first_arg_ty.as_ref(),
                                args[0].clone(),
                                &call.dest.ty,
                            ) {
                                self.local_var[dest_local] = Some(LocalValue::One(raw));
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                            // 1-arg `cast_int_to_ptr` of `Int → Str` is
                            // `Ptr(MAJIT_REF_OPAQUE)` (`lltype.py`
                            // `ann_cast_int_to_ptr`). Overlay refuses a
                            // string dest (`dest_overlay_ptr_lltype`).
                            if matches!(self.value_type_of(&call.dest.ty), ValueType::Str) {
                                let header =
                                    self.emit_int_word_as_rstr_str(mir_bb, args[0].clone());
                                self.bind_str_view_local(dest_local, header);
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                        }
                        return self.emit_host_cast_llop(
                            mir_bb,
                            dest_local,
                            target,
                            args[0].clone(),
                            op,
                            result_ty,
                            Some(&call.dest.ty),
                        );
                    }
                }
                // `core::intrinsics::saturating_add` / `saturating_sub`
                // (`rint.py` `rtype_add_ovf` / `rtype_sub_ovf` for signed).
                if args.len() == 2
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                    && matches!(
                        fd.item_meta.name_path_str(),
                        "core::intrinsics::saturating_add" | "core::intrinsics::saturating_sub"
                    )
                {
                    return self.emit_saturating_intrinsic(
                        mir_bb,
                        dest_local,
                        target,
                        args[0].clone(),
                        args[1].clone(),
                        &call.dest.ty,
                        fd.item_meta.name_path_str().ends_with("saturating_add"),
                    );
                }
                // Debug-MIR `a * b` is `mul_with_overflow` returning
                // `(T, bool)`; the product is the same scalar
                // `MulChecked` BinaryOp lowers to, so `.0` collapses
                // onto this Variable and the overflow Assert is
                // stripped (`TermKind::Assert`).
                if args.len() == 2
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                    && let Some(op) = overflow_intrinsic_binop(fd.item_meta.name_path().as_str())
                {
                    let result_ty = first_arg_ty
                        .as_ref()
                        .map(|ty| self.value_type_of(ty))
                        .unwrap_or(ValueType::Unsigned);
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: op.to_string(),
                            lhs: args[0].clone(),
                            rhs: args[1].clone(),
                            result_ty,
                        },
                    });
                    self.binop_result_locals.insert(dest_local);
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `we_are_jitted()` is true during tracing and blackholing
                // (rlib/jit.py); the rtyper folds the surviving
                // `_we_are_jitted` symbolic to a constant True
                // (rlib/jit.py, jtransform.py:1636-1639).  Folding it  allow-line-citation
                // to `ConstBool(true)` here — at the front, before annotation —
                // lets `simplify_lowered_graph`'s `fold_constant_exitswitch`
                // drop each JIT-dead `if not we_are_jitted()` interpreter arm
                // before the graph is annotated, instead of at
                // `fold_we_are_jitted_calls` (jtransform post-annotation).  A
                // dead interpreter arm reading a residual-only static (e.g.
                // `baseobjspace::METHOD_CACHE` behind
                // `lookup_where_with_method_cache`) would otherwise fail the
                // phaseA lift and drop the whole graph to the legacy walker.
                //
                // `gc_alloc_failed_pending()` is `exceptiontransform.py` `rpyexc_occurred`,
                // which `ExceptionTransformer.gen_exc_check` inserts only after the
                // codewriter has read the graphs, so the JIT's graph has no such branch;
                // folding it to False here also covers graphs the rtyper skips.
                if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                {
                    let path = fd.item_meta.name_path_str();
                    let folded = if path_ends_with_segments(&path, "jit::we_are_jitted") {
                        Some(true)
                    } else if path_ends_with_segments(&path, "majit_gc::gc_alloc_failed_pending") {
                        Some(false)
                    } else {
                        None
                    };
                    if let Some(value) = folded {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::ConstBool(value),
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `gc_alloc_storage_box(Wtf8Buf, tid) -> *mut Wtf8Buf` is
                // only the Rust ownership spelling of PyPy's direct `_utf8`
                // RPython-string field.  The input value has already become
                // the allocated `rpy_string`; a second nominal Wtf8Buf box
                // does not exist in the translated object model.  Alias this
                // one specialization to its value, exactly like
                // `malloc_raw_alloc` round-trips a `SomeString`.  Every other
                // `gc_alloc_storage_box<T>` keeps its translated GC-box body.
                if args.len() == 2
                    && self.is_string_storage_box_identity(
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                    )
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Reflexive blanket `into` — the callsite selected
                // `impl<T> From<T> for T`, a pure `T -> T` identity
                // conversion.  Bind the destination local to the
                // argument directly (same shape as a transparent
                // ctor alias) instead of emitting a call to core's
                // identity body, which is not a registered callee.
                // `is_reflexive_from` takes the same path for the same
                // impl reached through `From::from` directly.
                //
                // The clause-bound variant — `msg.into()` inside a
                // generic body with `T: Into<String>` — has no
                // resolved impl to devirtualize through; for a
                // string-family target the lifted value model treats
                // the conversion as identity too (Rust `String` and
                // `&str` both lower to the immutable rpy_string), so
                // it takes the same alias path.
                // `core::mem::forget(x)` leaves nothing behind to record: it
                // deliberately suppresses the destructor.  `core::mem::drop(x)`
                // runs that destructor at the call.  A `Move` of a local is
                // the same drop [`TermKind::Drop`] lowers; a type with no
                // drop glue is a no-op.  Any other type keeps the residual
                // call: its `FOREIGN_STDLIB_EXTERNALS` entry types the
                // callsite but still names a `core` body the build has no
                // address for, and one residual target a portal can reach
                // whose address the build left unbound refuses every trace,
                // arm taken or not.  Binding one address instead is not open:
                // the path key collapses every `T`, so a single address would
                // serve monomorphisations that do not share a destructor.
                if args.len() == 1 && self.is_mem_forget(&reg) {
                    let void = self.emit_unit(bb_id);
                    self.local_var[dest_local] = Some(LocalValue::One(void));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `majit_ir::icf::icf_identity_token::<ID>()` /
                // `majit_ir::icf::icf_identity_token_of::<T>()` is a
                // machine-code distinguisher with no semantic effect. genc
                // `FunctionCodeGenerator` emits one C function per graph and
                // never merges two graphs, so the helper's flow graph has no
                // operation for it. Bind the unit destination to `emit_unit`
                // and continue to the call's target block.
                if args.is_empty() && self.is_icf_identity_token(&reg) {
                    let void = self.emit_unit(bb_id);
                    self.local_var[dest_local] = Some(LocalValue::One(void));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 1
                    && self.is_mem_drop(&reg)
                    && let Some(place) = moved_local_arg.as_ref()
                    && self.emit_place_drop(mir_bb, place, None)?
                {
                    let void = self.emit_unit(bb_id);
                    self.local_var[dest_local] = Some(LocalValue::One(void));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 1
                    && self.try_lower_widening_int_from(
                        mir_bb,
                        &reg,
                        args[0].clone(),
                        dest_local,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        &arg_locals,
                        target,
                    )?
                {
                    return Ok(());
                }
                if args.len() == 1
                    && (matches!(self.blanket_into_devirt(&reg), Some(IntoDevirt::Identity))
                        || self.is_reflexive_from(&reg)
                        || self.into_place_types_identity(
                            &reg,
                            first_arg_ty.as_ref(),
                            &call.dest.ty,
                        )
                        || self.trait_clause_into_string_identity(&reg, &call.dest.ty)
                        || self.from_string_path_identity(
                            &reg,
                            first_arg_ty.as_ref().or(const_arg_ty.as_ref()),
                            &call.dest.ty,
                        )
                        || self.is_noop_ptr_cast(&reg)
                        || self.is_raw_ptr_as_ref(&reg)
                        || self.is_reflexive_into_iter(&reg)
                        || self.is_hint_must_use(&reg)
                        || self.is_arguments_from_str(&reg)
                        || self.is_rbigint_translated_alias(&reg, first_arg_ty.as_ref())
                        || self.is_transparent_scalar_word_identity(
                            &reg,
                            first_arg_ty.as_ref(),
                            &call.dest.ty,
                        ))
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<String>::deref` / `<str>::deref` and the Wtf8 string
                // family: a `Deref` between two string-value types is a
                // pointer-follow with no transformation.  `String` / `&str`
                // / `Wtf8` / `Wtf8Buf` all project to the single immutable
                // `s_unicode0` value, so the deref is identity — alias the
                // destination to the argument directly (the same zero-op
                // shape as the reflexive `into` above) instead of falling
                // through to the residual `method("deref", …)` build, an
                // unregistered callee.  `deref_cast_root` returns `None` for
                // these (the `&str` dest resolves no struct root), so the
                // cast arm below declines; gate on the receiver AND the
                // destination both being string values so slice / `Vec`
                // derefs (`&[T]`, root `Builtin::Slice`) keep their ordinary
                // path.
                //
                // `String::from_utf8_lossy` is rewritten to a plain string
                // (`unicodehelper.py str_decode_utf8` replace arm).  The
                // consumer is `push_str(&*cow)`: dest is string-family and
                // the Cow local is already the produced string
                // (`string_byte_view_locals`).  A residual Cow ADT is not
                // in that set and keeps the ordinary path.
                //
                // `Deref` takes `&self`, so the receiver is often `&Cow<str>`
                // (a `Ref` of the dest local, or a later `&_cow` binding).
                // `arg_locals` is `None` for a projection; follow the mark
                // the same way `Rvalue::Len` does.
                //
                // `PathBuf::deref` → `&Path` and `OsString::deref` → `&OsStr`
                // intern as `rpath.py` `s_Str0` the same way a rust-heap
                // `String` views as `str`. They stay out of
                // [`tyref_is_string_family`]; dest and receiver are
                // [`tyref_is_os_path_family`] and the view is
                // [`Self::bind_str_view_of_receiver`].
                if args.len() == 1
                    && is_deref_call_for(&reg, first_arg_ty.as_ref(), self.llbc)
                    && (tyref_is_string_family(&call.dest.ty, self.llbc)
                        || tyref_is_os_path_family(&call.dest.ty, self.llbc))
                {
                    let dest_string = tyref_is_string_family(&call.dest.ty, self.llbc);
                    let dest_os_path = tyref_is_os_path_family(&call.dest.ty, self.llbc);
                    let from_string = dest_string
                        && first_arg_ty
                            .as_ref()
                            .is_some_and(|t| tyref_is_string_family(t, self.llbc));
                    let from_os_path = dest_os_path
                        && first_arg_ty
                            .as_ref()
                            .is_some_and(|t| tyref_is_os_path_family(t, self.llbc));
                    let from_lossy_cow = dest_string
                        && first_arg_ty
                            .as_ref()
                            .is_some_and(|t| tyref_is_cow_str(t, self.llbc))
                        && first_arg_is_string_byte_view;
                    if from_string || from_lossy_cow || from_os_path {
                        // A builder-mode accumulator's Shared borrow feeding this
                        // deref is `ll_build`
                        // (`AbstractStringBuilderRepr.rtype_method_build`): the
                        // builder is a STRINGBUILDERPTR, and identity assumes
                        // SomeString.
                        let arg = match self.builder_identity_string(mir_bb, &arg_locals)? {
                            Some(built) => built,
                            None => args[0].clone(),
                        };
                        if from_lossy_cow {
                            self.alias_dest_to_arg0(dest_local, arg, true);
                        } else {
                            self.bind_str_view_of_receiver(
                                dest_local,
                                arg,
                                first_arg_ty.as_ref(),
                                &arg_locals,
                                &call.dest.ty,
                                bb_id,
                            );
                        }
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `Cow<str>::into_owned` of a lossy-decode dest is the
                // produced string (`rstr.py` immutable STR).
                if args.len() == 1
                    && self.is_cow_str_into_owned(&reg, first_arg_ty.as_ref(), &call.dest.ty)
                    && first_arg_is_string_byte_view
                {
                    self.alias_dest_to_arg0(dest_local, args[0].clone(), true);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Wtf8::to_string_lossy` is already rstr `STR`.
                if args.len() == 1
                    && self.is_string_family_to_string_lossy(
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                    )
                {
                    self.alias_dest_to_arg0(dest_local, args[0].clone(), true);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Erased FrameBox identity accessors (`deref` / `deref_mut`
                // / `frame_ptr`) ARE the word. The list lives on
                // `erased_tyref_lowering`; alias dest to arg0 once.
                if args.len() == 1
                    && let Some(erased) = first_arg_ty.as_ref().and_then(|ty| {
                        super::super::frame_box::erased_tyref_lowering(ty, self.llbc)
                    })
                    && let Some(fd) = deref_callee_fun_decl(&reg, first_arg_ty.as_ref(), self.llbc)
                    && erased.identity_accessors().contains(
                        &fd.item_meta
                            .name_path_str()
                            .rsplit("::")
                            .next()
                            .unwrap_or(""),
                    )
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // A bodyless `Deref::deref` / `DerefMut::deref_mut` (`Box<T>`,
                // and a one-word transparent wrapper) whose `&T` is a
                // registered struct.  The handle is one pointer word and
                // this LLBC has no body for the impl, so `*p` is a typed
                // pointer reinterpret: emit the `cast_pointer(T, p)`
                // downcast marker (`cast_pointer_marker_op`) the flowspace
                // adapter rebuilds into
                // `simple_call(lltype.cast_pointer, T, p)`, yielding
                // `SomeInstance(T)` regardless of the receiver's
                // classdef-less annotation.  A `deref` / `deref_mut` whose
                // `FunDecl` has a body is an ordinary method:
                // [`Self::deref_cast_root`] declines and the call lowers
                // on the normal path, so that body is lowered and inlined
                // like any other callee.  `Rc` / `Arc` stay out of the
                // cast (their word addresses a refcount header).  Slice /
                // `str` derefs resolve no struct root and keep their
                // ordinary lowering.  A by-value handle over a transparent
                // scalar (`ManuallyDrop<Guard>`) is that integer word, so
                // the dest aliases the receiver instead.
                if args.len() == 1
                    && let Some(cast) =
                        self.deref_cast_root(&reg, &call.dest.ty, first_arg_ty.as_ref())?
                {
                    match cast {
                        DerefCast::Pointer(root) => {
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(res.clone()),
                                kind: cast_pointer_marker_op(root, args[0].clone()),
                            });
                            self.local_var[dest_local] = Some(LocalValue::One(res));
                        }
                        DerefCast::Word => {
                            self.alias_dest_to_arg0_inherit(
                                dest_local,
                                args[0].clone(),
                                &arg_locals,
                            );
                        }
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }

                // `<String>::deref` / `<Vec<T>>::deref` (+ `deref_mut`) —
                // identity in the lifted value model (String/&str share one
                // repr), so alias the destination to the receiver instead of
                // emitting a `deref` method call the rtyper cannot route on
                // the classdef-less receiver.
                //
                // A `Vec` of one-word items is the address of its raw
                // `{ptr, len, cap}` header, not a list. Aliasing that header
                // would make a later item read consume the header words.
                // `<[T]>::reverse` is the one consumer of the alias: the call
                // arm retargets it to `ll_vec_reverse`. Every other use is
                // [`Self::pair_of_vec`] (`ll_vec_items` / `ll_vec_length`,
                // `rlist.py` `ll_getitem_fast` on the same list).
                if args.len() == 1
                    && self.is_container_identity_deref_for(
                        &reg,
                        first_arg_ty.as_ref(),
                        Some(&call.dest.ty),
                    )
                    && first_arg_ty
                        .as_ref()
                        .is_none_or(|ty| tyref_rust_vec_item_kind(ty, self.llbc).is_none())
                {
                    // A length slot is the `{ptr, len}` window. Kind-None
                    // native Vec must not alias the slice to the header:
                    // a later `len` would rtype as `FixedSizeListRepr`
                    // `ll_fixed_length` / `getarraysize` on `VEC_CAP_WORD`.
                    if self.len_shadow[dest_local].is_some()
                        && self.var_or_ty_is_native_kind_none_vec_with_local(
                            &args[0],
                            first_arg_ty.as_ref(),
                            arg_locals.first().copied().flatten(),
                        )
                    {
                        let wrap = self.body.locals.locals.get(dest_local).is_some_and(|loc| {
                            tyref_is_u8_window(&loc.ty, self.llbc)
                                || tyref_is_mut_u8_slice(&loc.ty, self.llbc)
                        });
                        let (ptr, len) = self.pair_of_native_vec(mir_bb, args[0].clone(), wrap);
                        self.bind_pair_local(
                            mir_bb,
                            dest_local,
                            ptr.clone(),
                            len.clone(),
                            Some(args[0].clone()),
                            None,
                        );
                        self.record_native_vec_window(args[0].clone(), ptr, len);
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `UnsafeCell<Box<[T]>>` Deref of leftover F1 dest is
                // handled before `is_pair_call`. Other dests keep this
                // one-word field projection (`rclass.py` `getfield`).
                if args.len() == 1
                    && self.try_lower_unsafecell_slice_deref(
                        mir_bb,
                        &reg,
                        &arg_locals,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        dest_local,
                        target,
                    )?
                {
                    return Ok(());
                }
                // One-word `Vec::deref` / `deref_mut` that did not enter
                // `is_pair_call`. `&[i64]` has a length slot and takes the
                // pair arm; `&[f64]` does not (`PAIR_SLICE_ITEM_KINDS` has
                // no Float — a `FloatArray` length stays `ll_length` of the
                // struct). The items and the length are still `pair_of_vec`.
                // With no slot the pointer word is the slice and the length
                // stays on this local for a later `.len()`. A reborrow aliases
                // that pointer (`Rvalue::Ref` ignores the slice metadata).
                if args.len() == 1
                    && let Some(path) = regular_call_name_path(&reg, self.llbc)
                    && rust_vec_slice_view(&path).is_some_and(RustVecSliceView::is_deref)
                    && let Some(kind) = first_arg_ty
                        .as_ref()
                        .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                {
                    // A reverse-only dest with no length slot stays the list
                    // header (`rlist.py` `ll_reverse`). A length slot is the
                    // `{ptr, len}` window (`rffi.ptradd` / `rgc.ll_arraycopy`
                    // / `rlist.py` `ll_listsetslice`); aliasing it as One
                    // JOINs the unbound shadow.
                    // rlist.py ListIteratorRepr needs both the items and
                    // length. Keep the header for iter-only borrows too:
                    // builtin_enumerate wraps its receiver unchanged.
                    if self.len_shadow[dest_local].is_none()
                        && (rust_vec_deref_feeds_only_reverse(self.body, self.llbc, dest_local)
                            || rust_vec_deref_only_used_by(
                                self.body,
                                self.llbc,
                                dest_local,
                                |callee| {
                                    self.is_concrete_iter_constructor(callee)
                                        || self.slice_formal_only_iterated(callee)
                                },
                            )
                            .is_some())
                    {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    } else {
                        let (ptr, len) = self.pair_of_vec(mir_bb, kind, args[0].clone());
                        if self.len_shadow[dest_local].is_some() {
                            self.bind_pair_local(mir_bb, dest_local, ptr, len, None, None);
                        } else {
                            self.local_var[dest_local] = Some(LocalValue::One(ptr));
                            self.record_numeric_array_view_len(dest_local, len);
                        }
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // A shared `&[u8]` dest produced by deref / as-slice of a W2
                // list owner aliases the list (`rlist.py` `ll_length` /
                // `ll_getitem_nonneg`). Convert to a window only at a
                // window boundary.
                if args.len() == 1
                    && self.list_view_locals.contains(&dest_local)
                    && (first_arg_is_list_view
                        || first_arg_ty
                            .as_ref()
                            .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc)))
                {
                    self.bind_list_view_local(dest_local, args[0].clone());
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<String as AsRef<str>>::as_ref` / `String::as_str` /
                // `<String as Borrow<str>>::borrow` — a `&str` view of the
                // same string. An already-STR receiver is identity in the
                // lifted value model; a rust-heap `{cap, ptr, len}` header
                // is `Repr.rtype_str` (`bind_str_view_of_receiver`) so the
                // residual `&str` trampoline (`rstr_payload`) sees `Ptr(STR)`.
                // Alias rather than emit an `as_ref` getattr the rtyper
                // cannot route on the classdef-less string receiver.
                if args.len() == 1 && self.is_std_borrow_identity(&reg) {
                    let arg = match self.builder_identity_string(mir_bb, &arg_locals)? {
                        Some(built) => built,
                        None => args[0].clone(),
                    };
                    self.bind_str_view_of_receiver(
                        dest_local,
                        arg,
                        first_arg_ty.as_ref(),
                        &arg_locals,
                        &call.dest.ty,
                        bb_id,
                    );
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if (args.len() == 1
                    && self.is_string_to_str_identity(&reg, first_arg_ty.as_ref(), &call.dest.ty))
                    || (args.len() == 2
                        && self.is_string_rangefull_index_identity(
                            &reg,
                            first_arg_ty.as_ref(),
                            second_arg_ty.as_ref(),
                            &call.dest.ty,
                        ))
                {
                    let arg = match self.builder_identity_string(mir_bb, &arg_locals)? {
                        Some(built) => built,
                        None => args[0].clone(),
                    };
                    self.bind_str_view_of_receiver(
                        dest_local,
                        arg,
                        first_arg_ty.as_ref(),
                        &arg_locals,
                        &call.dest.ty,
                        bb_id,
                    );
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `PathBuf::as_path` / `OsString::as_os_str` — a path/os-str
                // view of the same interned word (`rpath.py` `s_Str0`).
                if args.len() == 1
                    && self.is_os_path_view_identity(&reg, first_arg_ty.as_ref(), &call.dest.ty)
                {
                    self.bind_str_view_of_receiver(
                        dest_local,
                        args[0].clone(),
                        first_arg_ty.as_ref(),
                        &arg_locals,
                        &call.dest.ty,
                        bb_id,
                    );
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `utf8_payload_wtf8` / `utf8_payload_bytes` are views of an
                // rstr `STR` header (`Function.name`, `W_UnicodeObject._utf8`).
                // Alias dest to that STR so `from_utf8_unchecked` /
                // `as_str_unchecked` keep `SomeString` instead of a byte list.
                if args.len() == 1 && self.is_utf8_payload_wtf8_identity(&reg) {
                    self.alias_dest_to_arg0(dest_local, args[0].clone(), false);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 1 && self.is_utf8_payload_bytes_identity(&reg) {
                    self.bind_str_source_to_dest(mir_bb, dest_local, args[0].clone());
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `prebuilt_str_storage(&str)` is the literal's prebuilt
                // `STR` (`CONST_STR_CACHE`, `BaseLLStringRepr.convert_const`),
                // which the `&str` operand already is.
                if args.len() == 1 && self.is_prebuilt_str_storage_identity(&reg) {
                    self.alias_dest_to_arg0(dest_local, args[0].clone(), false);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `bytes_block_chars(block)` is `rstr.py` `ll_chars`: identity
                // on the `STR` header. Mark dest a byte view so `len` /
                // index plant `strlen` / `strgetitem`.
                if args.len() == 1 && self.is_bytes_block_chars(&reg) {
                    self.bind_str_source_to_dest(mir_bb, dest_local, args[0].clone());
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `w_bytes_data` returns the `&[u8]` view of
                // `W_BytesObject.data`.  The `&[u8]` return type is painted
                // as a u8 window (Int) rather than `Ptr(STR)`, so the read
                // stays hand-lowered until that accessor returns the STR
                // itself.  `w_bytes_block` (returns `*const BytesBlock`),
                // `w_str_get_wtf8` and `w_str_storage` stay flowed.
                if args.len() == 1 && self.is_w_bytes_data(&reg) {
                    let dest = self.emit_w_bytes_data_str_read(bb_id, args[0].clone());
                    self.bind_str_source_to_dest(mir_bb, dest_local, dest);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `String|str|Wtf8|Wtf8Buf::as_bytes` — the UTF-8 / WTF-8
                // byte view of a string.  A string IS its byte sequence in
                // the lifted value model (the immutable `rpy_string`), so
                // the byte view is an identity on the receiver: a downstream
                // byte `==` lowers to `ll_streq`, a `len` to `ll_strlen`.
                // Alias the destination to the receiver instead of the
                // `as_bytes` getattr the rtyper cannot route on the string
                // receiver (the `Cannot find attribute "as_bytes" on String`
                // wall).
                //
                // Scalar consumers are recorded as byte views and lower to
                // RPython's literal `ord(s[i])` pair below. This is distinct
                // from unicode code-point indexing: the receiver here is the
                // UTF-8/WTF-8 storage exposed explicitly by `as_bytes`.
                if args.len() == 1
                    && self.is_string_as_bytes_identity(&reg, first_arg_ty.as_ref(), &call.dest.ty)
                {
                    // `buf.as_bytes()` on a builder-mode accumulator is
                    // `ll_build` then the existing byte-view identity
                    // (`AbstractStringBuilderRepr.rtype_method_build`).
                    let arg = match self.builder_identity_string(mir_bb, &arg_locals)? {
                        Some(built) => built,
                        None => args[0].clone(),
                    };
                    self.bind_str_source_to_dest(mir_bb, dest_local, arg);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `str::to_ascii_lowercase` / `str::replace` are the byte-string
                // methods `StringRepr` already rtypes (`ll_lower`,
                // `ll_replace_chr_chr`). Emit that method call instead of an
                // unregistered `alloc::str` FunctionPath.
                if let Some(method) =
                    self.string_repr_method_name(&reg, args.len(), first_arg_ty.as_ref())
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::Method {
                                name: method.to_string(),
                                receiver_root: Some("str".into()),
                                resolved_path: None,
                                fun_decl_id: None,
                                branch_payloads: None,
                            },
                            args: args.iter().cloned().map(LinkArg::Value).collect(),
                            result_ty: ValueType::Str,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<[S] as Join<&str>>::join(items, sep)` is `sep.join(items)`
                // (`unaryop.py` `method_join`, `rstr.py`
                // `AbstractStringRepr.rtype_method_join`).
                if self.try_lower_slice_join(
                    mir_bb,
                    &reg,
                    &args,
                    first_arg_ty.as_ref().or(const_arg_ty.as_ref()),
                    second_arg_ty.as_ref().or(second_const_arg_ty.as_ref()),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // `Wtf8::from_bytes_unchecked` / `str::from_utf8_unchecked`
                // identity is rewritten to `same_as` after Result-scope /
                // combinator capture (`from_bytes_one_word`).
                // Checked `Wtf8::from_bytes(&[u8]) -> Option<&Wtf8>`:
                // `rutf8.py check_utf8` with `allow_surrogates=True`, then
                // Ok → `Option::Some` of the unchecked identity, Err → None.
                if self.try_lower_wtf8_from_bytes_checked(
                    mir_bb,
                    &reg,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `String::from_utf8_lossy(&[u8]) -> Cow<str>`:
                // `unicodehelper.py str_decode_utf8` replace / U+FFFD arm.
                if self.try_lower_from_utf8_lossy(
                    mir_bb,
                    &reg,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_to_string_lossy(
                    mir_bb,
                    &reg,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_unwrap_or_default_string(
                    mir_bb,
                    &reg,
                    &args,
                    first_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_unwrap_or_gcref(
                    mir_bb,
                    &reg,
                    &args,
                    first_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // Blanket `ToString::to_string` (`alloc::string::<Impl>::to_string`)
                // is `str(value)`: `unaryop.py` `SomeObject.str` annotates a
                // fresh `SomeString()`; `rmodel.py` `Repr.rtype_str` emits
                // `gendirectcall(self.ll_str, v)` (`rstr.py`
                // `AbstractStringRepr.ll_str` for a string). A missing
                // receiver type still takes this arm: the dest is `String`.
                // A Float receiver is excluded: `rfloat.py` `FloatRepr.ll_str`
                // / `floatobject.py` `float_repr` residualizes through
                // `rfloat_call::repr_residual_path`.
                if args.len() == 1
                    && self.is_to_string_path(&reg)
                    && !first_arg_ty.as_ref().is_some_and(|ty| {
                        to_string_receiver_is_float(
                            ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                    })
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                    stamp_as_rstr_str(&res);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::UnaryOp {
                            op: "str".to_string(),
                            operand: args[0].clone(),
                            result_ty: ValueType::Str,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Wtf8::to_wtf8_buf`, `<str>::to_owned`, and a string-family
                // `Clone::clone` on a string-family receiver — each an owned
                // copy of a value that is already the immutable rpy_string in
                // the lifted model, so alias the destination to the receiver
                // instead of emitting an unregistered clone/to_owned.
                if args.len() == 1
                    && (self.is_string_clone_identity(&reg, first_arg_ty.as_ref())
                        || self.is_copy_scalar_or_thin_ptr_clone(&reg, first_arg_ty.as_ref())
                        || self.is_copy_niche_option_clone(&reg, first_arg_ty.as_ref()))
                    // A `Wtf8::to_wtf8_buf` that defines a proven mutable
                    // accumulator is not the ordinary immutable-string copy
                    // this identity arm models.  Its later `push*` calls and
                    // single materialisation spell RPython's
                    // `StringBuilder`; let the builder-ctor arm below emit
                    // `newstringbuilder` plus the seed append.  Otherwise the
                    // identity shortcut binds the accumulator to the source
                    // `SomeString`, and the terminal `build` asks that string
                    // for a builder-only method.
                    && !(self.builder_mode
                        && str_builder_ctor_leaf(self.llbc, &reg).is_some()
                        && self.accumulator_is_builder_mode(dest_local))
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Trait `Clone::clone` of `Vec<T>` whose element word
                // `copy_nonoverlapping` may copy (`rlist.py` `ll_copy` /
                // `ll_arraycopy`), or a tuple `build_clone_shim` lowers
                // field-wise, specialized on the receiver before the call
                // becomes residual `["Clone","clone"]`.
                if args.len() == 1
                    && self.try_lower_trait_clone(
                        mir_bb,
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        dest_local,
                        &args,
                        target,
                    )?
                {
                    return Ok(());
                }
                // `T::default()` for a Copy scalar or thin-pointer `T` is the
                // zero of that kind — an RPython constant, not a residual
                // `core` body.
                if args.is_empty()
                    && self.is_scalar_or_ptr_default(&reg, &call.dest.ty)
                    && let Some(zero) = self.emit_zero_constant_of_ty(bb_id, &call.dest.ty)
                {
                    self.local_var[dest_local] = Some(LocalValue::One(zero));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `String::new` is also a builder-mode ctor
                // (`is_str_builder_owner` includes `String`). Binding the
                // accumulator to `__str_const ""` makes the terminal
                // `build` getattr a SomeString (`name_utf8_mirror`,
                // `PyError::stop_iteration`).
                // A buffer some residual call writes in place is not that
                // constant either ([`str_buffer_is_mutated_in_place`]).
                if args.is_empty()
                    && self.is_string_family_default(&reg, &call.dest.ty)
                    && !(self.builder_mode
                        && str_builder_ctor_leaf(self.llbc, &reg).is_some()
                        && self.accumulator_is_builder_mode(dest_local))
                    && !str_buffer_is_mutated_in_place(self.body, self.llbc, dest_local)
                    && let Some(empty) = self.emit_default_of_ty(bb_id, &call.dest.ty)
                {
                    self.local_var[dest_local] = Some(LocalValue::One(empty));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // A zero-sized std `default` is `lltype.Void`
                // (`ObjectDictStrategy.get_empty_storage`: the `r_dict`
                // hasher has no word). Layout size is the gate; a
                // `Default` with a payload stays a call.
                if args.is_empty() && self.is_void_zst_std_default(&reg, &call.dest.ty) {
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `(*p.add(i)).field` on a named struct pointee is
                // `getinteriorfield` (`rewrite_op_getinteriorfield`). Fusion
                // records the GcArray header and index; an element use
                // mallocs Interior `{ptr, index}`
                // (`rtype_interior_getitem_malloc`). The field use emits
                // `InteriorFieldRead` / `InteriorFieldWrite`. `sub`, a
                // constant index, and a pointer that escapes stay on the
                // `direct_ptradd` path below.
                if self.try_lower_struct_field_ptr_add(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    first_arg_ty.as_ref(),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // Copy-struct `<[T]>::get(s, i)` used only as `get(i)?.field`
                // is `ll_getitem_nonneg` + `getinteriorfield`. The Option
                // dest stays a bounds bool, never a tagged aggregate.
                if self.try_lower_copy_struct_slice_get(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    second_arg_ty.as_ref(),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_fused_option_try_branch(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // `storage[current].field` on a named struct element is
                // `setinteriorfield` (`rewrite_op_setinteriorfield`).
                // `Vec::index_mut` of `Utf8LocElem` is that shape
                // (`rutf8.py` `create_utf8_index_storage`); a residual
                // `index_mut` is not in CallRegistry.
                if self.try_lower_struct_field_vec_index(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    second_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `<(A, B, …) as Default>::default` is `TupleRepr.newtuple`
                // of each element's default: malloc of the tuple GcStruct
                // plus one setfield per item. A residual
                // `core::tuple::<Impl>::default` is not in CallRegistry.
                if args.is_empty()
                    && self.is_tuple_default(&reg, &call.dest.ty)
                    && let Some(tuple) = self.emit_default_of_ty(bb_id, &call.dest.ty)
                {
                    self.local_var[dest_local] = Some(LocalValue::One(tuple));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `CallKind::Trait` `<T as Default>::default` in a copied
                // generic body (a `Clause` rewritten to `TraitImpl`). The
                // impl method is often Opaque on a Struct owner, so
                // `specialized_trait_target` cannot name it; emit the
                // destination's default instead of residual
                // `["Default","default"]`. A Fun Regular path
                // `core::default::Default::default` is the lookalike
                // that stays residual.
                if args.is_empty()
                    && self.is_trait_default_call(&reg)
                    && let Some(value) = self.emit_default_of_ty(bb_id, &call.dest.ty)
                {
                    self.local_var[dest_local] = Some(LocalValue::One(value));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `i64::hash(&v, s)` is `s.write_i64(v)` (`core::hash`).
                if self.try_lower_integer_hash_hash(
                    mir_bb,
                    &reg,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    &args,
                    arg_operands.get(1),
                    target,
                    &spec_bindings,
                )? {
                    return Ok(());
                }
                // `BuildHasherDefault<H>::build_hasher` is `H::default()`.
                if self.try_lower_build_hasher_default_build_hasher(
                    mir_bb,
                    &reg,
                    first_arg_ty.as_ref(),
                    &call.dest.ty,
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                // `Hasher::finish(&state)` is the hasher impl (`ll_hash_int`).
                if self.try_lower_hasher_finish(
                    mir_bb,
                    &reg,
                    first_arg_ty.as_ref(),
                    &call.dest.ty,
                    dest_local,
                    &args,
                    target,
                )? {
                    return Ok(());
                }
                if args.len() == 1 && self.is_const_ptr_as_ref(&reg) {
                    self.alias_dest_to_arg0(dest_local, args[0].clone(), true);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<*mut T>::offset_from` / `<*const T>::offset_from` is
                // address arithmetic: `adr_delta` then int floordiv by
                // `size_of::<T>()` (`llmemory` address ops). A residual
                // call here is a symbolic path hash, not a code address.
                if args.len() == 2
                    && let Some(pointee_size) =
                        self.ptr_offset_from_pointee_size(&reg, first_arg_ty.as_ref())
                {
                    let ptr_int = push_cast_ptr_to_int(&mut self.graph, bb_id, args[0].clone());
                    let origin_int = push_cast_ptr_to_int(&mut self.graph, bb_id, args[1].clone());
                    let delta = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(delta.clone()),
                        kind: OpKind::BinOp {
                            op: "sub".to_string(),
                            lhs: ptr_int,
                            rhs: origin_int,
                            result_ty: ValueType::Int,
                        },
                    });
                    let result = if pointee_size <= 1 {
                        delta
                    } else {
                        let size = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(size.clone()),
                            kind: OpKind::ConstInt(pointee_size),
                        });
                        let quot = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(quot.clone()),
                            kind: OpKind::BinOp {
                                op: "floordiv".to_string(),
                                lhs: delta,
                                rhs: size,
                                result_ty: ValueType::Int,
                            },
                        });
                        quot
                    };
                    self.local_var[dest_local] = Some(LocalValue::One(result));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::ptr::from_ref` / `from_mut` is rustc `return r`
                // (`ptr/mod.rs`). RPython has no reference type separate
                // from `Ptr`; `rptr.py` / `annlowlevel.py specialize_call`
                // emit `cast_pointer` and `jtransform.py
                // rewrite_op_cast_pointer` aliases via `same_as`. Alias
                // here so unique-graph annotate never residualises a host
                // Call the registry does not own.
                if args.len() == 1
                    && regular_call_name_path(&reg, self.llbc)
                        .as_deref()
                        .is_some_and(|name| {
                            let segs: Vec<String> = name
                                .split("::")
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .collect();
                            crate::codewriter::jtransform::is_ptr_from_ref_path(&segs)
                        })
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<*mut T>::add` / `<*const T>::add` / `::sub` is
                // `lltype.direct_ptradd(ptr, unscaled_count)`.  `sub`
                // negates the count.  The pointer's concretetype carries
                // `TO.OF` so `rewrite_op_direct_ptradd` can scale; a char
                // pointer is `CCHARP` and stays unscaled.  A GcArray-item
                // STRUCT (`rordereddict.py` `DICTENTRY`) is that named
                // item when `llmemory.sizeof` matches the pointee.
                // The result is a raw pointer (int kind).
                //
                // Brick-1 accessors and brick-3 getarrayitem `.add`s have
                // their own intercepts later in this match; do not steal
                // those (the items-base collapse aliases to the header
                // because the gcarray descr already folds `base_size`).
                // A `GcArray` item pointer is `InteriorPtrRepr` even when
                // `json_ty_byte_size` is missing: `rewrite_op_direct_ptradd`
                // is raw-only and must not stay a residual `<*T>::add`.
                if let Some(ty) = first_arg_ty.as_ref()
                    && let Some(res) = self.emit_gcarray_item_ptr_offset(bb_id, &reg, &args, ty)
                {
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 2
                    && let Some(pointee_size) =
                        self.ptr_add_pointee_size(&reg, first_arg_ty.as_ref())
                    && !self.ptr_add_has_later_intercept(
                        &reg,
                        args.len(),
                        &arg_locals,
                        first_arg_ty.as_ref(),
                        dest_local,
                    )
                {
                    // `(s as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET)` is
                    // `s.chars` (`rstr.py` `STR`) only when `s` is the rstr
                    // header and the add produces a `u8` pointer. Any other
                    // add/sub of that constant is `rtype_direct_ptradd` with
                    // its displacement.
                    if self.is_string_header_chars_byte_ptr_add(
                        &reg,
                        &arg_locals,
                        &arg_operands,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                    ) {
                        self.alias_dest_to_arg0(dest_local, args[0].clone(), true);
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let offset = if pointee_size == 0 {
                        args[0].clone()
                    } else {
                        let mut count = args[1].clone();
                        if self.ptr_offset_is_sub(&reg) {
                            let neg = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(neg.clone()),
                                kind: OpKind::UnaryOp {
                                    op: "neg".to_string(),
                                    operand: count,
                                    result_ty: ValueType::Int,
                                },
                            });
                            count = neg;
                        }
                        let item = self.ptr_add_item_lltype(first_arg_ty.as_ref(), pointee_size);
                        push_direct_ptradd(&mut self.graph, bb_id, args[0].clone(), count, &item)
                    };
                    self.local_var[dest_local] = Some(LocalValue::One(offset));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `ptr::write(dest, T { .. })` into a GcArray item is
                // `setinteriorfield` per leaf (`rewrite_op_setinteriorfield`).
                // The destination is an `interior_field_alias` or the
                // interior word (`SomeInteriorPtr` / `ty_is_item_pointer`).
                // A scalar write stays the `raw_store` arm below.
                if self.try_lower_interior_aggregate_ptr_write(
                    mir_bb,
                    &reg,
                    &args,
                    &arg_locals,
                    dest_local,
                    target,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                )? {
                    return Ok(());
                }
                // `core::ptr::write` of a Copy scalar or thin pointer is a
                // raw store into the already-allocated object.  An aggregate
                // write is left for `lower_struct_ptr_writes`.
                // A constant value has no place type; its declared type is
                // the store's item type (`jtransform.py Transformer.rewrite_op_raw_store`).
                if args.len() == 2
                    && let Some((item_ty, itemsize, is_item_signed)) = self.ptr_write_store_descr(
                        &reg,
                        second_arg_ty.as_ref().or(second_const_arg_ty.as_ref()),
                    )
                {
                    let offset = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(offset.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::RawStore {
                            base: args[0].clone(),
                            offset,
                            value: args[1].clone(),
                            item_ty,
                            itemsize,
                            is_item_signed,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Option::as_ref` / `Option::as_mut` / `Option::<&T>::copied` /
                // `Option::<T>::cloned` on an `Option` receiver are identities
                // in the lifted value model: `T` and `&T` / `&mut T` are the
                // same value word and the Option tag is unchanged.  Alias the
                // destination instead of emitting a method call the rtyper
                // cannot route on the foreign Option receiver.
                if args.len() == 1
                    && self.is_option_value_identity(&reg, first_arg_ty.as_ref(), &call.dest.ty)
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Tagged `Option<T>::as_ref` / `as_mut` → null-niche
                // `Option<&T>`: Charon leaves `core::option::Option::as_ref`
                // Opaque (`call.py guess_call_kind` residual of a funcobj
                // without a graph). The same disc / payload / null diamond
                // `lower_rbigint_option_as_deref` already emits.
                if args.len() == 1
                    && self.try_lower_tagged_option_as_ref(
                        mir_bb,
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        dest_local,
                        args[0].clone(),
                        target,
                    )?
                {
                    return Ok(());
                }
                // `Option<String>::as_deref` → nullable `Ptr(STR)`: the
                // Some header is `Repr.rtype_str`, as for `String::as_str`.
                if args.len() == 1
                    && self.try_lower_option_of_heap_string_as_deref(
                        mir_bb,
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        dest_local,
                        args[0].clone(),
                        target,
                    )?
                {
                    return Ok(());
                }
                // `Option<Vec<PyObjectRef>>::as_deref` → nullable object
                // GcArray. The Option word is the header address (0 =
                // None); dest is `FixedSizeListRepr` (`rlist.py`).
                if args.len() == 1
                    && self.try_lower_option_of_rust_vec_as_deref(
                        mir_bb,
                        &reg,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                        dest_local,
                        args[0].clone(),
                        target,
                    )?
                {
                    return Ok(());
                }
                // `slice::Iter::copied` on a `Copy` element. The bytearray
                // slice assign feeds `Vec<u8>::splice` with
                // `sequence2.iter().copied()`. The adapter's next value is
                // the iterator's element; alias it so the splice sees the
                // same iterator word.
                if args.len() == 1 && self.is_slice_iter_copied(mir_bb, &reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `s.as_bytes().iter().position(|&b| b == c)` is RPython
                // `str.find(c)` (`LLHelpers.ll_find_char` /
                // `rpython_str_find_char`). The residual FunDecl is an
                // empty GraphCache stub; mergeinputargs of its iterator
                // slot unions every callsite.
                if args.len() == 2
                    && self.try_lower_str_view_iter_position(
                        mir_bb,
                        &reg,
                        &args,
                        dest_local,
                        dest_class_ty,
                        target,
                        second_arg_ty.as_ref(),
                    )?
                {
                    return Ok(());
                }
                // Workspace `Index::index` / `IndexMut::index_mut`
                // impls (`FixedObjectArray` and friends) bottom out at
                // raw-slice construction (`as_mut_slice` →
                // `from_raw_parts`), which has no graph lowering.  The
                // callsite is RPython's getarrayitem: lower it as an
                // eager `ArrayRead` for value uses (`x = arr[i]`
                // desugars to `x = *index(&arr, i)` and the `Deref`
                // read collapses to the bound element), and record the
                // `(base, index)` pair so the paired `*p = v` write
                // (`arr[i] = v` desugar) emits `ArrayWrite` from the
                // `emit_projection_write` `Deref` arm. Fixed arrays and
                // `Vec<T>::index` / `Vec<T>::index_mut`
                // ([`is_array_index_call`] / [`is_vec_index_call`]) lower
                // identically. The resized-list indirection for Vec is
                // supplied downstream by the repr-dispatched `getitem` /
                // `setitem`, not here.
                //
                // `Vec<T>::index_mut` yields a `&mut T`; binding
                // `local_var[dest]` to the element value is sound only when
                // that borrow is consumed by a single in-place deref
                // (`*p` read or `*p = v` write) and never escapes as a
                // pointer.  Unlike the `pyre_`-fenced workspace types, std
                // `Vec::index_mut` matches any `Vec` in the crate, so the
                // mutable leaf is gated on the [`add_dest_used_only_as_single_deref`]
                // escape guard (a failing shape stays residual — safe).  The
                // read leaf (`index`, a value copy) needs no such guard.
                let workspace_index = self.is_workspace_index_call(&reg);
                let array_index = self.is_array_index_call(&reg, second_arg_ty.as_ref());
                // `&vec[..]` / `&mut vec[..]` is Rust's whole-list borrowed
                // view (`Index<RangeFull>`). RPython has no borrow wrapper:
                // both sides are the same `SomeList` value.  Preserve that
                // identity before the scalar element arm; Range/RangeFrom/
                // RangeTo remain real getslice operations.
                //
                // `Vec<PyObjectRef>[..]` is [`Self::try_lower_object_vec_whole_list_view`].
                if args.len() == 2 && is_vec_rangefull_index_regular(&reg, self.llbc) {
                    // A `Vec` of raw pointers is an address (`getkind` int).
                    // The slice view is `lltype.cast_int_to_ptr`.
                    // `Vec<PyObjectRef>` already took the whole-list arm above.
                    let object_vec = first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_object_pointer_rust_vec(ty, self.llbc));
                    if !object_vec
                        && borrow_pointee_is_ptr_slice(&call.dest.ty, self.llbc, self.gc_struct_ids)
                    {
                        let casted = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(casted.clone()),
                            kind: cast_int_to_ptr_call(args[0].clone()),
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(casted));
                    } else {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `&vec[k..]` of a raw-pointer Vec is the same address
                // view as RangeFull, offset by `k` items
                // (`lltype.direct_ptradd`). The getslice rewrite declines
                // an Int-banked receiver (`arraylen_gc` of the header).
                if args.len() == 2 && is_vec_rangefrom_index_regular(&reg, self.llbc) {
                    let object_vec = first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_object_pointer_rust_vec(ty, self.llbc));
                    let start = self
                        .slice_index_rangefrom_sites
                        .iter()
                        .find(|site| site.range_result == args[1])
                        .map(|site| site.start.clone())
                        .or_else(|| self.rangefrom_start_of(&args[1]));
                    // `Vec<*mut PyObject>[k..]` is `l[start:]`
                    // (`ll_listslice_startonly`). Whole-list RangeFull
                    // already copies into a GcArray; the suffix is that
                    // copy plus the existing getslice marker.
                    if object_vec
                        && vec_index_regular_unchecked_leaf(&reg, self.llbc) == Some("index")
                        && let Some(start) = start.clone()
                    {
                        let view = self.emit_path_call(
                            mir_bb,
                            "pyre_object::gc_roots::gcarray_from_pyobject_vec",
                            vec![args[0].clone()],
                            ValueType::Ref(None),
                        );
                        let bb_id = self.emit_bb(mir_bb);
                        let dest_ty = {
                            let local = self.body.locals.locals.get(dest_local).ok_or_else(|| {
                                LowerError::Unsupported(format!(
                                    "bb{mir_bb}: object vec RangeFrom dest local {dest_local} is missing"
                                ))
                            })?;
                            clone_tyref(&local.ty)
                        };
                        if let Some(list_root) = object_pointer_slice_list_root(&dest_ty, self.llbc)
                            .or_else(|| object_pointer_slice_list_root(&call.dest.ty, self.llbc))
                            .or_else(|| {
                                first_arg_ty
                                    .as_ref()
                                    .and_then(|ty| object_vec_item_as_list_root(ty, self.llbc))
                            })
                        {
                            let list = self.narrow_value_to_instance_root(
                                bb_id,
                                crate::model::LinkArg::Value(view),
                                &list_root,
                            );
                            let list_var = list
                                .as_variable()
                                .expect("cast_instance of a Variable stays a Variable")
                                .clone();
                            let sliced =
                                self.emit_object_vec_getslice_rangefrom(bb_id, list_var, start);
                            self.local_var[dest_local] = Some(LocalValue::One(sliced));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                    }
                    if !object_vec
                        && borrow_pointee_is_ptr_slice(&call.dest.ty, self.llbc, self.gc_struct_ids)
                        && let Some(start) = start
                    {
                        let casted = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(casted.clone()),
                            kind: cast_int_to_ptr_call(args[0].clone()),
                        });
                        let word = crate::layout::target_word_size() as i64;
                        let item = item_lltype_for_size(word);
                        let offset =
                            push_direct_ptradd(&mut self.graph, bb_id, casted, start, &item);
                        self.local_var[dest_local] = Some(LocalValue::One(offset));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // RPython's UTF-8 carrier is a byte string. A Rust
                // `as_bytes()[i]` over the frontend's string identity is
                // therefore `ord(s[i])`, not a list/array element load and
                // not unicode code-point indexing. Keep it as a synthetic
                // marker until the flowspace adapter can create the Char
                // intermediate required by `ord`.
                if args.len() == 2
                    && (self.graph.name.ends_with("::copied_byte_vec")
                        || first_arg_is_string_byte_view)
                    && self.is_slice_scalar_index_call(&reg, second_arg_ty.as_ref())
                    && !self.is_slice_scalar_index_mut_call(&reg)
                {
                    if let Some(src) = self.take_string_repr_gcref(&args[0]) {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        let byte_copy = self.graph.name.ends_with("::copied_byte_vec");
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::Call {
                                target: CallTarget::function_path(["__string_byte_getitem"]),
                                args: crate::model::call_args(vec![src, args[1].clone()]),
                                // `ord` returns RPython Signed. The byte-copy
                                // helper stores `u8`, so that graph's read is
                                // unsigned. Rust's `u8` spelling is otherwise
                                // representation detail here.
                                result_ty: if byte_copy {
                                    ValueType::Unsigned
                                } else {
                                    ValueType::Int
                                },
                            },
                        });
                        // No `index_elem_alias` entry.  That table exists so a
                        // paired `*p = v` becomes an `ArrayWrite` over the same
                        // base, and this base is a `StringRepr` value — upstream
                        // has no `setitem` on one (`rstr.py` offers only
                        // `ll_str2mutable` / `mutable_str` for writes), so the
                        // write half cannot exist.  The arm is already guarded by
                        // `!is_slice_scalar_index_mut_call`, but recording an
                        // alias whose pairing would mint an op RPython does not
                        // have is a latent illegal-op source, and it also feeds
                        // `compute_index_write_extra_live`'s liveness reasoning.
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `as_bytes()[a..b]` / `w_bytearray_data(buf)[p..p+count]`
                // is `getslice` of the byte-string view (`RStringIO.read`
                // `__bigbuffer[p:p+count]`). Emit the `__getslice_*`
                // marker here so the dest is the copied `[u8]` array
                // (`ll_listslice_startstop`), not a Rust interior
                // subslice whose `arraylen_gc` would load payload bytes
                // as a length. Do not mark that dest a string byte view:
                // `strlen` / string `eq` expect a `W_UnicodeObject`, and
                // this dest is the slice object. `ArrayLen` on the
                // getslice result is the length of `[a..b]`.
                if args.len() == 2
                    && first_arg_is_string_byte_view
                    && self.is_slice_index_path(&reg)
                    && !self.is_slice_scalar_index_call(&reg, second_arg_ty.as_ref())
                    && let Some((leaf, getslice_args)) =
                        self.string_byte_view_getslice_args(&args[0], &args[1])
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                specialization: crate::parse::GraphSpecialization::Regular,
                                segments: vec![leaf.to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(getslice_args),
                            result_ty: ValueType::Ref(None),
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `ArrayRead` addresses its element as `base + index *
                // itemsize`.  A scalar host element carries its spelling as
                // the array identity so the descr computes the exact width;
                // a thin pointer, or a source value translated to RPython's
                // one-word GC pointer repr, needs only that pointer identity.
                // Any other inline Rust ADT falls through to the residual
                // call: assigning it a target-word stride would be false.
                // The workspace arm asks nothing: its `pyre_` fence admits
                // exactly the three element banks named below, all one word.
                let element_node = tyref_index_element_node(&call.dest.ty, self.llbc);
                let element_scalar =
                    element_node.and_then(|elem| json_ty_scalar_element_spelling(elem, self.llbc));
                // A string-family or tuple element gets NO spelling here, even
                // though `StringRepr.lowleveltype = Ptr(STR)` (`rstr.py`,
                // `StringRepr`) and `TUPLE_TYPE` (`rtuple.py`) really are one
                // GC pointer inside an RPython list.  Those describe the repr
                // of a list the translation BUILDS; a host Rust container
                // that no translation replaces still strides over its real
                // memory.  `&str` is two words there, `String`/`Wtf8Buf`
                // three, and `(Wtf8Buf, PyObjectRef)` four, so naming any of
                // them a one-word item reads the wrong address from the
                // second element on.  A translated `Vec<String>` is that
                // built list (`translated_str_vec_index` below) and mints
                // `STRING_GCREF_GCARRAY_TYPE_ID` without asking here.  The
                // managed `GcArray(GCREF)` of a string list — the other
                // container that IS one word per item — is read through
                // [`Self::is_string_items_elem_ptr_add`].  Routing a host
                // container through the same `[str]` identity would also
                // alias it into that array's `_cache_array` slot.
                let element_spelling = element_scalar;
                // A `&[PyObjectRef]` is `Ptr(GcArray(Ptr(PyObject)))` in the
                // translated type model — the block a gateway wrapper's
                // argument array is built as — so it names that ARRAY like
                // every other access to it.  A `Vec` stays a host container.
                let slice_object_element = self
                    .is_slice_scalar_index_call(&reg, second_arg_ty.as_ref())
                    && element_node.is_some_and(|elem| json_ty_is_objectptr(elem, self.llbc));
                // `Option<Box<T>>` (and the other null niches) is one pointer
                // word: `None` is null, `Some` is the payload. Indexing it
                // as a residual `Vec::index_mut` hands a virtualizable array
                // to a call, which `jtransform.py` rejects.
                let element_is_niche_option =
                    element_node.is_some_and(|elem| json_ty_is_niche_option_word(elem, self.llbc));
                let element_is_addressable = element_spelling.is_some()
                    || element_node
                        .is_some_and(|elem| json_ty_is_thin_pointer_element(elem, self.llbc))
                    || element_is_niche_option;
                let one_word_vec_item = first_arg_ty
                    .as_ref()
                    .and_then(|ty| rust_vec_one_word_copy_struct_item(ty, self.llbc));
                let one_word_vec_item_ty = first_arg_ty
                    .as_ref()
                    .and_then(|ty| rust_vec_item_tyref(ty, self.llbc));
                // A translated `Vec<String>` / `Vec<Wtf8Buf>` is `ListRepr` of
                // `SomeString` (`project_struct_field_type` maps the
                // string-family element to `s_str0`, then `Vec<` to
                // `SomeList`). Host `String` is three words, so it has no
                // `element_spelling` above; the list's items are one GCREF
                // each (`StringRepr`). Scalar `Vec::index` therefore emits
                // the same `ArrayRead` / `getitem` as any other `ListRepr`
                // (`rlist.py` `AbstractBaseListRepr.rtype_getitem` /
                // `ll_getitem_fast`) with `item_ty = Str`, on the list
                // itself — never the host buf pointer. A rust-heap
                // `{cap, ptr, len}` `Vec<String>` is not that list: dest
                // `&String` is still string-family, so the interpolant of
                // the receiver is the proof.
                let translated_str_vec_index = args.len() == 2
                    && self.is_vec_index_call(&reg, second_arg_ty.as_ref())
                    && tyref_is_string_family(&call.dest.ty, self.llbc)
                    && !crate::front::mir::interpolant_is_rust_heap_vec_string(
                        &self.graph,
                        &args[0],
                    );
                let vable_array_var = (args.len() == 2)
                    .then(|| declared_vable_array_var(&self.graph, &args[0]))
                    .flatten();
                // A declared virtualizable array is `setarrayitem_vable` /
                // `getarrayitem_vable`. Leaving `Vec::index_mut` as a call
                // makes the trace abort on a symbolic residual, and the
                // bounds check belongs on the array op as a guard.
                let index_leg = args.len() == 2
                    && (workspace_index
                        || vable_array_var.is_some()
                        || (array_index
                            && (!is_array_index_mut_call(
                                &reg,
                                second_arg_ty.as_ref(),
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            ) || index_mut_result_is_element(
                                self.llbc, self.body, dest_local,
                            )))
                        || (self.is_vec_index_call(&reg, second_arg_ty.as_ref())
                            && (!is_vec_index_mut_call(
                                &reg,
                                second_arg_ty.as_ref(),
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            ) || index_mut_result_is_element(
                                self.llbc, self.body, dest_local,
                            )))
                        || (self.is_slice_scalar_index_call(&reg, second_arg_ty.as_ref())
                            && (!self.is_slice_scalar_index_mut_call(&reg)
                                || add_dest_used_only_as_single_deref(
                                    self.llbc, self.body, dest_local,
                                ))));
                // The element kind and the ARRAY identity are decided above the
                // gate, not at the emit below, because the gate turns on the
                // identity: minting one is one of the two ways the element's
                // width reaches the descr.  One expression has to answer both
                // questions or a later edit desynchronises them, admitting an
                // element whose width the descr never learns.
                //
                // `Index::index(_mut)` returns `&T`/`&mut T`, while RPython's
                // getarrayitem returns `T`.  Preserve that pointee kind:
                // treating the reference wrapper itself as the item makes an
                // integer Vec load flow into `int_mul/ri>i`.
                //
                // The `pyre_`-fenced workspace arm has exactly three element
                // banks — `FixedObjectArray`, `IntArray`, `FloatArray` — so a
                // `*mut PyObject` element there IS the length-prefixed object
                // block that `set_ref` and the `swap` decomposition name, and
                // this read has to share their descr or a cached element
                // survives their store.  An object-pointer slice is that
                // block too (`slice_object_element`).  The `Vec<T>` leg reaches
                // object pointers that are not that block, and it keeps the
                // identity-less descr, which `arraydescrof_concrete` mints
                // locally without a cache publish.
                //
                // Unlike the `swap` arm, the item kind is sound evidence here.
                // The `Ref(None)` fallback that forced `swap` onto a positive
                // `output_type_is_objectptr` proof is reached when
                // `monomorphize:false` leaves a `TypeVar` at the call site; the
                // impls behind this arm are non-generic inherent/trait impls on
                // three concrete types, so `call.dest.ty` is a resolved
                // associated `Output` at every one and never lands on that
                // fallback.
                //
                // Outside that arm the element is whatever the receiver spells,
                // and an int-banked one narrower than 8 bytes needs its
                // identity for `get_type_flag` to be reachable at all
                // ([`narrow_item_array_type_id`]); a `Vec<u8>` read strides by
                // 8 without it.
                let index_element = index_leg.then(|| {
                    if translated_str_vec_index {
                        return (
                            ValueType::Str,
                            Some(STRING_GCREF_GCARRAY_TYPE_ID.to_string()),
                        );
                    }
                    let item_ty = tyref_deref_value_type_with(
                        &call.dest.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    );
                    // The `pyre_`-fenced workspace arm has exactly three
                    // element banks — `FixedObjectArray`, `IntArray`,
                    // `FloatArray` — so a `*mut PyObject` element there IS
                    // the length-prefixed object block that `set_ref` and the
                    // `swap` decomposition name, and this read has to share
                    // their descr or a cached element survives their store.
                    // An object-pointer slice is that block too
                    // (`slice_object_element`).  The `Vec<T>` leg reaches
                    // object pointers that are not that block, and it keeps
                    // the identity-less descr, which `arraydescrof_concrete`
                    // mints locally without a cache publish.
                    //
                    // Unlike the `swap` arm, the item kind is sound evidence
                    // here.  The `Ref(None)` fallback that forced `swap` onto
                    // a positive `output_type_is_objectptr` proof is reached
                    // when `monomorphize:false` leaves a `TypeVar` at the call
                    // site; the impls behind this arm are non-generic
                    // inherent/trait impls on three concrete types, so
                    // `call.dest.ty` is a resolved associated `Output` at
                    // every one and never lands on that fallback.
                    let array_type_id = if workspace_index {
                        matches!(item_ty, ValueType::Ref(_))
                            .then(|| OBJECT_REF_GCARRAY_TYPE_ID.to_string())
                    } else if array_index {
                        first_arg_ty.as_ref().and_then(|ty| {
                            let spelling = match tyref_reference_layout_string_with(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            ) {
                                Some(spelling) => spelling,
                                None => tyref_to_ast_string(ty, self.llbc),
                            };
                            fixed_array_index_identity(false, &spelling).0
                        })
                    } else if self.is_vec_index_call(&reg, second_arg_ty.as_ref())
                        && !reaches_declared_vable_array(&self.graph, &args[0])
                    {
                        // The buffer is headerless. `[u8]` is the length-prefixed
                        // byte block, so a Vec of an addressable element keeps
                        // its own identity: element `u8`, `nolength`, cache key
                        // distinct from `[u8]`. A multi-word element has no
                        // width in that string, so the call stays residual.
                        // A declared virtualizable array keeps the length-prefixed
                        // descr the vable protocol already uses.
                        if element_is_addressable || element_spelling.is_some() {
                            first_arg_ty
                                .as_ref()
                                .map(|ty| tyref_to_ast_string(ty, self.llbc))
                                .filter(|identity| !identity.starts_with("??"))
                        } else {
                            None
                        }
                    } else {
                        // `get_array_descr` keys the descr cache on the ARRAY
                        // lltype, so two sites naming the same element name the
                        // same array — which is what lets the width travel.
                        // A thin-pointer element stays unnamed: it is the one
                        // shape the identity-less mint already sizes right.
                        //
                        // The element spelling is the authority wherever it
                        // resolves, so only one name reaches the cache key for
                        // a given element.  Where it does not resolve, an
                        // int-banked receiver can still say what it holds:
                        // `arraydescrof_concrete`'s identity-less arm has no
                        // element name to hand `get_type_flag` and banks every
                        // non-`Ref` element at 8 bytes, so a narrow int read
                        // through such a receiver would stride past its
                        // neighbours.
                        slice_object_element
                            .then(|| {
                                slice_array_type_id("*mut PyObject")
                                    .expect("object-pointer slice names the object gcarray")
                            })
                            .or_else(|| element_spelling.as_deref().and_then(slice_array_type_id))
                            .or_else(|| {
                                if !matches!(
                                    item_ty,
                                    ValueType::Int | ValueType::Unsigned | ValueType::Bool
                                ) {
                                    return None;
                                }
                                first_arg_ty.as_ref().and_then(|ty| {
                                    narrow_item_array_type_id(
                                        ty,
                                        self.llbc,
                                        &self.raw_alloc_flavor_structs,
                                    )
                                })
                            })
                    };
                    (item_ty, array_type_id)
                });
                // `ArrayRead` addresses its element as `base + index *
                // itemsize`, so the op is sound only where that itemsize is the
                // element's real width.  Two disjoint proofs supply it:
                //
                // * the ARRAY identity minted above, which gives
                //   `arraydescrof_concrete` an element name to hand
                //   `get_type_flag` and so stamps the true width — this is the
                //   narrow-int case, `Vec<u8>` striding 1 and `Vec<i16>` 2;
                // * `element_is_addressable`, for an element the identity-less
                //   descr already describes: a scalar names its own spelling,
                //   and a thin pointer IS the one target word that arm assumes.
                //
                // An element neither proof can name falls through to the
                // residual call, where Rust computes the address itself.
                // `ValueType` cannot stand in for either: `Unsigned` is one
                // width-less variant spanning `u8` through `usize`, and every
                // non-primitive shape flattens to `Ref(None)`, so a `Vec<u8>`
                // and a `Vec<String>` are indistinguishable there while
                // striding 1 and 24 bytes.  The workspace arm needs no proof:
                // its `pyre_` fence admits exactly the three element banks
                // named above, all of them one word.
                if let Some((item_ty, array_type_id)) = index_element
                    && (workspace_index
                        || array_type_id.is_some()
                        || element_is_addressable
                        || one_word_vec_item.is_some())
                {
                    let mut array_type_id = array_type_id;
                    // `Box<[u8]>[i]` addresses the data word (`rffi.CArray`,
                    // `cpu.arraydescrof`). `[u8]` is length-prefixed; the fat
                    // box is not. A list view of a W2 owner stays the list
                    // (`rlist.py` `ll_getitem_nonneg`).
                    let fat_data = if first_arg_is_list_view {
                        None
                    } else {
                        self.fat_component(bb_id, &args[0], crate::model::VecFieldPart::FatData)
                    };
                    if fat_data.is_some() {
                        let receiver = first_arg_ty
                            .as_ref()
                            .map(|ty| tyref_to_ast_string(ty, self.llbc));
                        let remapped = element_spelling
                            .as_deref()
                            .and_then(crate::front::typestr::fat_box_array_id)
                            .or_else(|| {
                                array_type_id
                                    .as_deref()
                                    .and_then(crate::front::typestr::fat_box_array_id)
                            })
                            .or_else(|| {
                                receiver
                                    .as_deref()
                                    .and_then(crate::front::typestr::fat_box_array_id)
                            });
                        if let Some(id) = remapped {
                            array_type_id = Some(id);
                        }
                    }
                    // `&frame.items[i]` is a bounds-checked index (`nolength:
                    // false` below). When `items` is a declared virtualizable
                    // array, the address mark would keep the field read out of
                    // `vable_array_vars` and the index would stay a plain
                    // `getarrayitem_gc`. A fat box is not that array.
                    let vable_array = if fat_data.is_some() {
                        false
                    } else if let Some(root) = &vable_array_var {
                        self.release_declared_vable_array_address(root)
                    } else {
                        self.release_declared_vable_array_address(&args[0])
                    };
                    // Name the field-read variable. A later deref is not the
                    // key `vable_array_vars` stores, so `setarrayitem` would
                    // miss the virtualizable rewrite and write the header.
                    // A `Vec` of one-word items has a raw item buffer.  An
                    // inline field keeps the `(base, field)` read of its
                    // buffer word, now an address (`Int`); any other receiver
                    // is the header address, read and written through
                    // `ll_vec_getitem_fast` / `ll_vec_setitem_fast`.
                    let plain_vec_index = vable_array_var.is_none()
                        && !vable_array
                        && self.is_vec_index_call(&reg, second_arg_ty.as_ref())
                        && !reaches_declared_vable_array(&self.graph, &args[0])
                        && !translated_str_vec_index;
                    let rust_vec_kind = plain_vec_index
                        .then(|| {
                            first_arg_ty
                                .as_ref()
                                .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                        })
                        .flatten();
                    // `rlist.py` `rtype_setitem` / `ll_setitem_fast`: the
                    // receiver is the list header (`args[0]`), including an
                    // inline GC field whose header words are Int.
                    let rust_vec_header = rust_vec_kind;
                    let rust_vec_field_buf = (plain_vec_index && rust_vec_header.is_none())
                        .then(|| {
                            inline_vec_field_part(
                                &mut self.graph,
                                bb_id,
                                &args[0],
                                crate::model::VecFieldPart::Buf,
                                ValueType::Int,
                            )
                        })
                        .flatten();
                    let array_base = if let Some(data) = fat_data {
                        data
                    } else if let Some(root) = &vable_array_var {
                        root.clone()
                    } else if rust_vec_header.is_some() {
                        args[0].clone()
                    } else if let Some(buf) = rust_vec_field_buf {
                        buf
                    } else if plain_vec_index {
                        self.retarget_vec_part(bb_id, &args[0], crate::model::VecFieldPart::Buf)
                    } else {
                        args[0].clone()
                    };
                    // A trait-associated `Index::Output` can stay a TypeVar
                    // in this call's destination even though the workspace
                    // gate has resolved the concrete receiver. In that case
                    // `result_narrow_root` cannot recover the pointee name,
                    // but the canonical object-array identity is already the
                    // positive proof that the element is `PyObjectRef` (the
                    // int/float workspaces have non-Ref banks). String-list
                    // getitem is `rlist.py` `AbstractBaseListRepr.recast`
                    // after a GCREF-backed `getarrayitem`: the `"str"`
                    // string root is identity on an already-String operand
                    // and dest-Str of Instance. A class root would drop
                    // `Str`.
                    let item_narrow_root =
                        if array_type_id.as_deref() == Some(STRING_GCREF_GCARRAY_TYPE_ID) {
                            Some("str".to_string())
                        } else {
                            result_narrow_root.clone().or_else(|| {
                                (array_type_id.as_deref() == Some(OBJECT_REF_GCARRAY_TYPE_ID))
                                    .then(|| "PyObject".to_string())
                            })
                        };
                    // `ll_setitem_fast` stores the item and does not read the
                    // old one. A write-only `index_mut` emits no `list.getitem`
                    // / `ArrayRead` and no element constant. The alias still
                    // names the base and index for the later
                    // `ll_vec_setitem_fast`. The fresh Variable keeps
                    // `local_var` bound so `mem_slot` answers `MemSlot::Index`;
                    // it is not the loaded item, and `edge_args` does not pass
                    // it.
                    let write_only = rust_vec_header.is_some()
                        && add_dest_used_only_as_single_write_deref(
                            self.llbc, self.body, dest_local,
                        );
                    let mut res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let element_is_pointer_word = self.var_tracks_pointer_word_array(&args[0]);
                    if !write_only && (element_is_pointer_word || element_is_niche_option) {
                        self.pointer_word_vars.insert(res.clone());
                    }
                    let item_ty = if element_is_pointer_word || element_is_niche_option {
                        ValueType::Ref(None)
                    } else {
                        item_ty
                    };
                    let getitem_result_ty = one_word_vec_item
                        .as_ref()
                        .map(|item| item.word_value_type())
                        .unwrap_or_else(|| item_ty.clone());
                    if !write_only {
                        let read = match rust_vec_header {
                            Some(kind) => OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: rust_vec_helper_segments(
                                        majit_ir::rvec::VecOp::GetItem,
                                        kind,
                                    ),
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![
                                    array_base.clone(),
                                    args[1].clone(),
                                ]),
                                result_ty: getitem_result_ty.clone(),
                            },
                            None => OpKind::ArrayRead {
                                base: array_base.clone(),
                                index: args[1].clone(),
                                item_ty: getitem_result_ty.clone(),
                                array_type_id: array_type_id.clone(),
                                array: None,
                                nolength: crate::front::typestr::nolength_from_array_type_id(
                                    array_type_id.as_deref(),
                                ),
                                gckind: crate::front::typestr::gckind_from_array_type_id(
                                    array_type_id.as_deref(),
                                ),
                                pure: false,
                                taken_by_address: false,
                            },
                        };
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: read,
                        });
                        if let (Some(item), Some(item_tyref)) =
                            (one_word_vec_item.as_ref(), one_word_vec_item_ty.as_ref())
                        {
                            res = self.wrap_one_word_struct_item(mir_bb, res, item, item_tyref)?;
                        }
                    }
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: array_base,
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: args[1].clone(),
                            captured_operands: array_index,
                            item_ty,
                            array_type_id,
                            rust_vec: rust_vec_header,
                            list_root: None,
                            no_element: write_only,
                        },
                    );
                    // This intercept returns before the generic call-result
                    // tail below.  Repeat its registered-pointee narrow so
                    // `rlist.py:recast` exposes the concrete W_Root-equivalent
                    // repr after the GCREF-backed getarrayitem.
                    if write_only {
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                        self.drop_unvalued_index_local(dest_local);
                    } else if one_word_vec_item.is_some() {
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else if let Some(root) = item_narrow_root {
                        let narrowed = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(narrowed.clone()),
                            kind: crate::model::cast_instance_call(root, res),
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(narrowed));
                    } else {
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `*items_block_items_base(block).add(idx)` — a list /
                // tuple element load or store through an `ItemsBlock`
                // items pointer.  The same getarrayitem / setarrayitem
                // decomposition as the workspace `Index` arm above, but
                // reached through a raw `.add` whose base traces to the
                // header-returning accessor (brick 1) rather than
                // `Index::index`: emit an `ArrayRead` for `x = *p` (the
                // `Deref` read collapses to the bound element) and record
                // the `(base, index)` pair so a paired `*p = v` write
                // emits `ArrayWrite` from `emit_projection_write`'s
                // `Deref` arm.  The gate ([`is_list_items_elem_ptr_add`])
                // requires the `.add` result be dereferenced exactly once
                // and never escape as a raw pointer, so the residual
                // pointer-walking callers (`object_insert` / `_remove` /
                // `_splice`) keep their `add` and fall to the legacy
                // walker.
                //
                // A string list stores the same block, but its item is `str`:
                // `getarrayitem` reads the GCREF word and `rlist.py`
                // `AbstractBaseListRepr.recast` casts it back. The base is
                // erased before the `[str]` view, so the two item types never
                // share a ListDef.
                if self.is_string_items_elem_ptr_add(
                    &reg,
                    args.len(),
                    &arg_locals,
                    first_arg_ty.as_ref(),
                    dest_local,
                ) {
                    let array_type_id = STRING_GCREF_GCARRAY_TYPE_ID.to_string();
                    let base = self.narrow_gcref_items_to_str_list(bb_id, args[0].clone());
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayRead {
                            base,
                            index: args[1].clone(),
                            item_ty: ValueType::Str,
                            nolength: crate::front::typestr::nolength_from_array_type_id(Some(
                                &array_type_id,
                            )),
                            gckind: crate::front::typestr::gckind_from_array_type_id(Some(
                                &array_type_id,
                            )),
                            array_type_id: Some(array_type_id.clone()),
                            array: None,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: args[0].clone(),
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: args[1].clone(),
                            captured_operands: false,
                            item_ty: ValueType::Str,
                            array_type_id: Some(array_type_id),
                            rust_vec: None,
                            list_root: None,
                            no_element: false,
                        },
                    );
                    let item =
                        self.narrow_value_to_instance_root(bb_id, LinkArg::Value(res), "str");
                    self.local_var[dest_local] = Some(LocalValue::One(
                        item.as_variable()
                            .expect("a string getitem stays a Variable")
                            .clone(),
                    ));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if self.is_list_items_elem_ptr_add(
                    &reg,
                    args.len(),
                    &arg_locals,
                    first_arg_ty.as_ref(),
                    dest_local,
                ) {
                    // The accessor returns a pointer to the element pointer,
                    // null when the block is null. That word is a classdef-less
                    // instance, and `getitem` on it rewrites to
                    // `getattr("__getitem__")` (`getitem_SomeInstance`). The
                    // descr key stays `OBJECT_REF_GCARRAY_TYPE_ID`; the list
                    // spelling is the element class, which
                    // `project_struct_field_type` models as `SomeList`
                    // (`ll_getitem_fast`, `rlist.py`).
                    let list_root = first_arg_ty
                        .as_ref()
                        .and_then(|ty| object_ref_items_list_root(ty, self.llbc));
                    let base = match list_root.as_deref() {
                        Some(root) => self
                            .narrow_value_to_instance_root(bb_id, args[0].clone().into(), root)
                            .as_variable()
                            .expect("a materialized object-items base stays a Variable")
                            .clone(),
                        None => args[0].clone(),
                    };
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayRead {
                            base: base.clone(),
                            index: args[1].clone(),
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: base,
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: args[1].clone(),
                            captured_operands: false,
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            rust_vec: None,
                            list_root,
                            no_element: false,
                        },
                    );
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Scalar twin of the object-items arm above:
                // `*typed_items_block_items_base(block).cast::<i64|f64>()
                // .add(idx)` is RPython's getarrayitem on
                // `GcArray(Signed|Float)`. The accessor has already collapsed
                // its interior pointer to the block header, so use the typed
                // array identity to restore both header offset and item bank.
                // The shared escape gate proves the `.add` result is consumed
                // by exactly one dereference and never used as a raw pointer.
                if let Some((item_ty, array_type_id)) = self.typed_items_elem_ptr_add(
                    &reg,
                    args.len(),
                    &arg_locals,
                    first_arg_ty.as_ref(),
                    dest_local,
                ) {
                    let base = self
                        .narrow_value_to_instance_root(
                            bb_id,
                            args[0].clone().into(),
                            &array_type_id,
                        )
                        .as_variable()
                        .expect("a materialized typed-items base stays a Variable")
                        .clone();
                    // `hop.inputargs(r_ptr, lltype.Signed)` (`rptr.py`
                    // `pairtype(PtrRepr, IntegerRepr).rtype_getitem`;
                    // `rordereddict.py` `ll_dict_lookup` `indexes[intmask(i)]`).
                    let mut index = args[1].clone();
                    if arg_locals
                        .get(1)
                        .copied()
                        .flatten()
                        .and_then(|local| self.body.locals.locals.get(local))
                        .is_some_and(|loc| {
                            matches!(self.value_type_of(&loc.ty), ValueType::Unsigned)
                        })
                    {
                        let (kind, signed) = signedness_retype_op(&mut self.graph, index, true);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(signed.clone()),
                            kind,
                        });
                        index = signed;
                    }
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayRead {
                            base: base.clone(),
                            index: index.clone(),
                            item_ty: item_ty.clone(),
                            array_type_id: Some(array_type_id.clone()),
                            array: None,
                            nolength: crate::front::typestr::nolength_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            gckind: crate::front::typestr::gckind_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: base,
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: index,
                            captured_operands: false,
                            item_ty,
                            array_type_id: Some(array_type_id),
                            rust_vec: None,
                            list_root: None,
                            no_element: false,
                        },
                    );
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `*slice.as_ptr().add(i)` on a shared `&[u8]` is a
                // one-byte `raw_load` of the window (`CCHARP`); on
                // `&mut [u8]` it is `getarrayitem` on the list of
                // unsigned. A W1 `as_bytes()` view keeps
                // `__string_byte_getitem`.
                if let Some((item_ty, array_type_id)) = self.u8_slice_elem_ptr_add(
                    &reg,
                    args.len(),
                    &arg_locals,
                    first_arg_ty.as_ref(),
                    dest_local,
                ) {
                    let window_load = first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| raw_ptr_u8_is_const(ty, self.llbc));
                    // A `u8` element is `CHAR` (`Signed`). `Unknown` banks
                    // as `'r'` and `rewrite_op_raw_load` wraps the byte.
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    // The add traces to `<[u8]>::as_ptr`. Recover the STR
                    // even when the block-entry byte-view mark missed a
                    // forward edge (`merge_string_byte_view_state` skips
                    // not-yet-lowered successors). `&mut [u8]` has no STR
                    // and stays `ArrayRead`.
                    let (base, recovered_str) = match self.take_string_repr_gcref(&args[0]) {
                        Some(recovered) => (recovered, true),
                        None => (args[0].clone(), false),
                    };
                    let kind = if first_arg_is_string_byte_view || recovered_str {
                        OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__string_byte_getitem".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![base.clone(), args[1].clone()]),
                            result_ty: ValueType::Int,
                        }
                    } else if window_load {
                        OpKind::RawLoad {
                            base: args[0].clone(),
                            offset: args[1].clone(),
                            item_ty: ValueType::Unsigned,
                            itemsize: 1,
                            is_item_signed: false,
                        }
                    } else {
                        OpKind::ArrayRead {
                            base: base.clone(),
                            index: args[1].clone(),
                            item_ty: item_ty.clone(),
                            array_type_id: Some(array_type_id.clone()),
                            array: None,
                            nolength: crate::front::typestr::nolength_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            gckind: crate::front::typestr::gckind_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            pure: false,
                            taken_by_address: false,
                        }
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind,
                    });
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: base,
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: args[1].clone(),
                            captured_operands: false,
                            item_ty,
                            array_type_id: Some(array_type_id),
                            rust_vec: None,
                            list_root: None,
                            no_element: false,
                        },
                    );
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `FixedObjectArray::set_ref(self, index, value)` — the
                // length-prefixed array's GC-published element store.  The
                // method body hand-rolls the write-barrier dance
                // (`pin_root` / `try_gc_write_barrier` / reload-from-shadow-
                // stack) because Rust has no GC-transform pass; in the
                // lifted trace that is exactly RPython's single
                // `setarrayitem_gc` (`ll_setitem_fast`, `rlist.py`),
                // whose conditional write barrier is re-inserted by the
                // backend rewrite (`handle_write_barrier_setarrayitem`,
                // rewrite.py), not by a traced source call.  Collapse
                // the whole call to one `ArrayWrite` over the receiver
                // (a `FixedSizeListRepr`, `ll_fixed_items(l) = l`,
                // rlist.py) so the barrier-body accessors
                // (`items_mut_ptr`, `try_gc_owns_object`) never reach the
                // annotator.  The call returns `()`; its dead destination
                // binds to a defined unit constant.
                if args.len() == 3 && self.is_object_array_set_ref_call(&reg) {
                    // `FixedObjectArray._items` is `[PyObjectRef; 0]`, the
                    // Rust storage spelling of PyPy's fixed `[W_Root]` list.
                    // Preserve that external item annotation before the
                    // setitem generalizes its ListDef.  The internal list
                    // repr remains GCREF and rlist's recast lowers this marker
                    // to the same `cast_opaque_ptr` PyPy emits.
                    let value = self.narrow_value_to_instance_root(
                        bb_id,
                        args[2].clone().into(),
                        "PyObject",
                    );
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::ArrayWrite {
                            base: args[0].clone(),
                            index: args[1].clone(),
                            value,
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `FixedObjectArray::load_atomic(self, index, order)` is
                // `ll_getitem_fast` (`rlist.py`) on the same
                // `FixedSizeListRepr` `set_ref` writes. The method body
                // is `item_atomic_ptr(index).load(order)`; collapsing
                // the call keeps `getattr("item_atomic_ptr")` off the
                // SomeList intern. Ordering is the array descr's load.
                if args.len() == 3 && self.is_object_array_load_atomic_call(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayRead {
                            base: args[0].clone(),
                            index: args[1].clone(),
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    let narrowed =
                        self.narrow_value_to_instance_root(bb_id, LinkArg::Value(res), "PyObject");
                    self.local_var[dest_local] = Some(LocalValue::One(
                        narrowed
                            .as_variable()
                            .expect("a FixedObjectArray getitem stays a Variable")
                            .clone(),
                    ));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `FixedObjectArray::item_atomic_ptr(self, index)` is the
                // interior of `l.items[index]` (`rlist.py` `ll_getitem_fast`).
                // Bind dest to that getarrayitem and record
                // `index_elem_alias` so a following `Atomic::load` is
                // the element already read. Do not collapse
                // `compare_exchange_ref` here: CAS stays
                // `AtomicPtr::compare_exchange` (`extfunc.py`).
                if args.len() == 2 && self.is_object_array_item_atomic_ptr_call(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayRead {
                            base: args[0].clone(),
                            index: args[1].clone(),
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.index_elem_alias.insert(
                        dest_local,
                        IndexElemAlias {
                            base_local: arg_locals.first().copied().flatten(),
                            base_var: args[0].clone(),
                            index_local: arg_locals.get(1).copied().flatten(),
                            index_var: args[1].clone(),
                            captured_operands: false,
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            rust_vec: None,
                            list_root: None,
                            no_element: false,
                        },
                    );
                    let narrowed =
                        self.narrow_value_to_instance_root(bb_id, LinkArg::Value(res), "PyObject");
                    self.local_var[dest_local] = Some(LocalValue::One(
                        narrowed
                            .as_variable()
                            .expect("a FixedObjectArray item_atomic_ptr stays a Variable")
                            .clone(),
                    ));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `items_block_set_ref(block, index, value)` is
                // `ll_setitem_fast` (`rlist.py`) on the object-strategy
                // items list. `W_ListObject.items` is the erased
                // `lstorage` (`rerased.py`); the object strategy
                // `unerase`s it at the point of use (`listobject.py`
                // `ListStrategy.unerase`) to `GcArray(OBJECTPTR)`. The
                // list root is `[T]` from the stored value's `*mut T`
                // (`object_stored_ptr_items_list_root`); the stored
                // value is narrowed to `T`
                // (`object_stored_ptr_class_root`). The header-flag
                // test and the barrier call in its body are the GC
                // transform's work; the backend rewrite re-inserts
                // the conditional barrier in front of the store
                // (`handle_write_barrier_setarrayitem`). Collapse
                // the call to the one `ArrayWrite` over the unerased
                // block. A value operand whose type does not resolve
                // leaves the call in place.
                if args.len() == 3 && self.is_items_block_set_ref_call(&reg) {
                    let const_value_ty = arg_operands
                        .get(2)
                        .and_then(|op| const_operand_tyref(op, self.llbc));
                    let value_ty = third_arg_ty.as_ref().or(const_value_ty.as_ref());
                    let value_root =
                        value_ty.and_then(|ty| object_stored_ptr_class_root(ty, self.llbc));
                    let list_root =
                        value_ty.and_then(|ty| object_stored_ptr_items_list_root(ty, self.llbc));
                    if let Some(value_root) = value_root.as_deref() {
                        let base = match list_root.as_deref() {
                            Some(root) => self.unerase_object_strategy_items_block(
                                bb_id,
                                args[0].clone(),
                                root,
                            ),
                            None => args[0].clone(),
                        };
                        let value = self.narrow_value_to_instance_root(
                            bb_id,
                            args[2].clone().into(),
                            value_root,
                        );
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: None,
                            kind: OpKind::ArrayWrite {
                                base,
                                index: args[1].clone(),
                                value,
                                item_ty: ValueType::Ref(None),
                                array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                                array: None,
                                nolength: false,
                                gckind: crate::model::ArrayGcKind::Gc,
                            },
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // Source-level write-barrier helpers guard the `setfield` the
                // caller performs next (`type_write_barrier`,
                // `list_write_barrier`, `gc_store_write_barrier` before
                // `l.items = newitems`).
                // Jitcode is produced before the GC transform, so it carries
                // no barrier: the backend rewrite inserts `COND_CALL_GC_WB`
                // in front of that `setfield_gc` (`handle_write_barrier_setfield`).
                // The array form is regenerated in front of a typed GC array
                // or interior store (`COND_CALL_GC_WB_ARRAY`,
                // `handle_write_barrier_setarrayitem`); that holds only
                // because the store stays `setarrayitem_gc` /
                // `setinteriorfield_gc`, not a raw write.
                // The call returns `()`; its destination binds to a unit
                // constant.
                if (args.len() == 1 && self.is_source_write_barrier_call(&reg))
                    || (args.len() == 2 && self.is_source_write_barrier_from_array_call(&reg))
                {
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<[T]>::swap(s, a, b)` over a `&mut [T]` whose base is
                // the same `FixedObjectArray` shape the workspace index
                // path reads.  Lower to the getarrayitem/setarrayitem
                // decomposition: read both elements, then write each
                // back to the other's index.  The base operand feeds the
                // synthetic `ArrayWrite`s the MIR never spells, but every
                // arg here is live in the call block (no cross-block
                // rebind like the deferred `index_mut` write), so no
                // extra liveness threading is needed.  The call returns
                // `()`; its destination binds to a defined unit constant.
                if args.len() == 3 && self.is_slice_swap_call(&reg) {
                    let base = args[0].clone();
                    let idx_a = args[1].clone();
                    let idx_b = args[2].clone();
                    // The four synthetic ops below name the SLICE's own item
                    // kind and array identity.  `swap` is matched by name
                    // alone, and the name reaches three call sites: the
                    // generic `listsort::sort_with<T>` (through
                    // `reverse_slice`), the `array` module's `Vec<u8>` byte
                    // buffer, and `FixedObjectArray::swap`'s
                    // `&mut [PyObjectRef]`.  Only the last is the
                    // length-prefixed object block, whose identity every
                    // other devirtualized accessor arm spells explicitly;
                    // leaving it unnamed keeps the swap out of that descr's
                    // key, so a trace could cache an element through one arm
                    // and miss the invalidation this store owes it.
                    //
                    // The identity is gated on `output_type_is_objectptr`, a
                    // POSITIVE proof that the element is `*mut PyObject`, not
                    // on the item kind coming out `Ref` — see
                    // [`Self::slice_swap_elem_tyref`] for why the `Ref(None)`
                    // fallback cannot stand in for that proof.
                    let elem_tyref = self.slice_swap_elem_tyref(&reg);
                    let elem_ty = elem_tyref
                        .as_ref()
                        .map(|ty| self.value_type_of(ty))
                        .unwrap_or(ValueType::Ref(None));
                    let elem_array_type_id = elem_tyref
                        .as_ref()
                        .is_some_and(|ty| output_type_is_objectptr(ty, self.llbc))
                        .then(|| OBJECT_REF_GCARRAY_TYPE_ID.to_string());
                    let elem_a = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let elem_b = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(elem_a.clone()),
                        kind: OpKind::ArrayRead {
                            base: base.clone(),
                            index: idx_a.clone(),
                            item_ty: elem_ty.clone(),
                            array_type_id: elem_array_type_id.clone(),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(elem_b.clone()),
                        kind: OpKind::ArrayRead {
                            base: base.clone(),
                            index: idx_b.clone(),
                            item_ty: elem_ty.clone(),
                            array_type_id: elem_array_type_id.clone(),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::ArrayWrite {
                            base: base.clone(),
                            index: idx_a,
                            value: LinkArg::Value(elem_b),
                            item_ty: elem_ty.clone(),
                            array_type_id: elem_array_type_id.clone(),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::ArrayWrite {
                            base,
                            index: idx_b,
                            value: LinkArg::Value(elem_a),
                            item_ty: elem_ty.clone(),
                            array_type_id: elem_array_type_id.clone(),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `rstring.py` `StringBuilder(size)`, `.append(s)` and
                // `.build()` are `SomeStringBuilder` operations
                // (`rtyper/rbuilder.py` `AbstractStringBuilderRepr`), wherever
                // the builder lives: a local or an instance attribute such as
                // `rutf8.py` `Utf8StringBuilder._s`.
                // The markers exist for the lift-only adapter
                // (`flowspace_adapter`); a graph that stays on this spine
                // keeps the FunDecl so residual_shim can bind
                // `StringBuilder::{new,append,build}`.
                if self.builder_mode
                    && let Some(method) = string_builder_method_leaf(self.llbc, &reg)
                {
                    // `AbstractStringBuilderRepr.rtyper_new` yields the
                    // builder (`SomeStringBuilder`); `rtype_method_build`
                    // yields `SomeString` (`Ptr(STR)`).

                    let (marker, result_ty, concrete) = match method {
                        "new" => (
                            crate::runtime_names::shims::STRINGBUILDER_NEW,
                            ValueType::StringBuilder,
                            crate::model::ConcreteType::Unknown,
                        ),
                        "append" => (
                            crate::runtime_names::shims::STRINGBUILDER_APPEND,
                            ValueType::Void,
                            crate::model::ConcreteType::Void,
                        ),
                        _ => (
                            crate::runtime_names::shims::STRINGBUILDER_BUILD,
                            ValueType::Str,
                            crate::model::ConcreteType::Unknown,
                        ),
                    };
                    let res = self.graph.alloc_value_var_with_type(concrete);
                    let call_args = if method == "new" && args.is_empty() {
                        let size = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(size.clone()),
                            kind: OpKind::ConstInt(
                                crate::runtime_names::shims::STRINGBUILDER_INIT_SIZE,
                            ),
                        });
                        crate::model::call_args(vec![size])
                    } else {
                        crate::model::call_args(args.clone())
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![marker.to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: call_args,
                            result_ty,
                        },
                    });
                    let stored = if method == "append" {
                        self.emit_unit(bb_id)
                    } else {
                        res
                    };
                    self.local_var[dest_local] = Some(LocalValue::One(stored));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Builder-mode ctor. In the canonical builder-form lowering, the
                // single definition of a builder-mode accumulator is a
                // constructor call ([`single_def_str_builder_ctor`],
                // required on top of the owned single-def rule in
                // [`is_fresh_str_builder`]).  That call mints the
                // `StringBuilder` once via the `__majit_stringbuilder_new`
                // marker instead of the concat empty string; later appends
                // mutate it in place.  Placed before the method-specific arms
                // so it preempts any generic ctor lowering. Inert unless
                // [`enable_builder_mode`] selected this canonical form; the
                // accumulator test reads the per-body table.
                //
                // The marker always carries a size: `new()` emits
                // `ConstInt(STRINGBUILDER_INIT_SIZE)` (`rstring.py`
                // `INIT_SIZE`) and `with_capacity(n)` carries `n`
                // ([`str_builder_ctor_leaf`]). `AbstractStringBuilderRepr.rtyper_new`
                // (`rbuilder.py`) always calls `ll_new` with one argument.
                let builder_ctor_leaf = str_builder_ctor_leaf(self.llbc, &reg);
                if self.builder_mode && self.accumulator_is_builder_mode(dest_local) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let ctor_args = if builder_ctor_leaf == Some("with_capacity") {
                        crate::model::call_args(args.clone())
                    } else {
                        let size = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(size.clone()),
                            kind: OpKind::ConstInt(
                                crate::runtime_names::shims::STRINGBUILDER_INIT_SIZE,
                            ),
                        });
                        crate::model::call_args(vec![size])
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![
                                    crate::runtime_names::shims::STRINGBUILDER_NEW.to_string(),
                                ],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: ctor_args,
                            // `AbstractStringBuilderRepr.rtyper_new`.
                            result_ty: ValueType::StringBuilder,
                        },
                    });
                    // `Wtf8Buf::from_string(initial)` and
                    // `Wtf8::to_wtf8_buf(&initial)` are the Rust ownership
                    // spellings of an RPython builder followed by its first
                    // append.  Keep the initial value as an append operand;
                    // passing it to `new` would misread it as the optional
                    // integer capacity argument.
                    //
                    // So the builder is born at `INIT_SIZE`, not at
                    // `len(initial)`.  That is the size RPython source with
                    // this shape gets: `b = StringBuilder(); b.append(s)`
                    // reaches `rtyper_new` with `len(hop.args_v) == 0`
                    // (`rtyper/rbuilder.py`).  `convert_const`'s
                    // `ll_new(len(s))` (`:57-63`) is the PREBUILT-constant
                    // path — a builder already built at translation time —
                    // and is not this callsite.
                    if matches!(builder_ctor_leaf, Some("from_string" | "to_wtf8_buf")) {
                        let void = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(void),
                            kind: OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: vec!["__majit_stringbuilder_append".to_string()],
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![res.clone(), args[0].clone()]),
                                result_ty: ValueType::Void,
                            },
                        });
                    }
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `String::push(&mut buf, ch)`, `Wtf8Buf` /
                // `String`::push_str(&mut buf, s), or push_wtf8(&mut buf, w) —
                // and the argument-swapped `Wtf8Piece::push_onto(&s, &mut
                // buf)` — an accumulator append.  A `Wtf8Buf` / `String`
                // lifts to the single immutable `ValueType::Str`, so there is
                // no builder to mutate in place; model the append functionally
                // as `buf = ll_strconcat(buf, piece)` (the `add` BinOp the
                // rtyper routes to `ll_strconcat`) and rebind the accumulator's
                // MIR local so its later reads — and the loop-header phi that
                // threads it across the back-edge — observe the concatenated
                // string.  `str_builder_append_args` gives the accumulator and
                // piece arg positions (push / push_str / push_wtf8: acc 0, piece 1;
                // push_onto: acc 1, piece 0).  The `&mut buf` accumulator
                // arrives as a per-site ref-temp; the per-body table answers
                // [`append_accumulator_of_arg_temp`] for it, resolving
                // to `buf` only when `buf` is an owned single-def `Wtf8Buf` /
                // `String` (not local 0, not a parameter) whose every borrow
                // feeds such an append, so a `&mut`-parameter accumulator
                // (whose caller observes the real-buffer mutation) is excluded
                // and keeps its residual rather than miscompiling.  The call
                // returns `()`; its dead destination binds to a defined unit
                // constant.
                if args.len() == 2
                    && let Some((acc_i, piece_i)) = str_builder_append_args(self.llbc, &reg)
                    && let Some(buf_local) = arg_locals
                        .get(acc_i)
                        .copied()
                        .flatten()
                        .and_then(|rt| self.accumulator_of_append_arg(rt))
                {
                    // Concatenate onto the accumulator's current binding
                    // (`local_var[buf_local]`), not `args[acc_i]`: the latter is
                    // the value the `&mut buf` borrow resolved to, which an
                    // earlier append in the same block — or the loop-header phi —
                    // may already have superseded.  Fall back to the borrow value
                    // only if the slot is somehow unbound.
                    let acc_val = self.local_var[buf_local]
                        .as_ref()
                        .and_then(|value| value.one().ok())
                        .unwrap_or_else(|| args[acc_i].clone());
                    let piece_val = if self.builder_mode
                        && let Some(piece_temp) = arg_locals.get(piece_i).copied().flatten()
                        && let Some(piece_builder) =
                            self.piece_accumulator_of_append_arg(piece_temp)
                    {
                        self.resolve_builder_build(mir_bb, piece_builder)?
                    } else if str_builder_ctor_leaf(self.llbc, &reg) == Some("push") {
                        // `String::push(c)` / `Wtf8Buf::push(c)`: `c` is a
                        // code point (`rutf8.py unichr_as_utf8`), not a
                        // leftover SomeInteger append piece.
                        self.emit_codepoint_as_utf8(
                            mir_bb,
                            &args[piece_i],
                            arg_operands.get(piece_i),
                        )?
                    } else {
                        args[piece_i].clone()
                    };
                    if self.builder_mode && self.accumulator_is_builder_mode(buf_local) {
                        // Builder form: `b.append(piece)` mutates the buffer in
                        // place and returns `()`, so — unlike the concat rebind
                        // below — the accumulator binding is unchanged.  Emit the
                        // void `__majit_stringbuilder_append` marker
                        // (`flowspace_adapter` → getattr("append") + simple_call).
                        let void = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(void),
                            kind: OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: vec![
                                        crate::runtime_names::shims::STRINGBUILDER_APPEND
                                            .to_string(),
                                    ],
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![acc_val, piece_val]),
                                result_ty: ValueType::Void,
                            },
                        });
                    } else {
                        let concat = emit_str_add(&mut self.graph, bb_id, &acc_val, &piece_val);
                        self.local_var[buf_local] = Some(LocalValue::One(concat));
                    }
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `buf.len()` / `buf.is_empty()` between the appends: the
                // length of what the accumulator holds now, so it reads the
                // current binding, not the value the borrow resolved to.  On
                // a builder that is `b.getlength()`
                // (`AbstractStringBuilderRepr.rtype_method_getlength`).
                if let Some(leaf) = str_builder_length_leaf(self.llbc, &reg)
                    && let Some(buf_local) = arg_locals
                        .first()
                        .copied()
                        .flatten()
                        .and_then(|rt| self.accum.length_accumulator.get(rt).copied().flatten())
                {
                    let buf = self.local_var[buf_local]
                        .as_ref()
                        .and_then(|value| value.one().ok())
                        .unwrap_or_else(|| args[0].clone());
                    let length_path =
                        if self.builder_mode && self.accumulator_is_builder_mode(buf_local) {
                            crate::runtime_names::shims::STRINGBUILDER_GETLENGTH
                        } else {
                            "__len"
                        };
                    let mut push_op = |kind: OpKind| {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind,
                        });
                        res
                    };
                    let mut res = push_op(OpKind::Call {
                        target: CallTarget::function_path([length_path]),
                        args: crate::model::call_args(vec![buf]),
                        result_ty: ValueType::Int,
                    });
                    if leaf == "is_empty" {
                        let zero = push_op(OpKind::ConstInt(0));
                        res = push_op(OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: res,
                            rhs: zero,
                            result_ty: ValueType::Int,
                        });
                    }
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `*const T::cast_mut()` / `*mut T::cast_const()` /
                // `<ptr>::cast()` — address-preserving pointer
                // reinterprets the JIT models as identity (the
                // receiver-method twin of the `CastKind::RawPtr` Rvalue
                // → `same_as`).  Alias the destination to the receiver so
                // the method name never reaches the rtyper as a
                // `ptr.getattr`.
                let rawrefcount_type_root = self.rawrefcount_typed_type_root(&reg)?;
                if args.len() == 1 && self.is_ptr_identity_cast(&reg) {
                    // Dest-Str / dest-GCREF (`lltype.py` `ann_cast_opaque_ptr`
                    // / `GCRefRepr.convert_from_to`) before aliasing.
                    // `<*mut GCREFOpaque>::cast::<BytesBlock>()` and
                    // `p.cast::<GCREFOpaque>()` are the method twins of
                    // `CastKind::RawPtr`. A GCREF source is `Ref`
                    // (`history.py` `getkind` of `Ptr(GcOpaqueType)`); a
                    // raw byte pointer is the int-kinded CCHARP intern.
                    // [`Lowering::cast_src_is_pointer`] counts both, so a
                    // chained `alloc_varsize_with_gc_header_immortal`
                    // result stamped `llmemory.GCREF` still dest-Str
                    // restores (`rstr.py` `mallocstr`). An i64 aliased
                    // onto that RawPtr (`alloc_utf8_payload`) stays the
                    // identity alias.
                    let src_kind = first_arg_ty.as_ref().map(|ty| self.value_type_of(ty));
                    let src_root = first_arg_ty.as_ref().and_then(|ty| {
                        tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)
                    });
                    let src_is_pointer_operand = self.cast_src_is_pointer(
                        first_arg_ty.as_ref(),
                        src_kind.as_ref(),
                        &args[0],
                    );
                    if (self.dest_ty_is_rstr_str(&call.dest.ty)
                        || tyref_is_gcref_spelling(&call.dest.ty, self.llbc))
                        && let Some((kind, res)) = self.ptr_cast_marker(
                            src_kind.as_ref(),
                            src_root.as_deref(),
                            &call.dest.ty,
                            &args[0],
                            src_is_pointer_operand,
                            first_arg_ty.as_ref(),
                        )
                    {
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind,
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // When the cast target names a registered struct root
                    // (`ptr.cast::<W_SRE_Pattern>()` then a field read),
                    // narrow the result to `SomeInstance(root)` exactly
                    // like the `Rvalue::Cast` arm: a bare alias leaves the
                    // pointer classdef-less and the downstream `getattr`
                    // blocks at the annotator.  The receiver is already a
                    // raw pointer (`is_ptr_identity_cast`), so this is a
                    // genuine `cast_pointer` (ptr→ptr).
                    //
                    // `addr_of_mut!((*header).items).cast::<Entry>()` is
                    // `lltype.py` `direct_arrayitems`: the address of a
                    // `[T; N]` field, `array_items_base` past the header
                    // (`rordereddict.py` `get_ll_dict`, `DICTENTRYARRAY`).
                    // The field read is the array value (`SomeList`), and
                    // casting that list to the element root is not a
                    // pointer cast. Recover the header and add the field
                    // offset, then `cast_int_to_ptr`. An inlined non-GC
                    // item (`lltype.py` `Struct`) is the 2-arg form.
                    // Index 0 of `direct_arrayitems` (`_subarray._makeptr`
                    // builds `FixedSizeArray(ITEM, 1)`) has the array
                    // address. `_ptr._expose` of that raw parent is
                    // `Ptr(ITEM)` (`ann_cast_int_to_ptr`).
                    // `direct_ptradd`
                    // is the wrong op here: the header is `SomeInstance`,
                    // `null_mut` joins that as an instance, and
                    // `ann_direct_arrayitems` is still deferred.
                    // `get().0 as *mut T` of an erased `OwnerRootGuard` is
                    // the loaded GCREF word (`owner_root_guard.rs`). rustc
                    // may emit that as `<ptr>::cast` after an int-to-ptr.
                    // Recast onto the registered dest
                    // (`rgc.cast_gcref_to_instance`). `deref_mut` casts a
                    // `frame_ptr` call, which is not a guard word.
                    let dest_kind = self.value_type_of(&call.dest.ty);
                    let dest_is_ref = matches!(dest_kind, ValueType::Ref(_));
                    // history.py getkind: Ptr with TO._gckind == 'raw' is
                    // 'int'. A RawPtr of a non-GC ADT (GcArray ITEM) is
                    // that Ptr, so dest_is_ref is false. Skipping
                    // direct_arrayitems aliases the FieldRead (the array
                    // value, Ref) onto dest and FUNC.RESULT=i disagrees
                    // with CFG r. instance_narrow stays dest_is_ref:
                    // a recast onto SomeInstance is a Ref dest.
                    let dest_is_nongc_raw_int = matches!(dest_kind, ValueType::Int)
                        && raw_ptr_nongc_adt_is_int_bank(
                            &call.dest.ty,
                            self.llbc,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        );
                    let array_tail = if dest_is_ref || dest_is_nongc_raw_int {
                        self.taken_array_field_address(bb_id, &args[0], Some(&call.dest.ty))?
                    } else {
                        None
                    };
                    // Dest rstr `STR` (`is_rstr_str_layout_declaration`).
                    // Aliasing keeps the source annotation (`llmemory.GCREF`
                    // `alloc_varsize_with_gc_header_immortal` returns) on a
                    // `SomeString` dest;
                    // `mergeinputargs` panics `String ∪ Ptr(Array)`
                    // (`llannotation.py` has no arm). Same dest-Str restore
                    // / `cast_int_to_ptr(Ptr(STR))` the `Rvalue::Cast` arm
                    // already emits (`ptr_cast_marker`,
                    // `emit_cast_int_to_strptr`).
                    let dest_is_str = matches!(dest_kind, ValueType::Str)
                        || tyref_raw_ptr_pointee_is_string_value(&call.dest.ty, self.llbc);
                    let src_kind = first_arg_ty.as_ref().map(|ty| self.value_type_of(ty));
                    let src_root = first_arg_ty.as_ref().and_then(|ty| {
                        tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)
                    });
                    if let Some(word) = self.guard_root_word(&args[0]) {
                        let recast =
                            self.recast_gcref_word_to_registered_dest(bb_id, &call.dest.ty, word);
                        self.local_var[dest_local] = Some(LocalValue::One(recast));
                    } else if dest_is_str
                        && let Some((kind, res)) = self.ptr_cast_marker(
                            src_kind.as_ref(),
                            src_root.as_deref(),
                            &call.dest.ty,
                            &args[0],
                            self.cast_src_is_pointer(
                                first_arg_ty.as_ref(),
                                src_kind.as_ref(),
                                &args[0],
                            ),
                            first_arg_ty.as_ref(),
                        )
                    {
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind,
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else if dest_is_str
                        && matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && tyref_raw_ptr_pointee_is_string_value(&call.dest.ty, self.llbc)
                    {
                        let dest_root = self.dest_rstr_str_layout_root(&call.dest.ty);
                        let raw = emit_cast_int_to_strptr(
                            &mut self.graph,
                            bb_id,
                            args[0].clone(),
                            dest_root.as_deref(),
                        );
                        self.local_var[dest_local] = Some(LocalValue::One(raw));
                    } else if let Some((base, offset)) = array_tail
                        && (self.ty_is_item_pointer(&call.dest.ty)
                            || tyref_class_root_with(
                                &call.dest.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            )
                            .is_some())
                    {
                        // `addr_of_mut!((*header).items).cast()` is
                        // `direct_arrayitems` (`lltype.py`). A `GcArray`
                        // item pointer is `InteriorPtrRepr.rtype_getitem`:
                        // malloc of `GcStruct('Interior', ptr, index)` with
                        // index 0 (`rptr.py`). `getinteriorfield` adds
                        // `array_items_base` itself
                        // (`jtransform.py` `rewrite_op_getinteriorfield`).
                        // The items byte offset is not stored in the word.
                        // Any other root stays `emit_array_tail_item_ptr`.
                        let res = if self.ty_is_item_pointer(&call.dest.ty) {
                            let zero = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(zero.clone()),
                                kind: OpKind::ConstInt(0),
                            });
                            self.emit_item_interior(bb_id, base, zero, &call.dest.ty)
                        } else {
                            let root = tyref_class_root_with(
                                &call.dest.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            )
                            .expect("class root checked above");
                            self.emit_array_tail_item_ptr(bb_id, base, offset, &root, &call.dest.ty)
                        };
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && src_root
                            != tyref_class_root_with(
                                &call.dest.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            )
                        && let Some(raw) = self.emit_dest_overlay_cast(
                            bb_id,
                            src_kind.as_ref(),
                            first_arg_ty.as_ref(),
                            args[0].clone(),
                            &call.dest.ty,
                        )
                    {
                        // A declared-raw struct dest is the same
                        // `SomePtr(PTRTYPE)` the `as` form gives. Aliasing
                        // would keep the source pointer's own type. A cast
                        // that keeps the pointee (`cast_mut` /
                        // `cast_const`) stays the alias.
                        self.local_var[dest_local] = Some(LocalValue::One(raw));
                    } else if dest_is_ref
                        && let Some(kind) = self.instance_narrow_for_type(
                            &call.dest.ty,
                            &args[0],
                            src_root.as_deref(),
                        )
                    {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind,
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else if self.should_emit_rffi_cast_identity_to_raw_scalar(
                        &call.dest.ty,
                        self.ssa_value_kind(&args[0]).as_ref(),
                    ) {
                        // `index_words_ptr` is `typed_items_block_items_base
                        // as *mut i64` and returns that address. The source
                        // is the int-kinded `*mut u8` address. Aliasing
                        // would keep a GC instance on that word, and the
                        // caller's `direct_ptradd` (`rffi.py` `ptradd`) then
                        // fails `ann_direct_ptradd`. `rffi.cast` onto the
                        // raw `CArrayPtr` is `cast_ptr_to_int` then
                        // `cast_int_to_ptr` (`lltype.py`). An already-int
                        // raw scalar (`HashStateStorage::as_mut_ptr`) stays
                        // in the int bank. `IntArray::base` and
                        // `set_sizehint_state_value` keep the alias
                        // (GcArray header).
                        let res = self.emit_rffi_cast_to_raw_scalar_ptr(
                            bb_id,
                            args[0].clone(),
                            &call.dest.ty,
                        );
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else if self
                        .identity_cast_int_raw_ptr_to_ccharp(&call.dest.ty, first_arg_ty.as_ref())
                        && !orig_lltype_is_ptr(&args[0])
                        && !self.var_is_gc_ref_value(&args[0])
                    {
                        // `libc::malloc` is `*mut c_void` (`lltype.py`
                        // `ann_malloc` flavor raw, kind Int/Unsigned).
                        // `ptr.cast::<u8>()` of a Primitive is
                        // `lltype.py` `ann_cast_int_to_ptr`. A live Ptr
                        // ORIG is Ptr → Ptr (`rbuiltin.py` `gen_cast`);
                        // [`Self::bind_raw_u8_dest`] emits `rffi.cast`.
                        let res = emit_cast_int_to_ccharp(&mut self.graph, bb_id, args[0].clone());
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    } else {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    }
                    // Dest `*u8` is CCHARP (`rffi.py` `CCHARP`).
                    // `rbuiltin.py` `gen_cast`: same lltype aliases;
                    // a different Ptr / a Signed word is a new dest-typed
                    // CCHARP. An items-base accessor keeps `cast_ptr_to_adr`.
                    self.bind_raw_u8_dest(mir_bb, dest_local, &call.dest.ty);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `try_gc_current_object_address(p)` is a Rust-interpreter
                // adapter for the root reload RPython inserts after a
                // collecting call (`gc_pop_roots` -> `gc_restore_root`,
                // `memory/gctransform/shadowcolor.py`).  The translated JIT
                // graph already carries `p` as a GC reference whose backend
                // root map is rewritten when an object moves, so tracing the
                // forwarding-stub query would duplicate the GC transform and
                // expose a Rust-only `majit_gc` helper that has no PyPy graph
                // counterpart.  Erase only the adapter's own one-call body;
                // integer/raw-address uses elsewhere must keep their runtime
                // normalization.
                if args.len() == 1 && self.is_gc_current_object_address_adapter(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `FnPtrCell::get` (`hook_cell::FnPtrCell::get`) is an
                // acquire load of the cell's `AtomicPtr` word. Null is
                // `None`; a non-null word is `Some(F)` with `F` a
                // `Ptr(FuncType)` (`NicheIntNull::FnPtr`,
                // `history.getkind` `'int'`). The cell is opaque in
                // consumer LLBC, so the load is a word-sized `raw_load`
                // at offset 0 rather than a field read.
                if args.len() == 1 && self.is_fnptrcell_get(&reg) {
                    let res =
                        self.emit_signed_word_fn_ptr_load(bb_id, args[0].clone(), 0, &call.dest.ty);
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `OnceLock::get` on a `OnceLock<fn>` receiver is a load
                // of the payload word as `Option<F>` with `F: Ptr(FuncType)`
                // (`NicheIntNull::FnPtr`, `history.getkind` `'int'`). Null
                // / uninitialized is `None`. The offset is the LLBC layout
                // of the `value` field. The initializer does not run
                // (`bookkeeper.immutablevalue` is the prebuilt address, not
                // a baked payload). Layout missing from the artefact leaves
                // the Call so the miss names `OnceLock::get`.
                if args.len() == 1
                    && self.is_oncelock_fn_get(&reg, first_arg_ty.as_ref())
                    && let Some(offset) = first_arg_ty
                        .as_ref()
                        .and_then(|ty| oncelock_fn_payload_offset(ty, self.llbc))
                {
                    let stamp_ty = first_arg_ty
                        .as_ref()
                        .and_then(|ty| tyref_adt_generics_type_arg(ty, 0, self.llbc));
                    let stamp = stamp_ty.as_ref().unwrap_or(&call.dest.ty);
                    let res =
                        self.emit_signed_word_fn_ptr_load(bb_id, args[0].clone(), offset, stamp);
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Atomic*::from_ptr(p)` creates a borrowed atomic view over
                // the same address; it neither allocates nor changes the
                // pointer representation.  The translated object model keeps
                // these slots as their upstream scalar fields (for example
                // unicode `hash`, `rstr.py` `UNICODE`), so alias the view to the
                // field pointer exactly like the raw-pointer casts above.
                if args.len() == 1 && self.is_atomic_from_ptr_identity(&reg) {
                    if let Some(src) = arg_locals.first().copied().flatten() {
                        self.copy_atomic_slots(src, dest_local);
                    }
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `CStr::from_ptr(p)` is the CCHARP itself (`rffi.py` CCHARP).
                if args.len() == 1 && self.is_cstr_from_ptr(&reg, &call.dest.ty) {
                    let ptr = self.ensure_window_ccharp(mir_bb, args[0].clone());
                    stamp_as_ccharp(&ptr);
                    self.local_var[dest_local] = Some(LocalValue::One(ptr));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `ONCE.get_or_init(f)` on a lazily-built prebuilt whose refs
                // row carries the built object is `Bookkeeper.immutablevalue`
                // of that object: the host initialized it before the row was
                // captured, so the call is the constant and `f` never runs.
                // std's `get_or_init` cannot carry `specialize:memo`
                // (`objectmodel.py specialize.memo`, `rlib/cache.py
                // Cache.getorbuild`), so it keeps this by-name rule.
                if args.len() == 2
                    && !self.multi_assigned_locals.contains(&dest_local)
                    && self.is_prebuilt_once_lock_get_or_init(&reg, &args[0])
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    self.prebuilt_once_value_locals.push(dest_local);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // A `specialize:memo` accessor of a MemoTable-registered
                // OnceLock / newtype static is that payload
                // (`objectmodel.py specialize.memo`, `specialize.py`
                // `memo` / `all_values`). Non-receiver arguments must
                // be translation-time constants and must match a
                // registered row; a miss is an annotator error, not a
                // lift of the accessor body.
                //
                // The folded dest is `bookkeeper.py Bookkeeper.immutablevalue`
                // of the result: a class-backed declared output (`*mut T`)
                // is `__cast_instance_intrinsic[<root>]` of the payload,
                // the same shape `resolve_place` uses for a refs-row
                // STRUCT. An integer / raw-address output stays the
                // bare alias. A multi-assigned dest is an ordinary
                // definition in this block; `edge_args` merges it
                // (`specialize.py` `memo`).
                if !args.is_empty() {
                    let memo_payload = self.try_specialize_memo_table_fold(
                        mir_bb,
                        bb_id,
                        &reg,
                        &args,
                        &arg_operands,
                    )?;
                    if let Some(payload) = memo_payload {
                        let output_root = match &reg.kind {
                            CallKind::Fun(FunId::Regular { id }) => {
                                self.llbc.fn_by_id(*id).and_then(|fd| {
                                    tyref_class_root_with(
                                        &fd.signature.output,
                                        self.llbc,
                                        self.tombstoned_leaves,
                                    )
                                })
                            }
                            _ => None,
                        };
                        let folded = if let Some(root) = output_root {
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(res.clone()),
                                kind: crate::model::cast_instance_call(root, payload),
                            });
                            res
                        } else {
                            payload
                        };
                        self.alias_dest_to_arg0_inherit(dest_local, folded, &arg_locals);
                        if !self.multi_assigned_locals.contains(&dest_local) {
                            self.prebuilt_once_value_locals.push(dest_local);
                        }
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `Atomic*::new(v)` builds the layout-transparent wrapper over
                // its inner scalar; the translated field is that scalar, so
                // the constructor is the value itself.
                if args.len() == 1 && self.is_atomic_new_identity(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // A Relaxed load is the scalar field value.
                //
                // An Acquire load of a field declared quasi-immutable is
                // that field's read: the codewriter emits
                // `record_quasiimmut_field` and the getfield, and the
                // descr's Acquire bit orders the executable read.
                // A traced atomic load of a GC / pointer field is the same
                // `getfield_gc` (`FieldDescr::load_is_acquire`);
                // `QuasiImmutField.ptr` (`is_installed`) is that shape.
                // SeqCst, Release, an unknown ordering, and an integer
                // Acquire (`w_type_get_version_tag`) stay unsupported.
                // `&self` may already alias the loaded value, NOT its
                // address, so those cannot fall through to an ordinary
                // `Atomic::load` call.
                // FlowContext.record_block in flowcontext.py propagates an
                // unsupported operation rather than publishing a wrong graph.
                // This rejects the body, not the whole translation: the
                // whole-program builder's pre-existing residual fallback is
                // separate #346 work, not an implementation of atomic loads.
                if args.len() == 2 && self.is_atomic_load(&reg) {
                    let ordering = arg_locals
                        .get(1)
                        .copied()
                        .flatten()
                        .and_then(|local| self.atomic_ordering_locals.get(&local).cloned());
                    let recv = arg_locals.first().copied().flatten();
                    let foldable = recv.and_then(|local| self.atomic_foldable_interior(local));
                    let is_acquire = ordering.as_deref() == Some("Acquire");
                    // Fold on the parent and indexes captured at the borrow
                    // (`rptr.py InteriorPtrRepr`). A pinned template
                    // needs no parent. An Acquire load of a
                    // quasi-immutable field is that field's read: the
                    // descr's Acquire bit orders the executable read.
                    if let Some((template, parent)) = foldable
                        && (ordering.as_deref() == Some("Relaxed")
                            || (is_acquire
                                && self
                                    .atomic_template_final_field_is_quasi_immutable(&template)?))
                    {
                        // A pinned static Atomic* is the object's address
                        // (`rptr.py InteriorPtrRepr` parentptrtype). The
                        // load is the inner scalar at that address
                        // (`rtype_getattr` getinteriorfield of a
                        // non-container FIELD_TYPE), not the static object
                        // (`bookkeeper.py immutablevalue`).
                        // Integer Atomic* statics stay a word `raw_load`.
                        // `AtomicPtr` dest is a GCREF (`sys_exc_info_code`);
                        // `raw_load` of Unsigned from that Ptr fails
                        // `rtype_raw_load`. Fold the field instead
                        // (`rptr.py InteriorPtrRepr`).
                        if parent.is_none()
                            && matches!(template.kind, PlaceKind::Global { .. })
                            && matches!(
                                self.value_type_of(&call.dest.ty),
                                ValueType::Int | ValueType::Unsigned | ValueType::Bool
                            )
                            && let Some((item_ty, itemsize, is_item_signed)) =
                                self.atomic_load_word_descr(&call.dest.ty, first_arg_ty.as_ref())
                        {
                            let base = self.resolve_place(mir_bb, template.clone())?;
                            let loaded = self.emit_raw_word_load(
                                bb_id,
                                base,
                                item_ty,
                                itemsize,
                                is_item_signed,
                            );
                            self.local_var[dest_local] = Some(LocalValue::One(loaded));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        let value = self.fold_atomic_field_on_captured_parent(
                            template,
                            parent,
                            recv,
                            |lowering, place| lowering.resolve_place(mir_bb, place),
                        )?;
                        self.local_var[dest_local] = Some(LocalValue::One(value));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let class = recv.and_then(|local| self.atomic_class.get(local));
                    let sources = recv
                        .map(|local| self.atomic_receiver_sources(mir_bb, local))
                        .unwrap_or_default();
                    if ordering.as_deref() == Some("Relaxed") {
                        if matches!(class, Some(AtomicClass::Interior(_)))
                            || sources.borrow
                            || (sources.call_value && sources.address)
                        {
                            return Err(LowerError::Unsupported(
                                "atomic load ordering Relaxed requires address-preserving ordered lowering"
                                    .to_string(),
                            ));
                        }
                        if sources.call_value {
                            // A reborrow of a lowered callee returning `&Atomic*` aliases the
                            // field value that callee designates; the load is that value.
                            self.alias_dest_to_arg0_inherit(
                                dest_local,
                                args[0].clone(),
                                &arg_locals,
                            );
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        // `from_ptr` identity of a non-borrow leaves the
                        // field *address*; loading that word is `raw_load`.
                        if let Some((item_ty, itemsize, is_item_signed)) =
                            self.atomic_load_word_descr(&call.dest.ty, first_arg_ty.as_ref())
                        {
                            let res = self.emit_raw_word_load(
                                bb_id,
                                args[0].clone(),
                                item_ty,
                                itemsize,
                                is_item_signed,
                            );
                            self.local_var[dest_local] = Some(LocalValue::One(res));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // `item_atomic_ptr` already bound dest to
                    // `ll_getitem_fast`. Unique-graph of `load_atomic`
                    // takes `Ordering` as an argument, so the slot is
                    // `unknown`; the getarrayitem is still the element.
                    // A write-only `index_mut` alias has no element.
                    if recv.is_some_and(|local| {
                        self.index_elem_alias
                            .get(&local)
                            .is_some_and(|alias| !alias.no_element)
                    }) {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let ordering_label = ordering.as_deref().unwrap_or("unknown");
                    return Err(LowerError::Unsupported(format!(
                        "atomic load ordering {ordering_label} requires address-preserving ordered lowering"
                    )));
                }
                // `<Atomic*>::store(&self, value, ordering)` — the write twin
                // of the load fold above.  A read needs no place, so the load
                // gets away with aliasing the receiver Variable; a write does,
                // so recover the borrowed place from the reaching definitions
                // of `&self` and the parent from
                // [`Lowering::atomic_shadow`], and emit the same
                // `FieldWrite` a plain `slot = value` assignment would.
                //
                // PRECONDITION, and it is a real one: a `FieldWrite` lowers to
                // one plain machine store, which implements a RELAXED atomic
                // store only where that store is single-copy atomic — i.e. the
                // backend emits ONE store for the slot's width.  It does on
                // every target pyre emits for: `mov` / `str` for a naturally
                // aligned word or narrower on x86_64 and aarch64, and `iN.store`
                // for every atomic width on wasm32.  Relaxed buys freedom from
                // tearing and nothing else — no fence, no `lock` prefix — so
                // under that condition the emitted access IS the access the
                // residual call would have performed.  What would break it is a
                // slot the backend has to split: an `AtomicU64` field on a
                // 32-bit NATIVE target, which pyre has none of.  The threshold
                // is deliberately NOT checked here: it is a per-backend store
                // granularity, not a front-end fact, and spelling it as
                // `target_word_size()` would decline `AtomicI64` on wasm32,
                // where `i64.store` is a single instruction.  Adding such a
                // target means teaching the BACKEND, or declining there.
                // The load fold rests on the same precondition.
                //
                // A Relaxed store folds for any field whose reaching
                // definitions share a supported template. A Release store
                // folds only for a quasi-immutable field: the descr carries
                // `store_is_release`, so the setfield is the Release store
                // (the store twin of the Acquire `?` load fold). A Release
                // store of any other field, SeqCst, and AcqRel stay the
                // residual call. A reaching borrow whose parent was not
                // captured, or whose reaching templates disagree, is
                // Unsupported rather than a fold.  `w_type_set_version_tag`
                // publishes `version_tag` with Release against
                // `w_type_get_version_tag`'s Acquire reader; folding that `?`
                // store to FieldWrite lets `hook_setfield` mint the force, and
                // the descr bit keeps the executable store Release.
                if args.len() == 3 && self.is_atomic_store(&reg) {
                    let ordering = arg_locals
                        .get(2)
                        .copied()
                        .flatten()
                        .and_then(|l| self.atomic_ordering_locals.get(&l).cloned());
                    let recv = arg_locals.first().copied().flatten();
                    let foldable = recv.and_then(|local| self.atomic_foldable_interior(local));
                    let template = recv.and_then(|local| {
                        self.atomic_template
                            .get(local)
                            .and_then(|place| place.as_ref())
                    });
                    let want_fold = ordering.as_deref() == Some("Relaxed")
                        || (ordering.as_deref() == Some("Release")
                            && match template {
                                Some(place) => {
                                    self.atomic_template_final_field_is_quasi_immutable(place)?
                                }
                                None => false,
                            });
                    let sources = recv
                        .map(|local| self.atomic_receiver_sources(mir_bb, local))
                        .unwrap_or_default();
                    // Fold on the parent and indexes captured at the borrow
                    // (`rptr.py InteriorPtrRepr`). A pinned template
                    // needs no parent. A reaching borrow whose parent
                    // was not captured is Unsupported rather than a fold.
                    // Otherwise fall through to the ordinary call path.
                    // A `call_value` receiver is the field value, not an
                    // address: do not fold or raw-store it.
                    if want_fold && let Some((template, parent)) = foldable {
                        let value = args[1].clone();
                        // The store twin of the pinned static load above: an
                        // integer Atomic* static is the word at the static's
                        // address, and a Relaxed store writes that word
                        // (`jtransform.py rewrite_op_raw_store`). An
                        // `AtomicPtr` static has no projection and stays
                        // Unsupported.
                        if parent.is_none()
                            && matches!(template.kind, PlaceKind::Global { .. })
                            && let Some((item_ty, itemsize, is_item_signed)) = second_arg_ty
                                .as_ref()
                                .or(second_const_arg_ty.as_ref())
                                .and_then(|ty| self.raw_word_descr(ty))
                            && matches!(
                                item_ty,
                                ValueType::Int | ValueType::Unsigned | ValueType::Bool
                            )
                        {
                            let base = self.resolve_place(mir_bb, template)?;
                            crate::front::mir::address::emit_raw_cell_store(
                                &mut self.graph,
                                bb_id,
                                base,
                                value,
                                item_ty,
                                itemsize,
                                is_item_signed,
                            );
                            self.local_var[dest_local] =
                                Some(LocalValue::One(self.emit_unit(bb_id)));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        let ordering_label = ordering.as_deref().unwrap_or("unknown").to_string();
                        self.fold_atomic_field_on_captured_parent(
                            template,
                            parent,
                            recv,
                            |lowering, place| {
                                let field_ty = clone_tyref(&place.ty);
                                let PlaceKind::Projection(inner, elem) = place.kind else {
                                    return Err(LowerError::Unsupported(format!(
                                        "atomic store ordering {ordering_label} requires address-preserving ordered lowering"
                                    )));
                                };
                                lowering.emit_projection_write(
                                    mir_bb,
                                    *inner,
                                    elem,
                                    value.into(),
                                    &field_ty,
                                    None,
                                )
                            },
                        )?;
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    } else if sources.call_value || (want_fold && sources.borrow) {
                        return Err(LowerError::Unsupported(format!(
                            "atomic store ordering {} requires address-preserving ordered lowering",
                            ordering.as_deref().unwrap_or("unknown")
                        )));
                    }
                }
                // `bytes_block_chars` is `rstr.py` `ll_chars`: recover the
                // owning `STR` from the address-taken `chars` FieldRead and
                // alias the returned slice to that header. Function-scoped;
                // arbitrary `from_raw_parts(p, n)` cannot discard `n` (a
                // list's logical length may be below capacity).
                if args.len() == 2
                    && let Some(block) =
                        self.bytes_block_header_from_raw_parts(bb_id, &reg, &args[0])
                {
                    self.alias_dest_to_arg0(dest_local, block, true);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Body-side twin of [`Self::numeric_array_slice_view_owner`]:
                // the `from_raw_parts` inside those accessors. The second
                // word is `l.length` (`ll_length`).
                if args.len() == 2
                    && let Some(root) = self.numeric_array_view_from_raw_parts_root(&reg)
                {
                    let view =
                        self.narrow_value_to_instance_root(bb_id, args[0].clone().into(), root);
                    self.local_var[dest_local] = Some(LocalValue::One(
                        view.as_variable()
                            .expect("a numeric-items view stays a Variable")
                            .clone(),
                    ));
                    self.record_numeric_array_view_len(dest_local, args[1].clone());
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `RBigInt::digits{,_mut}` is a Rust view adapter around a
                // typed-items GcArray:
                // `slice::from_raw_parts(items_base(block), capacity)`.  The
                // items-base call above already aliases the header pointer so the
                // gcarray descr re-applies `base_size`; the resulting slice is
                // therefore the same array value in the translated model, and its
                // length is the block capacity the descr reports.  Fold only these
                // capacity-length enclosing accessors, not arbitrary raw slices
                // (an object list's logical length can differ from its items
                // block capacity — see [`is_container_items_view_from_raw_parts`]).
                if args.len() == 2 && self.is_container_items_view_from_raw_parts(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `from_raw_parts((base as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET),
                // bh_lowlevel_string_len(base))` is the rstr `STR` itself
                // (`rstr.py` `STR`): `chars` is the inline `Array(Char)`,
                // read by `ll_strlen` (`len(s.chars)`) and `strgetitem`
                // (`s.chars[i]`). There is no separate slice object. Bind
                // the destination to that same `base` and record it as a
                // string byte view so `view[i]` / `len(view)` lower to
                // `__string_byte_getitem` / `__strlen`. A different base, a
                // length that is not this string's own length, or a
                // different offset falls through: an arbitrary
                // `from_raw_parts(p, n)` cannot drop `n`. Not keyed on the
                // enclosing function name.
                if args.len() == 2
                    && let (Some(ptr_local), Some(len_local)) = (
                        arg_locals.first().copied().flatten(),
                        arg_locals.get(1).copied().flatten(),
                    )
                    && let Some(base) =
                        str_chars_view_base(self.body, self.llbc, &reg, ptr_local, len_local)
                    && let Some(base_var) = self
                        .local_var
                        .get(base)
                        .and_then(|slot| slot.as_ref())
                        .and_then(|value| value.one().ok())
                {
                    self.alias_dest_to_arg0(dest_local, base_var, true);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `from_raw_parts` of a fat box's own FatData and FatLen
                // rebuilds that box. A different length is a subslice and
                // keeps `n`.
                if args.len() == 2
                    && self.is_from_raw_parts_call(&reg)
                    && let Some(box_var) =
                        self.fat_box_whole_slice_from_raw_parts(&args[0], &args[1])
                {
                    if !self.is_fat_box_var(&box_var) {
                        self.fat_box_vars.push(box_var.clone());
                    }
                    self.alias_dest_to_arg0(dest_local, box_var, false);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `f64::abs(x)` is `float_abs` (`lloperation.py` /
                // `rfloat.rtype_abs`).  Opaque in core, so the callsite
                // would skip as an unregistered FunctionPath.
                if args.len() == 1 && self.is_f64_abs(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::UnaryOp {
                            op: "abs".to_string(),
                            operand: args[0].clone(),
                            result_ty: ValueType::Float,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `i64::abs(x)` is `int_abs` (`rint.py rtype_abs`,
                // `hop.genop(self.opprefix + 'abs', ...)`).  jtransform
                // routes the int-bank `abs` to `_ll_1_int_abs`.
                if args.len() == 1 && self.is_word_int_abs(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::UnaryOp {
                            op: "abs".to_string(),
                            operand: args[0].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Opaque `f64::{hypot,atan2,copysign,floor,ceil,powf,ln,
                // exp,sin,cos,sqrt,log10,atan,tan,asin,acos,…}` are the C
                // llexternals in `ll_math.py` (`math_hypot`, …), listed by
                // `ll_math::f64_method_llexternal`.  The raising wrappers
                // (`ll_math_hypot`, …) stay around them.
                if let Some((arity, leaf)) = self.f64_ll_math_leaf(&reg)
                    && args.len() == arity
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["ll_math".to_string(), leaf.to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(args.iter().cloned()),
                            result_ty: ValueType::Float,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 1 && self.is_f64_is_nan(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "ne".to_string(),
                            lhs: args[0].clone(),
                            rhs: args[0].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // ll_math.py ll_math_isfinite / ll_math_isinf (jitted arm):
                // `(x - x) == 0.0` / `(x + VERY_LARGE_FLOAT) == x`.
                // Like isnan above, these opaque Rust primitives become
                // ordinary graph operations, not unresolved host calls.
                let is_infinite = self.is_f64_is_infinite(&reg);
                if args.len() == 1 && (self.is_f64_is_finite(&reg) || is_infinite) {
                    let zero = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(zero.clone()),
                        // Upstream starts at 1.0 and multiplies by 64 until
                        // multiplying by 100 overflows: exactly 2**1020.
                        kind: OpKind::ConstFloat(if is_infinite {
                            (2.0_f64.powi(1020)).to_bits()
                        } else {
                            0
                        }),
                    });
                    let diff = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(diff.clone()),
                        kind: OpKind::BinOp {
                            op: if is_infinite { "add" } else { "sub" }.to_string(),
                            lhs: args[0].clone(),
                            rhs: if is_infinite {
                                zero.clone()
                            } else {
                                args[0].clone()
                            },
                            result_ty: ValueType::Float,
                        },
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: diff.clone(),
                            rhs: if is_infinite {
                                args[0].clone()
                            } else {
                                zero.clone()
                            },
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `f64::from_bits(bits)` is RPython's
                // `longlong2float.longlong2float(bits)`: reinterpret the integer
                // bit pattern as an f64 instead of following the opaque core body.
                if args.len() == 1 && self.is_f64_from_bits(&reg) {
                    return self.emit_longlong2float_call(
                        mir_bb,
                        dest_local,
                        target,
                        args[0].clone(),
                        true,
                    );
                }
                // `f64::to_bits(x)` is `longlong2float.float2longlong(x)`.
                if args.len() == 1 && self.is_f64_to_bits(&reg) {
                    return self.emit_longlong2float_call(
                        mir_bb,
                        dest_local,
                        target,
                        args[0].clone(),
                        false,
                    );
                }
                // Host llops spelled as calls: `pyre_*::longlong2float::*`
                // (`Float2LongLongEntry.specialize_call` /
                // `LongLong2FloatEntry.specialize_call`) and
                // `*::lltype::cast_{ptr_to_int,int_to_ptr}`
                // (`rewrite_op_cast_ptr_to_int`). Exact trailing
                // segments plus banks; a look-alike module or leaf
                // stays residual.
                if args.len() == 1
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                {
                    let path = fd.item_meta.name_path_str();
                    let src = first_arg_ty.as_ref().map(|ty| self.value_type_of(ty));
                    let dst = self.value_type_of(&call.dest.ty);
                    if let Some(to_float) = host_longlong2float_llop(&path, src.as_ref(), &dst) {
                        return self.emit_float_bytes_llop(
                            mir_bb,
                            dest_local,
                            target,
                            args[0].clone(),
                            to_float,
                        );
                    }
                    if let Some((op, result_ty)) = host_lltype_cast_llop(&path, src.as_ref(), &dst)
                    {
                        if op == "cast_int_to_ptr" {
                            if let Some(raw) = self.emit_dest_overlay_cast(
                                bb_id,
                                src.as_ref(),
                                first_arg_ty.as_ref(),
                                args[0].clone(),
                                &call.dest.ty,
                            ) {
                                self.local_var[dest_local] = Some(LocalValue::One(raw));
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                            if let Some(orig) = self.cast_ptr_to_int_src.get(&args[0]).cloned() {
                                // Same recast as the `as` identity fold:
                                // `lltype.py` `ann_cast_opaque_ptr` so a
                                // GCREF orig used as `PyObjectRef` becomes
                                // `SomeInstance(PyObject)`.
                                let recovered = match self.ptr_cast_marker(
                                    Some(&ValueType::Ref(None)),
                                    None,
                                    &call.dest.ty,
                                    &orig,
                                    self.cast_src_is_pointer(
                                        None,
                                        Some(&ValueType::Ref(None)),
                                        &orig,
                                    ),
                                    None,
                                ) {
                                    Some((kind, res)) => {
                                        self.graph.block_mut(bb_id).operations.push(
                                            SpaceOperation {
                                                result: Some(res.clone()),
                                                kind,
                                            },
                                        );
                                        res
                                    }
                                    None => orig,
                                };
                                self.local_var[dest_local] = Some(LocalValue::One(recovered));
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                            // Same recovery as the `as` cast above when
                            // `hint_promote` sits between the two halves
                            // (`Function.getcode`).
                            if let Some(orig) = self.address_cast_pointer(&args[0]) {
                                let recovered = match self.ptr_cast_marker(
                                    Some(&ValueType::Ref(None)),
                                    None,
                                    &call.dest.ty,
                                    &orig,
                                    self.cast_src_is_pointer(
                                        None,
                                        Some(&ValueType::Ref(None)),
                                        &orig,
                                    ),
                                    None,
                                ) {
                                    Some((kind, res)) => {
                                        self.graph.block_mut(bb_id).operations.push(
                                            SpaceOperation {
                                                result: Some(res.clone()),
                                                kind,
                                            },
                                        );
                                        res
                                    }
                                    None => orig,
                                };
                                self.local_var[dest_local] = Some(LocalValue::One(recovered));
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                        }
                        return self.emit_host_cast_llop(
                            mir_bb,
                            dest_local,
                            target,
                            args[0].clone(),
                            op,
                            result_ty,
                            Some(&call.dest.ty),
                        );
                    }
                    // A raw scalar pointer is already `int` (`history.py`
                    // `getkind` of a raw `Ptr`). `cast_ptr_to_int` /
                    // `cast_int_to_ptr` of that word is identity.
                    if host_lltype_cast_is_int_identity(&path, src.as_ref(), &dst) {
                        self.local_var[dest_local] = Some(LocalValue::One(args[0].clone()));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `llop.threadlocalref_get` / `threadlocalref_store`
                // (`rthread.py ThreadLocalField.getraw` / `setraw`).
                // The intrinsic body reads `THREADLOCALS`; project the
                // call so that body is never walked. Offset must be a
                // call-site constant (`CDefinedIntSymbolic`); otherwise
                // leave the call.
                if args.len() == 2
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                {
                    let path = fd.item_meta.name_path_str();
                    match host_rthread_threadlocalref_llop(&path) {
                        Some(ThreadLocalRefLlop::Get) if self.var_is_const_int(&args[0]) => {
                            let result_ty = self.value_type_of(&call.dest.ty);
                            return self.emit_threadlocalref_get(
                                mir_bb,
                                dest_local,
                                target,
                                args[0].clone(),
                                args[1].clone(),
                                result_ty,
                            );
                        }
                        Some(ThreadLocalRefLlop::Store) if self.var_is_const_int(&args[0]) => {
                            return self.emit_threadlocalref_store(
                                mir_bb,
                                dest_local,
                                target,
                                args[0].clone(),
                                args[1].clone(),
                            );
                        }
                        _ => {}
                    }
                }
                // `llop.threadlocalref_addr` (`lloperation.py`;
                // `llmodel.py` `threadlocalref_addr(llmemory.Address)`).
                // Project the 0-arg call by path so that body is never
                // walked, including when `--include` translates it.
                // Get/store projection above is unchanged.
                if args.is_empty()
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                {
                    let path = fd.item_meta.name_path();
                    if host_rthread_threadlocalref_llop(&path) == Some(ThreadLocalRefLlop::Addr) {
                        return self.emit_threadlocalref_addr(mir_bb, dest_local, target);
                    }
                }
                // Inherent `char::from_u32_unchecked(i)` is `unichr(i)`
                // (`rint.py` `rtype_unichr`). Matched by the full core
                // path (`specialcase.py` `register_flow_sc`). Resolved
                // here so a residual host result does not annotate
                // SomeInteger.
                if args.len() == 1
                    && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
                    && let Some(fd) = self.llbc.fn_by_id(*id)
                    && is_char_from_u32_unchecked(fd.item_meta.name_path_str())
                {
                    let res = push_unichr(&mut self.graph, bb_id, args[0].clone());
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `f64::to_int_unchecked::<i64>(x)` is `cast_float_to_int`.
                // Truncation toward zero, undefined outside the signed
                // range — the same contract as the llop.  A saturating
                // `as i64` helper is not this spelling and stays residual.
                if args.len() == 1
                    && self.is_f64_to_int_unchecked_i64(&reg, &call.dest.ty, first_arg_ty.as_ref())
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::UnaryOp {
                            op: "cast_float_to_int".to_string(),
                            operand: args[0].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `f64::is_sign_negative(x)` is `float2longlong(x) < 0` — reinterpret
                // the f64 bits as i64 (sign bit = MSB) instead of an unresolved call.
                if args.len() == 1 && self.is_f64_is_sign_negative(&reg) {
                    let bits = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(bits.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![
                                    "longlong2float".to_string(),
                                    "float2longlong".to_string(),
                                ],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    });
                    let zero = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(zero.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "lt".to_string(),
                            lhs: bits.clone(),
                            rhs: zero.clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `f64::is_sign_positive(x)` is the complementary sign-bit
                // test, `float2longlong(x) >= 0`. PyPy spells the complex repr
                // decision as `math.copysign(1.0, x) == 1.0`; both must inspect
                // the sign bit so +0.0/-0.0 remain distinct.
                if args.len() == 1 && self.is_f64_is_sign_positive(&reg) {
                    let bits = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(bits.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![
                                    "longlong2float".to_string(),
                                    "float2longlong".to_string(),
                                ],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    });
                    let zero = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(zero.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "ge".to_string(),
                            lhs: bits,
                            rhs: zero,
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // The concrete container `IntoIterator::into_iter` impls
                // (`&[T]`/`Vec`/`[T;N]`) and `<[T]>::iter` / `iter_mut`
                // construct a container iterator. Emit the `iter` operation
                // on the container receiver — the `("slice","iter")` bridge
                // routes it to `Repr::rtype_iter` — instead of the FunDecl
                // `&[T]` signature, which would annotate a STR-view
                // receiver as List (`List ∪ String` at getslice). A window
                // `CCHARP` data word is not a container; it stays residual.
                // A STR-view receiver is copied through `ll_str2uintlist`
                // first so `iter` walks a list and the STR SSA stays
                // `String` for `__getslice` / `__strlen`.
                // `s.as_bytes().iter().position(|&b| b == c)` does not
                // walk the iterator: the successor is `str.find(c)`, so
                // the STR is forwarded as the haystack and the list copy
                // is not emitted (its inlined helper was a used-before-
                // definition of the find needle).
                if args.len() == 1
                    && self.is_concrete_iter_constructor(&reg)
                    && !args[0]
                        .concretetype()
                        .as_ref()
                        .is_some_and(lltype_is_raw_char_array_ptr)
                {
                    if (first_arg_is_string_byte_view || self.var_is_str_repr(&args[0]))
                        && self.mir_target_is_const_eq_iter_position(target)
                    {
                        self.bind_str_view_local(dest_local, args[0].clone());
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let recv = if first_arg_is_string_byte_view || self.var_is_str_repr(&args[0]) {
                        self.emit_ll_str_to_u8_list(bb_id, args[0].clone())
                    } else if first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| !slice_ty_item_is_object_pointer(ty, self.llbc))
                        && let Some(header) = arg_locals
                            .first()
                            .copied()
                            .flatten()
                            .and_then(|local| self.vec_header_of_whole_slice_view(bb_id, local))
                    {
                        header
                    } else {
                        args[0].clone()
                    };
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![
                                    "core".to_string(),
                                    "slice".to_string(),
                                    "iter".to_string(),
                                ],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![recv]),
                            result_ty: ValueType::Ref(None),
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::str::<Impl>::chars` (and the autoderef `String` →
                // `str` receiver) constructs `rutf8.Utf8StringIterator`, not
                // a byte `StringIteratorRepr`.  Emit `__majit_utf8iter(s)`
                // with `fun_decl_id: None` so CallRegistry is not asked for
                // the Opaque `chars` body (`Utf8StringIteratorRepr`).
                if args.len() == 1 && self.is_str_chars_constructor(&reg, first_arg_ty.as_ref()) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![crate::runtime_names::shims::UTF8_ITER.to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Ref(None),
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::str::<Impl>::as_ptr` on a string-family receiver
                // is `rffi.get_raw_address_of_string` (`CCHARP`).  Emit
                // `__majit_get_raw_address_of_string(s)` with
                // `fun_decl_id: None` so CallRegistry is not asked for
                // the Opaque `as_ptr` body.  `AtomicIsize::as_ptr` and
                // slice/vec `as_ptr` have no `str` path segment.
                if args.len() == 1
                    && self.is_str_as_ptr(&reg, first_arg_ty.as_ref(), const_arg_ty.as_ref())
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    stamp_as_ccharp(&res);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec![
                                    crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING
                                        .to_string(),
                                ],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::str::<Impl>::len` on a string-family receiver
                // is `len(s)` = `ll_strlen` (`rstr.py
                // AbstractStringRepr.rtype_len`), planted as the
                // `__strlen` marker the rtyper adapter and `jtransform`
                // both lower. Slice/Vec/Wtf8 `len` have their own arms.
                if args.len() == 1
                    && self.is_str_len(&reg, first_arg_ty.as_ref(), const_arg_ty.as_ref())
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__strlen".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::str::<Impl>::contains(haystack, needle)` is the
                // flowspace `contains` operation (`op.contains(container, item)`,
                // `rstr.py` `rtype_contains`).  A `char` Pattern — including
                // the utf8iter code-point Variable `decompose_valuefmt` feeds
                // `FMTS.contains(spec)` — becomes a one-code-point UTF-8
                // string (`rutf8.py unichr_as_utf8`) so the pairtype is
                // String+String.  `&str` / `&String` needles stay as the
                // string.  Any other Pattern (closure, `&[char]`, …) keeps
                // the residual FunctionPath.
                if args.len() == 2
                    && self.is_str_contains_call(&reg)
                    && let Some(kind) = self.str_contains_needle_kind(
                        &reg,
                        second_arg_ty.as_ref(),
                        second_const_arg_ty.as_ref(),
                    )
                {
                    let needle = match kind {
                        StrContainsNeedleKind::Char => {
                            self.emit_codepoint_as_utf8(mir_bb, &args[1], arg_operands.get(1))?
                        }
                        StrContainsNeedleKind::Str => args[1].clone(),
                    };
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "contains".to_string(),
                            lhs: args[0].clone(),
                            rhs: needle,
                            result_ty: ValueType::Bool,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::str::<Impl>::find` / `rfind` is the flowspace
                // method call (`getattr(s, 'find'/'rfind')` +
                // `simple_call(needle)`), then `None` when the RPython
                // result is `-1` (`rstr.py` `rtype_method_find`). A
                // `char` Pattern is `unichr_as_utf8` then the
                // String+String find pair; `&str` / `&String` stay the
                // string. Any other Pattern keeps the residual.
                if self.try_lower_str_findlike(
                    mir_bb,
                    &reg,
                    &args,
                    arg_operands.get(1),
                    second_arg_ty.as_ref(),
                    second_const_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `core::str::<Impl>::strip_prefix(s, pat)` is
                // `Some(s[len(pat):])` when `s.startswith(pat)`, else
                // `None` (`rstr.py` `ll_startswith` +
                // `ll_stringslice_startonly`). `strip_suffix(s, pat)` is
                // `Some(s[:len(s)-len(pat)])` when `s.endswith(pat)`,
                // else `None` (`ll_endswith` + `ll_stringslice_startstop`).
                // A `char` Pattern is `unichr_as_utf8` then the
                // String+String pair; `&str` / `&String` stay the string.
                if self.try_lower_str_strip_affix(
                    mir_bb,
                    &reg,
                    &args,
                    arg_operands.get(1),
                    second_arg_ty.as_ref(),
                    second_const_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `core::str::<Impl>::split_once(s, pat)` /
                // `rsplit_once(s, pat)` is `Some((s[:i], s[i+len(pat):]))`
                // when `i = s.find(pat)` / `s.rfind(pat)` satisfies
                // `i >= 0`, else `None` (`rstr.py` `rtype_method_find` /
                // `ll_stringslice_startstop` / `ll_stringslice_startonly`).
                // `ge` against 0 is `binaryop.py` `_compare_helper`'s
                // `nonneg=True` on the true branch, so `s[:i]` has a
                // proven non-negative stop. A `char` Pattern is
                // `unichr_as_utf8` then the String+String find pair;
                // `&str` / `&String` stay the string.
                if self.try_lower_str_split_once(
                    mir_bb,
                    &reg,
                    &args,
                    arg_operands.get(1),
                    second_arg_ty.as_ref(),
                    second_const_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `core::ptr::{const_ptr,mut_ptr}::<Impl>::is_null(p)`
                // spelling follows intern of the pointer.
                //
                // SomePtr (word-storage ADT, flavor-raw, Address, GCREF,
                // scalar, GcArray wrapper / `TypedItemsBlock`):
                // `eq(bool(p), Constant(False))` (`llannotation.py`
                // `SomePtr.bool`, `rptr.py` `PtrRepr.rtype_bool` →
                // `ptr_nonzero`, `raddress.py` `AddressRepr.rtype_bool` →
                // `adr_ne`). `SomePtr.can_be_none` is False, so `is_`
                // would fold. Flowspace has no `not_` op; `operator.not_`
                // is `bool` plus inversion. Routing as
                // `getattr(p, "is_null")` dies on `String`.
                //
                // SomeInstance / SomeString (GC string, registered GC
                // instance, or classed T that is not word-storage):
                // `is_(p, Constant(None))` (`rnone.py` `rtype_is_None` →
                // `ptr_iszero`). `Constant(None)` is Void (`rmodel.py`
                // `pairtype(Repr, VoidRepr).convert_from_to`). Classed T
                // stays `InstanceRepr` (`rclass.py` `getgcflavor`); a
                // type object is this case (`raw_struct_ptr_from_layout`).
                if args.len() == 1 && self.is_raw_ptr_is_null(&reg) {
                    // GCREF (`llmemory.py` `GCREF = Ptr(GcOpaqueType('GCREF'))`)
                    // operand typed GCREF so `bool` lowers to `ptr_nonzero`
                    // rather than `int_is_true` (`w_pytraceback_new`
                    // `raw.is_null()`).
                    if first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_gcref_spelling(ty, self.llbc))
                    {
                        if !matches!(
                            crate::model::FunctionGraph::concretetype_of(&args[0]),
                            crate::model::ConcreteType::GcRef
                        ) {
                            args[0].set_concretetype(Some(
                                crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
                            ));
                        }
                    }
                    let keep_is_none = self.is_raw_ptr_is_null_keeps_is_none(first_arg_ty.as_ref());
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    if keep_is_none {
                        let none = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(none.clone()),
                            kind: OpKind::ConstNone,
                        });
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::BinOp {
                                op: "is_".to_string(),
                                lhs: args[0].clone(),
                                rhs: none,
                                result_ty: ValueType::Int,
                            },
                        });
                    } else {
                        let truth = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        let false_var = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(truth.clone()),
                            kind: OpKind::UnaryOp {
                                op: "bool".to_string(),
                                operand: args[0].clone(),
                                result_ty: ValueType::Bool,
                            },
                        });
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(false_var.clone()),
                            kind: OpKind::ConstBool(false),
                        });
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::BinOp {
                                op: "eq".to_string(),
                                lhs: truth,
                                rhs: false_var,
                                result_ty: ValueType::Int,
                            },
                        });
                    }
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<[T]>::is_empty` is `arraylen_gc(s) == 0`.  Keep both
                // operations in the graph instead of residualizing the
                // graph-less std helper.  A string-byte-view (`as_bytes()`)
                // is `ll_strlen == 0`, not a GcArray header read.
                if args.len() == 1 && self.is_slice_is_empty(&reg) {
                    let str_family_len = first_arg_is_string_byte_view
                        || self.var_is_str_family_len_receiver(&args[0], first_arg_ty.as_ref());
                    let leftover_f1_recv = first_arg_ty.as_ref().is_some_and(|ty| {
                        tyref_is_leftover_f1_slice_value(ty, self.llbc)
                            || tyref_is_leftover_f1_pair(ty, self.llbc)
                            || tyref_is_leftover_f1_fat_box(ty, self.llbc)
                    });
                    let fat_len = if str_family_len {
                        None
                    } else {
                        self.fat_len_of(bb_id, &args[0])
                    };
                    let len = if let Some(len_var) = self.array_view_logical_len_for_var(&args[0]) {
                        self.bind_array_view_len_in_block(bb_id, len_var)
                    } else if let Some(len_var) = fat_len {
                        len_var
                    } else if leftover_f1_recv {
                        self.window_len_of_data_word(bb_id, &args[0])
                            .ok_or_else(|| {
                                LowerError::Unsupported(format!(
                                    "bb{mir_bb}: leftover F1 is_empty without a length word"
                                ))
                            })?
                    } else {
                        self.emit_slice_len(
                            bb_id,
                            &args[0],
                            str_family_len,
                            first_arg_is_list_view,
                            self.slice_object_array_type_id(&reg),
                        )?
                    };
                    self.emit_int_eq_zero(bb_id, dest_local, len);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<[T]>::len` is already a low-level GcArray operation in
                // the translated type model.  Emit ArrayLen directly, just
                // as `Rvalue::Len(place)` eventually does, so a gateway
                // wrapper's red `&[PyObjectRef]` argument never detours
                // through an unregistered host residual.
                //
                // A string-byte-view (`as_bytes()`) is the same place
                // `Rvalue::Len` rewrites to `__strlen`: the view is the
                // `W_UnicodeObject`, not a GcArray header.
                if args.len() == 1 && self.is_slice_len(&reg) {
                    // A `Box<[T]>` field read — list views included — reads the fat pointer's length word (`rlist.py` `ll_length` reads the list's own length);
                    // a list view with no fat word in the graph (a parameter, a `Vec`) keeps `__len`.
                    let str_family_len = first_arg_is_string_byte_view
                        || self.var_is_str_family_len_receiver(&args[0], first_arg_ty.as_ref());
                    let leftover_f1_recv = first_arg_ty.as_ref().is_some_and(|ty| {
                        tyref_is_leftover_f1_slice_value(ty, self.llbc)
                            || tyref_is_leftover_f1_pair(ty, self.llbc)
                            || tyref_is_leftover_f1_fat_box(ty, self.llbc)
                    });
                    let fat_len = if str_family_len {
                        None
                    } else {
                        self.fat_len_of(bb_id, &args[0])
                    };
                    let res = if let Some(len_var) = self.array_view_logical_len_for_var(&args[0]) {
                        self.bind_array_view_len_in_block(bb_id, len_var)
                    } else if let Some(len_var) = fat_len {
                        len_var
                    } else if leftover_f1_recv {
                        self.window_len_of_data_word(bb_id, &args[0])
                            .ok_or_else(|| {
                                LowerError::Unsupported(format!(
                                    "bb{mir_bb}: leftover F1 slice::len without a length word"
                                ))
                            })?
                    } else {
                        self.emit_slice_len(
                            bb_id,
                            &args[0],
                            str_family_len,
                            first_arg_is_list_view,
                            self.slice_object_array_type_id(&reg),
                        )?
                    };
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `items_block_items_base(block)` on a fixed-list GcArray
                // is `ll_fixed_items` (`rlist.py` `FixedSizeListRepr`):
                // the translated value is the array header itself. Alias
                // to the receiver so a subsequent `*base.add(idx)` is
                // `getarrayitem_gc` on that array, not a call whose
                // `*mut ItemsBlock` signature seeds `SomeInstance` and
                // unions with `SomeList` at `mergeinputargs`. A scalar
                // `_arrayfld` block (`TypedItemsBlock`) is the same
                // identity: `typed_items_block_items_base` is
                // `ll_fixed_items` of `GcArray(ITEM)`. The same callee
                // on a resizable list's `l.items` header stays a call;
                // the split is the operand's lowleveltype.
                if args.len() == 1
                    && regular_call_name_path(&reg, self.llbc)
                        .is_some_and(|path| items_block_accessor_returns_its_block(&path))
                    && (match arg_locals.first().copied().flatten() {
                        Some(local) => self.local_is_fixed_object_array(local)?,
                        None => false,
                    } || first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| self.tyref_is_scalar_flexible_gcarray(ty)))
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `items_block_capacity` on a fixed-list GcArray is
                // `ll_fixed_length` (`rlist.py` `FixedSizeListRepr`): `len`
                // of the array itself. The same callee on a resizable
                // `ItemsBlock` is `len(l.items)` (`rlist.py`
                // `_ll_list_resize_hint`) and stays a call: pyre empty
                // lists keep a NULL `items` field and
                // `items_block_capacity` returns 0 for NULL, while
                // PyPy's `ll_newemptylist` allocates a zero-length array
                // so `len(l.items)` is always safe. pyre does not have
                // that non-null empty storage yet. The split is the
                // operand's lowleveltype (`[*mut PyObject]` /
                // `FixedObjectArray` vs the header).
                if args.len() == 1
                    && self.is_items_block_capacity(&reg)
                    && match arg_locals.first().copied().flatten() {
                        Some(local) => self.local_is_fixed_object_array(local)?,
                        None => false,
                    }
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayLen {
                            base: args[0].clone(),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `items_block_items_base` on a fixed-list GcArray is the
                // list itself (`rlist.py` `FixedSizeListRepr`,
                // `W_TupleObject.getitem` is `self.wrappeditems[index]`).
                // Alias the destination to the operand so `*base.add(idx)`
                // indexes that list. The same callee on an `ItemsBlock`
                // header stays a call. The split is the operand's
                // lowleveltype (`[*mut PyObject]` / `FixedObjectArray` vs
                // the header).
                if args.len() == 1
                    && self.is_items_block_items_base(&reg)
                    && match arg_locals.first().copied().flatten() {
                        Some(local) => self.local_is_fixed_object_array(local)?,
                        None => false,
                    }
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `FixedObjectArray::len` reads the array's own length
                // header, which is `arraylen_gc` — so emit `ArrayLen`
                // rather than routing it through the `__len` call below.
                //
                // The receiver is the virtualizable array
                // (`PyFrame.locals_cells_stack_w`), and the codewriter's
                // virtualizable protocol requires it to be consumed by an
                // array operation in its defining block.  A `__len` call
                // passes it as a *call argument* instead, which reaches
                // `jtransform`'s `handle_residual_call` and trips
                // `_check_no_vable_array` ("a virtualizable array is passed
                // around") — witnessed on `pyframe::<Impl>::_check_stack_index`,
                // whose `locals_w!(self).len()` lowered to
                // `FieldRead(locals_cells_stack_w)` feeding
                // `Call(__len, [array])`.
                //
                // This completes the array-op family the front already
                // applies to the same receiver: `is_object_array_set_ref_call`
                // gives `set_ref` an `ArrayWrite`, and the workspace `Index`
                // interception gives `index` / `index_mut` an
                // `ArrayRead` / `ArrayWrite`.  `IntArray` is a
                // `{ block, len }` record; `is_container_len` reads that
                // word as a `FieldRead`.
                if args.len() == 1 && self.is_object_array_len(&reg) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ArrayLen {
                            base: args[0].clone(),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Vec::len` returns the container element
                // count.  Emit the `__len` operation on the receiver — the
                // rtyper routes it through the `len` op
                // (`flowspace_adapter`), which on a `SomeList` receiver
                // lowers to `AbstractBaseListRepr.rtype_len` — instead of
                // the `getattr("len")` the generic method fallback emits,
                // which dead-ends at `Cannot find attribute "len"` on the
                // list annotation.  Same routing
                // [`is_concrete_iter_constructor`] gives the container
                // `iter`.
                // `IntArray::len` is the same call:
                // the receiver is the `{ block, len }` struct, so `__len`
                // becomes `getattr("__len__")`. [`Self::is_container_len`]
                // emits the `FieldRead` of `len` (`typed_array_len_owner`)
                // instead of entering that body.
                // `Vec::is_empty` is the same length op compared with 0
                // (`rlist.py` `ll_length`; RPython has no `is_empty`
                // callee). Dispatch stays per receiver (`ListRepr` /
                // `RustVecRepr` `rtype_len`).
                let is_container_is_empty = self.is_container_is_empty(&reg);
                if args.len() == 1 && (self.is_container_len(&reg) || is_container_is_empty) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    // `Vec::len` on a declared virtualizable array field is
                    // `arraylen_vable` (`rewrite_op_getarraysize`), not a
                    // residual `__len` that would carry the array out of the
                    // block. The index check uses the same length.
                    let vable_array = self.release_declared_vable_array_address(&args[0]);
                    // `Vec::len` is `rlist.ll_length`: `return l.length`,
                    // oopspec `list.len`. The rtyper's `len` op on a
                    // `SomeList` is that read. A `FieldRead` named `"len"`
                    // reaches the annotator as `getattr(list, "len")`, and
                    // the list struct has no such attribute
                    // (`rlist.py` `("length", Signed)`).
                    let rust_vec_kind = first_arg_ty
                        .as_ref()
                        .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc));
                    let kind = if vable_array {
                        OpKind::ArrayLen {
                            base: args[0].clone(),
                            array_type_id: None,
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        }
                    } else if let Some(kind) = rust_vec_kind {
                        // A `Vec` of one-word items: an inline field keeps the
                        // `(base, field)` length-word read; every other
                        // receiver is its header address and calls
                        // `ll_vec_length`.
                        if let Some(len) = inline_vec_field_part(
                            &mut self.graph,
                            bb_id,
                            &args[0],
                            crate::model::VecFieldPart::Len,
                            ValueType::Int,
                        ) {
                            // `rlist.ll_length` is `return l.length`. The
                            // component is a new op; the whole-field read
                            // stays the key (`retarget_fat_operand`: one
                            // field feeds `.len()` and an index). Dropping
                            // it here is unsound: `count_var_uses` only
                            // sees already-lowered uses, so a later
                            // `gcarray_from_pyobject_vec` / link of the
                            // same field would keep a dead operand.
                            if is_container_is_empty {
                                self.emit_int_eq_zero(bb_id, dest_local, len);
                            } else {
                                self.local_var[dest_local] = Some(LocalValue::One(len));
                            }
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: rust_vec_helper_segments(
                                    majit_ir::rvec::VecOp::Length,
                                    kind,
                                ),
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        }
                    } else if let Some(owner) = self.typed_array_len_owner(&reg) {
                        // The `IntArray` record's `len` is the LIST
                        // `length` word (`rlist.py`); the record is not a
                        // `SomeList`.  `__len` on that struct is
                        // `getattr(__len__)` on a classdef with no such
                        // method; the word is
                        // `getfield_gc_i` of `len`.  Signed, matching
                        // `("length", Signed)` and `getfield_gc_i`.
                        OpKind::FieldRead {
                            base: args[0].clone(),
                            field: FieldDescriptor::new("len", Some(owner.to_string())),
                            ty: ValueType::Int,
                            pure: true,
                        }
                    } else {
                        // `signature.py` `num_argnames` / `scope_length` are
                        // `len(self.argnames)`. A `Vec` whose item is wider
                        // than one word is still that header word
                        // (`rlist.ll_length`), not a value the codewriter can
                        // pass to `__len`. The address of the inline header
                        // on a GC struct is `rewrite_op_getsubstruct`'s
                        // refusal. The component read is the length; drop the
                        // address when nothing else consumes it.
                        let wide_vec = first_arg_ty
                            .as_ref()
                            .is_some_and(|ty| tyref_is_vec_value(ty, self.llbc));
                        if wide_vec
                            && let Some(len) = inline_vec_field_part(
                                &mut self.graph,
                                bb_id,
                                &args[0],
                                crate::model::VecFieldPart::Len,
                                ValueType::Int,
                            )
                        {
                            // Same as the one-word arm: keep the whole-field
                            // read; the length word is a second getfield.
                            if is_container_is_empty {
                                self.emit_int_eq_zero(bb_id, dest_local, len);
                            } else {
                                self.local_var[dest_local] = Some(LocalValue::One(len));
                            }
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        // Kind-None native Vec header (`*mut Vec<u8>`, `&*ptr`,
                        // `&Vec<u8>`/`&mut Vec<u8>` param or return):
                        // `ll_vec_as_len` reads `VEC_LEN_WORD` (`rlist.py`
                        // `ll_length`, `rrustvec.rs` `RustVecRepr::rtype_len`).
                        // Residual `__len` rtypes as `FixedSizeListRepr`
                        // `ll_fixed_length` / `getarraysize` on `VEC_CAP_WORD`.
                        if self.var_or_ty_is_native_kind_none_vec_with_local(
                            &args[0],
                            first_arg_ty.as_ref(),
                            arg_locals.first().copied().flatten(),
                        ) {
                            let len = self.emit_native_vec_as_len(mir_bb, args[0].clone());
                            let bb_id = self.emit_bb(mir_bb);
                            if is_container_is_empty {
                                self.emit_int_eq_zero(bb_id, dest_local, len);
                            } else {
                                // `ll_vec_as_len` is Int (`emit_native_vec_as_len_of_header`);
                                // a `usize` dest is Unsigned (`pair_of_native_vec`).
                                let len = self.retype_word(
                                    mir_bb,
                                    len,
                                    &ValueType::Int,
                                    &ValueType::Unsigned,
                                );
                                self.local_var[dest_local] = Some(LocalValue::One(len));
                            }
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                        OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__len".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        }
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind,
                    });
                    if is_container_is_empty {
                        self.emit_int_eq_zero(bb_id, dest_local, res);
                    } else {
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Vec::set_len(v, n)` on an inline field is `l.length = n`
                // (`rlist.py` `ll_set_length`). A standalone `Vec` is not
                // that LIST header; the generic call path keeps the std
                // method so a raw buffer's `set_len` is not recorded as a
                // GC setfield.
                if args.len() == 2
                    && self.is_vec_set_len(&reg)
                    && let Some(kind) = vec_set_len_write(&self.graph, &args[0], args[1].clone())
                {
                    self.graph
                        .block_mut(bb_id)
                        .operations
                        .push(SpaceOperation { result: None, kind });
                    // `ll_set_length` is void. Bind a unit dest only when
                    // the MIR dest is `()`; a dest typed as the header is
                    // the same pointer `l.length = n` leaves unchanged.
                    let dest_is_void = matches!(self.value_type_of(&call.dest.ty), ValueType::Void);
                    self.local_var[dest_local] = Some(LocalValue::One(if dest_is_void {
                        self.emit_unit(bb_id)
                    } else {
                        args[0].clone()
                    }));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `IntArray::as_slice` is `from_raw_parts(base, length)`. The receiver is the
                // record that holds the array, so aliasing it makes the
                // following index `getitem_SomeInstance`. Read the array
                // field and narrow it to `[i64]`, the GcArray the
                // unwrapped push sites write. Record the length field so a
                // length read of the view is `ll_length`, not
                // `ll_fixed_length` of the items block.
                if args.len() == 1
                    && let Some((owner, root)) = self.numeric_array_slice_view_owner(&reg)
                {
                    let block = self.emit_numeric_array_items_read(bb_id, args[0].clone(), owner);
                    let logical_len =
                        self.emit_numeric_array_len_read(bb_id, args[0].clone(), owner);
                    let view =
                        self.narrow_value_to_instance_root(bb_id, LinkArg::Value(block), root);
                    self.local_var[dest_local] = Some(LocalValue::One(
                        view.as_variable()
                            .expect("a numeric-items view stays a Variable")
                            .clone(),
                    ));
                    self.record_numeric_array_view_len(dest_local, logical_len);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Vec::as_slice` / `<[T]>::as_slice` borrows the same
                // elements over shared storage — identity on the list
                // model.  Alias the result to the receiver so the consumer
                // reads the list directly, instead of the
                // `getattr("as_slice")` the generic method fallback emits,
                // which dead-ends at `Cannot find attribute …` on the list
                // annotation.  Same shape as the reflexive identity aliases
                // below.
                //
                // `Vec<PyObjectRef>::as_slice` is [`Self::try_lower_object_vec_whole_list_view`].
                if args.len() == 1 && self.is_container_slice_identity(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<[T]>::as_ptr` — the slice's data pointer is the receiver
                // value in the erased array-pointer model.  Alias the result to
                // the receiver (twin of the `as_slice` identity above and
                // `NonNull::as_ptr`) when dest getkind is still `ref`. Dest
                // `*mut u8` is `rffi.CCHARP` (`history.py` `getkind` of a
                // raw `Ptr` is `'int'`), so a GC receiver is
                // `rbuiltin.py` `rtype_cast_ptr_to_int`. A `Vec::as_ptr` is
                // deliberately excluded (its items live behind a getfield,
                // not the receiver) — see `is_container_as_ptr_identity`.
                // A window's `as_ptr` is `FatData` only; it does not mark
                // `string_byte_view`. A W1 `as_bytes()` view keeps the mark
                // via `alias_dest_to_arg0_inherit`.
                // A W2 list receiver (`&mut [u8]` / `Vec<u8>` after
                // as_mut_slice identity) is `rgc.nonmoving_raw_ptr_for_resizable_list`
                // (`emit_list_items_ccharp`), the same helper the
                // `alloc::vec::as_ptr` arm below uses. Identity would alias
                // dest to the list header (Signed) and never emit that CCHARP.
                if args.len() == 1 && self.is_container_as_ptr_identity(&reg) {
                    if first_arg_is_list_view
                        || first_arg_ty
                            .as_ref()
                            .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
                    {
                        let ptr = self.emit_list_items_ccharp(mir_bb, args[0].clone());
                        self.local_var[dest_local] = Some(LocalValue::One(ptr));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // A fat `Box<[T]>` receiver's data word is not the box
                    // variable. `arraylen_gc` on that word reads a constant.
                    let data = if let Some(data) =
                        self.fat_component(bb_id, &args[0], crate::model::VecFieldPart::FatData)
                    {
                        data
                    } else {
                        args[0].clone()
                    };
                    // A W1 string view is still `Ptr(STR)` (`rstr.py
                    // ll_stritem_nonneg`), not a materialized CCHARP window.
                    // `is_as_view_noop`: receiver and dest share a repr
                    // class (10-26). `slice_as_ptr_word` only when they
                    // differ. Mark dest so `p.add(i)` sees the STR even
                    // when `merge_string_byte_view_state` skipped the
                    // successor (`*const u8` is not a pre-pass window).
                    let view_noop =
                        is_as_view_noop(self.llbc, &reg, first_arg_ty.as_ref(), &call.dest.ty);
                    let data = if view_noop {
                        data
                    } else {
                        self.slice_as_ptr_word(mir_bb, &call.dest.ty, data, true)
                    };
                    if view_noop {
                        self.alias_dest_to_arg0(dest_local, data, true);
                    } else {
                        self.stamp_pair_window_as_ptr_ccharp(&call.dest.ty, &data);
                        self.alias_dest_to_arg0_inherit(dest_local, data, &arg_locals);
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `UnsafeCell<T>` is `#[repr(transparent)]` over `T`. `new`,
                // `get`, and `get_mut` are the cell word itself — the same
                // identity as `<*mut T>::cast_mut`. `core` has no graph for
                // them, so alias the result to the single argument.
                if args.len() == 1 && self.is_unsafecell_word_identity(&reg) {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                let cell_method = cell_method_of_call(
                    self.llbc,
                    &reg,
                    args.len(),
                    second_arg_ty.as_ref().or(second_const_arg_ty.as_ref()),
                    &call.dest.ty,
                );
                // The read is the containing field's own `getfield`
                // (`jtransform.py rewrite_op_getfield`); `Cell<T>` is
                // transparent over `T`, e.g. `nestedscope.py
                // CellFamily.ever_mutated` is a plain attribute.
                if cell_method == Some(CellMethod::Get) {
                    if let Some(slot) = self.mem_slot(arg_locals.first().copied().flatten()) {
                        let v = self.read_mem_slot(mir_bb, &slot)?;
                        self.local_var[dest_local] = Some(LocalValue::One(v));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // Field-address `Cell::get` is that field's `getfield`
                    // (`jtransform.py` `rewrite_op_getfield`). The borrow
                    // is `taken_by_address` on the preceding FieldRead.
                    if let Some(OpKind::FieldRead {
                        base,
                        mut field,
                        pure,
                        ..
                    }) = self.address_field_read_of(bb_id, &args[0])
                    {
                        field.taken_by_address = false;
                        let ty = self.value_type_of(&call.dest.ty);
                        let res = self
                            .graph
                            .alloc_value_var_with_type(concretetype_for_field(&ty));
                        stamp_int_type(&res, &ty);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::FieldRead {
                                base,
                                field,
                                ty,
                                pure,
                            },
                        });
                        let res = self.recast_onto_dest_class_root(bb_id, res, &call.dest.ty);
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // No containing field place: the call stays
                    // (`jtransform.py rewrite_op_getfield` has no field to
                    // read), except a GCREF `FieldRead` without
                    // `taken_by_address` is still that field's value.
                    if tyref_is_copy_scalar_or_thin_ptr(&call.dest.ty, self.llbc)
                        && !first_arg_ty.as_ref().is_some_and(|ty| {
                            tyref_is_borrowed_transparent_scalar(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        })
                    {
                        let dest_ty = tyref_to_value_type_with(
                            &call.dest.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        );
                        let field_kind = {
                            let mut found = None;
                            for block in &self.graph.blocks {
                                for op in block.operations.iter().rev() {
                                    let OpKind::FieldRead { field, .. } = &op.kind else {
                                        continue;
                                    };
                                    if op.result.as_ref() == Some(&args[0])
                                        && field.vec_part.is_none()
                                        && !field.inline_vec
                                    {
                                        found = Some(op.kind.clone());
                                        break;
                                    }
                                }
                                if found.is_some() {
                                    break;
                                }
                            }
                            found
                        };
                        if let Some(OpKind::FieldRead {
                            base,
                            mut field,
                            pure,
                            ..
                        }) = field_kind
                        {
                            field.taken_by_address = false;
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(res.clone()),
                                kind: OpKind::FieldRead {
                                    base,
                                    field,
                                    ty: dest_ty,
                                    pure,
                                },
                            });
                            self.local_var[dest_local] = Some(LocalValue::One(res));
                            let target_bb = self.block_id[target];
                            let link_args = self.edge_args(mir_bb, target)?;
                            self.graph.set_goto(bb_id, target_bb, link_args);
                            return Ok(());
                        }
                    }
                }
                // `Cell::set(&self, v)` is the containing field's own
                // `setfield` (`jtransform.py rewrite_op_setfield`). The
                // borrow names the place: a call that makes `v` ends the
                // block of the borrow, and the Variable that crosses the
                // edge is the word the field held. `*c` of a pointer word
                // has no containing field and is written below.
                if cell_method == Some(CellMethod::Set) {
                    let scalar = second_arg_ty
                        .as_ref()
                        .or(second_const_arg_ty.as_ref())
                        .is_some_and(|ty| tyref_is_primitive_scalar(ty, self.llbc));
                    let slot = self
                        .mem_slot(arg_locals.first().copied().flatten())
                        .filter(|slot| scalar || self.bare_deref_place(slot).is_none());
                    if let Some(slot) = slot {
                        self.write_mem_slot(mir_bb, slot, args[1].clone())?;
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `Cell::replace(&self, v)` is that field's `getfield` then
                // `setfield` (`jtransform.py rewrite_op_getfield` /
                // `rewrite_op_setfield`).
                if cell_method == Some(CellMethod::Replace) {
                    if let Some(slot) = self.mem_slot(arg_locals.first().copied().flatten()) {
                        let old = self.read_mem_slot(mir_bb, &slot)?;
                        self.write_mem_slot(mir_bb, slot, args[1].clone())?;
                        self.local_var[dest_local] = Some(LocalValue::One(old));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `Cell<T>` is `#[repr(transparent)]` over `UnsafeCell<T>`.
                // `set` is a store of that inner word (`setfield` on the
                // owning struct). Scalar `get` is the field-place rewrite
                // above. A write through the cell address would assemble
                // `setfield_gc` on an interior pointer (`jtransform.py`
                // `rewrite_op_setfield` only barriers a gc STRUCT).
                if args.len() == 2 && self.is_cell_word_set(&reg) {
                    let payload_ty = first_arg_ty.as_ref().and_then(|ty| {
                        let peeled = self
                            .tyref_peel_ref_to_pointee(ty)
                            .unwrap_or_else(|| ty.clone());
                        self.tyref_adt_type_arg(&peeled, 0)
                    });
                    if let Some(value_ty) = second_arg_ty
                        .as_ref()
                        .or(second_const_arg_ty.as_ref())
                        .or(payload_ty.as_ref())
                    {
                        let ty = tyref_to_value_type_with(
                            value_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        );
                        let kind = if let Some(OpKind::FieldRead {
                            base, mut field, ..
                        }) = self.address_field_read_of(bb_id, &args[0])
                        {
                            field.taken_by_address = false;
                            OpKind::FieldWrite {
                                base,
                                field,
                                value: args[1].clone().into(),
                                ty,
                            }
                        } else {
                            let cell_ty = first_arg_ty.as_ref().map(|ty| {
                                self.tyref_peel_ref_to_pointee(ty)
                                    .unwrap_or_else(|| ty.clone())
                            });
                            let owner_declared_gc = cell_ty.as_ref().and_then(|ty| {
                                container_declared_gc(
                                    ty,
                                    self.llbc,
                                    self.gc_struct_ids,
                                    self.immutable_fields,
                                    &self.raw_alloc_flavor_structs,
                                )
                            });
                            OpKind::FieldWrite {
                                base: args[0].clone(),
                                field: FieldDescriptor::new(
                                    "value",
                                    Some("core::cell::Cell".into()),
                                )
                                .with_owner_declared_gc(owner_declared_gc),
                                value: args[1].clone().into(),
                                ty,
                            }
                        };
                        self.graph
                            .block_mut(bb_id)
                            .operations
                            .push(SpaceOperation { result: None, kind });
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }

                // `alloc::fmt::format` of a no-placeholder constant
                // message — `format!("literal")`, whose `format_args!`
                // lowered to `Arguments::from_str` (aliased to its
                // `__str_const` operand by the identity fold above).  The
                // render of a constant string is that string, so alias the
                // result to the constant instead of leaving an unregistered
                // `alloc::fmt::format` call.
                if args.len() == 1
                    && self.is_fmt_format_call(&reg)
                    && self.traces_to_str_const(&args[0])
                {
                    self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Resolve the target function's fully-qualified path
                // through the FunId → FunDecl table. `Trait` here is
                // Charon's "trait-bound generic resolved at extraction
                // time", which is itself a direct call once the impl
                // is selected — same OpKind shape as Direct.
                //
                // When the FunDecl's name path encodes an `Impl`
                // segment whose owner type is resolvable, emit
                // `CallTarget::Method` instead of `FunctionPath` so the
                // annotator's `MethodDesc.func_args`
                // (`annotator/description.rs`) prepends a
                // classdef-bound `SomeInstance` for `self`.  Without it,
                // the callee body's `self` lands with `classdef=None`
                // and any `.field` projection on it panics at
                // `unaryop.rs` (lib test
                // `generic_handler_graphs_keep_symbolic_fnaddr_surface`).
                // `spec_bindings` is the graph decision computed above
                // (`find_all_graphs` / `callparse`). Residual is all-One.
                let (segments, method_hint) =
                    self.call_target_segments(mir_bb, &reg, first_arg_ty.as_ref(), &spec_bindings)?;
                let original_segments = segments.clone();
                let original_matcher_segments =
                    call_segments_with_template_leaf(&original_segments);
                let original_method_hint = method_hint.clone();
                // FunDecl identity is the std `Vec` impl
                // (`FlowContext.call_function` keeps `w_function`). A
                // specialized instance leaf is `leaf__spec_<hash>` on
                // `original_segments`; `name_path` is still the template
                // (`alloc::vec::<Impl>::resize` / `clone_from` / `clear`).
                let name_path_segments = regular_call_name_path(&reg, self.llbc)
                    .map(|p| path_segments_respecting_angles(&p));
                let rust_vec_leaf = rust_vec_std_leaf(&original_segments).or_else(|| {
                    name_path_segments
                        .as_ref()
                        .and_then(|segs| rust_vec_std_leaf(segs))
                });
                // `extend_from_slice` of a `STR` onto `Vec<u8>` is the same
                // copy: convert the source first, then the existing
                // `list.extend` rewrite sees unsigned items.
                let std_extend_from_slice =
                    is_std_vec_extend_from_slice(&original_matcher_segments)
                        || name_path_segments
                            .as_ref()
                            .is_some_and(|segs| is_std_vec_extend_from_slice(segs));
                if args.len() == 2 && second_arg_is_string_byte_view && std_extend_from_slice {
                    args[1] = self.emit_ll_str_to_u8_list(bb_id, args[1].clone());
                }
                // `v.extend_from_slice(s)` of a `Vec<u8>` source onto a CHAR
                // list stays `list.extend` (`rtype_method_extend`). A window
                // source is `rlist.py` `ll_extend_with_str` at the FunDecl
                // intercept (`alloc::vec::<Impl>::extend_from_slice`): this
                // Direct Regular arm is not reached when the FunDecl spells
                // `&[u8]` (`pair_lens` takes the pair-ABI splice) or when
                // the intercept already returned.
                let extend_window_to_list = args.len() == 2
                    && std_extend_from_slice
                    && first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
                    && second_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc));
                // `<[T]>::to_vec(slice)` copies the slice into an owned Vec —
                // the RPython `list(slice)` builtin, whose `rtype_bltn_list`
                // (`rlist.py`) `gendirectcall`s `ll_copy`. Retarget the
                // call to the single-segment `list` builtin path so both the
                // annotator (SomeList result) and the rtyper (`rtype_n` ->
                // `rtype_bltn_list`) see a list construction. (The old
                // slice-identity alias was a miscompile: `to_vec` is a fresh
                // allocation, not an alias of the source.)
                // A `Vec` of one-word items is a raw header, not the list
                // `list(slice)` builds, so that copy stays a residual call
                // until the slice view is lowered.
                let (segments, method_hint) = if args.len() == 1
                    && is_slice_to_vec(&original_matcher_segments)
                    && tyref_rust_vec_item_kind(&call.dest.ty, self.llbc).is_none()
                {
                    (vec!["list".to_string()], None)
                } else if args.len() == 2
                    && (second_arg_is_string_byte_view || extend_window_to_list)
                    && std_extend_from_slice
                {
                    (
                        vec![
                            "vec".to_string(),
                            "Vec".to_string(),
                            "extend_from_slice".to_string(),
                        ],
                        None,
                    )
                } else if args.is_empty() && is_alloc_vec_new_segments(&segments) {
                    // `Vec::new()` is the empty-list constructor.  Retarget
                    // onto the `vec::Vec::new` path `flowspace_adapter`
                    // already rewrites to `newlist()` / `ll_newemptylist`.
                    // Keep the instance leaf so two opaque `Vec<T>::new`
                    // graphs do not share one symbolic fnaddr.
                    let leaf = segments
                        .last()
                        .cloned()
                        .unwrap_or_else(|| "new".to_string());
                    (vec!["vec".to_string(), "Vec".to_string(), leaf], None)
                } else if args.len() == 2
                    && is_vec_extend_segments(&original_matcher_segments)
                    && second_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_vec_value(ty, self.llbc))
                {
                    // PyPy expresses these source sites as list
                    // concatenation / `list.extend`, and
                    // `AbstractListRepr.rtype_method_extend` lowers them to
                    // `ll_extend`.  Rust's `Vec::extend(Vec<T>)` consumes its
                    // source, but the source is dead after the call and both
                    // values are translated lists, so route this exact
                    // by-value Vec input through the already-orthodox
                    // `extend_from_slice` → list.extend bridge.  An iterator
                    // value (`Vec::IntoIter`, Map, Range, or a custom iterator)
                    // is not a list and deliberately keeps the residual wall.
                    (
                        vec![
                            "vec".to_string(),
                            "Vec".to_string(),
                            "extend_from_slice".to_string(),
                        ],
                        None,
                    )
                } else if args.len() == 2
                    && crate::front::str_find::is_rpython_str_slice_prefix(&segments)
                {
                    // PyPy's `name[:dotindex]` reaches ordinary
                    // `rtype_getslice`.  Rust's core string index body is
                    // opaque to Charon, so route the exact interpreter
                    // compatibility helper through the existing marker that
                    // becomes `getslice(s, 0, stop)` after annotation.
                    (vec!["__getslice_rangeto".to_string()], None)
                } else {
                    (segments, method_hint)
                };
                // `Vec::set_len(n)` is `l.length = n` (`lltypesystem/rlist.py`
                // `ll_newlist` after `ll_newlist_hint`). There is no
                // `ll_vec_set_len` helper; write the header `len` word.
                // `VecFieldPart::Len` is the inline-field projection
                // (`inline_vec_field_part`); on this owner `fielddescrof`
                // would mint `len.len` with no parent SizeDescr
                // (`get_field_descr`). The codewriter stores the word
                // (`vec_set_header_word`).
                if args.len() == 1
                    && rust_vec_leaf == Some("clear")
                    && first_arg_ty
                        .as_ref()
                        .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                        .is_some()
                {
                    // `Vec::clear` is `Vec::truncate(0)` (`ll_listdelslice_startonly`).
                    let zero = self.emit_const_uint(mir_bb, 0);
                    let _ = self.emit_path_call(
                        mir_bb,
                        "vec::Vec::truncate",
                        vec![args[0].clone(), zero],
                        ValueType::Void,
                    );
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 2
                    && rust_vec_leaf == Some("set_len")
                    && first_arg_ty
                        .as_ref()
                        .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc))
                        .is_some()
                {
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::FieldWrite {
                            base: args[0].clone(),
                            field: FieldDescriptor::new("len", Some("alloc::vec::Vec".to_string())),
                            value: crate::model::LinkArg::Value(args[1].clone()),
                            ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // Dropped `Vec::drain(v, a..b)` is `del l[a:b]`
                // (`rlist.py` `ll_listdelslice_startstop`). Drain's
                // destructor does the deletion; `TermKind::Drop` of a
                // non-Vec header is a Goto, so a residual `drain` call
                // would drop the range. Recognise the MIR shape only:
                // std `Vec::drain` + immediate Drop of the Drain dest +
                // a captured `Range { start, end }` operand. rustc MIR
                // is `drain(self, Range)` (two args). A used Drain, or a
                // 2-arg call whose range is not that aggregate, stays
                // residual — the leaf name alone is not a rewrite.
                if rust_vec_leaf == Some("drain")
                    && self.mir_successor_is_immediate_drop_of_local(target, dest_local)
                {
                    let bounds =
                        dropped_vec_drain_range_bounds(&args, &self.slice_index_range_sites);
                    if let Some((start, stop)) = bounds {
                        let _ = self.emit_path_call(
                            mir_bb,
                            "__delslice_range",
                            vec![args[0].clone(), start, stop],
                            ValueType::Void,
                        );
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `ptr::copy_nonoverlapping::<T>(src, dst, n)` is
                // `rgc.ll_arraycopy` / `llmemory.raw_memcopy` of `n`
                // items (`rlist.py` `ll_arraycopy`). A one-word `T` is
                // `ll_slice_arraycopy_*`; `typed_items_block_items_base`
                // dests are the header, so add `itemoffsetof` first.
                // A non-one-word `T` is `rtype_copy_nonoverlapping`:
                // `cast_ptr_to_adr` then residual `raw_memcopy` of
                // `sizeof(T)*n` (`misc.py _raw_memcopy_opaque`).
                if args.len() == 3 && self.is_ptr_copy_nonoverlapping(&reg) {
                    let kind = first_arg_ty
                        .as_ref()
                        .and_then(|ty| raw_ptr_one_word_item_kind(ty, self.llbc))
                        .or_else(|| {
                            second_arg_ty
                                .as_ref()
                                .and_then(|ty| raw_ptr_one_word_item_kind(ty, self.llbc))
                        });
                    if let Some(kind) = kind
                        && let Some(src) = self.copy_nonoverlapping_item_addr(
                            mir_bb,
                            args[0].clone(),
                            arg_locals.first().copied().flatten(),
                            first_arg_ty.as_ref(),
                        )
                        && let Some(dst) = self.copy_nonoverlapping_item_addr(
                            mir_bb,
                            args[1].clone(),
                            arg_locals.get(1).copied().flatten(),
                            second_arg_ty.as_ref(),
                        )
                    {
                        let zero = self.emit_const_uint(mir_bb, 0);
                        let count_from = third_arg_ty
                            .as_ref()
                            .map(|ty| self.value_type_of(ty))
                            .unwrap_or(ValueType::Unsigned);
                        let count = self.retype_word(
                            mir_bb,
                            args[2].clone(),
                            &count_from,
                            &ValueType::Unsigned,
                        );
                        let _ = self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::ArrayCopy,
                                kind,
                            ),
                            vec![src, dst, zero.clone(), zero, count],
                            ValueType::Void,
                        );
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let itemsize = first_arg_ty
                        .as_ref()
                        .and_then(|ty| raw_ptr_pointee_byte_size(ty, self.llbc))
                        .or_else(|| {
                            second_arg_ty
                                .as_ref()
                                .and_then(|ty| raw_ptr_pointee_byte_size(ty, self.llbc))
                        })
                        .or_else(|| {
                            let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                                return None;
                            };
                            let fd = self.llbc.fn_by_id(*id)?;
                            raw_ptr_pointee_byte_size(fd.signature.inputs.first()?, self.llbc)
                        });
                    if let Some(itemsize) = itemsize
                        && let Some(src) = self.copy_nonoverlapping_raw_addr(
                            mir_bb,
                            args[0].clone(),
                            arg_locals.first().copied().flatten(),
                            first_arg_ty.as_ref(),
                        )
                        && let Some(dst) = self.copy_nonoverlapping_raw_addr(
                            mir_bb,
                            args[1].clone(),
                            arg_locals.get(1).copied().flatten(),
                            second_arg_ty.as_ref(),
                        )
                    {
                        let nbytes = self.scale_copy_count_to_nbytes(
                            mir_bb,
                            args[2].clone(),
                            third_arg_ty.as_ref(),
                            itemsize,
                        );
                        self.emit_raw_memcopy(mir_bb, src, dst, nbytes);
                        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    // Remaining raw `*u8` / usize `copy_nonoverlapping`
                    // (`copy_longdouble`, cffi `raw_read_u8`) stays HOST_ENV.
                }
                // A `Vec` of one-word items is the raw header `RustVecRepr`
                // lowers; its constructors, `push`, and `as_ptr` /
                // `as_mut_ptr` call the `ll_vec_*` helper that repr names
                // for the item kind, as the rtyper writes
                // `gendirectcall(ll_newlist_hint | ll_append | ll_items, ...)`
                // into the graph it hands the codewriter. `as_ptr` of a W2
                // `Vec<u8>` list is `rgc.nonmoving_raw_ptr_for_resizable_list`
                // (CCHARP). Any other `Vec<T>` still reads the header pointer
                // word (`rlist.py` `ll_items` / `ll_vec_as_ptr`).
                if args.len() == 1
                    && matches!(rust_vec_leaf, Some("as_ptr" | "as_mut_ptr"))
                    && (first_arg_is_list_view
                        || first_arg_ty
                            .as_ref()
                            .is_some_and(|ty| tyref_is_u8_list(ty, self.llbc)))
                    && !self.var_or_ty_is_native_kind_none_vec_with_local(
                        &args[0],
                        first_arg_ty.as_ref(),
                        arg_locals.first().copied().flatten(),
                    )
                {
                    let ptr = self.emit_list_items_ccharp(mir_bb, args[0].clone());
                    self.list_view_locals.retain(|&local| local != dest_local);
                    self.local_var[dest_local] = Some(LocalValue::One(ptr));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `alloc::vec::from_elem` (and Rust nightly-2026-11-25's
                // `alloc::vec::from_elem_global`) crate-strips to
                // `vec::from_elem{,_global}`; `is_alloc_vec_from_elem` still
                // wants the three-segment alloc path. A residual instance leaf
                // is `from_elem__inst_*` / `from_elem_global__inst_*`.
                let (segments, method_hint) = if args.len() == 2
                    && (call_path_ends_with(&original_segments, &["vec", "from_elem"])
                        || call_path_ends_with(&original_segments, &["vec", "from_elem_global"]))
                    && let Some(kind) = tyref_rust_vec_item_kind(&call.dest.ty, self.llbc)
                {
                    args.swap(0, 1);
                    if let Some(item) = rust_vec_one_word_copy_struct_item(&call.dest.ty, self.llbc)
                    {
                        args[1] = self.unwrap_one_word_struct_item(mir_bb, args[1].clone(), &item);
                    }
                    (
                        rust_vec_helper_segments(majit_ir::rvec::VecOp::AllocAndSet, kind),
                        None,
                    )
                } else {
                    let rust_vec_op = rust_vec_std_call(
                        &original_segments,
                        args.len(),
                        &call.dest.ty,
                        first_arg_ty.as_ref(),
                        self.llbc,
                    )
                    .or_else(|| {
                        name_path_segments.as_ref().and_then(|segs| {
                            rust_vec_std_call(
                                segs,
                                args.len(),
                                &call.dest.ty,
                                first_arg_ty.as_ref(),
                                self.llbc,
                            )
                        })
                    });
                    match rust_vec_op {
                        Some((op, kind)) => {
                            // `alloc::vec::from_elem(elem, n)` — the helper is
                            // `ll_alloc_and_set(count, item)`.
                            if op == majit_ir::rvec::VecOp::AllocAndSet && args.len() == 2 {
                                args.swap(0, 1);
                            }
                            let one_word = first_arg_ty
                                .as_ref()
                                .and_then(|ty| rust_vec_one_word_copy_struct_item(ty, self.llbc))
                                .or_else(|| {
                                    rust_vec_one_word_copy_struct_item(&call.dest.ty, self.llbc)
                                })
                                .or_else(|| {
                                    first_arg_ty.as_ref().and_then(|ty| {
                                        tyref_one_word_copy_struct_item(ty, self.llbc)
                                    })
                                });
                            if let Some(item) = one_word {
                                match op {
                                    majit_ir::rvec::VecOp::Append if args.len() >= 2 => {
                                        args[1] = self.unwrap_one_word_struct_item(
                                            mir_bb,
                                            args[1].clone(),
                                            &item,
                                        );
                                    }
                                    majit_ir::rvec::VecOp::InsertNonneg if args.len() >= 3 => {
                                        args[2] = self.unwrap_one_word_struct_item(
                                            mir_bb,
                                            args[2].clone(),
                                            &item,
                                        );
                                    }
                                    majit_ir::rvec::VecOp::AllocAndSet if args.len() >= 2 => {
                                        args[1] = self.unwrap_one_word_struct_item(
                                            mir_bb,
                                            args[1].clone(),
                                            &item,
                                        );
                                    }
                                    majit_ir::rvec::VecOp::Resize if args.len() >= 3 => {
                                        args[2] = self.unwrap_one_word_struct_item(
                                            mir_bb,
                                            args[2].clone(),
                                            &item,
                                        );
                                    }
                                    majit_ir::rvec::VecOp::PopNonneg => {
                                        let word = self.emit_path_call(
                                            mir_bb,
                                            &rust_vec_helper_segments(op, kind).join("::"),
                                            args.clone(),
                                            item.word_value_type(),
                                        );
                                        let inst = self.wrap_one_word_struct_item(
                                            mir_bb,
                                            word,
                                            &item,
                                            &call.dest.ty,
                                        )?;
                                        self.local_var[dest_local] = Some(LocalValue::One(inst));
                                        let target_bb = self.block_id[target];
                                        let link_args = self.edge_args(mir_bb, target)?;
                                        self.graph.set_goto(bb_id, target_bb, link_args);
                                        return Ok(());
                                    }
                                    _ => {}
                                }
                            }
                            (rust_vec_helper_segments(op, kind), None)
                        }
                        None if args.len() == 1
                            && matches!(rust_vec_leaf, Some("as_ptr" | "as_mut_ptr")) =>
                        {
                            // `ll_vec_as_ptr(header: usize)` reads `VEC_PTR_WORD`
                            // (`rvec.rs`). One-word `as_ptr` is `ll_vec_items_*`
                            // and takes the Vec; this arm is the kind-independent
                            // helper. Convert the Vec to that header the same way
                            // `pair_rustvec_integer_convert_from_to` /
                            // `gen_cast` do: `cast_ptr_to_int` then `r_uint`.
                            // Passing the Vec unique-graphs `vec_header_word`
                            // as `r_uint ∪ list` (`mergeinputargs`).
                            //
                            // Byte items (`Vec<u8>` / `CHAR`) are `rlist.py`
                            // `ll_items` / `rgc.py`
                            // `ll_nonmovable_raw_ptr_for_resizable_list`: the
                            // helper returns an integer word and the destination
                            // `*mut u8` / `*const u8` is `CCHARP`, so wrap with
                            // `cast_int_to_ptr(CCHARP, items)`. Other item kinds
                            // keep the integer result.
                            let signed =
                                push_cast_ptr_to_int(&mut self.graph, bb_id, args[0].clone());
                            args[0] = push_r_uint(&mut self.graph, bb_id, signed);
                            if tyref_is_raw_byte_ptr(&call.dest.ty, self.llbc) {
                                let items = self.emit_path_call(
                                    mir_bb,
                                    &rust_vec_as_ptr_helper_segments().join("::"),
                                    vec![args[0].clone()],
                                    ValueType::Unsigned,
                                );
                                let ccharp = emit_cast_int_to_ccharp(&mut self.graph, bb_id, items);
                                self.local_var[dest_local] = Some(LocalValue::One(ccharp));
                                let target_bb = self.block_id[target];
                                let link_args = self.edge_args(mir_bb, target)?;
                                self.graph.set_goto(bb_id, target_bb, link_args);
                                return Ok(());
                            }
                            (rust_vec_as_ptr_helper_segments(), None)
                        }
                        None => (segments, method_hint),
                    }
                };
                // `v.reverse()` reaches `<[T]>::reverse` through
                // `Vec::deref_mut` / `as_mut_slice`. A one-word-item Vec
                // aliases the slice to the header (`ll_vec_reverse`). An
                // object-pointer slice is the length-prefixed array, and
                // `rtype_method_reverse` (`rlist.py`) wants the FunctionPath
                // `flowspace_adapter` rewrites to `getattr(recv, "reverse")`.
                // Leaving Charon's impl `Method` on `[T]` residualizes
                // `core::slice::<Impl>::reverse` — `[T]` has no classdef.
                let (segments, method_hint) =
                    if args.len() == 1 && is_core_slice_reverse(&original_matcher_segments) {
                        match arg_locals.first().copied().flatten().and_then(|local| {
                            local_is_rust_vec_deref(self.body, self.llbc, local).or_else(|| {
                                // A whole-list view already lowered to an
                                // object-Vec header has no Rust-typed deref
                                // provenance; it is the Ref instance of the
                                // same `ll_reverse`.
                                self.local_is_object_vec_header(local)
                                    .then_some(majit_ir::rvec::VecItemKind::Ref)
                            })
                        }) {
                            Some(kind) => (
                                rust_vec_helper_segments(majit_ir::rvec::VecOp::Reverse, kind),
                                None,
                            ),
                            None => (original_segments.clone(), None),
                        }
                    } else {
                        (segments, method_hint)
                    };
                // `&mut vec[..]` of `Vec<PyObjectRef>` is the header address.
                // Write the shadow-stack range into that vec. The codewriter
                // sends the call back when that argument is not a signed word.
                // Method `RootScope::pin_roots(&self, slice)`: the guard is
                // the save_point word, the slice is the length-prefixed
                // GcArray (`rlist.py` `GcArray(OBJECTPTR)`). Free `pin_roots`
                // takes that one GcArray (`pin_roots_jit_abi`). Drop the
                // receiver when it is still present.
                let (segments, method_hint) = if original_segments.last().map(String::as_str)
                    == Some("pin_roots")
                    && original_segments.iter().any(|s| s == "gc_roots")
                {
                    if args.len() == 2 {
                        args.remove(0);
                        arg_locals.remove(0);
                    }
                    if args.len() == 1 {
                        (
                            vec![
                                "pyre_object".to_string(),
                                "gc_roots".to_string(),
                                "pin_roots".to_string(),
                            ],
                            None,
                        )
                    } else {
                        (segments, method_hint)
                    }
                } else {
                    (segments, method_hint)
                };
                // Method `RootScope::publish(&self, slice)` is the same
                // guard-word / GcArray split (`root_scope_publish_jit_abi`).
                // `get_and_call_function` publishes then normalizes; a pair
                // helper with the GcArray in rdi and leftover `len` in rdx
                // copies the length word as slot 0 (`pair_items`). Free
                // `publish_roots` takes the length-prefixed GcArray
                // (`publish_roots_jit_abi`).
                let (segments, method_hint) = if original_segments.last().map(String::as_str)
                    == Some("publish")
                    && original_segments.iter().any(|s| s == "gc_roots")
                {
                    if args.len() == 2 {
                        args.remove(0);
                        arg_locals.remove(0);
                    }
                    if args.len() == 1 {
                        (
                            vec![
                                "pyre_object".to_string(),
                                "gc_roots".to_string(),
                                "publish_roots".to_string(),
                            ],
                            None,
                        )
                    } else {
                        (segments, method_hint)
                    }
                } else {
                    (segments, method_hint)
                };
                // Remaining `RootScope` methods keep main's
                // `dont_look_inside*`, so the method path is the
                // pointer-receiver trampoline. Methods that use the
                // thread cell drop the receiver and name the free
                // helper, the `pin_roots` / `publish` rewrite above.
                // Close still needs the save_point word; name the
                // lowered close (`root_scope_close_word`).
                let (segments, method_hint) = if original_segments.last().map(String::as_str)
                    == Some("root_scope_close")
                    && original_segments.iter().any(|s| s == "gc_roots")
                {
                    (
                        vec![
                            "pyre_object".to_string(),
                            "gc_roots".to_string(),
                            "root_scope_close_word".to_string(),
                        ],
                        None,
                    )
                } else {
                    (segments, method_hint)
                };
                let (segments, method_hint) = if original_segments.iter().any(|s| s == "RootScope")
                    && original_segments.iter().any(|s| s == "gc_roots")
                {
                    match original_segments.last().map(String::as_str) {
                        Some("pin_root") if args.len() == 2 => {
                            args.remove(0);
                            arg_locals.remove(0);
                            (
                                vec![
                                    "pyre_object".to_string(),
                                    "gc_roots".to_string(),
                                    "pin_root".to_string(),
                                ],
                                None,
                            )
                        }
                        Some("get") if args.len() == 2 => {
                            args.remove(0);
                            arg_locals.remove(0);
                            (
                                vec![
                                    "pyre_object".to_string(),
                                    "gc_roots".to_string(),
                                    "shadow_stack_get".to_string(),
                                ],
                                None,
                            )
                        }
                        Some("set") if args.len() == 3 => {
                            args.remove(0);
                            arg_locals.remove(0);
                            (
                                vec![
                                    "pyre_object".to_string(),
                                    "gc_roots".to_string(),
                                    "shadow_stack_set".to_string(),
                                ],
                                None,
                            )
                        }
                        Some("normalize") if args.len() == 3 => {
                            args.remove(0);
                            arg_locals.remove(0);
                            (
                                vec![
                                    "pyre_object".to_string(),
                                    "gc_roots".to_string(),
                                    "normalize_roots".to_string(),
                                ],
                                None,
                            )
                        }
                        Some("normalize_moved") if args.len() == 3 => {
                            args.remove(0);
                            arg_locals.remove(0);
                            (
                                vec![
                                    "pyre_object".to_string(),
                                    "gc_roots".to_string(),
                                    "root_scope_normalize_moved_jit_abi".to_string(),
                                ],
                                None,
                            )
                        }
                        _ => (segments, method_hint),
                    }
                } else {
                    (segments, method_hint)
                };
                let (segments, method_hint) = if args.len() == 2
                    && call_path_ends_with(
                        &original_segments,
                        &["gc_roots", "shadow_stack_copy_range"],
                    ) {
                    let into_vec = || {
                        (
                            vec![
                                "pyre_object".to_string(),
                                "gc_roots".to_string(),
                                "shadow_stack_copy_range_into_vec".to_string(),
                            ],
                            None,
                        )
                    };
                    let dest_local = arg_locals.get(1).copied().flatten().or_else(|| {
                        match arg_operands.get(1)? {
                            Operand::Copy(place) | Operand::Move(place) => place_base_local(place),
                            Operand::Const(_) => None,
                        }
                    });
                    let dest_is_object_pair = pair_lens.iter().any(|(at, _)| *at == 1)
                        || dest_local.is_some_and(|local| {
                            matches!(
                                self.local_var.get(local).and_then(|slot| slot.as_ref()),
                                Some(LocalValue::Pair(_, _, _, _))
                            ) && self.body.locals.locals.get(local).is_some_and(|loc| {
                                slice_ty_item_is_object_pointer(&loc.ty, self.llbc)
                            })
                        });
                    if self.var_is_object_vec_header(&args[1]) {
                        into_vec()
                    } else if let Some(local) = dest_local {
                        let vec_var = self.vec_header_var_of_slice_local(local).or_else(|| {
                            let loc = self.body.locals.locals.get(local)?;
                            if !tyref_is_object_pointer_rust_vec(&loc.ty, self.llbc) {
                                return None;
                            }
                            self.local_var
                                .get(local)?
                                .as_ref()
                                .map(LocalValue::link_word)
                        });
                        if let Some(vec_var) = vec_var {
                            args[1] = vec_var;
                            pair_lens.retain(|(at, _)| *at != 1);
                            into_vec()
                        } else if dest_is_object_pair {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: shadow_stack_copy_range dest is an object-pointer \
                                 pair slice with no Vec header"
                            )));
                        } else {
                            (segments, method_hint)
                        }
                    } else if dest_is_object_pair {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: shadow_stack_copy_range dest is an object-pointer \
                             pair slice with no Vec header"
                        )));
                    } else {
                        (segments, method_hint)
                    }
                } else {
                    (segments, method_hint)
                };
                // PyPy's `__import__` fast path uses the signed
                // `str.find` operation directly.  Replace the
                // interpreter's native compatibility helper with that same
                // existing RPython method lowering.
                if crate::front::str_find::is_rpython_str_find_char(&segments) {
                    let index = crate::front::str_find::emit_rpython_str_find_char(
                        &mut self.graph,
                        bb_id,
                        &args,
                    )
                    .map_err(LowerError::Unsupported)?;
                    self.local_var[dest_local] = Some(LocalValue::One(index));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `vec![e0, …, eN-1]` is `new_uninit<[T; N]>` + Array store
                // into `(*box).Field(1).Field(0)` + `box_assume_init_into_vec_unsafe`.
                // Emit `ll_vec_newlist_{kind}(N)` then `ll_vec_setitem_fast`
                // per item (`rlist.py` `rtype_newlist` / `ll_newlist` /
                // `ll_setitem_fast`). The 2026-09-27 raw-repr decision: do
                // not plant `OpKind::NewList` (`rtype_newlist` is a GC list).
                if self.try_lower_vec_literal_into_vec(
                    mir_bb,
                    &original_matcher_segments,
                    &arg_locals,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // For a method/direct callee this equals the callee's
                // `name_path()`; the scope predicate keys on the module
                // path, which the built `CallTarget::Method` drops.
                callee_name_path = Some(segments.join("::"));
                if self.try_lower_then_some(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_checked_neg(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_wrapping_binop(
                    mir_bb, &reg.kind, &segments, &args, dest_local, target,
                )? {
                    return Ok(());
                }
                if self.try_lower_ptr_read(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_wrapping_unop(
                    mir_bb, &reg.kind, &segments, &args, dest_local, target,
                )? {
                    return Ok(());
                }
                if self.try_lower_cmp_minmax(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_cmp_binop(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_word_rotate(
                    mir_bb, &reg.kind, &segments, &args, dest_local, target,
                )? {
                    return Ok(());
                }
                if self.try_lower_rbigint_divmod_pair(
                    mir_bb,
                    &segments,
                    &args,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_rbigint_div_scalar(
                    mir_bb,
                    &segments,
                    &args,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_usize_try_from(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    first_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_oparg_try_from(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_i64_to_i32_try_from(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    first_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_slice_from_ref(
                    mir_bb,
                    &segments,
                    &args,
                    first_arg_ty.as_ref(),
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_vec_try_reserve_exact(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_num_from(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_from_le_bytes(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_rbigint_toint(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_bigint_i64_try_from(
                    mir_bb,
                    &reg.kind,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_wtf8_as_str(
                    mir_bb,
                    &segments,
                    &args,
                    dest_local,
                    &call.dest.ty,
                    target,
                )? {
                    return Ok(());
                }
                // `RBigInt::{one,zero}()` — a 0-arg constructor returning the
                // translated one-GC-reference bigint. Emit the same constant
                // through the pointer-ABI `rbigint.fromint` residual instead
                // of exposing Rust's by-value struct return ABI.
                if args.is_empty()
                    && let [.., owner_a, owner_b, leaf] = segments.as_slice()
                    && owner_a == "rbigint"
                    && owner_b == "RBigInt"
                {
                    let leaf = crate::front::clause_spec::template_callable_leaf(leaf);
                    if matches!(leaf, "one" | "zero") {
                        let n = if leaf == "one" { 1 } else { 0 };
                        let cst = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(cst.clone()),
                            kind: OpKind::ConstInt(n),
                        });
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: vec![
                                        "majit_rlib".to_string(),
                                        "rbigint".to_string(),
                                        "jit_bigint_from_i64".to_string(),
                                    ],
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![cst]),
                                result_ty: ValueType::Ref(None),
                            },
                        });
                        // `one`/`zero` return before the shared call-result
                        // narrow. The destination is still the user class
                        // `annotationoftype` would build
                        // (`getuniqueclassdef`).
                        let stored =
                            if let Some(root) = self.rbigint_result_class_root(&call.dest.ty) {
                                let narrowed = self
                                    .graph
                                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                    result: Some(narrowed.clone()),
                                    kind: crate::model::cast_instance_call(root, res),
                                });
                                narrowed
                            } else {
                                res
                            };
                        self.local_var[dest_local] = Some(LocalValue::One(stored));
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                }
                // `<str as PartialEq>::eq` and the matching `ne` methods
                // are string equality (`rtype_eq` → `ll_streq`). A
                // rust-heap `String` is not `Ptr(STR)`; `<String as
                // PartialEq>::eq` stays residual so `ll_streq` does not
                // consume a `{cap, ptr, len}` header.
                if args.len() == 2
                    && let Some(leaf) = segments.last()
                    && matches!(
                        crate::front::clause_spec::template_callable_leaf(leaf),
                        "eq" | "ne"
                    )
                    && (call_path_ends_with(&segments, &["str", "traits", "<Impl>", "eq"])
                        || call_path_ends_with(&segments, &["str", "traits", "<Impl>", "ne"]))
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: crate::front::clause_spec::template_callable_leaf(leaf).to_string(),
                            lhs: args[0].clone(),
                            rhs: args[1].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `as_bytes()[a..b] == as_bytes()[c..d]` is `s[a:b] == t[c:d]`.
                // Rust types the byte view as `[u8]`, so `==` resolves to
                // `core::slice::cmp::<Impl>::eq` rather than `<str as
                // PartialEq>::eq`.  Both operands are the frontend's string
                // identity (`string_byte_view_locals`); emit the same
                // `BinOp("eq")` that becomes `ll_streq`.
                if args.len() == 2
                    && call_path_ends_with(&segments, &["slice", "cmp", "<Impl>", "eq"])
                    && first_arg_is_string_byte_view
                    && second_arg_is_string_byte_view
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: args[0].clone(),
                            rhs: args[1].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Wtf8::len` is `ll_strlen` only when the word is an rstr
                // (a marked byte view) or a `Wtf8Buf`, whose `Vec` length
                // sits at the same offset.  A `W_UnicodeObject` keeps its
                // class pointer there, so a host `&Wtf8` stays residual.
                if args.len() == 1
                    && (first_arg_is_string_byte_view
                        || first_arg_ty
                            .as_ref()
                            .is_some_and(|ty| tyref_is_wtf8buf(ty, self.llbc)))
                    && (call_path_ends_with(&segments, &["Wtf8", "len"])
                        || call_path_ends_with(&segments, &["rustpython_wtf8", "Wtf8", "len"]))
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__strlen".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Wtf8::code_points` constructs `rutf8.Utf8StringIterator`,
                // like `str::chars` above. A single `count` or `nth` needs no
                // iterator object: there the dest is the string itself, and
                // `count` is `rutf8.codepoints_in_utf8` with the same defaults
                // as upstream (`start=0, end=sys.maxint`).
                if args.len() == 1
                    && (call_path_ends_with(&segments, &["Wtf8", "code_points"])
                        || call_path_ends_with(
                            &segments,
                            &["rustpython_wtf8", "Wtf8", "code_points"],
                        ))
                {
                    if code_points_feed_one_index_call(self.body, self.llbc, dest_local) {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                    } else {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: vec![
                                        crate::runtime_names::shims::WTF8_ITER.to_string(),
                                    ],
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![args[0].clone()]),
                                result_ty: ValueType::Ref(None),
                            },
                        });
                        self.local_var[dest_local] = Some(LocalValue::One(res));
                    }
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if args.len() == 1
                    && call_template_leaf(&segments) == Some("count")
                    && segments.iter().any(|seg| seg.contains("Wtf8CodePoints"))
                    && arg_locals.first().copied().flatten().is_some_and(|local| {
                        local_is_code_points_string(self.body, self.llbc, local)
                    })
                {
                    let start = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(start.clone()),
                        kind: OpKind::ConstUInt(0),
                    });
                    let end = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(end.clone()),
                        kind: OpKind::ConstUInt(usize::MAX as u64),
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::function_path([
                                "pyre_object",
                                "rutf8",
                                "codepoints_in_utf8",
                            ]),
                            args: crate::model::call_args(vec![args[0].clone(), start, end]),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `Wtf8CodePoints::nth(s, n)` — receiver aliased to the
                // string by the `code_points` arm. `unicodeobject.py`
                // `_index_to_byte` without index storage: the minted
                // helper steps with `rutf8.py` `next_codepoint_pos` then
                // `codepoint_at_pos`. Dest `Option` is the same tagged
                // construction `slice_first` / `str.find` mint from
                // `resolve_option_dest_owners`.
                if args.len() == 2
                    && call_template_leaf(&segments) == Some("nth")
                    && segments.iter().any(|seg| seg.contains("Wtf8CodePoints"))
                    && arg_locals.first().copied().flatten().is_some_and(|local| {
                        local_is_code_points_string(self.body, self.llbc, local)
                    })
                    && self.try_lower_wtf8_code_points_nth(
                        mir_bb,
                        &args,
                        dest_local,
                        &call.dest.ty,
                        target,
                    )?
                {
                    return Ok(());
                }
                // `&a == &b` / `&a != &b` on two string-family references
                // (`&Wtf8`, `&str`, `&String`) resolves to the blanket
                // `impl PartialEq<&B> for &A` (`core::cmp::impls`), whose body
                // forwards to the pointee's own `eq`.  Both operands already
                // carry the single `SomeString` value the reference projects
                // to, so this is the same `BinOp("eq")` / `BinOp("ne")`
                // (`ll_streq`) the `<str as PartialEq>::eq` arm above emits;
                // `ne` is the same lowering: `AbstractStringRepr.rtype_ne`
                // is `ll_streq` followed by `bool_not`, and the flow graph's
                // string `BinOp("ne")` is that decomposition's canonical
                // spelling.  Left residual,
                // every `w_str_get_wtf8(a) == w_str_get_wtf8(b)`
                // and `name == "__doc__"` is an unlowered helper that blocks
                // the descent into its caller (`is_w`, `getattr_str_impl`).
                // The operand-type gate keeps the integer and float impls
                // that share this owner (`<i64 as PartialEq>::eq`) out.
                if args.len() == 2
                    && let [.., owner_a, owner_b, owner_c, leaf] = segments.as_slice()
                    && owner_a == "cmp"
                    && owner_b == "impls"
                    && owner_c == "<Impl>"
                    && matches!(
                        crate::front::clause_spec::template_callable_leaf(leaf),
                        "eq" | "ne"
                    )
                    && ([first_arg_ty.as_ref(), second_arg_ty.as_ref()]
                        .iter()
                        .all(|t| t.is_some_and(|t| tyref_is_string_family(t, self.llbc)))
                        || arg_locals.iter().all(|local| {
                            local.is_some_and(|local| self.string_byte_view_locals.contains(&local))
                        }))
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: crate::front::clause_spec::template_callable_leaf(leaf).to_string(),
                            lhs: args[0].clone(),
                            rhs: args[1].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<NonNull<T> as PartialEq>::eq` / `ne` compares the two
                // addresses (`as_ptr` with `as_ptr`). Each operand is
                // `&NonNull<T>`, and `Rvalue::Ref` of that local is the
                // pointer word, so the args are those two refs.
                // `rclass.py` `pairtype(InstanceRepr, InstanceRepr)`
                // `rtype_eq` / `rtype_ne` lower the comparison to `ptr_eq`
                // / `ptr_ne`.
                if args.len() == 2
                    && (call_path_ends_with_owner_method(
                        &segments,
                        &["non_null", "NonNull"],
                        &["core", "cmp", "PartialEq"],
                        "eq",
                    ) || call_path_ends_with_owner_method(
                        &segments,
                        &["non_null", "NonNull"],
                        &["core", "cmp", "PartialEq"],
                        "ne",
                    ))
                {
                    let leaf = if call_path_ends_with_owner_method(
                        &segments,
                        &["non_null", "NonNull"],
                        &["core", "cmp", "PartialEq"],
                        "ne",
                    ) {
                        "ne"
                    } else {
                        "eq"
                    };
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::BinOp {
                            op: leaf.to_string(),
                            lhs: args[0].clone(),
                            rhs: args[1].clone(),
                            result_ty: ValueType::Int,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // FunctionPath `option::Option::eq` / `ne`. The Method
                // spelling is the same helper, called again before
                // `CallTarget::Method` is built.
                if self.try_lower_option_niche_eq_ne(
                    mir_bb,
                    &segments,
                    method_hint.as_ref(),
                    &args,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_option_tagged_eq_ne(
                    mir_bb,
                    &segments,
                    method_hint.as_ref(),
                    &args,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    target,
                )? {
                    return Ok(());
                }
                if self.try_lower_list_eq_ne(
                    mir_bb,
                    &segments,
                    method_hint.as_ref(),
                    &args,
                    first_arg_ty.as_ref(),
                    second_arg_ty.as_ref(),
                    dest_local,
                    target,
                    &arg_operands,
                )? {
                    return Ok(());
                }
                // FunctionPath `result::Result::eq` / `ne`. Same
                // `partial_eq_eq_ne_leaf` matcher as the niche Option
                // fold; Result is a tagged sum, so the body is the
                // structural derive (disc switch + payload compare).
                if self.try_lower_result_eq_ne(
                    mir_bb,
                    &segments,
                    method_hint.as_ref(),
                    &args,
                    first_arg_ty.as_ref().or(const_arg_ty.as_ref()),
                    second_arg_ty.as_ref().or(second_const_arg_ty.as_ref()),
                    dest_local,
                    target,
                    &arg_locals,
                    &arg_operands,
                )? {
                    return Ok(());
                }
                // `<T as ToString>::to_string(x)` is `str(x)` (`ll_str`)
                // only when `x` already has an rstr `ll_str`: an integer
                // (`ll_int2dec`) or rstr `STR` (identity). A Rust-heap
                // `String` is Vec-shaped and a class instance has no
                // `ll_str`; lowering those to `UnaryOp("str")` assembles
                // as the unwired `int_str/r>r`. Leave them as the residual
                // `to_string` call.
                if args.len() == 1
                    && (call_path_ends_with(&segments, &["string", "<Impl>", "to_string"])
                        || self.callee_template_is(&reg, "alloc::string::<Impl>::to_string"))
                    && first_arg_ty.as_ref().is_some_and(|ty| {
                        matches!(
                            self.value_type_of(ty),
                            ValueType::Str
                                | ValueType::Int
                                | ValueType::Unsigned
                                | ValueType::Bool
                                | ValueType::Int128
                                | ValueType::UInt128
                        )
                    })
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                    stamp_as_rstr_str(&res);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::UnaryOp {
                            op: "str".to_string(),
                            operand: args[0].clone(),
                            result_ty: ValueType::Str,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `char::encode_utf8(c, buf)` is the one-code-point UTF-8 string
                // (`rutf8.py unichr_as_utf8`), a fresh STR; `buf` is not written.
                // The Rust body returns `buf` viewed as `&mut str`, which has no
                // RPython counterpart (no byte list is ever a string).
                if args.len() == 2
                    && call_path_ends_with(&segments, &["char", "methods", "<Impl>", "encode_utf8"])
                {
                    // `rutf8.py unichr_as_utf8` takes the code point: `ord(c)` of the
                    // `char` (`rstr.py` `rtype_ord`). A constant `char` folds to its
                    // UTF-8 text inside `emit_codepoint_as_utf8`.
                    let code = if matches!(arg_operands.get(0), Some(Operand::Const(_))) {
                        args[0].clone()
                    } else {
                        let ord = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(ord.clone()),
                            kind: OpKind::UnaryOp {
                                op: "ord".to_string(),
                                operand: args[0].clone(),
                                result_ty: ValueType::Int,
                            },
                        });
                        ord
                    };
                    let res = self.emit_codepoint_as_utf8(mir_bb, &code, arg_operands.get(0))?;
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `<str>::is_empty(s)` is `len(s) == 0` (`ll_strlen` then a
                // `ConstInt(0)` compare) — emit the `__len` + `BinOp("eq")`
                // decomposition instead of leaving the graph-less
                // trait-method extern.  `__len` routes through the rtyper's
                // `len` op (`flowspace_adapter`), which on a `&str` operand
                // lowers to `StringRepr.rtype_len` → `ll_strlen` → the
                // `strlen` blackhole op; the `eq` of the two `Signed`
                // operands lowers to `int_eq`.
                if args.len() == 1 && call_path_ends_with(&segments, &["str", "<Impl>", "is_empty"])
                {
                    let push_op = |graph: &mut FunctionGraph, kind: OpKind| {
                        let res =
                            graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind,
                        });
                        res
                    };
                    let len = push_op(
                        &mut self.graph,
                        OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__len".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![args[0].clone()]),
                            result_ty: ValueType::Int,
                        },
                    );
                    let zero = push_op(&mut self.graph, OpKind::ConstInt(0));
                    let res = push_op(
                        &mut self.graph,
                        OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: len,
                            rhs: zero,
                            result_ty: ValueType::Int,
                        },
                    );
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `core::intrinsics::discriminant_value(v)` reads the integer
                // tag of the enum `*v` — the intrinsic (call) form of
                // `Rvalue::Discriminant`.  Emit the same synthetic
                // `__discriminant` `FieldRead` instead of leaving the graph-less
                // intrinsic extern.  The owner is derived from the arg's enum
                // type (peeling the `&T` ref), keyed to the enum base identity
                // so it resolves at the tag's real byte position; an
                // unresolvable type falls back to the unowned read (offset 0),
                // matching `Rvalue::Discriminant`'s `None` path.
                if args.len() == 1
                    && call_path_ends_with(&segments, &["intrinsics", "discriminant_value"])
                {
                    let (owner_root, owner_id) = match first_arg_ty
                        .as_ref()
                        .and_then(|t| self.tyref_ref_adt_def_id(t))
                        .and_then(|id| self.llbc.type_by_id(id))
                        .map(|td| td.item_meta.name_path_str())
                    {
                        Some(name_path) => {
                            let canon = decl_path_for_tombstone(&name_path, self.tombstoned_leaves);
                            let sid = majit_ir::descr::StructId::from_canonical(&canon);
                            (Some(canon), Some(sid))
                        }
                        None => (None, None),
                    };
                    // A FIELDLESS enum is `Int`-valued (`tyref_to_value_type`),
                    // and `&enum` aliases the enum value (`Rvalue::Ref` is the
                    // identity), so `args[0]` already IS the discriminant int —
                    // alias it directly rather than reading a `__discriminant`
                    // field off an integer base (no rtype clsfield / blackhole
                    // handler covers a getfield off an int).  Mirrors the
                    // standalone `Rvalue::Discriminant` identity collapse.  A
                    // payload enum keeps the `__discriminant` `FieldRead`.
                    let pointee_fieldless = first_arg_ty
                        .as_ref()
                        .and_then(|t| self.tyref_ref_adt_def_id(t))
                        .and_then(|id| self.llbc.type_by_id(id))
                        .is_some_and(|td| type_decl_is_fieldless_enum(td, self.llbc));
                    if pointee_fieldless {
                        self.alias_dest_to_arg0_inherit(dest_local, args[0].clone(), &arg_locals);
                        let target_bb = self.block_id[target];
                        let link_args = self.edge_args(mir_bb, target)?;
                        self.graph.set_goto(bb_id, target_bb, link_args);
                        return Ok(());
                    }
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::FieldRead {
                            base: args[0].clone(),
                            field: crate::model::FieldDescriptor {
                                name: "__discriminant".to_string(),
                                owner_root,
                                owner_id,
                                base_is_deref: None,
                                taken_by_address: false,
                                inline_vec: false,
                                vec_part: None,
                                owner_declared_gc: None,
                                owner_typeptr_hint: false,
                                host_index: None,
                                scalar_word: None,
                                declared_fn_ptr: false,
                            },
                            ty: ValueType::Int,
                            pure: true,
                        },
                    });
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                if regular_call_name_path(&reg, self.llbc).as_deref()
                    == Some("majit_ir::llop::gc_load_indexed")
                {
                    let res = self.lower_llop_gc_load_indexed(
                        mir_bb,
                        bb_id,
                        &args,
                        &arg_operands,
                        &call.dest.ty,
                    )?;
                    self.local_var[dest_local] = Some(LocalValue::One(res));
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                // `objectmodel.py keepalive_until_here` / `rtype_keepalive_until_here`.
                // The identity alias hook cannot emit an op; plant the host
                // keepalive call and no other residual.
                if call_path_ends_with(&segments, &["objectmodel", "keepalive_until_here"])
                    && let Some(owner) = args.first()
                {
                    let unit = self.emit_keepalive(mir_bb, owner.clone());
                    self.local_var[dest_local] = Some(LocalValue::One(unit));
                    let bb_id = self.emit_bb(mir_bb);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                let alias = if let Some(payload) =
                    self.expect_on_const_ok(&segments, &args, &arg_locals)
                {
                    // Identity unwrap: the receiver variable was bound
                    // directly to the `Ok` payload, so the result is
                    // that variable — bind and close the block with no
                    // op emitted.
                    Some(payload)
                } else {
                    self.reflexive_into_alias(
                        &reg,
                        &segments,
                        &args,
                        first_arg_ty.as_ref(),
                        &call.dest.ty,
                    )
                    .or_else(|| {
                        self.reflexive_into_iter_alias(
                            &segments,
                            &args,
                            first_arg_ty.as_ref(),
                            &call.dest.ty,
                        )
                    })
                    .or_else(|| {
                        self.trait_into_string_alias(
                            &reg,
                            &segments,
                            &args,
                            first_arg_ty.as_ref().or(const_arg_ty.as_ref()),
                            &call.dest.ty,
                        )
                    })
                    .or_else(|| self.wtf8_string_identity_alias(&segments, &args))
                    .or_else(|| {
                        self.oparg_arg_get_alias(&reg.kind, &segments, &args, &call.dest.ty)
                    })
                    .or_else(|| {
                        self.oparg_value_alias(
                            &segments,
                            &args,
                            first_arg_ty.as_ref(),
                            &call.dest.ty,
                        )
                    })
                    .or_else(|| self.identity_passthrough_alias(&segments, &args))
                    .or_else(|| self.nonnull_new_identity_alias(&segments, &args, &call.dest.ty))
                };
                if let Some(value) = alias {
                    self.local_var[dest_local] = Some(LocalValue::One(value));
                    let bb_id = self.emit_bb(mir_bb);
                    let target_bb = self.block_id[target];
                    let link_args = self.edge_args(mir_bb, target)?;
                    self.graph.set_goto(bb_id, target_bb, link_args);
                    return Ok(());
                }
                {
                    self.refuse_borrowed_transparent_scalar_residual(mir_bb, &reg, &call_arg_tys)?;
                    self.note_f1_slice_iter_residual(&segments, &call_arg_tys, &call_formals);
                    // `jit::promote(x)` (and its `promote_string` /
                    // `promote_unicode` siblings) rewrites to the synthesised
                    // `hint_promote*` marker so the residual `OpKind::Call`
                    // reaches `jtransform::rewrite_op_hint`, which emits
                    // `[-live-, <kind>_guard_value(x)]`
                    // (`codewriter/jtransform.py`).  The rtyper
                    // lowers the marker to `same_as` for the dual-gate type
                    // projection (`flowspace_adapter`), and jtransform aliases
                    // the result back to `x`.  Same single-segment marker
                    // shape as the `elidable_promote` wrapper's
                    // `hint_promote_or_string`.
                    // Residual `w_bytes_getitem` yields a `u8` byte.
                    let byte_item = matches!(
                        call_template_leaf(&segments),
                        Some("w_bytes_getitem" | "w_bytearray_getitem" | "bytes_like_getitem")
                    );
                    let promote_marker = self.jit_promote_marker(&reg);
                    let fun_decl_id = regular_call_fun_decl_id(&reg.kind);
                    let fun_decl_identity =
                        fun_decl_id.and_then(|id| self.llbc.fn_by_id(id)).map(|fd| {
                            crate::front::mir::graph_identity_of_fun_decl_for_call(
                                self.llbc,
                                fd,
                                specialize_generics.as_ref().unwrap_or(&reg.generics),
                            )
                        });
                    let result_ty = if byte_item {
                        ValueType::Unsigned
                    } else {
                        result_ty
                    };
                    if let Some((trait_root, method_name)) =
                        abstract_trait_call_target(&reg, self.llbc)
                    {
                        // rpbc.py FunctionReprBase.call: a Constant funcptr is a direct_call; an Unsize vtable is a constant.
                        if let Some(kind) =
                            self.unsize_constant_vtable_direct_call(&reg, &args, result_ty.clone())
                        {
                            kind
                        } else {
                            // Path B: a bodyless `dyn Trait` method. Path A already
                            // emits `ClassRepr.getclsfield` (`{vtable}.method_*`)
                            // plus `FunctionReprBase.call` (`IndirectCall` with
                            // `family_key`). Synthesize that same pair; do not
                            // emit `CallTarget::Indirect`.
                            let trait_decl_path = match &reg.kind {
                                CallKind::Trait(value) => trait_payload_decl_path(value, self.llbc),
                                _ => None,
                            }
                            .expect("abstract_trait_call_target resolved the trait decl");
                            let receiver = args.first().cloned().ok_or_else(|| {
                                LowerError::Unsupported(format!(
                                    "bb{mir_bb}: dyn-Trait method call must have a receiver arg"
                                ))
                            })?;
                            let funcptr = self.emit_vtable_method_slot_read(
                                mir_bb,
                                &receiver,
                                &trait_decl_path,
                                &method_name,
                            );
                            self.keep_dyn_call_receiver(mir_bb, &mut args);
                            let signature = crate::dyn_method_signature_of(
                                &call_arg_tys,
                                &call.dest.ty,
                                self.llbc,
                                self.gc_struct_ids,
                                self.static_addrs.error_carrier,
                            )
                            .map(Box::new);
                            OpKind::IndirectCall {
                                funcptr,
                                args,
                                graphs: None,
                                family_key: Some(crate::model::IndirectFamilyKey::dyn_trait(
                                    trait_root,
                                    method_name,
                                )),
                                signature,
                                result_ty,
                            }
                        }
                    } else {
                        let target = if segments == original_segments
                            && let Some(path) = scalar_inherent_method_path(
                                &reg,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            ) {
                            // A prior retarget (`pin_roots` / `publish` → the
                            // free helper) already rewrote `segments`. The
                            // inherent-method path would stamp the wrapper
                            // method back over that helper.
                            CallTarget::FunctionPath {
                                segments: path,
                                fun_decl_id: None,
                                resolved_path: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            }
                        } else if args.len() == 1
                            && let Some(marker) = promote_marker
                        {
                            CallTarget::FunctionPath {
                                segments: vec![marker.to_string()],
                                fun_decl_id: None,
                                resolved_path: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            }
                        } else {
                            // `CallTarget::Method` requires a receiver in `args[0]`
                            // (the flowspace adapter lowers it to `getattr(recv,
                            // method_leaf) → simple_call(bound_method, …)`).
                            // Charon's `impl_method_owner` matches both inherent
                            // methods (which carry `&self`) *and* associated
                            // functions (e.g. `RootScope::new()` — no `self` arg).
                            // Only the former actually has a receiver in `args[0]`;
                            // routing a 0-arg associated function through `Method`
                            // panics at `flowspace_adapter.rs` ("Call::Method
                            // has empty args").  Fall back to the `FunctionPath`
                            // segments when there is no receiver to thread.
                            // Fold niche `Option` `eq`/`ne` before the Method
                            // target is chosen (`impl_method_owner` /
                            // `first_is_self`). Left as `CallTarget::Method
                            // { name: "eq" }`, the adapter getattr's `eq` off
                            // the niche payload (`SomeInstance(PyObject,
                            // can_be_None=True)`) and annotate blocks.
                            if self.try_lower_option_niche_eq_ne(
                                mir_bb,
                                &segments,
                                method_hint.as_ref(),
                                &args,
                                first_arg_ty.as_ref(),
                                second_arg_ty.as_ref(),
                                dest_local,
                                target,
                            )? {
                                return Ok(());
                            }
                            if self.try_lower_option_tagged_eq_ne(
                                mir_bb,
                                &segments,
                                method_hint.as_ref(),
                                &args,
                                first_arg_ty.as_ref(),
                                second_arg_ty.as_ref(),
                                dest_local,
                                target,
                            )? {
                                return Ok(());
                            }
                            if self.try_lower_list_eq_ne(
                                mir_bb,
                                &segments,
                                method_hint.as_ref(),
                                &args,
                                first_arg_ty.as_ref(),
                                second_arg_ty.as_ref(),
                                dest_local,
                                target,
                                &arg_operands,
                            )? {
                                return Ok(());
                            }
                            if self.try_lower_result_eq_ne(
                                mir_bb,
                                &segments,
                                method_hint.as_ref(),
                                &args,
                                first_arg_ty.as_ref().or(const_arg_ty.as_ref()),
                                second_arg_ty.as_ref().or(second_const_arg_ty.as_ref()),
                                dest_local,
                                target,
                                &arg_locals,
                                &arg_operands,
                            )? {
                                return Ok(());
                            }
                            if self.try_lower_unwrap_or_default_string(
                                mir_bb,
                                &reg,
                                &args,
                                first_arg_ty.as_ref(),
                                dest_local,
                                &call.dest.ty,
                                target,
                            )? {
                                return Ok(());
                            }
                            if self.try_lower_unwrap_or_gcref(
                                mir_bb,
                                &reg,
                                &args,
                                first_arg_ty.as_ref(),
                                dest_local,
                                &call.dest.ty,
                                target,
                            )? {
                                return Ok(());
                            }
                            let same_callee = segments == original_segments
                                && method_hint == original_method_hint;
                            let closure_body =
                                self.call_target_fun_decl_id(&reg).is_some_and(|id| {
                                    self.llbc
                                        .fn_by_id(id)
                                        .is_some_and(|fd| fun_decl_is_closure_body(self.llbc, fd))
                                });
                            // `is_alloc_vec_new_segments` rewrites the
                            // harvest owner, not the callee graph.
                            let same_callee = same_callee
                                || (args.is_empty()
                                    && is_alloc_vec_new_segments(&original_segments)
                                    && rust_vec_std_leaf(&segments) == Some("new"));
                            // The FunctionPath names a FunDecl when it still
                            // carries that decl's id. A later rewrite
                            // (`ll_vec_*`, pin_roots, …) drops it. Blanket
                            // `Into` already resolved a different `from` id
                            // inside `call_target_segments`.
                            let path_fun_decl_id = if !same_callee {
                                None
                            } else if let Some(IntoDevirt::Target { fn_id: from_id, .. }) =
                                self.blanket_into_devirt(&reg)
                            {
                                Some(from_id)
                            } else {
                                fun_decl_id
                            };
                            let target = match method_hint {
                                Some((owner_root, leaf, _)) if !args.is_empty() => {
                                    // Method is this FunDecl: stamp its registered
                                    // path so `target_to_path` does not use the
                                    // owner leaf as a suffix of the impl key.
                                    let mut target = CallTarget::method(leaf, Some(owner_root));
                                    if let Some(identity) = fun_decl_identity.clone() {
                                        let id = identity
                                            .decl
                                            .expect("direct-call identity has a FunDecl");
                                        target = target.with_graph_identity(identity);
                                        if let Some(fd) = self.llbc.fn_by_id(id) {
                                            target =
                                                stamp_call_target_fun_decl(target, self.llbc, fd);
                                        }
                                    }
                                    if same_callee
                                        && original_segments
                                            .last()
                                            .is_some_and(|s| s.contains("__inst_"))
                                    {
                                        target =
                                            target.with_resolved_path(crate::parse::CallPath {
                                                segments: original_segments.clone(),
                                                specialization:
                                                    crate::parse::GraphSpecialization::Regular,
                                            });
                                    }
                                    target
                                }
                                _ => {
                                    // Opaque cross-crate `self` (`RootScope` in the
                                    // caller's LLBC). `impl_method_owner` declines
                                    // `CallTarget::Method`, so `MethodDesc.func_args`
                                    // never prepends `SomeInstance(selfclassdef)`
                                    // and the traced body binds a classdef-less
                                    // receiver. Paint the classdef onto this
                                    // argument only.
                                    // A prior retarget (`pin_roots` / `get` → the
                                    // free helper) already dropped that receiver;
                                    // `args[0]` is then the helper's payload.
                                    if segments == original_segments
                                        && let Some(root) =
                                            self.opaque_traced_method_self_root(&reg)
                                        && let Some(recv) = args.first().cloned()
                                    {
                                        let narrowed = self.graph.alloc_value_var_with_type(
                                            crate::model::ConcreteType::Unknown,
                                        );
                                        let bb_id = self.emit_bb(mir_bb);
                                        self.graph.block_mut(bb_id).operations.push(
                                            SpaceOperation {
                                                result: Some(narrowed.clone()),
                                                kind: crate::model::cast_instance_call(root, recv),
                                            },
                                        );
                                        args[0] = narrowed;
                                    }
                                    // `ll_dict_setitem` / `ll_dict_lookup`
                                    // (`rordereddict.py`) type the receiver as
                                    // the ordered dict. Paint the instantiated
                                    // `RDict<K,V,S>` so that cast is `SomeDict`;
                                    // a bare `RDict` parameter stays an instance.
                                    if let Some(root) = rdict_insert_get_cast_root(
                                        &segments,
                                        first_arg_ty.as_ref(),
                                        self.llbc,
                                    ) && let Some(recv) = args.first().cloned()
                                    {
                                        let narrowed = self.graph.alloc_value_var_with_type(
                                            crate::model::ConcreteType::Unknown,
                                        );
                                        let bb_id = self.emit_bb(mir_bb);
                                        self.graph.block_mut(bb_id).operations.push(
                                            SpaceOperation {
                                                result: Some(narrowed.clone()),
                                                kind: crate::model::cast_instance_call(root, recv),
                                            },
                                        );
                                        args[0] = narrowed;
                                    }
                                    // Residual `__inst_` keeps FunDecl identity
                                    // (`FunctionDesc.cachedgraph`) when harvest vs
                                    // identity spelling made `same_callee` false.
                                    let residual_inst = segments
                                        .last()
                                        .is_some_and(|leaf| leaf.contains("__inst_"));
                                    let names_fun_decl = fun_decl_id.is_some_and(|id| {
                                        function_path_names_fun_decl(path_fun_decl_id, id)
                                    });
                                    let mut target = CallTarget::FunctionPath {
                                        segments,
                                        fun_decl_id: None,
                                        resolved_path: None,
                                        generic_rust_args: Vec::new(),
                                        specialization: crate::parse::GraphSpecialization::Regular,
                                        is_closure_body: false,
                                    };
                                    // Method stamps whenever `fun_decl_id` is
                                    // present so `target_to_path` reads
                                    // `funcobj.graph`. FunctionPath must too:
                                    // `enqueue_spec` rewrites the leaf to
                                    // `leaf__spec_<hash>`, and an unstamped
                                    // Call then misses the specialized graph
                                    // (`graphanalyze.py` `analyze_direct_call`).
                                    // `same_callee` keeps that stamp off a
                                    // rewritten helper (`list`, `ll_vec_*`).
                                    // A closure-body DirectCall
                                    // (`closure_call_once_direct_call`) rewrites
                                    // FunOnce to Fun of the body, so harvest
                                    // segments differ from the trait method.
                                    // Still stamp FunDecl identity: residual
                                    // `getfunctionptr` cannot bind a closure
                                    // body (`call.py guess_call_kind`
                                    // `is_candidate` → regular).
                                    if (same_callee || closure_body || residual_inst)
                                        && let Some(identity) = fun_decl_identity.clone()
                                    {
                                        let id = identity
                                            .decl
                                            .expect("direct-call identity has a FunDecl");
                                        target = target.with_graph_identity(identity);
                                        if let Some(fd) = self.llbc.fn_by_id(id) {
                                            target =
                                                stamp_call_target_fun_decl(target, self.llbc, fd);
                                        }
                                    }
                                    // A rewritten std `Vec` helper (`ll_vec_*`) is
                                    // monomorphic; the original FunDecl's type
                                    // arguments must not ride along as turbofish
                                    // (`ll_vec_newlist_hint_r::<PyObject>`), or
                                    // the oopspec / fnaddr lookup misses. Stamp
                                    // generics only when the path still names
                                    // that FunDecl.
                                    if names_fun_decl
                                        && let Some(id) = fun_decl_id
                                        && let Some(fd) = self.llbc.fn_by_id(id)
                                    {
                                        target = self.attach_call_generics(
                                            target,
                                            fd,
                                            &reg.generics,
                                            first_arg_ty.as_ref(),
                                        );
                                    }
                                    target
                                }
                            };
                            target
                        };
                        if self.graph.name.ends_with("pyobject_from_constant_addr")
                            && args.len() == 1
                            && regular_call_name_path(&reg, self.llbc)
                                .is_some_and(|path| path.ends_with("pyobject_from_constant"))
                        {
                            // The address argument is an int word. The callee
                            // takes `&ConstantData`. `lltype.cast_int_to_ptr`
                            // is the host call `rtype_cast_int_to_ptr` accepts.
                            let cast = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                            let bb_id = self.emit_bb(mir_bb);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(cast.clone()),
                                kind: cast_int_to_ptr_call(args[0].clone()),
                            });
                            args[0] = cast;
                        }
                        if let Some(id) = fun_decl_id
                            && let Some(fd) = self.llbc.fn_by_id(id)
                            && fundecl_keeps_zst_self(
                                self.llbc,
                                fd,
                                None,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        {
                            self.keep_dyn_call_receiver(mir_bb, &mut args);
                        }
                        converted_window_owners.extend(self.marshal_by_value_object_vec_args(
                            mir_bb,
                            fun_decl_id,
                            &mut args,
                        ));
                        if !pair_lens.is_empty() {
                            let name = regular_call_name_path(&reg, self.llbc).unwrap_or_default();
                            self.pair_callee_decl(
                                mir_bb,
                                &reg,
                                &name,
                                &pair_lens,
                                callee_output_is_pair,
                                call_has_f1_pair,
                            )?;
                            callee_name_path = Some(name);
                            let target = self.pair_call_target(
                                mir_bb,
                                &reg,
                                &args,
                                &pair_lens,
                                &spec_bindings,
                            )?;
                            let args = splice_call_arg_words(args, pair_lens, tagged_discs.clone());
                            OpKind::Call {
                                target,
                                args: call_args_with_rawrefcount_type_root(
                                    args,
                                    rawrefcount_type_root.as_deref(),
                                ),
                                result_ty,
                            }
                        } else {
                            let args = splice_tagged_option_discs(args, tagged_discs.clone());
                            OpKind::Call {
                                target,
                                args: call_args_with_rawrefcount_type_root(
                                    args,
                                    rawrefcount_type_root.as_deref(),
                                ),
                                result_ty,
                            }
                        }
                    }
                }
            }
            (CallClass::Dynamic, CallFunc::Dynamic(dyn_operand, _)) => {
                // `dyn Trait` virtual call.  The inline-dispatch form reads
                // the method fn-ptr straight out of the receiver's vtable
                // (`(*recv).vtable.method_<name>`), so the operand's
                // terminal projection is `Field[Adt(vtable_id), slot]`.
                // Preserve that projection as the funcptr operand of an
                // `IndirectCall`; `rpbc::lower_indirect_calls` supplies the
                // full impl family, matching `ClassRepr.getclsfield` followed
                // by `FunctionReprBase.call`, instead of routing through the
                // synthetic `__dyn_call`.  The
                // call args already carry the receiver in `args[0]` (the
                // fat-pointer data word). RPython method `indirect_call`
                // always has self: keep that word as Ref (GC instance;
                // `history.getkind` of a Gc Ptr) even when the rustc
                // strategy type is ZST (`keep_dyn_call_receiver`). The
                // callee ICT jitcode keeps the matching unused `self`
                // inputarg (`fundecl_keeps_zst_self`).
                //
                // A stored fn-ptr — the one-hop `Option<fn-ptr>` deref, a
                // host-registered callback table, a settable hook — is not a
                // vtable slot, so `dyn_indirect_target` does not name it.  It
                // is still a PBC: RPython's rtyped call through a
                // `Ptr(FuncType)` value is `indirect_call(funcptr, *args,
                // c_graphs)`, not a synthetic opaque helper, and the family
                // it carries decides whether the codewriter looks inside the
                // callees or emits a residual call. Only a genuinely
                // non-pointer operand, such as a `dyn` fat pointer the vtable
                // arm could not resolve, keeps the synthetic `__dyn_call`
                // path with the receiver threaded into `args[0]`.
                let fn_ptr_family =
                    if operand_reads_family_field(self.llbc, self.body, &dyn_operand) {
                        Some(FnPtrFamily::BuiltinFastFunc2)
                    } else {
                        operand_fn_ptr_family(&dyn_operand, self.llbc)
                    };
                let eval_hook_graphs =
                    eval_hook_graphs_for_call(self.llbc, self.body, &dyn_operand);
                let profilefunc_graphs = profilefunc_graphs_for_call(self.llbc, &dyn_operand);
                let const_fn_id = operand_fundef(self.llbc, &dyn_operand);
                // A monomorphized vtable stores every method slot as
                // `*const ()`: the call casts the slot to the method's fn-ptr
                // type into a temporary and calls the temporary.  The slot
                // read is that cast's operand.
                let vtable_slot = vtable_slot_under_fn_ptr_cast(self.llbc, self.body, &dyn_operand)
                    .or_else(|| fnptr_field_under_use(self.llbc, self.body, &dyn_operand))
                    .unwrap_or_else(|| dyn_operand.clone());
                let indirect = self.dyn_indirect_target(&vtable_slot)?;
                let signature = operand_place(&dyn_operand)
                    .and_then(|place| {
                        crate::fn_ptr_signature_of(
                            &place.ty,
                            self.llbc,
                            self.gc_struct_ids,
                            self.static_addrs.error_carrier,
                        )
                    })
                    .map(|signature| {
                        Box::new(if indirect.is_some() {
                            crate::with_thin_receiver(signature)
                        } else {
                            signature
                        })
                    });
                let harvested_fnptr_field = self.fnptr_struct_field_target(&vtable_slot);
                // A stored `Ptr(FuncType)` call site in RPython writes
                // `cast_instance_to_base_ptr` or `cast_instance_to_gcref`
                // in the source (`annlowlevel.py`), including for a null
                // instance. Wrap here so `SomePtr.call` sees
                // already-converted arguments. A dyn vtable slot
                // (`indirect`) is `ClassRepr.getclsfield`, not that call.
                // A harvested field family is SomePBC: rpbc.py
                // FunctionReprBase.call takes the source-level annotations.
                // Erasing its instance arguments to OBJECTPTR here would
                // feed SomePtr into source graphs that accept SomeInstance.
                // An unpublished stored field is SomePtr; wrap still runs.
                // `fnptr_stored_field_target` is kept for the residual
                // `indirect_call` arm below, not for this wrap skip.
                // A `global_hook!` cell read is that `SomePtr(FuncType)`
                // whatever family the switch names: with no family it is
                // the `__dyn_call` residue, still `SomePtr.call`.
                if indirect.is_none()
                    && harvested_fnptr_field.is_none()
                    && (eval_hook_graphs.is_some()
                        || fn_ptr_family.is_some()
                        || operand_is_declared_fnptr_result(self.llbc, self.body, &dyn_operand)
                        || operand_is_fnptrcell_hook_read(self.llbc, self.body, &dyn_operand))
                {
                    args = self.wrap_stored_fn_ptr_call_args(
                        mir_bb,
                        args,
                        &arg_operands,
                        &call_arg_tys,
                    );
                    // `SomePtr.call` returns the low-level result
                    // (`ll_to_annotation`). A class-backed result is
                    // `cast_base_ptr_to_instance` at the call site
                    // (`annlowlevel.py` `CastBasePtrToInstanceEntry`),
                    // also when the declared pointee already names
                    // the class.
                    lowlevel_call_result = true;
                    if recast_result_root.is_none() {
                        recast_result_root = result_narrow_root.clone();
                    }
                }
                let passes_pairs = !pair_lens.is_empty();
                let mut args = splice_call_arg_words(args, pair_lens, tagged_discs.clone());
                if let Some((trait_root, method_name)) = indirect {
                    // `SetStrategy::remove` and `has_key` take
                    // `(&self, w_set, ObjectKey, hash)`. The flow graph drops
                    // the ZST `&self`. `ObjectKey` is one pointer
                    // (`rordereddict.py get_ll_dict` DICTKEY = OBJECTPTR);
                    // the digest is the third residual word (`ll_hash_from_cache`).
                    // The vtable slot is the rustc method, which would read those
                    // words as `self` and `w_set`, so call the word trampoline
                    // that matches the residual instead; do not recast the
                    // receiver; inside the trampoline the vtable call stays an
                    // `indirect_call` (the trampoline is `dont_look_inside`).
                    //
                    // `SetStrategy::add` takes `(w_set, w_key)` wrapped
                    // objects (`setobject.py SetStrategy.add`) and uses
                    // the vtable `indirect_call` below, matching
                    // `rpython/jit/codewriter/jtransform.py::handle_regular_indirect_call`.
                    let leaf = match method_name.as_str() {
                        "remove" => "set_strategy_remove_key_ptr",
                        _ => "set_strategy_has_key_ptr",
                    };
                    let trampoline_path = format!("pyre_object::setobject::{leaf}");
                    let current_fn = self
                        .graph
                        .source_identity
                        .as_deref()
                        .unwrap_or(self.graph.name.as_str());
                    if trait_root == "SetStrategy"
                        && matches!(method_name.as_str(), "remove" | "has_key")
                        && (args.len() == 3 || args.len() == 4)
                        && current_fn != trampoline_path
                    {
                        let key_args = if args.len() == 4 {
                            vec![args[1].clone(), args[2].clone(), args[3].clone()]
                        } else {
                            vec![args[0].clone(), args[1].clone(), args[2].clone()]
                        };
                        OpKind::Call {
                            target: CallTarget::function_path(["pyre_object", "setobject", leaf]),
                            args: crate::model::call_args(key_args),
                            result_ty,
                        }
                    } else {
                        // RPython `ClassRepr.getclsfield` emits the concrete
                        // vtable field read, then `FunctionReprBase.call` feeds
                        // that pointer to `indirect_call`.  `resolve_operand`
                        // already lowers this exact MIR Field projection, so keep
                        // it instead of replacing it with a blackhole-only
                        // name-based lookup that has no upstream counterpart.
                        // Keep the fat-pointer data word as the first Ref
                        // argument (the strategy instance) so the residual
                        // matches rustc `(&self, ...)` and the family's
                        // FUNC type.
                        self.keep_dyn_call_receiver(mir_bb, &mut args);
                        let funcptr = self.resolve_operand(mir_bb, vtable_slot)?;
                        OpKind::IndirectCall {
                            funcptr,
                            args,
                            graphs: None,
                            family_key: Some(crate::model::IndirectFamilyKey::dyn_trait(
                                trait_root,
                                method_name,
                            )),
                            signature,
                            result_ty,
                        }
                    }
                } else if let Some(fun_id) = const_fn_id.or_else(|| {
                    folded_fun_id_from_immutable_static(self.llbc, self.body, &dyn_operand)
                }) && let Some(fd) = self.llbc.fn_by_id(fun_id)
                {
                    // A Const `FnDef` (or a field of an immutable static
                    // that folded to one) is `direct_call`.
                    // `jtransform.py handle_regular_indirect_call` inlines
                    // the same target when the funcbox is Const; naming
                    // the FunDecl here lets `find_all_graphs` enter it.
                    let path = registered_path_for_fun_decl(self.llbc, fd);
                    OpKind::Call {
                        target: CallTarget::function_path(path.segments).with_fun_decl_id(fun_id),
                        args: crate::model::call_args(args),
                        result_ty,
                    }
                } else if let Some(graphs) = eval_hook_graphs.or(profilefunc_graphs) {
                    // `register_eval_override`'s function, `_trace`'s
                    // `profilefunc` trampolines, and the `FnDef` values
                    // stored into those slots are one prebuilt constant
                    // set each. `FunctionsPBCRepr` /
                    // `SmallFunctionSetPBCRepr` (`rpbc.py`) lower it to
                    // `indirect_call(funcptr, *args, c_graphs)`.
                    // `guess_call_kind` answers `recursive` only when the
                    // funcptr is `portal_runner_ptr`; this pointer is not,
                    // so `rewrite_op_indirect_call` takes
                    // `handle_regular_indirect_call` or `handle_residual_call`.
                    let funcptr = self.resolve_operand(mir_bb, dyn_operand)?;
                    OpKind::IndirectCall {
                        funcptr,
                        args,
                        graphs: Some(graphs),
                        family_key: None,
                        signature,
                        result_ty,
                    }
                } else if let Some((struct_path, field_name)) =
                    harvested_fnptr_field.or_else(|| self.fnptr_stored_field_target(&vtable_slot))
                {
                    // `FunctionReprBase.call`: `descs = list(s_pbc.descriptions)`
                    // then `row_of_graphs = callfamily.calltables[shape][index]`;
                    // `vfn = hop.inputarg(self, arg=0)` is the already-loaded
                    // callable. `vtable_slot` (the Field place) names that
                    // family only; the callee is `dyn_operand`, the loaded
                    // pointer, matching the `fn_ptr_family` arm.
                    let funcptr = self.resolve_operand(mir_bb, dyn_operand)?;
                    OpKind::IndirectCall {
                        funcptr,
                        args,
                        graphs: None,
                        family_key: Some(crate::model::IndirectFamilyKey::fnptr_field(
                            struct_path,
                            field_name,
                        )),
                        signature,
                        result_ty,
                    }
                } else if let Some(family) = fn_ptr_family {
                    let funcptr = self.resolve_operand(mir_bb, dyn_operand)?;
                    let (graphs, family_key) = match family {
                        FnPtrFamily::BuiltinWrapper => (Some(Vec::new()), None),
                        // rpbc.py FunctionReprBase.call — the family is the slot's value set.
                        FnPtrFamily::BuiltinFastFunc2 => (
                            Some(Vec::new()),
                            Some(crate::model::IndirectFamilyKey::fnptr_field(
                                crate::runtime_names::shims::FASTFUNC_2_STRUCT_PATH,
                                crate::runtime_names::shims::FASTFUNC_2_FIELD,
                            )),
                        ),
                        FnPtrFamily::Unknown => (None, None),
                    };
                    OpKind::IndirectCall {
                        funcptr,
                        args,
                        graphs,
                        family_key,
                        signature,
                        result_ty,
                    }
                } else if passes_pairs {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: pair slice through a dynamic call"
                    )));
                } else {
                    let recv = self.resolve_operand(mir_bb, dyn_operand)?;
                    let mut full_args = Vec::with_capacity(args.len() + 1);
                    full_args.push(recv);
                    full_args.extend(args);
                    OpKind::Call {
                        target: CallTarget::FunctionPath {
                            segments: vec!["__dyn_call".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(full_args),
                        result_ty,
                    }
                }
            }
            (CallClass::Ptr, _) => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: Call CallClass::Ptr (fn pointer) not yet supported"
                )));
            }
            (CallClass::Unknown, _) | (_, CallFunc::Unknown) => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: Call with unknown CallFunc/CallClass"
                )));
            }
            // Class/payload mismatches shouldn't happen — `classify`
            // is total over the typed variants — but cover the arm so
            // the match is exhaustive without `_`.
            (CallClass::Dynamic, _) | (CallClass::Direct, _) | (CallClass::Trait, _) => {
                return Err(LowerError::Schema(format!(
                    "bb{mir_bb}: CallClass / CallFunc mismatch"
                )));
            }
        };

        // A hint-marker call (`jit::promote(x)` → `hint_promote`,
        // `#[elidable_promote]` → `hint_promote_or_string`) lowers to the
        // distinct `OpKind::Hint` op (RPython `flowspace/operation.py
        // add_operator('hint', None, dispatch=1)`) carrying the structured
        // hint `kind`, instead of a synthesised `Call` marker classified by
        // name downstream.  The flowspace oracle types it as `same_as(value)`
        // and `jtransform::rewrite_op_hint` rewrites it to the
        // `<kind>_guard_value` family.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && !args.is_empty()
            && let Some(kind) =
                crate::hints::classify_hint_segments(segments.iter().map(String::as_str))
        {
            OpKind::Hint {
                value: args[0].clone().into_variable(),
                kind,
            }
        } else {
            op_kind
        };

        // PyPy float repr and each complex repr component call
        // `rfloat.formatd`, an external returning one low-level `STR` GC
        // pointer. RustPython's equivalent host formatters return a three-word
        // Rust `String`, which the residual ABI cannot express. Retarget only
        // those exact formatting boundaries to one-word `Utf8Str*` (`rstr.py`
        // `rpy_string`) wrappers; the complex sign/parenthesis builder remains
        // in its graph.
        // The wrapper's own body is the one caller of the host formatter that
        // keeps it: retargeting there would make the wrapper call itself.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && let Some(residual) = crate::front::rfloat_call::repr_residual_path(segments)
            && residual.join("::") != self.graph.name
        {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Str,
            }
        } else {
            op_kind
        };

        // Rust's `RBigInt::clone` returns a new by-value handle sharing the
        // immutable digit array. In the translated one-GC-reference shape that
        // requires a fresh payload allocation: neither a reference-identity
        // assignment nor descending into the classdef-less `_digits` field is
        // correct. Retarget the exact receiver/result pair to the GC-aware
        // shallow-clone residual.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && tyref_is_rbigint(&call.dest.ty, self.llbc)
            && let Some(segments) = match target {
                CallTarget::FunctionPath { segments, .. } => call_template_leaf(segments)
                    .and_then(crate::front::rbigint_call::clone_residual_for_method),
                CallTarget::Method { name, .. } => {
                    crate::front::rbigint_call::clone_residual_for_method(
                        crate::front::clause_spec::template_callable_leaf(name),
                    )
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::function_path(segments),
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // A translated RBigInt value is already its one-GC-reference payload.
        // Rust's host-only `w_long_new(RBigInt)` / constant-boxing functions
        // accept the two-word by-value handle and allocate that payload first;
        // keeping that call in JIT IR would therefore use the wrong ABI and
        // duplicate the translated object. Wrap the existing payload pointer
        // directly, matching `W_LongObject(value)` in PyPy.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some(residual) = crate::front::rbigint_call::long_box_residual_path(segments)
        {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // Retarget an RBigInt Rust trait-operator call (`<RBigInt as
        // BitAnd>::bitand`, …) to its elidable `jit_bigint_*`
        // residual. The trait shell obscures the RPython method, and both operands
        // and the result are the classdef-less `*mut BigInt` GcRef the front
        // models a `BigInt` as, so the i64-ABI residual is a faithful pointer
        // pass.  Guarded on both operands resolving to the opaque `BigInt` ADT
        // so a same-named operator on another type is never mis-retargeted; a
        // pure target swap (args + result var unchanged), fail-safe by
        // construction (a non-BigInt / unlisted operator leaves the residual
        // `<Impl>` call the census Skips).
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|t| tyref_is_rbigint(t, self.llbc))
            && second_arg_ty
                .as_ref()
                .is_some_and(|t| tyref_is_rbigint(t, self.llbc))
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    crate::front::bigint_binop::bigint_binop_residual_path(
                        &call_segments_with_template_leaf(segments),
                    )
                }
                CallTarget::Method { name, .. } => {
                    crate::front::bigint_binop::bigint_binop_residual_for_method(
                        crate::front::clause_spec::template_callable_leaf(name),
                    )
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // PyPy W_LongObject dispatches a mixed long/int add, subtract,
        // multiply, or bitwise operation directly to rbigint.int_* with the
        // W_IntObject's signed machine word. Preserve that one-GCREF +
        // one-Signed call shape: dependent-crate LLBC keeps RBigInt opaque,
        // so following the inherent Rust method would otherwise either Skip
        // or force a temporary RBigInt conversion. The exact I64 gate avoids
        // silently narrowing Rust's i128/u128 carriers, which RPython's JIT
        // cannot place in a register.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && second_arg_ty
                .as_ref()
                .is_some_and(|ty| self.tyref_literal_int_atom(ty) == Some("I64"))
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    crate::front::rbigint_call::bigint_int_payload_residual_path(
                        &call_segments_with_template_leaf(segments),
                    )
                    .or_else(|| {
                        call_template_leaf(segments)
                            .and_then(crate::front::rbigint_call::int_binop_residual_for_method)
                    })
                }
                CallTarget::Method { name, .. } => {
                    crate::front::rbigint_call::int_binop_residual_for_method(
                        crate::front::clause_spec::template_callable_leaf(name),
                    )
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // A derived `PartialEq` comparison between two FIELDLESS enums is an
        // integer comparison of their discriminants.  The enum is modelled
        // by-value as that discriminant (`tyref_to_value_type` colors it
        // `Int`), so the derived `eq` arrives as a `CallTarget::Method` whose
        // receiver already sits in the int bank — and `SomeInteger` has no
        // `eq` attribute, so leaving the call residual blocks the annotator
        // with `Cannot find attribute "eq" on Integer`.  Emit the `BinOp`
        // instead: RPython spells a C-like enum's dispatch as an `int_eq`
        // chain against named int constants (`pypy/interpreter/pyopcode.py`
        // `dispatch_bytecode`, folded by `merge_if_blocks`), never as a
        // method on the tag.  Twin of the `<str as PartialEq>::eq` fold.
        //
        // `!=` resolves to `PartialEq::ne`, which `derive` does not generate:
        // it is the trait's PROVIDED method, whose body lives in `core` and so
        // outside every extracted closure.  It therefore arrives fully
        // qualified as `<module>::<Enum>::ne` rather than as a method on the
        // receiver, and both spellings fold to the same discriminant `BinOp`.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let Some(name) = match target {
                CallTarget::Method { name, .. } => {
                    Some(crate::front::clause_spec::template_callable_leaf(name))
                }
                CallTarget::FunctionPath { segments, .. } => call_template_leaf(segments),
                _ => None,
            }
            && let Some(binop) = fieldless_enum_cmp_binop(name)
            && [first_arg_ty.as_ref(), second_arg_ty.as_ref()]
                .iter()
                .all(|t| t.is_some_and(|t| self.tyref_is_borrowed_fieldless_enum(t)))
        {
            OpKind::BinOp {
                op: binop.to_string(),
                lhs: args[0].clone().into_variable(),
                rhs: args[1].clone().into_variable(),
                result_ty: ValueType::Int,
            }
        } else {
            op_kind
        };

        // `[u8; N]` / `&[u8]` `PartialEq::{eq,ne}` is `ll_streq`
        // (`AbstractStringRepr.rtype_ne`). Left as
        // `core::array::equality::<Impl>::ne`, CallRegistry has no
        // occupant (`occupant_is_same_callable` keys the FunDecl
        // identity). Twin of the `<str as PartialEq>::eq` fold.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let CallTarget::FunctionPath {
                segments,
                resolved_path,
                ..
            } = target
            && let Some(binop) = crate::front::mir::is_core_array_equality_segments(segments)
                .or_else(|| {
                    resolved_path.as_ref().and_then(|p| {
                        crate::front::mir::is_core_array_equality_segments(&p.segments)
                    })
                })
            && first_arg_ty
                .as_ref()
                .or(const_arg_ty.as_ref())
                .is_some_and(|ty| {
                    tyref_is_fixed_u8_list(ty, self.llbc)
                        || tyref_slice_elem_is_u8(ty, self.llbc)
                        || tyref_is_u8_window(ty, self.llbc)
                        || tyref_is_mut_u8_slice(ty, self.llbc)
                })
            && second_arg_ty
                .as_ref()
                .or(second_const_arg_ty.as_ref())
                .is_none_or(|ty| {
                    tyref_is_fixed_u8_list(ty, self.llbc)
                        || tyref_slice_elem_is_u8(ty, self.llbc)
                        || tyref_is_u8_window(ty, self.llbc)
                        || tyref_is_mut_u8_slice(ty, self.llbc)
                }) {
            OpKind::BinOp {
                op: binop.to_string(),
                lhs: args[0].clone().into_variable(),
                rhs: args[1].clone().into_variable(),
                result_ty: ValueType::Int,
            }
        } else {
            op_kind
        };

        // A `Method` `eq`/`ne` whose operands are already `SomeString`
        // (or a `[u8]` view of one) is the same `BinOp` as
        // `<str as PartialEq>::eq`.  Left as a method, the annotator
        // looks up `eq` on `String` and stops.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let CallTarget::Method { name, .. } = target
            && matches!(name.as_str(), "eq" | "ne")
            && first_arg_ty
                .as_ref()
                .or(const_arg_ty.as_ref())
                .is_some_and(|ty| {
                    self.tyref_compares_as_string(ty)
                        || tyref_is_fixed_u8_list(ty, self.llbc)
                        || tyref_slice_elem_is_u8(ty, self.llbc)
                        || tyref_is_u8_window(ty, self.llbc)
                        || tyref_is_mut_u8_slice(ty, self.llbc)
                })
            && second_arg_ty
                .as_ref()
                .or(second_const_arg_ty.as_ref())
                .is_none_or(|ty| {
                    self.tyref_compares_as_string(ty)
                        || tyref_is_fixed_u8_list(ty, self.llbc)
                        || tyref_slice_elem_is_u8(ty, self.llbc)
                        || tyref_is_u8_window(ty, self.llbc)
                        || tyref_is_mut_u8_slice(ty, self.llbc)
                }) {
            OpKind::BinOp {
                op: name.clone(),
                lhs: args[0].clone().into_variable(),
                rhs: args[1].clone().into_variable(),
                result_ty: ValueType::Int,
            }
        } else {
            op_kind
        };

        // Scalar `PartialEq` / `PartialOrd` on the rich spine: the same
        // `core::cmp::{eq..ge}` FunctionPath the adapter rewrites, or a
        // `Method` whose receiver is already in a scalar bank.  Twin of
        // the fieldless-enum fold above; strings stay on the dedicated
        // arm so they keep `ll_streq`.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let Some(leaf) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    crate::codewriter::minmax::cmp_binop_leaf(segments)
                }
                CallTarget::Method { name, .. } => match name.as_str() {
                    "eq" | "ne" | "lt" | "le" | "gt" | "ge" => Some(name.as_str()),
                    _ => None,
                },
                _ => None,
            }
            && {
                let lhs = first_arg_ty
                    .as_ref()
                    .and_then(|ty| self.scalar_cmp_bank(ty));
                let rhs = second_arg_ty
                    .as_ref()
                    .and_then(|ty| self.scalar_cmp_bank(ty));
                crate::codewriter::minmax::scalar_cmp_banks_compatible(
                    lhs.as_ref(),
                    rhs.as_ref(),
                    leaf,
                )
            } {
            let lhs = first_arg_ty
                .as_ref()
                .and_then(|ty| self.scalar_cmp_bank(ty));
            let rhs = second_arg_ty
                .as_ref()
                .and_then(|ty| self.scalar_cmp_bank(ty));
            OpKind::BinOp {
                op: crate::codewriter::minmax::scalar_cmp_opname(leaf, lhs.as_ref(), rhs.as_ref()),
                lhs: args[0].clone().into_variable(),
                rhs: args[1].clone().into_variable(),
                result_ty: ValueType::Int,
            }
        } else {
            op_kind
        };

        // Mixed W_LongObject/W_IntObject comparisons use rbigint.int_* in
        // both operand orders (the int-left descriptor reverses the relation).
        // The receiver remains one RBigInt GCREF, the other operand is exactly
        // Signed, and the result occupies the bool/int bank.
        let cmp_int_ty = second_arg_ty.as_ref().or(second_const_arg_ty.as_ref());
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && cmp_int_ty.is_some_and(|ty| {
                matches!(
                    self.tyref_literal_int_atom(ty),
                    Some("I8" | "I16" | "I32" | "I64" | "Isize")
                )
            })
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => call_template_leaf(segments)
                    .and_then(crate::front::rbigint_call::int_comparison_residual_for_method),
                CallTarget::Method { name, .. } => {
                    crate::front::rbigint_call::int_comparison_residual_for_method(
                        crate::front::clause_spec::template_callable_leaf(name),
                    )
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Bool,
            }
        } else {
            op_kind
        };

        // Direct-RBigInt dest of `bigint_rshift` retargets to `jit_bigint_shr`.
        // A Result dest of `int_floordiv` / `int_mod_int_result` takes
        // `emit_fallible_rbigint_residual` instead.
        let nonzero_int_ty = second_arg_ty.as_ref().or(second_const_arg_ty.as_ref());
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && nonzero_int_ty.is_some_and(|ty| {
                matches!(
                    self.tyref_literal_int_atom(ty),
                    Some("I8" | "I16" | "I32" | "I64" | "Isize")
                )
            })
            && let Some((residual, scalar_result)) =
                crate::front::rbigint_call::nonzero_leaf_residual_path(segments)
        {
            let result_ty = match scalar_result {
                crate::front::rbigint_call::ScalarResult::Int => ValueType::Int,
                crate::front::rbigint_call::ScalarResult::Bool => ValueType::Bool,
                crate::front::rbigint_call::ScalarResult::Ref => ValueType::Ref(None),
            };
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty,
            }
        } else {
            op_kind
        };

        // Retarget an RBigInt Rust trait shift call (`<RBigInt as Shl<usize>>::shl`,
        // …) to its `jit_bigint_{shl,shr}` residual.  Split from the binary
        // retarget above because the shift amount is a machine integer, not a
        // `BigInt`: the guard requires the first operand to be the opaque
        // `BigInt` ADT and the second to be an integer, so the residual reads
        // `b` as the shift count rather than as a `*mut BigInt` pointer.  Same
        // pure-target-swap, fail-safe contract.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|t| tyref_is_rbigint(t, self.llbc))
            && second_arg_ty.as_ref().is_some_and(|t| {
                matches!(self.value_type_of(t), ValueType::Int | ValueType::Unsigned)
            })
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    crate::front::bigint_binop::bigint_shift_residual_path(segments)
                }
                CallTarget::Method { name, .. } => {
                    crate::front::bigint_binop::bigint_shift_residual_for_method(name)
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // Retarget an RBigInt Rust trait unary call (`<RBigInt as Neg>::neg`)
        // to its `jit_bigint_neg` residual.  Split from the binary retarget
        // above because the operator takes a single `BigInt` operand: the guard
        // requires the sole operand to be the opaque `BigInt` ADT.  Same
        // pure-target-swap, fail-safe contract.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|t| tyref_is_rbigint(t, self.llbc))
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    crate::front::bigint_binop::bigint_unop_residual_path(segments)
                }
                CallTarget::Method { name, .. } => {
                    crate::front::bigint_binop::bigint_unop_residual_for_method(name)
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // Retarget the interpreter's own unary RBigInt wrappers to the same
        // residuals.  A descent reaches `descroperation::bigint_neg` /
        // `bigint_invert` as an unlowered helper and never walks their
        // bodies, so the `<RBigInt as Neg>::neg` call inside is not a call the
        // retarget above ever sees.  Guarded like the divmod projections:
        // sole operand and destination both the opaque `BigInt` ADT.  Same
        // pure-target-swap, fail-safe contract.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && tyref_is_rbigint(&call.dest.ty, self.llbc)
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some(residual) = crate::front::rbigint_call::unop_wrapper_residual_path(
                &call_segments_with_template_leaf(segments),
            ) {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // `RBigInt::digits{,_mut}` is only the Rust view adapter for
        // RPython's direct `self._digits` GcArray field.  Project the field
        // itself so the annotator receives the `[Signed]` SomeList registered
        // above instead of following `slice::from_raw_parts` and manufacturing
        // a classdef-less slice instance.  This is the literal rbigint.py
        // storage shape; `digits_mut` differs only in Rust borrow mutability,
        // which does not exist in the translated graph.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && match target {
                CallTarget::FunctionPath { segments, .. } => {
                    matches!(call_template_leaf(segments), Some("digits" | "digits_mut"))
                }
                CallTarget::Method { name, .. } => {
                    matches!(
                        crate::front::clause_spec::template_callable_leaf(name),
                        "digits" | "digits_mut"
                    )
                }
                _ => false,
            } {
            OpKind::FieldRead {
                base: args[0].clone().into_variable(),
                field: FieldDescriptor::new("_digits", Some("RBigInt".to_string())).with_owner_id(
                    Some(majit_ir::descr::StructId::from_canonical(
                        "rbigint::RBigInt",
                    )),
                ),
                ty: ValueType::Ref(None),
                pure: true,
            }
        } else {
            op_kind
        };

        // rbigint.py marks its raw digit projections `_always_inline_ = True`.
        // A dependent-crate LLBC sees `RBigInt` as opaque and therefore drops
        // the ordinary impl-owner method hint, even though the combined
        // pyre-object LLBC owns the concrete classdef and method graph. Restore
        // that Method target after proving the exact nominal receiver so
        // MethodDesc seeds a classdef-bound `self`; otherwise `digit(0)` in
        // longobject.py's `-1 ** exponent` shortcut enters the concrete method
        // with `SomeInstance(classdef=None)` and fails on `_digits`.
        let op_kind = if let OpKind::Call {
            target,
            args,
            result_ty,
        } = &op_kind
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some(leaf) = match target {
                CallTarget::FunctionPath { segments, .. } => call_template_leaf(segments),
                _ => None,
            }
            && matches!(
                leaf,
                "digit" | "widedigit" | "uwidedigit" | "udigit" | "numdigits"
            ) {
            let narrowed_receiver = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(narrowed_receiver.clone()),
                kind: crate::model::cast_instance_call("RBigInt", args[0].clone().into_variable()),
            });
            let mut narrowed_args = args.clone();
            narrowed_args[0] = narrowed_receiver.into();
            OpKind::Call {
                target: CallTarget::method(leaf.to_string(), Some("RBigInt".to_string())),
                args: narrowed_args,
                result_ty: result_ty.clone(),
            }
        } else {
            op_kind
        };

        // RBigInt comparisons are `@jit.elidable` scalar residuals in
        // RPython. Keep the two GCREF operands and return an integer-bank
        // boolean instead of following Rust's trait shim into a classless
        // receiver method. `_divrem`'s lhs-remainder test takes the same
        // two-GCREF, one-boolean shape.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && second_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some(residual) = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    let segs = call_segments_with_template_leaf(segments);
                    crate::front::bigint_binop::bigint_comparison_residual_path(&segs).or_else(
                        || crate::front::rbigint_call::divrem_lhs_remainder_residual_path(&segs),
                    )
                }
                CallTarget::Method { name, .. } => {
                    crate::front::bigint_binop::bigint_comparison_residual_for_method(
                        crate::front::clause_spec::template_callable_leaf(name),
                    )
                }
                _ => None,
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Bool,
            }
        } else {
            op_kind
        };

        // Scalar rbigint queries are pure residuals over one GCREF. This is
        // especially important for dependent-crate LLBCs, where Charon keeps
        // the nominal RBigInt type opaque and a Method getattr cannot inspect
        // its fields.
        let op_kind = if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some((segments, scalar_result)) = match target {
                CallTarget::FunctionPath { segments, .. } => segments
                    .last()
                    .and_then(|leaf| crate::front::rbigint_call::scalar_residual_for_method(leaf)),
                CallTarget::Method { name, .. } => {
                    crate::front::rbigint_call::scalar_residual_for_method(name)
                }
                _ => None,
            } {
            let result_ty = match scalar_result {
                crate::front::rbigint_call::ScalarResult::Int => ValueType::Int,
                crate::front::rbigint_call::ScalarResult::Bool => ValueType::Bool,
                crate::front::rbigint_call::ScalarResult::Ref => ValueType::Ref(None),
            };
            OpKind::Call {
                target: CallTarget::function_path(segments),
                args: args.clone(),
                result_ty,
            }
        } else {
            op_kind
        };

        // `rbigint.fromint` is `@jit.elidable` in RPython and returns one
        // GC reference. Retarget word-sized Rust constructors to wrappers
        // whose C ABI returns `*mut RBigInt`; never narrow i128/u128, which
        // RPython's JIT deliberately has no register kind for.
        //
        // A constant word argument (`RBigInt::from(1)` in `long_pow`) has no
        // place type; `const_arg_ty` is its declared type, so it retargets
        // the same way a place argument does.
        let ctor_arg_ty = first_arg_ty.as_ref().or(const_arg_ty.as_ref());
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && tyref_is_rbigint(&call.dest.ty, self.llbc)
            && let Some(arg_ty) = ctor_arg_ty
        {
            // `bool` is `frombool`: 0 or 1 in the signed word, same residual
            // as `I32`/`I64`. `U128`/`I128` stay out of this list.
            let signed = matches!(
                self.tyref_literal_int_atom(arg_ty),
                Some("I8" | "I16" | "I32" | "I64" | "Isize")
            ) || tyref_is_literal_bool(arg_ty, self.llbc);
            let unsigned = matches!(
                self.tyref_literal_uint_atom(arg_ty),
                Some("U8" | "U16" | "U32" | "U64" | "Usize")
            );
            let segments = call_segments_with_template_leaf(segments);
            let residual = if signed || unsigned {
                crate::front::rbigint_call::constructor_residual_path(&segments, unsigned)
            } else if self.tyref_literal_float_atom(arg_ty) == Some("F64") {
                crate::front::rbigint_call::fromfloat_finite_residual_path(&segments)
            } else {
                None
            };
            if let Some(residual) = residual {
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: residual,
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: args.clone(),
                    result_ty: ValueType::Ref(None),
                }
            } else {
                op_kind
            }
        } else {
            op_kind
        };

        // Keep the RustPython compiler's foreign BigInt at the fixed
        // LOAD_CONST seam.  The conversion result is the same translated
        // one-GC-reference RBigInt shape as every local constructor.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && tyref_is_rbigint(&call.dest.ty, self.llbc)
            && let Some(residual) =
                crate::front::rbigint_call::compiler_bigint_residual_path(segments)
        {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // Rust carries `rbigint.pow(..., None)` through
        // `Result<RBigInt, PyError>` in the interpreter source. RPython's
        // translated shape is instead one GCREF result plus an implicit
        // MemoryError edge. Retarget the exact host helper to that pointer ABI;
        // the Result-of-PyError capture immediately below rewires the compiler
        // generated `?` diamond into LastException exits. `bigint_add` returns
        // the payload pointer directly and takes the same GC-reference swap.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && second_arg_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
            && let Some(residual) = crate::front::rbigint_call::pow_nomod_residual_path(segments)
                .or_else(|| crate::front::rbigint_call::bigint_add_residual_path(segments))
        {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };

        // Rust carries the fallible allocation of `rbigint.lshift` through a
        // `Result<RBigInt, PyError>`. RPython has a direct GCREF result plus
        // an implicit MemoryError edge, so retarget the validated
        // machine-count helper to that pointer ABI before `result_exc` erases
        // the Result diamond.  The `_make_ovf2long` seams take the same shape
        // with both operands already machine words.
        let op_kind = if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && match call_template_leaf(segments) {
                Some("bigint_lshift_count" | "bigint_int_pow_nomod") => {
                    first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
                        && second_arg_ty
                            .as_ref()
                            .is_some_and(|ty| self.value_type_of(ty) == ValueType::Int)
                }
                Some(
                    "bigint_lshift_int_int_result"
                    | "bigint_add_int_int"
                    | "bigint_sub_int_int"
                    | "bigint_mul_int_int",
                ) => {
                    first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| self.value_type_of(ty) == ValueType::Int)
                        && second_arg_ty
                            .as_ref()
                            .is_some_and(|ty| self.value_type_of(ty) == ValueType::Int)
                }
                _ => false,
            }
            && let Some(residual) = {
                let segs = call_segments_with_template_leaf(segments);
                crate::front::rbigint_call::lshift_count_residual_path(&segs)
                    .or_else(|| crate::front::rbigint_call::ovf2long_residual_path(&segs))
                    .or_else(|| crate::front::rbigint_call::pow_nomod_residual_path(&segs))
            } {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: residual,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: args.clone(),
                result_ty: ValueType::Ref(None),
            }
        } else {
            op_kind
        };
        self.note_gc_field_address_of_call(shared_gc_field_address_callee, &op_kind);
        let stamp_result_ty = match &op_kind {
            OpKind::Call { result_ty, .. } => Some(result_ty.clone()),
            _ => None,
        };

        // Allocate the result Variable now. Bind it to the destination
        // local after copy-in so `p = f(&mut p)` still reads the previous
        // local, not this not-yet-defined result.
        // `rtyper.py` `setconcretetype` writes `v.concretetype =
        // bindingrepr(v).lowleveltype` from `FUNC.RESULT`. Stamp that
        // kind here so a later `Discriminant` can read
        // `getkind(var.concretetype)` without reconstructing it from the
        // producer op (`rnone.py` `rtype_is_None`).
        let result_stamp = if callee_is_std_alloc_raw || inout_hasher_index.is_some() {
            crate::model::ConcreteType::Signed
        } else {
            concretetype_for_op_kind(&op_kind, &self.raw_alloc_flavor_structs)
        };
        let result_var = self.graph.alloc_value_var_with_type(result_stamp);
        if !(callee_is_std_alloc_raw || inout_hasher_index.is_some()) {
            stamp_int_result(&result_var, &op_kind);
        }
        if dest_is_rstr_str {
            stamp_as_rstr_str(&result_var);
        } else if tyref_is_rust_heap_string(dest_class_ty, self.llbc) {
            crate::front::mir::stamp_rust_heap_string_dest_annotation(
                &result_var,
                &ValueType::Ref(tyref_class_root_with(
                    dest_class_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                )),
            );
        }
        // `lltype.py` `GcArray`: dest identity is `GcArray<i64>` /
        // `GcArray<f64>` (or the rust header leaf, recovered before the
        // intern-narrow). Stamp `Ptr(GcArray)` so Dual-gate Skip cannot
        // leave `FUNC.RESULT` as interned `object { typeptr }`.
        // `do_fixed_newlist` then reads `op.result.concretetype.TO`.
        if result_narrow_root.as_deref().is_some_and(|root| {
            root == LIST_INT_ITEMS_ARRAY
                || root == LIST_FLOAT_ITEMS_ARRAY
                || root.rsplit("::").next() == Some("TypedItemsBlock")
        }) {
            use crate::translator::rtyper::lltypesystem::lltype::{
                Array, LowLevelType, Ptr, PtrTarget,
            };
            let item = if result_narrow_root.as_deref() == Some(LIST_FLOAT_ITEMS_ARRAY) {
                LowLevelType::Float
            } else {
                LowLevelType::Signed
            };
            result_var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Array(Array::gc(item)),
            }))));
        }
        // `newlist_clear` forks on `op.result.concretetype`
        // (`jtransform.py` `LIST = deref(op.result.concretetype)`).
        // A `Vec` result is `RustVecRepr.lowleveltype`
        // (`rrustvec.rs rust_vec_lltype`), kind `int`. Without that
        // pointer the arm emits GC `new_array_clear`, whose result
        // bank is `ref`. Stamp `FUNC.RESULT` first (`dest_class_ty`,
        // the FunDecl output): `annlowlevel.py`
        // `MixLevelHelperAnnotator.getgraph` annotates the helper
        // from that signature, not the dest place.
        stamp_by_value_object_vec_call_dest(
            &result_var,
            dest_class_ty,
            &call.dest.ty,
            &result_ty_for_vec_stamp,
            self.llbc,
            self.struct_fields,
            &self.struct_layouts,
        );
        // A Ref-banked items-block result (`rlist.py` `ll_items`) keeps
        // the `tyref_to_value_type_with` record; CCHARP is Int-banked.
        // Result-of-carrier dest is the Ok payload after rewire
        // (`result_exc` `remint_call_as_payload`). Stamp that payload so
        // overlay Signed keeps CCHARP / VOIDP (`set_concretetype_of_inline`).
        if !callee_returns_gc_block && !graph_is_items_block_base_accessor(&self.graph.name) {
            let dest_ok = crate::front::result_exc::result_exc_projected_ok(
                &call.dest.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            )
            .or_else(|| crate::front::result_exc::tyref_result_ok(&call.dest.ty, self.llbc));
            let class_ok = crate::front::result_exc::result_exc_projected_ok(
                dest_class_ty,
                self.llbc,
                self.static_addrs.error_carrier,
            )
            .or_else(|| crate::front::result_exc::tyref_result_ok(dest_class_ty, self.llbc));
            let dest_peel = dest_ok.as_ref().unwrap_or(&call.dest.ty);
            let class_peel = class_ok.as_ref().unwrap_or(dest_class_ty);
            let is_raw_c_ptr = |ty: &TyRef| {
                tyref_is_raw_u8_ptr(ty, self.llbc)
                    || tyref_is_raw_c_void_ptr(ty, self.llbc)
                    || tyref_is_raw_c_void_pp(ty, self.llbc)
            };
            // Result dest is the Ok payload after rewire
            // (`result_exc` `remint_call_as_payload`). Stamp that payload
            // so overlay Signed keeps CCHARP / VOIDP
            // (`set_concretetype_of_inline`). `tyref_result_ok` peels
            // without the carrier spec; FunDecl output is the same peel
            // when the dest local is not the Result ADT.
            let stamp_src = if is_raw_c_ptr(dest_peel) {
                dest_peel
            } else if is_raw_c_ptr(class_peel) {
                class_peel
            } else {
                dest_peel
            };
            stamp_raw_u8_ccharp(&result_var, stamp_src, self.llbc);
            stamp_raw_c_void_voidp(&result_var, stamp_src, self.llbc);
            stamp_fn_ptr(
                &result_var,
                stamp_src,
                self.llbc,
                self.static_addrs.error_carrier,
                self.struct_fields,
            );
        }
        // Residual Call dest whose declared type is a raw pointer to
        // rstr `STR` (`*const BytesBlock`, `*mut Utf8Str`). rtyper sets
        // `op.result.concretetype = Ptr(STR)` (`rstr.py` `STR`) for
        // every `StringRepr` value; `_handle_stroruni_call` reads that
        // cell (`jtransform.py` `SoU = args[0].concretetype`).
        stamp_rstr_str_ptr_from_pointee(&result_var, &call.dest.ty, self.llbc);
        // A call returning `&mut T` for a primitive `T` of a residual
        // callee, or `&T` / `&mut T` of a host/opaque callee, yields the
        // address. `*dest` is then `LoadThroughPtr` / `rewrite_op_raw_load`
        // and `history.getkind` of the loaded bool / int is `int`. A
        // lowerable shared `&T` of a field is the field word itself
        // (`call_result_through_ptr_word`). A raw pointer stays on the
        // raw-pointer arm and is not recorded here.
        // The destination local stays bound to the previous value until
        // after copy-in, so `p = f(&mut p)` still reads that value.
        //
        // Look-inside dest is `return_binding`. `dest_scalar_address_kind`
        // remains for residual / opaque dests, a skipped harvest graph,
        // and for the field-chain `call_result_through_ptr_word` case.
        // Exclusive `&mut T` of a residual is Raw (`cast_ptr_to_adr`).
        // A shared `&T` of a residual is the field word (`None`). Uses
        // read the kind off the binding.
        let dest_scalar_kind = if callee_return_binding.is_some() {
            None
        } else if matches!(op_kind, OpKind::Call { .. })
            && !tyref_is_raw_pointer(&call.dest.ty, self.llbc)
            && tyref_scalar_pointee_value_type(&call.dest.ty, self.llbc).is_some()
        {
            self.dest_scalar_address_kind(dest_local, &call.dest.ty)
        } else {
            None
        };
        // Last-write-wins: a residual Call is not `as_bytes` /
        // `w_str_get_wtf8`.  Those arms mark dest and return above.
        // A STR-view receiver whose dest is still a string or a shared
        // `&[u8]` keeps the mark: `&view[a..b]` is `__getslice_*` of the
        // header (`rstr.py` `LLHelpers.ll_stringslice_startstop`).
        // A Call that stamps `ValueType::Str` is the length-prefixed
        // byte-string view: mark dest so `[p..p+count]` emits
        // `__getslice_range`. A host `&[u8]` pair stamps Unsigned.
        if first_arg_is_string_byte_view && tyref_is_one_word_str_view(&call.dest.ty, self.llbc) {
            if !self.string_byte_view_locals.contains(&dest_local) {
                self.string_byte_view_locals.push(dest_local);
            }
            stamp_as_rstr_str(&result_var);
        } else {
            self.string_byte_view_locals
                .retain(|&local| local != dest_local);
            if opkind_is_byte_payload_view(&op_kind)
                && !self.string_byte_view_locals.contains(&dest_local)
            {
                self.string_byte_view_locals.push(dest_local);
            }
        }
        // Leftover dests must be banked before `FrameState.copy`.
        // Minting Unknown leaves the cell unset; copies then stay
        // Unknown. `get_value_kind_var` banks Unknown as GCREF, so an
        // integer dest such as `enter_recursive_frame`
        // (`RecursionDepthGuard` peels to Unsigned) would put
        // `stack.len()` in the jitframe gcmap. A GCREF dest such as
        // `recursion_accounted_activation` would keep the same bank
        // but lose the kind on every phi, so leftover
        // `restore_recursive_frame` would take the claim as Unknown.
        // Stamp after rust-vec / CCHARP / fn-ptr overlays — those
        // arms are gated on `concretetype().is_none()`.
        if !result_var.has_concretetype()
            && let Some(ty) = stamp_result_ty.as_ref()
        {
            let concrete = crate::codewriter::type_state::valuetype_to_concrete_for_legacy(
                ty,
                &self.raw_alloc_flavor_structs,
            );
            if matches!(
                concrete,
                crate::model::ConcreteType::Signed
                    | crate::model::ConcreteType::Float
                    | crate::model::ConcreteType::Void
                    | crate::model::ConcreteType::GcRef
            ) {
                crate::model::FunctionGraph::set_concretetype_of_inline(&result_var, concrete);
            }
        }
        // Carrier `Result::expect` via FunDecl / FunctionPath spelling.
        // `core::result::<Impl>::expect` on the `Method` spelling, and
        // `result::Result::expect` when a raw `&Result` takes the static
        // `FunctionPath` (`impl_method_owner` declines the method hint).
        // A non-carrier Result expect is a regular call of the extracted
        // core body. `as_ref` is already that shape.
        let result_expect_callee = callee_name_path.as_deref().is_some_and(|path| {
            let segs: Vec<&str> = path.split("::").collect();
            *segs.last().unwrap_or(&"") == "expect"
                && matches!(
                    segs.as_slice(),
                    ["core" | "std", "result", "<Impl>" | "Result", _] | ["result", "Result", _]
                )
        });
        if result_expect_callee
            && let OpKind::Call { args, .. } = &op_kind
            && args.len() == 2
            && let Some(site) = self.recognize_carrier_combinator_site(
                first_arg_ty.as_ref(),
                &result_var,
                crate::front::result_exc::CarrierCatchKind::RaiseImplicit,
            )
        {
            self.carrier_combinator_sites.push(site);
        }
        // `Option::ok_or_else(opt, closure)?` is one combined value-or-raise
        // boundary in the translated graph.  Record it separately from an
        // ordinary scoped `Result` call: `ok_or_else` is a foreign core
        // combinator, and lowering only the downstream `?` would leave that
        // unregistered residual (while lowering only the Option select would
        // materialise the Result shell RPython never has).
        let captured_option_ok_or_else_try = if let OpKind::Call { target, args, .. } = &op_kind
            && call_is_option_ok_or_else(target, args.len(), callee_name_path.as_deref())
            && let Some(site) = self.recognize_option_ok_or_else_try_site(
                first_arg_ty.as_ref(),
                second_arg_ty.as_ref(),
                &call.dest.ty,
                &result_var,
            )? {
            self.option_ok_or_else_try_sites.push(site);
            true
        } else {
            false
        };
        // The Option of a leftover F1 slice is a nullable data word and a
        // length word, with no tag and no payload field. Only the fused `?`
        // reads it that way; the call takes both words for it.
        let f1_option_len = if first_arg_ty
            .as_ref()
            .is_some_and(|ty| tyref_option_payload_is_leftover_f1(ty, self.llbc))
            && let CallFunc::Regular(reg) = &call.func
            && self.is_option_ok_or(reg)
        {
            let len = match arg_operands.first() {
                Some(Operand::Copy(place) | Operand::Move(place))
                    if captured_option_ok_or_else_try =>
                {
                    self.leftover_f1_len_word(mir_bb, place)?
                }
                _ => None,
            };
            Some(len.ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: ok_or on an Option of an address-pair slice without `?`"
                ))
            })?)
        } else {
            None
        };
        // `Option::ok_or_else` is a combinator (`DiscCombinator::OptionOkOrElse`),
        // not a transformed `Result<T, PyError>` callee.  Capturing it as a
        // scoped call remints the residual Method / FunctionPath as a payload
        // and leaves the foreign `ok_or_else` in the graph. Regular Fun
        // `core::option::<Impl>::ok_or_else` is the same combinator as the
        // Method form.
        let option_ok_or_else_method = matches!(
            &op_kind,
            OpKind::Call { target, args, .. }
                if call_is_option_ok_or_else(target, args.len(), callee_name_path.as_deref())
        ) && first_arg_ty.as_ref().is_some_and(|ty| {
            crate::front::result_exc::tyref_is_option(ty, self.llbc)
                || self.peel_to_option_or_result(ty).is_some_and(|peeled| {
                    crate::front::result_exc::tyref_is_option(&peeled, self.llbc)
                })
        });
        // Capture scoped `Result<T, PyError>` call results for the
        // `?`-diamond rewiring pass (`front::result_exc`) that runs
        // after the body lowering completes.
        //
        // A dyn vtable slot and a harvested struct FnPtr field are
        // `OpKind::IndirectCall` with `family_key` set. Dest that
        // `tyref_lowers_as_result_exc` accepts is the Result shell;
        // `exceptiontransform.py` `create_exception_handling` gives
        // the call an exception edge and the continue edge carries T.
        // `remint_call_as_payload` mints a fresh variable for that T
        // so the shell identity does not mix with the payload at phis.
        // Sharing the Ref bank between a PyObject payload and the
        // Result shell is why remint exists, not a reason to skip the
        // site: skipping left a tail-forwarded IndirectCall with no
        // LastException, and the callee rule then declined "no
        // rewritable returns" (`has_tail_forwarded_call_result`
        // matches only `Call`).
        let indirect_family_call = matches!(
            &op_kind,
            OpKind::IndirectCall {
                family_key: Some(_),
                ..
            }
        );
        // Dynamic residue (`fnptr_indirect` off) is `Call(__dyn_call)` with
        // no `callee_name_path`. Unknown-family `IndirectCall` is the same
        // Result-of-carrier dest as a named Fun: `remint_call_as_payload`
        // (`annrpython.py` `follow_link` binds the value the source returns).
        let dyn_call_residue = matches!(
            &op_kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.as_slice() == ["__dyn_call"]
        );
        let unknown_family_indirect = matches!(
            &op_kind,
            OpKind::IndirectCall {
                family_key: None,
                ..
            }
        );
        if (matches!(&op_kind, OpKind::Call { .. }) && callee_name_path.is_some()
            || indirect_family_call
            || dyn_call_residue
            || unknown_family_indirect)
            && !captured_option_ok_or_else_try
            && !option_ok_or_else_method
            && crate::front::result_exc::tyref_lowers_as_result_exc(
                &call.dest.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            )
        {
            // The per-instantiation suffix of the callee's `Result<T,
            // PyError>` keys the shells `result_exc` rebuilds at the
            // rewrap site, matching the front aggregate path's suffix so
            // both writers share one ClassDef per instantiation.
            let suffix = crate::front::result_exc::tyref_result_instantiation_suffix(
                &call.dest.ty,
                self.llbc,
                self.tombstoned_leaves,
            );
            // `Result<(), PyError>`: the transformed callee returns void
            // (`tyref_result_ok_is_unit`), so the payload is `Void`, not the
            // unit tuple's aggregate `Ref`.
            let ok_ty = crate::front::result_exc::tyref_result_ok(&call.dest.ty, self.llbc);
            let payload_ty =
                if crate::front::result_exc::tyref_result_ok_is_unit(&call.dest.ty, self.llbc) {
                    ValueType::Void
                } else if self.result_pair_slice_kind(&call.dest.ty).is_some() {
                    ValueType::Unsigned
                } else if callee_returns_ll_str {
                    // The payload the callee returns is already `Ptr(STR)`
                    // (`rstr.py` `StringRepr.lowleveltype`), not the
                    // rust-heap header the declared `Ok` type spells.
                    ValueType::Str
                } else {
                    ok_ty
                        .as_ref()
                        .map(|ty| {
                            tyref_enum_payload_value_type(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        })
                        .unwrap_or(ValueType::Ref(None))
                };
            // The Ok payload of a `SomePtr.call` is the low-level pointer.
            // `result_exc` erases the Result shell, so its
            // `cast_base_ptr_to_instance` goes on the normal edge
            // (`apply_payload_recasts`).
            if lowlevel_call_result && let ValueType::Ref(Some(root)) = &payload_ty {
                self.lowlevel_payload_recasts.push(
                    crate::front::result_exc::LowLevelPayloadRecast {
                        result: result_var.clone(),
                        root: root.clone(),
                    },
                );
            }
            self.result_exc_call_results
                .push(crate::front::result_exc::ResultExcCall {
                    result: result_var.clone(),
                    suffix,
                    payload_ty,
                    sum: crate::front::result_exc::exception_sum_of_result(
                        &call.dest.ty,
                        self.llbc,
                        self.static_addrs.error_carrier,
                    ),
                    ok_vsid: self.stamp_variant_vsid(&call.dest.ty, "Ok")?,
                    err_vsid: self.stamp_variant_vsid(&call.dest.ty, "Err")?,
                    ok_len: None,
                });
        }
        // Capture `Iterator::next()` results (`Option<T>`-typed) for the
        // `next`-diamond rewiring pass (`front::iter_next`).  Recognition
        // is liberal — any `next`-leaf call returning `Option` — because
        // the rewrite itself validates the surrounding for-loop match and
        // declines (leaving the residual call) on any other shape.
        // A `slice::iter::{Iter,IterMut}::next` FunDecl (inherent or the
        // `Iterator` trait-impl identity) may type the dest as opaque `Ref`
        // so `tyref_is_option` misses; still record it — same method
        // `ListIteratorRepr.rtype_next` already rewrites from the inherent
        // four-segment path.
        if let OpKind::Call { target, .. } = &op_kind
            && ((crate::front::iter_next::is_iterator_next_target(target)
                && (crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc)
                    || matches!(
                        target,
                        CallTarget::FunctionPath { segments, .. }
                            if crate::front::iter_next::is_slice_iter_next_segments(segments)
                    )))
                || (crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc)
                    && first_arg_ty
                        .as_ref()
                        .is_some_and(|ty| tyref_is_exclusive_word_int_range(ty, self.llbc))))
        {
            // A slice iterator yields `Option<&T>`; peel that one `&` so the
            // recorded kind is the item's own, the way `ll_listnext` hands
            // back the list's item repr rather than a pointer to it — and
            // only that one, so an element that is itself a reference stays
            // reference-typed.  Which iterator this is decides whether there
            // is a reference to peel at all: the receiver names the iterator
            // ADT, and a by-value one yields the element directly.  An
            // unreadable shape records `Ref(None)` — the answer the fold
            // assumed unconditionally before this was carried, so an
            // unreadable type keeps today's behaviour instead of inventing a
            // new one.
            let enumerate_next = crate::front::iter_adapter::is_enumerate_next_target(target)
                || first_arg_ty.as_ref().is_some_and(|receiver| {
                    self.tyref_ref_adt_path(receiver)
                        .or_else(|| {
                            self.tyref_peel_ref_to_pointee(receiver)
                                .and_then(|ty| adt_path_of_tyref(&ty, self.llbc))
                        })
                        .is_some_and(|path| {
                            crate::front::iter_adapter::is_enumerate_adapter_path(&path)
                        })
                });
            let iterator_added_a_reference = if enumerate_next {
                // `Enumerate<I>::next` yields `(usize, I::Item)`; the native
                // `next` runs on `I`, so the reference-peel follows I, not
                // the adapter.  `Enumerate`'s first type argument is I.
                first_arg_ty
                    .as_ref()
                    .and_then(|receiver| self.tyref_peel_ref_to_pointee(receiver))
                    .and_then(|enum_ty| {
                        let body = match &enum_ty {
                            TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
                            TyRef::Dedup { id } => self.llbc.dedup_body(*id)?,
                        };
                        let inner =
                            type_decl_ref_generics(body.get("Adt")?.as_object()?, self.llbc)?
                                .get("types")?
                                .get(0)?;
                        let inner_ty = serde_json::from_value::<TyRef>(inner.clone()).ok()?;
                        self.tyref_ref_adt_path(&inner_ty)
                    })
                    .is_some_and(|path| iterator_adds_a_reference(&path))
            } else {
                first_arg_ty
                    .as_ref()
                    .and_then(|receiver| self.tyref_ref_adt_path(receiver))
                    .is_some_and(|path| iterator_adds_a_reference(&path))
            };
            let item_ty = crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc)
                .and_then(|payload| {
                    let body = match &payload {
                        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
                        TyRef::Dedup { id } => self.llbc.dedup_body(*id)?,
                    };
                    // `Option<(usize, I::Item)>` — the recorded kind is the
                    // tuple's item, peeled like `I::next`'s own payload.
                    let body = if enumerate_next {
                        type_decl_ref_generics(body.get("Adt")?.as_object()?, self.llbc)?
                            .get("types")?
                            .get(1)?
                    } else {
                        body
                    };
                    let item =
                        iterator_payload_element(body, self.llbc, iterator_added_a_reference)?;
                    serde_json::from_value::<TyRef>(item.clone()).ok()
                })
                .map(|ty| self.value_type_of(&ty))
                .unwrap_or(ValueType::Ref(None));
            if first_arg_ty
                .as_ref()
                .is_some_and(|ty| self.tyref_is_code_point_iter(ty))
                && let Some(item) =
                    crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc)
            {
                self.note_code_point_item(&item);
            }
            self.next_call_results.push((result_var.clone(), item_ty));
        }
        // Capture `RangeInclusive::new(lo, hi)` over an integer element so
        // `front::range_iter` can divert `for _ in lo..=hi` to `range(lo, hi + 1)`.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && crate::front::range_iter::is_range_inclusive_new_segments(segments)
            && args.len() == 2
            && let Some((narrow, unsigned)) = {
                let body = match &call.dest.ty {
                    TyRef::Inline { value: (_, v) } | TyRef::Other(v) => Some(v.as_ref()),
                    TyRef::Dedup { id } => self.llbc.dedup_body(*id),
                };
                body.and_then(|body| strip_ty_indirections(body, self.llbc))
                    .and_then(|body| {
                        let head = body.get("Adt")?.as_object()?;
                        self.int_range_head_narrow(head, "core::ops::range::RangeInclusive")
                    })
            }
        {
            self.range_iter_new_sites
                .push(crate::front::range_iter::RangeNewSite::new(
                    result_var.clone(),
                    crate::front::range_iter::RangeSiteKind::Inclusive { narrow, unsigned },
                ));
        }
        // Capture `Map::collect` at the construction site, where the
        // callable is a concrete closure ADT or a function item.  The
        // adapter body is polymorphic (Charon does not monomorphise per
        // closure); the caller is not.  A miss — non-Map receiver,
        // non-Vec dest, or a callable that is neither a closure ADT nor
        // a `FnDef` — leaves the residual.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && crate::front::iter_adapter::is_map_collect_target(target)
            && tyref_is_vec_value(&call.dest.ty, self.llbc)
            && let Some(recv_ty) = first_arg_ty.as_ref()
            && adt_path_of_tyref(recv_ty, self.llbc)
                .as_deref()
                .is_some_and(crate::front::iter_adapter::is_map_adapter_path)
            && let Some(i_ty) = self.tyref_adt_type_arg(recv_ty, 0)
            && let Some(f_ty) = self.tyref_adt_type_arg(recv_ty, 1)
        {
            let call_once_owner = self
                .tyref_adt_def_id(&f_ty)
                .or_else(|| self.tyref_ref_adt_def_id(&f_ty))
                .and_then(|id| self.llbc.type_by_id(id))
                .map(closure_env_call_once_owner)
                .filter(|owner| !owner.is_empty())
                .unwrap_or_default();
            let fn_item_ty = self
                .tyref_peel_ref_to_pointee(&f_ty)
                .unwrap_or_else(|| clone_tyref(&f_ty));
            let fn_item_fd = tyref_node(&fn_item_ty, self.llbc)
                .and_then(|n| type_node_fn_def_fun_id(n, self.llbc))
                .and_then(|id| self.llbc.fn_by_id(id));
            let elem_tyref = self
                .tyref_adt_type_arg(&call.dest.ty, 0)
                .unwrap_or_else(|| clone_tyref(&call.dest.ty));
            // Tuple-struct / tuple-variant constructor (`AdtConstructor`)
            // has no graph; `constructor_fn_item_shape` is the aggregate
            // `ClassDesc.pycall` / `InstanceRepr.new_instance` builds.
            let fn_item_ctor = match fn_item_fd.filter(|fd| fd.is_adt_constructor()) {
                Some(fd) => self.emitted_constructor_fn_item_shape(fd, &elem_tyref)?,
                None => None,
            };
            let fn_item_segments = if call_once_owner.is_empty() {
                match self.tyref_fn_item_segments(&f_ty)? {
                    Some(segments) => Some(segments),
                    None => match self.tyref_peel_ref_to_pointee(&f_ty) {
                        Some(ty) => self.tyref_fn_item_segments(&ty)?,
                        None => None,
                    },
                }
            } else {
                None
            };
            if !call_once_owner.is_empty() || fn_item_segments.is_some() || fn_item_ctor.is_some() {
                let iter_ty = match self.tyref_peel_ref_to_pointee(&i_ty) {
                    Some(ty) => ty,
                    None => i_ty,
                };
                let item_tyref = self.iterator_item_tyref(&iter_ty, &f_ty, false);
                let payload_ty = self.value_type_of(&item_tyref);
                let payload_class_root = enum_payload_instance_class_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                );
                let args_tuple_suffix = payload_tuple_suffix(&item_tyref, self.llbc);
                let gc_mut_ref_root = tyref_gc_mut_ref_cell_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                );
                let rust_vec_kind = tyref_rust_vec_item_kind(&call.dest.ty, self.llbc);
                // A `usize` / `u64` element is `r_uint` (`rint.py`
                // `unsigned_repr`). `value_type_of` of a missed type-arg
                // projection is the Vec header (`Int`), which would stamp
                // the mapped call as signed and `ll_getitem` (`rlist.py`)
                // would yield `int`. The header spelling is the Vec's
                // real item: `call_result_ty` is Unsigned for every
                // unsigned width.
                let rust_vec_item_spelling = tyref_rust_vec_item_spelling(&call.dest.ty, self.llbc);
                let rust_vec_header = rust_vec_kind.map(|kind| {
                    rust_vec_header_lltype(
                        kind,
                        rust_vec_item_spelling.as_deref(),
                        self.struct_fields,
                        &self.struct_layouts,
                    )
                });
                let rust_vec_word_field = self.rust_vec_item_word_field(&call.dest.ty);
                let call_result_ty = match rust_vec_item_spelling.as_deref() {
                    Some("usize" | "u64") if rust_vec_word_field.is_none() => ValueType::Unsigned,
                    _ => self.value_type_of(&elem_tyref),
                };
                self.map_collect_sites
                    .push(crate::front::iter_adapter::MapCollectSite {
                        result_var: result_var.clone(),
                        call_once_owner,
                        fn_item_segments,
                        fn_item_ctor,
                        collects_items: false,
                        payload_ty: payload_ty.clone(),
                        payload_class_root,
                        args_tuple_suffix,
                        gc_mut_ref_root,
                        call_result_ty,
                        inner_item_ty: payload_ty,
                        rust_vec_kind,
                        rust_vec_word_field,
                        rust_vec_header,
                    });
            }
        }
        // `s.code_points().collect::<Vec<CodePoint>>()`: the same loop with
        // no callable. The `Vec` element is the iterator's item.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && crate::front::iter_adapter::is_map_collect_target(target)
            && tyref_is_vec_value(&call.dest.ty, self.llbc)
            && first_arg_ty
                .as_ref()
                .is_some_and(|ty| self.tyref_is_code_point_iter(ty))
            && let Some(item_tyref) = self.tyref_adt_type_arg(&call.dest.ty, 0)
        {
            self.note_code_point_item(&item_tyref);
            let payload_ty = self.value_type_of(&item_tyref);
            let rust_vec_kind = tyref_rust_vec_item_kind(&call.dest.ty, self.llbc);
            let rust_vec_header = rust_vec_kind.map(|kind| {
                rust_vec_header_lltype(
                    kind,
                    tyref_rust_vec_item_spelling(&call.dest.ty, self.llbc).as_deref(),
                    self.struct_fields,
                    &self.struct_layouts,
                )
            });
            self.map_collect_sites
                .push(crate::front::iter_adapter::MapCollectSite {
                    result_var: result_var.clone(),
                    call_once_owner: String::new(),
                    fn_item_segments: None,
                    fn_item_ctor: None,
                    collects_items: true,
                    payload_ty: payload_ty.clone(),
                    payload_class_root: enum_payload_instance_class_root(
                        &item_tyref,
                        self.llbc,
                        self.tombstoned_leaves,
                    ),
                    args_tuple_suffix: String::new(),
                    gc_mut_ref_root: None,
                    call_result_ty: payload_ty.clone(),
                    inner_item_ty: payload_ty,
                    rust_vec_kind,
                    rust_vec_word_field: self.rust_vec_item_word_field(&call.dest.ty),
                    rust_vec_header,
                });
        }
        // Capture `Iterator::any(it, f)` / `Iterator::all(it, f)` at the
        // construction site, where
        // the closure env is a concrete ADT.  The default body is
        // polymorphic (Charon does not monomorphise per iterator item);
        // the caller is not.  A miss — non-bool dest, or env that does
        // not resolve to a closure ADT — leaves the residual.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let stop_on = crate::front::iter_adapter::is_iterator_any_target(target)
            && (stop_on || crate::front::iter_adapter::is_iterator_all_target(target))
            && tyref_to_value_type_with(
                &call.dest.ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            ) == ValueType::Bool
            && let Some(recv_ty) = first_arg_ty.as_ref()
            && let Some(pred_ty) = second_arg_ty.as_ref()
            && let Some(env_def_id) = self
                .tyref_adt_def_id(pred_ty)
                .or_else(|| self.tyref_ref_adt_def_id(pred_ty))
            && let Some(env_td) = self.llbc.type_by_id(env_def_id)
            && type_decl_is_closure_env(env_td)
        {
            let call_once_owner = closure_env_call_once_owner(env_td);
            if !call_once_owner.is_empty() {
                let iter_ty = match self.tyref_peel_ref_to_pointee(recv_ty) {
                    Some(ty) => ty,
                    None => recv_ty.clone(),
                };
                let item_tyref = self.iterator_item_tyref(&iter_ty, pred_ty, false);
                let payload_ty = tyref_to_value_type_with(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                );
                let payload_class_root = enum_payload_instance_class_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                );
                let args_tuple_suffix = payload_tuple_suffix(&item_tyref, self.llbc);
                let gc_mut_ref_root = tyref_gc_mut_ref_cell_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                );
                self.iterator_any_sites
                    .push(crate::front::iter_adapter::IteratorAnySite {
                        result_var: result_var.clone(),
                        stop_on,
                        call_once_owner,
                        payload_ty: payload_ty.clone(),
                        payload_class_root,
                        args_tuple_suffix,
                        gc_mut_ref_root,
                        inner_item_ty: payload_ty,
                    });
            }
        }
        // Capture `Iterator::find(it, f)` / `Iterator::find_map(it, f)` at
        // the construction site. Dest is `Option`, not `bool`. `find_map`'s
        // closure returns that same Option. A miss — dest that is not
        // Option, env that is not a closure ADT, or a dest whose None and
        // Some-test disagree — leaves the residual.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && let Some(find_kind) = crate::front::iter_adapter::is_iterator_find_or_position_target(
                &call_target_with_template_leaf(target),
            )
            && matches!(
                find_kind,
                crate::front::iter_adapter::IteratorFindKind::Find
                    | crate::front::iter_adapter::IteratorFindKind::FindMap
            )
            && (find_kind != crate::front::iter_adapter::IteratorFindKind::FindMap
                || self.find_map_dest_has_one_repr(&call.dest.ty))
            && let Some((option_owner, some_owner, dest_payload_ty)) =
                self.resolve_option_consumer_owners(&call.dest.ty)
            && let Some(recv_ty) = first_arg_ty.as_ref()
            && let Some(pred_ty) = second_arg_ty.as_ref()
            && let Some(env_def_id) = self
                .tyref_adt_def_id(pred_ty)
                .or_else(|| self.tyref_ref_adt_def_id(pred_ty))
            && let Some(env_td) = self.llbc.type_by_id(env_def_id)
            && type_decl_is_closure_env(env_td)
        {
            let call_once_owner = closure_env_call_once_owner(env_td);
            if !call_once_owner.is_empty() {
                let iter_ty = match self.tyref_peel_ref_to_pointee(recv_ty) {
                    Some(ty) => ty,
                    None => recv_ty.clone(),
                };
                let takes_ref = find_kind == crate::front::iter_adapter::IteratorFindKind::Find;
                let item_tyref = self.iterator_item_tyref(&iter_ty, pred_ty, takes_ref);
                let payload_ty = tyref_to_value_type_with(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                );
                let payload_class_root = enum_payload_instance_class_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                );
                let args_tuple_suffix = payload_tuple_suffix(&item_tyref, self.llbc);
                let gc_mut_ref_root = tyref_gc_mut_ref_cell_root(
                    &item_tyref,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                );
                let niche = self.tyref_is_niche_option_ptr(&call.dest.ty);
                let payload_narrow_root = niche
                    .then(|| self.option_niche_payload_class_root(&call.dest.ty))
                    .flatten();
                self.iterator_find_sites
                    .push(crate::front::iter_adapter::IteratorFindSite {
                        result_var: result_var.clone(),
                        kind: find_kind,
                        call_once_owner,
                        payload_ty: payload_ty.clone(),
                        payload_class_root,
                        args_tuple_suffix,
                        gc_mut_ref_root,
                        inner_item_ty: payload_ty,
                        option_owner,
                        some_owner,
                        dest_payload_ty,
                        call_result_ty: self.value_type_of(&call.dest.ty),
                        niche,
                        niche_null_cast: self.option_niche_null_cast(&call.dest.ty),
                        int_null: self.option_niche_int_null(&call.dest.ty),
                        payload_narrow_root,
                    });
            }
        }
        // Capture `Iterator::position(it, f)` at the construction site,
        // where the closure env is a concrete ADT.  The default body is
        // polymorphic (Charon does not monomorphise per iterator item);
        // `mergeinputargs` would union the index `r_uint` with the item
        // (`ProfilerEntry`).  A miss — dest not `Option<usize>`, or env
        // that does not resolve to a closure ADT — leaves the residual.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && crate::front::iter_adapter::is_iterator_find_or_position_target(
                &call_target_with_template_leaf(target),
            ) == Some(crate::front::iter_adapter::IteratorFindKind::Position)
            && let Some(pred_ty) = second_arg_ty.as_ref()
            && let Some(env_def_id) = self
                .tyref_adt_def_id(pred_ty)
                .or_else(|| self.tyref_ref_adt_def_id(pred_ty))
            && let Some(env_td) = self.llbc.type_by_id(env_def_id)
            && type_decl_is_closure_env(env_td)
        {
            let dest_ty = if crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc) {
                &call.dest.ty
            } else {
                dest_class_ty
            };
            if let Some((option_owner, some_owner, index_ty)) =
                self.resolve_option_dest_owners(dest_ty)
                && matches!(index_ty, ValueType::Int | ValueType::Unsigned)
                && let Some(recv_ty) = first_arg_ty.as_ref()
            {
                let call_once_owner = closure_env_call_once_owner(env_td);
                if !call_once_owner.is_empty() {
                    let iter_ty = match self.tyref_peel_ref_to_pointee(recv_ty) {
                        Some(ty) => ty,
                        None => recv_ty.clone(),
                    };
                    let item_tyref = self.iterator_item_tyref(&iter_ty, pred_ty, false);
                    let payload_ty = tyref_to_value_type_with(
                        &item_tyref,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    );
                    let payload_class_root = enum_payload_instance_class_root(
                        &item_tyref,
                        self.llbc,
                        self.tombstoned_leaves,
                    );
                    let args_tuple_suffix = payload_tuple_suffix(&item_tyref, self.llbc);
                    let gc_mut_ref_root = tyref_gc_mut_ref_cell_root(
                        &item_tyref,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    );
                    self.iterator_position_sites.push(
                        crate::front::iter_adapter::IteratorPositionSite {
                            result_var: result_var.clone(),
                            call_once_owner,
                            payload_ty: payload_ty.clone(),
                            payload_class_root,
                            args_tuple_suffix,
                            gc_mut_ref_root,
                            inner_item_ty: payload_ty,
                            option_owner,
                            some_owner,
                            index_ty,
                            some_vsid: self.stamp_variant_vsid(dest_ty, "Some")?,
                            none_vsid: self.stamp_variant_vsid(dest_ty, "None")?,
                        },
                    );
                }
            }
        }
        // Transparent std wrappers (`Cell::{new,get}`, `Atomic*::new`,
        // `Box::as_ref`, `Ref`/`MutexGuard` deref) are operations, not
        // residual calls.  Rewrite the Call before the capture gates
        // below see it.
        let identity_recv = first_arg_ty
            .as_ref()
            .and_then(|ty| adt_path_of_tyref(ty, self.llbc));
        let identity_dest = adt_path_of_tyref(&call.dest.ty, self.llbc);
        let identity_dest_ty = self.value_type_of(&call.dest.ty);
        let dest_is_bool = matches!(identity_dest_ty, ValueType::Bool);
        // A borrow carries no representation of its own here -- `Rvalue::Ref`
        // aliases the place's Variable -- so the receiver's bank is the
        // pointee's.  `Box`/`Ref`/`MutexGuard` still read `Ref` through it
        // and keep their identity; a wrapper the LLBC leaves Opaque reads
        // `Ref` against a scalar destination and declines, because that
        // member is a load, not an alias.
        // A literal payload (`Cell::new(false)`) has no place type; its
        // declared `ty` is its bank, as `const_arg_ty` is for a constructor.
        let identity_banks_agree =
            first_arg_ty
                .as_ref()
                .or(const_arg_ty.as_ref())
                .is_some_and(|ty| {
                    let recv_ty = match self.tyref_peel_ref_to_pointee(ty) {
                        Some(pointee) => self.value_type_of(&pointee),
                        None => self.value_type_of(ty),
                    };
                    value_type_bank(&recv_ty) == value_type_bank(&identity_dest_ty)
                });
        // A std cell whose `value` is a pointer to T (`Ref` / `RefMut`)
        // occupies T's bank (`tyref_std_cell_class_root` is None). Passing
        // that layout would FieldRead the NonNull word. Harvested inline
        // `value` keeps the intern-row layout so `borrow` FieldReads T
        // even when this artefact's TypeDecl is Opaque
        // (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
        let identity_layout = if let Some(ty) = first_arg_ty
            .as_ref()
            .filter(|ty| tyref_is_std_cell_wrapper(ty, self.llbc))
        {
            match tyref_std_cell_class_root(
                ty,
                self.llbc,
                self.tombstoned_leaves,
                self.struct_fields,
            ) {
                None => None,
                Some(root) => self.struct_fields.and_then(|reg| {
                    reg.intern_field_rows(&root).map(|rows| {
                        rows.iter()
                            .map(|row| (row.name.clone(), ValueType::Unknown))
                            .collect()
                    })
                }),
            }
        } else if matches!(
            &op_kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if call_template_leaf(segments) == Some("new")
        ) {
            self.adt_struct_fields(&call.dest.ty)
        } else {
            first_arg_ty
                .as_ref()
                .and_then(|ty| self.adt_struct_fields(ty))
        };
        // Only a thin `Box<T>` is one pointer word. `Box<[T]>`, `Box<str>` and
        // `Box<dyn Trait>` carry a metadata word that a `same_as` would drop.
        let receiver_is_thin_box = first_arg_ty.as_ref().is_some_and(|ty| {
            let peeled = self
                .tyref_peel_ref_to_pointee(ty)
                .unwrap_or_else(|| ty.clone());
            tyref_node(&peeled, self.llbc)
                .is_some_and(|node| type_node_is_thin_box(node, self.llbc))
        });
        let refcell_borrow = matches!(
            &op_kind,
            OpKind::Call { target, .. }
                if crate::front::std_identity::is_refcell_borrow_target(target)
        );
        let ref_deref_payload = match &op_kind {
            OpKind::Call {
                target,
                args,
                result_ty,
            } if crate::front::std_identity::is_ref_deref_target(target)
                && args
                    .first()
                    .and_then(|a| a.as_variable())
                    .is_some_and(|v| self.refcell_payload_vars.iter().any(|p| p == v)) =>
            {
                args.first()
                    .and_then(|a| a.as_variable())
                    .cloned()
                    .map(|operand| (operand, result_ty.clone()))
            }
            _ => None,
        };
        let op_kind = crate::front::std_identity::lower_std_primitive_op(
            op_kind,
            identity_recv.as_deref(),
            identity_dest.as_deref(),
            self.tyref_literal_int_atom(&call.dest.ty),
            self.tyref_literal_uint_atom(&call.dest.ty),
            dest_is_bool,
            identity_banks_agree,
            identity_layout.as_deref(),
            receiver_is_thin_box,
        );
        let op_kind = if let Some((operand, result_ty)) = ref_deref_payload {
            OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand,
                result_ty,
            }
        } else {
            op_kind
        };
        if refcell_borrow && matches!(&op_kind, OpKind::FieldRead { .. }) {
            self.refcell_payload_vars.push(result_var.clone());
        }
        // `Option::as_deref` / `as_deref_mut` on a null-niche
        // `Option<Box<T>>` is the pointer word (`Box::as_mut` is the
        // same identity on the box itself). `None` stays null.
        let niche_option_ptr = first_arg_ty.as_ref().is_some_and(|ty| {
            let peeled = self
                .tyref_peel_ref_to_pointee(ty)
                .unwrap_or_else(|| ty.clone());
            self.tyref_is_niche_option_ptr(&peeled)
        });
        // `CallTarget::Method` keeps the leaf. The inherent impl's owner
        // ADT is on the FunDecl (`impl_method_owner_for_fundecl`):
        // `option::Option::as_deref` / `as_deref_mut`.
        let decl_is_option_deref = match &op_kind {
            OpKind::Call { target, .. } => target
                .fun_decl_id()
                .and_then(|id| self.llbc.fn_by_id(id))
                .and_then(|fd| impl_method_owner_for_fundecl(self.llbc, fd))
                .is_some_and(|(owner, leaf)| {
                    (owner == "option::Option" || owner == "core::option::Option")
                        && matches!(leaf.as_str(), "as_deref" | "as_deref_mut")
                }),
            _ => false,
        };
        let op_kind = crate::front::std_identity::lower_niche_option_deref(
            op_kind,
            niche_option_ptr,
            decl_is_option_deref,
        );
        // Capture `i64::checked_{add,sub,mul}()` results (`Option<i64>`-
        // typed) for the checked-arith rewiring pass
        // (`front::checked_arith`), which rewrites each into the native
        // `*_ovf` op + OverflowError edge.  Recognition is liberal about the
        // SHAPE — any `core::num::<Impl>::checked_*` call returning `Option`
        // — because the rewrite itself validates the surrounding
        // overflow-fallback match and declines (leaving the residual call) on
        // any other shape.  It is not liberal about the WIDTH: the operand
        // atoms are only in hand here (Charon renders every inherent integer
        // impl as `<Impl>`, and `tyref_to_value_type` colors every signed
        // width `Int`), and the emitted `*_ovf` tests the machine-word bound,
        // so a narrower operand would answer the wrong question.  A literal
        // operand (`needed.checked_add(63)`) has no Place type, so the
        // destination `Option<Self>` payload is the width; either operand
        // is only a fallback.  Same placement rationale as the unsigned
        // pass's signedness gate below.
        if let OpKind::Call { target, .. } = &op_kind
            && crate::front::checked_arith::is_checked_arith_target(
                &call_target_with_template_leaf(target),
            )
            && crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc)
            && {
                let dest_payload =
                    crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc);
                let dest_atom = dest_payload
                    .as_ref()
                    .and_then(|ty| self.tyref_literal_int_atom(ty));
                let peel0 = first_arg_ty
                    .as_ref()
                    .and_then(|ty| self.tyref_peel_ref_to_pointee(ty));
                let peel1 = second_arg_ty
                    .as_ref()
                    .and_then(|ty| self.tyref_peel_ref_to_pointee(ty));
                let op0 = first_arg_ty
                    .as_ref()
                    .and_then(|ty| self.tyref_literal_int_atom(ty))
                    .or_else(|| {
                        peel0
                            .as_ref()
                            .and_then(|ty| self.tyref_literal_int_atom(ty))
                    });
                let op1 = second_arg_ty
                    .as_ref()
                    .and_then(|ty| self.tyref_literal_int_atom(ty))
                    .or_else(|| {
                        peel1
                            .as_ref()
                            .and_then(|ty| self.tyref_literal_int_atom(ty))
                    });
                crate::front::checked_arith::signed_ovf_width_reaches(dest_atom, [op0, op1])
            }
        {
            let dest_payload =
                crate::front::result_exc::tyref_option_payload(dest_class_ty, self.llbc).or_else(
                    || crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc),
                );
            let option = self.resolve_checked_arith_option(
                dest_class_ty,
                dest_payload.as_ref(),
                [first_arg_ty.as_ref(), second_arg_ty.as_ref()],
            )?;
            self.checked_arith_call_results
                .push(crate::front::checked_arith::CheckedArithSite {
                    opt: result_var.clone(),
                    option,
                });
        }
        // Capture list-family `Vec::pop()` results (`Option<T>`-typed) for
        // the vec-pop rewiring pass (`front::vec_pop`), which rewrites each
        // into the raising `[__vec_pop]` marker + IndexError edge
        // (`rlist.py` `rtype_method_pop` / `ll_pop_default`). Recognition
        // is the same std-`Vec` owner `rust_vec_std_leaf` uses, plus the
        // one-word vs list-family split `rust_vec_std_call` /
        // `list_family_vec_call_is_lowered` already make: a one-word
        // `Vec<T>` (`tyref_rust_vec_item_kind` is `Some`) stays unrecorded
        // (`RustVecRepr` rejects pop). The rewrite itself validates the
        // surrounding Option diamond and declines on any other shape.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && rust_vec_std_leaf(&call_segments_with_template_leaf(segments)) == Some("pop")
            && args.len() == 1
            && crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc)
            && first_arg_ty.as_ref().is_some_and(|ty| {
                let peeled = self.tyref_peel_ref_to_pointee(ty);
                let vec_ty = peeled.as_ref().unwrap_or(ty);
                tyref_is_vec_value(vec_ty, self.llbc)
                    && tyref_rust_vec_item_kind(ty, self.llbc).is_none()
            })
        {
            self.vec_pop_call_results.push(result_var.clone());
        }
        // Capture `Option::ok_or_else(opt, closure)` as a possible immediate
        // continuation of signed checked arithmetic.  The post-pass still
        // validates the producer/consumer CFG adjacency; this site only keeps
        // the closure and Result type ownership that is unavailable after MIR
        // lowering.
        if let OpKind::Call { target, args, .. } = &op_kind
            && call_is_option_ok_or_else(target, args.len(), callee_name_path.as_deref())
            && let Some(closure_arg) = args.get(1).and_then(|arg| arg.as_variable()).cloned()
            && let Some(site) = self.recognize_checked_arith_ok_or_else_site(
                first_arg_ty.as_ref(),
                second_arg_ty.as_ref(),
                &call.dest.ty,
                &result_var,
                closure_arg,
            )?
        {
            self.checked_arith_ok_or_else_sites.push(site);
        }
        // Capture UNSIGNED `checked_{add,sub,mul}()` results (`Option<T>`)
        // for the native-overflow rewiring pass (`front::checked_arith_uint`).
        // Signed arithmetic of the bank's width stays on
        // `front::checked_arith` (→ `*_ovf` + OverflowError); unsigned has
        // no signed-overflow op, so it lowers to `uint_mul_high` /
        // `uint_lt` (bank) or `uint_gt(result, max)` (narrower than the JIT
        // int bank) + a virtualized `Option`.  A signed atom narrower than
        // the bank joins it with an `int_signext` test.  The
        // operand-signedness gate lives here because the operand types are
        // only in hand at the call site.
        //
        // Either operand answers for both: these are
        // `fn(self, rhs: Self) -> Option<Self>`, so the two are one type.  A
        // literal operand carries no `Place` to read a type from, which is
        // what `n.checked_sub(1)` spells, so demanding that both resolve would
        // leave the constant-operand form on the residual path for want of a
        // type the callee's signature already fixes.  Both-const
        // (`1usize.checked_add(2)`) has no operand Place at all; the
        // destination `Option<Self>` payload is then the width.
        if let OpKind::Call { target, .. } = &op_kind
            && let CallTarget::FunctionPath { segments, .. } = target
            && matches!(
                call_template_leaf(segments),
                Some("checked_add" | "checked_sub" | "checked_mul")
            )
            && crate::front::checked_arith::is_checked_arith_target(
                &call_target_with_template_leaf(target),
            )
            && crate::front::result_exc::tyref_is_option(dest_class_ty, self.llbc)
        {
            let dest_payload =
                crate::front::result_exc::tyref_option_payload(dest_class_ty, self.llbc).or_else(
                    || crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc),
                );
            let peel0 = first_arg_ty
                .as_ref()
                .and_then(|ty| self.tyref_peel_ref_to_pointee(ty));
            let peel1 = second_arg_ty
                .as_ref()
                .and_then(|ty| self.tyref_peel_ref_to_pointee(ty));
            // Each operand's own type, then its pointee.
            let operands = [
                [first_arg_ty.as_ref(), peel0.as_ref()],
                [second_arg_ty.as_ref(), peel1.as_ref()],
            ];
            let dest_uint = dest_payload
                .as_ref()
                .and_then(|ty| self.tyref_literal_uint_atom(ty));
            let uint_operands = operands.map(|tys| {
                tys.into_iter()
                    .flatten()
                    .find_map(|ty| self.tyref_literal_uint_atom(ty))
            });
            let dest_int = dest_payload
                .as_ref()
                .and_then(|ty| self.tyref_literal_int_atom(ty));
            let int_operands = operands.map(|tys| {
                tys.into_iter()
                    .flatten()
                    .find_map(|ty| self.tyref_literal_int_atom(ty))
            });
            let width =
                crate::front::checked_arith_uint::checked_uint_atom(dest_uint, uint_operands)
                    .map(|bits| (bits, false))
                    .or_else(|| {
                        crate::front::checked_arith_uint::checked_narrow_sint_atom(
                            dest_int,
                            int_operands,
                        )
                        .map(|bits| (bits, true))
                    });
            if let Some((bits, signed)) = width {
                if let Some(option) = self.resolve_checked_arith_option(
                    dest_class_ty,
                    dest_payload.as_ref(),
                    [first_arg_ty.as_ref(), second_arg_ty.as_ref()],
                )? {
                    self.checked_arith_uint_sites.push(
                        crate::front::checked_arith_uint::CheckedArithUintSite {
                            opt: result_var.clone(),
                            option,
                            bits,
                            signed,
                        },
                    );
                }
            }
        }
        // Word-sized `{u64,usize}::saturating_mul` and signed
        // `{i64,isize}::saturating_mul`.  Narrow unsigned saturating mul
        // is not a word high-word test (`u32::MAX * u32::MAX` fits in
        // u64), so the dest atom is required here.  Signed narrower than
        // the ovf bank stays residual, the same `is_ovf_width_int_atom`
        // gate as saturating add/sub.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && call_path_ends_with(segments, &["num", "<Impl>", "saturating_mul"])
            && (self
                .tyref_literal_uint_atom(&call.dest.ty)
                .is_some_and(crate::front::checked_arith_uint::is_word_sized_uint_atom)
                || self
                    .tyref_literal_int_atom(&call.dest.ty)
                    .is_some_and(crate::front::checked_arith::is_ovf_width_int_atom))
        {
            self.saturating_mul_sites.push(result_var.clone());
        }
        // Capture `Layout::from_size_align(size, align)` itself
        // (`Result<Layout, LayoutError>`) for the producer-side rewrite
        // (`front::from_size_align`).  Opaque core, no extracted body; the
        // rewrite is int arithmetic plus a virtualized Result, the same
        // shape `checked_arith_uint` uses for `checked_mul`.  RPython has
        // no Layout object (`lltype.malloc(..., flavor='raw')` /
        // `llmemory.raw_malloc(size)`).  Downstream `Result::ok` / `expect`
        // / `unwrap` consume that Result.  A miss leaves the residual Call
        // for the existing Skip fallback.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && crate::front::from_size_align::is_layout_from_size_align_target(target)
            && let Some(site) = self
                .recognize_from_size_align_call_site(dest_class_ty, &result_var)?
                .or(self.recognize_from_size_align_call_site(&call.dest.ty, &result_var)?)
        {
            self.from_size_align_call_sites.push(site);
        }
        // Capture `Layout::size` / `Layout::align` on a virtualized
        // `{size, align}` aggregate.  Both are opaque core accessors with
        // no extracted body; the rewrite is a `__pos_0` / `__pos_1`
        // FieldRead.  The receiver type must peel to the Layout ADT.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && let Some(field) = crate::front::from_size_align::layout_accessor_field(target)
            && let Some(site) =
                self.recognize_layout_accessor_site(field, first_arg_ty.as_ref(), &result_var)
        {
            self.layout_accessor_sites.push(site);
        }
        // Capture `Result::ok()` results whose payload is `Layout`
        // (`Option<Layout>`) for the `from_size_align` bound-check rewiring pass
        // (`front::from_size_align`).  The `.ok()` is the second residual of
        // `Layout::from_size_align(size, align).ok()`; the destination
        // `Option<Layout>` type resolves the `Option`/`Some`/`Layout` owners
        // here, and the post-pass validates the preceding `from_size_align`
        // residual + folded-const align before mutating.  A miss leaves both
        // residual calls for the existing Skip fallback.
        // Method-hint (`Result::ok`) and FunDecl (`result::<Impl>::ok`)
        // spellings both record: the rewriter already accepts both.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && crate::front::slice_get::is_result_ok_call_target(&call_target_with_template_leaf(
                target,
            ))
            && crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc)
            && let Some(site) =
                self.recognize_from_size_align_ok_site(&call.dest.ty, &result_var)?
        {
            self.from_size_align_sites.push(site);
        }
        // Capture `Result::expect(res, msg)` results whose payload is `Layout`
        // (the by-value `Layout`) for the `from_size_align` bound-check rewiring
        // pass (`front::from_size_align`).  The `.expect()` is the second
        // residual of `Layout::from_size_align(size, align).expect(msg)`; unlike
        // `.ok()`, the destination is `Layout` (not `Option<Layout>`), so the
        // receiver is `Result` (not `Option`) — distinguishing it from
        // `Option::expect`.  The post-pass validates the preceding
        // `from_size_align` residual before mutating; a miss leaves both
        // residual calls for the existing Skip fallback.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 2
            && crate::front::slice_get::is_result_expect_call_target(
                &call_target_with_template_leaf(target),
            )
            && let Some(site) =
                self.recognize_from_size_align_expect_site(&call.dest.ty, &result_var)
        {
            self.from_size_align_expect_sites.push(site);
        }
        // Capture `Try::branch(res)` sites where the receiver is a
        // non-carrier `Result`.  Option `?` is a regular call of the
        // extracted `core::option::<Impl>::branch` body; Result `?` stays
        // on `result_try_sites` / `result_exc`.
        if let OpKind::Call { target, args, .. } = &op_kind
            && args.len() == 1
            && call_target_leaf(target) == Some("branch")
            && let Some(site) =
                self.recognize_result_try_site(first_arg_ty.as_ref(), &result_var)?
        {
            self.result_try_sites.push(site);
        }
        // Capture `<[T]>::first(slice)` sites for the length-checked
        // `Option<&T>` diamond `front::slice_first` synthesizes.  `first` is a
        // foreign leaf (its `Self` is the primitive slice `[T]`, so `lower_call`
        // keeps the raw `FunctionPath` segments), residualized as an
        // unregistered callee the rtyper census Skips; a resolution miss leaves
        // the residual call.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1 + f1_recv_words
            && call_path_ends_with(segments, &["slice", "<Impl>", "first"])
            && let Some(mut site) = self.recognize_slice_first_site(&call.dest.ty, &result_var)?
        {
            self.annotate_slice_first_site(
                &mut site,
                &arg_locals,
                first_arg_ty.as_ref(),
                slice_first_element.clone(),
            );
            site.object_array_type_id = slice_object_array_type_id.clone();
            site.raw_item = f1_raw_item.clone();
            self.slice_first_sites.push(site);
        }
        // `<[T]>::last(slice)` is `first` with index `len-1` and the
        // same non-empty guard.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1 + f1_recv_words
            && call_path_ends_with(segments, &["slice", "<Impl>", "last"])
            && let Some(mut site) = self.recognize_slice_first_site(&call.dest.ty, &result_var)?
        {
            site.access = crate::front::slice_first::SliceAccess::Last;
            self.annotate_slice_first_site(
                &mut site,
                &arg_locals,
                first_arg_ty.as_ref(),
                slice_first_element.clone(),
            );
            site.object_array_type_id = slice_object_array_type_id.clone();
            site.raw_item = f1_raw_item.clone();
            self.slice_first_sites.push(site);
        }
        // `<[T]>::last_mut(slice)` is `last` for a GC-ref element: the
        // `ArrayRead` yields the pointer, and field writes go through it.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && call_path_ends_with(segments, &["slice", "<Impl>", "last_mut"])
            && let Some(mut site) = self.recognize_slice_first_site(&call.dest.ty, &result_var)?
        {
            site.access = crate::front::slice_first::SliceAccess::Last;
            self.annotate_slice_first_site(
                &mut site,
                &arg_locals,
                first_arg_ty.as_ref(),
                slice_first_element.clone(),
            );
            site.object_array_type_id = slice_object_array_type_id.clone();
            self.slice_first_sites.push(site);
        }
        // Capture `<[T]>::get(slice, i)` / `get_mut` sites for the
        // bounds-checked `Option<&T>` diamond `front::slice_get` synthesizes.
        // `get` is the general case of `first` — the same foreign leaf, the
        // same raw `FunctionPath` segments and the same unregistered-callee
        // census Skip — with the subscript in `args[1]`.  `get_mut` is the
        // same two-argument call; the rewriter already consumes that shape.
        // `recognize_slice_get_site` pins the scalar `SliceIndex` instantiation
        // off that operand's type, so a range instantiation (whose payload is
        // a sub-slice) and any other resolution miss both leave the residual
        // call.  `slice_get_element` is scalar / thin-pointer only: an
        // `AtomicU64` or `Option<Entry>` element never produces a proof, and
        // `get_mut` of a scalar is dropped because `ArrayRead` would copy it.
        // Packed Copy C-repr `T` (`CodeUnit`) is a separate proof: the
        // Some payload is the element ADDRESS, not a copied `T`.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2 + f1_recv_words
            && crate::front::slice_get::is_slice_get_segments(
                &call_segments_with_template_leaf(segments),
            )
            && slice_get_index_is_scalar
            // `first`/`last` carry the mark onto the site and answer a byte
            // view with `__strlen` plus `__string_byte_getitem`; the scalar
            // `get` rewriter has neither, so its diamond would read the string
            // object as a GC array.  Leave the residual call.
            && !self.slice_receiver_is_string_byte_view(&arg_locals, first_arg_ty.as_ref())
        {
            let proven = if let Some((item_ty, array_type_id)) = slice_get_element.clone() {
                Some((item_ty, array_type_id, false, 0usize))
            } else {
                slice_get_packed_size.and_then(|size| {
                    crate::front::slice_get::packed_copy_array_type_id(size)
                        .map(|array_type_id| (ValueType::Int, Some(array_type_id), true, size))
                })
            };
            if let Some((item_ty, array_type_id, payload_is_element_addr, element_byte_size)) =
                proven
                && let Some(mut site) = self.recognize_slice_get_site(
                    &call.dest.ty,
                    &result_var,
                    item_ty,
                    array_type_id,
                )?
            {
                // An item read of an address pair is `Ptr(ITEM)`; the integer
                // element address would join it as another type.
                if payload_is_element_addr && f1_recv_words == 1 {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: get of an address-pair slice of structs"
                    )));
                }
                site.object_array_type_id = slice_object_array_type_id.clone();
                site.raw_item = f1_raw_item.clone();
                if payload_is_element_addr {
                    site.payload_is_element_addr = true;
                    site.element_byte_size = element_byte_size;
                    site.payload_ty = ValueType::Int;
                    // A raw element address is not a CodeUnit instance.
                    site.payload_narrow_root = None;
                }
                self.slice_get_sites.push(site);
            }
        }
        // Capture `<[u8]>::is_ascii(slice)` and `str::is_ascii(s)` sites for the
        // `rutf8.check_ascii` rewrite (`first_non_ascii_char(s) < 0`).
        // `is_ascii` is a foreign leaf on the primitive `[u8]` (FunDecl
        // `core::slice::ascii::<Impl>::is_ascii`), residualized as an
        // unregistered callee the rtyper census Skips; a resolution miss
        // leaves the residual call.  The receiver's `as_bytes()` mark
        // picks the StringRepr helper vs the `[u8]` GcArray helper.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && (args.len() == 1 || args.len() == 2)
            && let on_str = crate::front::slice_ascii::is_str_is_ascii_segments(segments)
            && (on_str || crate::front::slice_ascii::is_slice_is_ascii_segments(segments))
        {
            let window = args.len() == 2;
            let string_byte_view = !window
                && (on_str
                    || self.slice_receiver_is_string_byte_view(&arg_locals, first_arg_ty.as_ref()));
            self.slice_is_ascii_sites
                .push(crate::front::slice_ascii::SliceIsAsciiSite {
                    result_var: result_var.clone(),
                    string_byte_view,
                    window,
                });
        }
        // `<[T]>::get(slice, start..)` returns an Option subslice.  Preserve
        // that Option shape with the same guarded diamond as scalar `get`, but
        // make the successful payload RPython's `getslice(start, None)`.  The
        // RangeFrom aggregate was captured at construction time; exact value
        // identity keeps this arm separate from arbitrary SliceIndex impls.
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && call_path_ends_with(segments, &["slice", "<Impl>", "get"])
            && !slice_get_index_is_scalar
            && let Some(range_site) = self
                .slice_index_rangefrom_sites
                .iter()
                .find(|range_site| range_site.range_result == args[1])
                .cloned()
            && let Some(mut site) = self.recognize_slice_first_site(&call.dest.ty, &result_var)?
        {
            site.access = crate::front::slice_first::SliceAccess::RangeFrom {
                range: range_site.range_result,
                start: range_site.start,
            };
            self.annotate_slice_first_site(
                &mut site,
                &arg_locals,
                first_arg_ty.as_ref(),
                slice_first_element.clone(),
            );
            site.object_array_type_id = slice_object_array_type_id.clone();
            self.slice_first_sites.push(site);
        }
        // Capture carrier `Result<T, PyError>::unwrap_or(res, default)` for
        // `front::result_exc` LastException fusion (`except OperationError`).
        // Also takes the static `result::Result::unwrap_or` FunctionPath
        // spelling (specialized leaf). Plain Option / Result stay residual
        // Method calls whose core bodies CHARON_CORE_INCLUDE translates.
        // A non-carrier miss leaves that call.
        if is_result_unwrap_or_call(&op_kind) {
            if let Some(site) = self.recognize_carrier_combinator_site(
                first_arg_ty.as_ref(),
                &result_var,
                crate::front::result_exc::CarrierCatchKind::JoinDefault,
            ) {
                self.carrier_combinator_sites.push(site);
            } else if let Some(site) = self.recognize_overflow_combinator_site(
                first_arg_ty.as_ref(),
                &result_var,
                crate::front::result_exc::CarrierCatchKind::JoinDefault,
            ) {
                self.rbigint_combinator_sites.push(site);
            }
        }
        // Capture carrier `Result<T, PyError>::unwrap(res)` for
        // `front::result_exc` LastException fusion. Plain Option / Result
        // unwrap are regular calls of the extracted core bodies. A
        // non-carrier miss leaves that call.
        if let OpKind::Call {
            target: CallTarget::Method { name, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 1
            && name == "unwrap"
            && let Some(site) = self.recognize_carrier_combinator_site(
                first_arg_ty.as_ref(),
                &result_var,
                crate::front::result_exc::CarrierCatchKind::RaiseImplicit,
            )
        {
            self.carrier_combinator_sites.push(site);
        }
        // Carrier `Result::expect(res, msg)` (`interp_deque.py`
        // `W_Deque.trimleft` / `popleft`; the `msg` operand is dropped).
        // Option / plain Result expect are regular calls of the extracted
        // core bodies.
        if let OpKind::Call {
            target: CallTarget::Method { name, .. },
            args,
            ..
        } = &op_kind
            && args.len() == 2
            && name == "expect"
            && let Some(site) = self.recognize_carrier_combinator_site(
                first_arg_ty.as_ref(),
                &result_var,
                crate::front::result_exc::CarrierCatchKind::RaiseImplicit,
            )
        {
            self.carrier_combinator_sites.push(site);
        }
        // Carrier map_err: dest is Result of the exception carrier. The
        // post-pass runs after result_exc hung LastException so the Err
        // arm can call the mapper and raise. A plain Result dest stays a
        // regular call of the extracted core body.

        let map_err_path = match &op_kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                args,
                ..
            } if args.len() == 2 && name == "map_err" => callee_name_path.clone(),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if args.len() == 2 && call_template_leaf(segments) == Some("map_err") => {
                Some(segments.join("::"))
            }
            _ => None,
        };
        if map_err_path
            .as_deref()
            .is_some_and(is_core_result_map_err_path)
            && crate::front::result_exc::tyref_is_result_of_carrier(
                &call.dest.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            )
            && let Some(site) = self.recognize_result_map_err_site(
                first_arg_ty.as_ref(),
                second_arg_ty.as_ref(),
                second_arg_fn_item.as_deref(),
                &call.dest.ty,
                &result_var,
            )?
        {
            self.result_map_err_sites.push(site);
        }
        // Discriminant-switch combinators whose opaque core body is an
        // if/else on the receiver tag (plus `call_once` of a closure
        // argument when there is one). Option `unwrap_or_else`/`or_else`/
        // `is_some_and`/`map_or` stay extracted core bodies
        // (`CHARON_CORE_INCLUDE`); `map`/`and_then` rewrite at the caller
        // like Result (`if x is not None: f(x)`).
        let combinator = match &op_kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                args,
                ..
            } => DiscCombinator::from_method(name, args.len(), callee_name_path.as_deref())
                .map(|kind| (kind, args.as_slice())),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } => call_template_leaf(segments).and_then(|leaf| {
                let path = segments.join("::");
                DiscCombinator::from_method(leaf, args.len(), Some(path.as_str()))
                    .or_else(|| {
                        callee_name_path
                            .as_deref()
                            .and_then(|p| DiscCombinator::from_method(leaf, args.len(), Some(p)))
                    })
                    .map(|kind| (kind, args.as_slice()))
            }),
            _ => None,
        };
        if let Some((kind, args)) = combinator
            && let Some(mut site) = self.recognize_disc_combinator_site(
                kind,
                args,
                first_arg_ty.as_ref(),
                second_arg_ty.as_ref(),
                second_arg_fn_decl,
                second_arg_fn_item.as_deref(),
                &call.dest.ty,
                &result_var,
            )?
        {
            site.gc_mut_ref_root = first_arg_ty.as_ref().and_then(|ty| {
                // `rtuple.py` `TupleRepr.newtuple`: each combinator invokes
                // its callback with the payload of the arm that owns it —
                // `ResultUnwrapOrElse` / `ResultOrElse` pass `Err(E)`, not
                // `Ok(T)`.
                let payload = match kind {
                    DiscCombinator::OptionFilter
                    | DiscCombinator::OptionMap
                    | DiscCombinator::OptionAndThen => {
                        crate::front::result_exc::tyref_option_payload(ty, self.llbc)?
                    }
                    DiscCombinator::ResultMap | DiscCombinator::ResultAndThen => {
                        crate::front::result_exc::tyref_result_ok(ty, self.llbc)?
                    }
                    DiscCombinator::ResultUnwrapOrElse | DiscCombinator::ResultOrElse => {
                        crate::front::result_exc::tyref_result_err(ty, self.llbc)?
                    }
                    DiscCombinator::OptionOkOr
                    | DiscCombinator::OptionOkOrElse
                    | DiscCombinator::ResultOk
                    | DiscCombinator::ResultErr
                    | DiscCombinator::ResultIsOk
                    | DiscCombinator::ResultIsErr => return None,
                };
                tyref_gc_mut_ref_cell_root(
                    &payload,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
            });
            self.disc_combinator_sites.push(site);
        }
        let op_kind =
            self.rewrite_equal_layout_result_branch(op_kind, first_arg_ty.as_ref(), &call.dest.ty)?;
        let mut op_kind =
            self.stamp_result_branch_payloads(op_kind, first_arg_ty.as_ref(), &call.dest.ty)?;
        if from_bytes_identity && !resolved_call_args.is_empty() {
            // `rstr.STR` stores the UTF-8/WTF-8 bytes in the string itself
            // (`rutf8` reads that same buffer), so a Wtf8 view of those
            // bytes is the string. Bind dest to the argument with no op
            // after Result-scope / combinator capture so a following `?`
            // still sees an immediate `Result::branch` consumer.
            // A W3 window copies (`rffi.py` `charpsize2str`).
            let src = resolved_call_args[0].clone();
            if first_arg_is_string_byte_view || self.var_is_str_repr(&src) {
                self.alias_dest_to_arg0(dest_local, src, true);
                stamp_as_rstr_str(&resolved_call_args[0]);
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
            let window_len = from_bytes_window_len
                .clone()
                .or_else(|| self.window_len_companion(&src));
            if from_bytes_one_word && window_len.is_none() {
                self.alias_dest_to_arg0(dest_local, src, true);
                stamp_as_rstr_str(&resolved_call_args[0]);
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
            if let Some(len) = window_len {
                let header = self.emit_charpsize2str(mir_bb, src, len);
                self.bind_str_view_local(dest_local, header);
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
        }
        // `lower_std_primitive_op` rewrites an identity wrapper
        // (`Box::as_ref` / `as_mut`, `Cell::get`, scalar `clone`) to
        // `same_as` only when the banks agree. Bind the destination
        // local to that operand. A separate `same_as` variable hides
        // the producer from `retarget_vec_operand`.
        if let OpKind::UnaryOp { op, operand, .. } = &op_kind
            && op == "same_as"
        {
            self.local_var[dest_local] = Some(LocalValue::One(operand.clone()));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        // Copy the borrowed GC reference into the cell before the call.
        // The copy-out below rebinds the local before the successor edge.
        let mut gc_mut_ref_copies = self.install_gc_mut_ref_call(
            mir_bb,
            &mut op_kind,
            &gc_mut_ref_sig,
            &arg_locals,
            &arg_operands,
            &resolved_call_args,
            !spec_bindings.is_all_one(),
        )?;
        gc_mut_ref_copies.extend(self.install_gc_mut_ref_fn_family_args_call(
            mir_bb,
            &call.func,
            &mut op_kind,
            &arg_operands,
            &resolved_call_args,
        )?);
        // Skip arg 1 when address.rs rebuilds that Args tuple, including a
        // closure-body DirectCall (`FunctionReprBase.call`) that keeps it.
        let passes_fn_family_args_tuple =
            self.call_passes_fn_family_args_tuple(&call.func, &arg_operands);
        for (i, op) in arg_operands.iter().enumerate() {
            if passes_fn_family_args_tuple && i == 1 {
                continue;
            }
            if !self.operand_or_borrow_tuple_cell_fields(op).is_empty() {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: passing a tuple with GC MutRef cell fields to a non-Fn-family call at arg {i} is unsupported"
                )));
            }
        }
        if self.in_framestate
            || tyref_is_tuple(&call.dest.ty, self.llbc)
            || tyref_ref_to_tuple(&call.dest.ty, self.llbc)
        {
            self.record_tuple_local_cell_provenance(
                mir_bb,
                dest_local,
                TupleCellProvenance::empty(),
            )?;
        }
        let raw_scalar_reloads = self.install_raw_scalar_address_call(
            mir_bb,
            &mut op_kind,
            &raw_scalar_spills,
            &arg_locals,
            &arg_operands,
            &resolved_call_args,
            &call.dest.ty,
        )?;
        stamp_by_value_object_vec_call_dest(
            &result_var,
            dest_class_ty,
            &call.dest.ty,
            &result_ty_for_vec_stamp,
            self.llbc,
            self.struct_fields,
            &self.struct_layouts,
        );
        // `hint` is `same_as` of its value (`jtransform.py`
        // `rewrite_op_hint`). `Function.getcode` is
        // `promote(self.code as usize) as PyObject`: the promote
        // result is a fresh variable, so the int→ptr fold has to see
        // the pointer the word came from. Record it here so
        // [`Self::address_cast_pointer`] does not walk the graph.
        if let OpKind::Hint { value, .. } = &op_kind {
            if let Some(orig) = self
                .cast_ptr_to_int_src
                .get(value)
                .cloned()
                .or_else(|| self.address_cast_origin_by_id(value.id()))
            {
                self.cast_ptr_to_int_src.insert(result_var.clone(), orig);
            }
            if let Some(orig) = self.raw_address_uint_src.get(value).cloned() {
                self.raw_address_uint_src.insert(result_var.clone(), orig);
            }
        }
        let dest_is_cell = self.is_cell_local(dest_local);
        if dest_is_cell {
            // This path stores the call result itself.
            self.assigned_cell = None;
        }
        // Look-inside dest is `binding(getreturnvar())` (`recursivecall`)
        // for every BindingKey, all-One included. A declared return with
        // no reference or pointer is `One` by type (`SomeInteger` is
        // never `SomeInteriorPtr`); FieldInterior args still lower the
        // BindingKey copy for the parent ABI. A generic FunDecl's
        // BindingKey copy is the spec body (`specialize_argtype` plus
        // `spec_leaf`); lowering the unsubstituted template here makes
        // `stamp_declared` see a harvest leaf and a parentptrtype formal
        // against the spec header (`getcalldescr`). No graph uses the
        // residual dest path (`dest_scalar_kind`).
        let dest_from_return =
            if matches!(&op_kind, OpKind::Call { .. } | OpKind::IndirectCall { .. }) {
                if !spec_bindings.is_all_one() {
                    match &mut op_kind {
                        OpKind::Call { args, target, .. } => {
                            self.rewrite_look_inside_binding_args(
                                mir_bb,
                                args,
                                &arg_locals,
                                &spliced_arg_positions,
                            )?;
                            crate::front::repr_binding::apply_binding_key_to_call_target(
                                target,
                                &spec_bindings,
                            );
                        }
                        OpKind::IndirectCall { args, .. } => {
                            self.rewrite_look_inside_binding_args(
                                mir_bb,
                                args,
                                &arg_locals,
                                &spliced_arg_positions,
                            )?;
                        }
                        _ => {}
                    }
                }
                if let Some(return_binding) = &callee_return_binding {
                    Some(self.dest_from_return_binding(result_var.clone(), return_binding)?)
                } else {
                    None
                }
            } else {
                None
            };
        // FieldInterior dest is parentptrtype (`InteriorPtrRepr`
        // `lowleveltype`). `getcalldescr` kind `'r'` on both sides.
        if let Some(LocalValue::FieldInterior(_, repr)) = &dest_from_return {
            if let OpKind::Call { result_ty, .. } = &mut op_kind {
                *result_ty = ValueType::Ref(Some(repr.dict_key.owner_fallback.clone()));
            }
            crate::model::FunctionGraph::set_concretetype_of_inline(
                &result_var,
                crate::model::ConcreteType::GcRef,
            );
        }
        // ScalarAddress dest is the address word (`PtrRepr.lowleveltype`).
        // Same function the Input rewrite uses, so header and Call dest
        // cannot disagree.
        let dest_is_scalar_address =
            matches!(dest_from_return, Some(LocalValue::ScalarAddress(_, _)))
                || dest_scalar_kind.is_some();
        if dest_is_scalar_address {
            if let OpKind::Call { result_ty, .. } = &mut op_kind {
                let class_root = {
                    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
                    result_var
                        .concretetype()
                        .filter(|ct| ct == &*CCHARP)
                        .map(|_| "CCHARP".to_string())
                };
                let (ty, _) = crate::front::repr_binding::scalar_address_word_type(
                    result_ty.clone(),
                    class_root,
                );
                *result_ty = ty;
            }
            crate::front::repr_binding::stamp_scalar_address_word(&result_var);
        }
        if !dest_is_cell {
            if let Some(dest) = dest_from_return {
                self.local_var[dest_local] = Some(dest);
            } else {
                // Remaining-pointer dest is the `direct_call` result
                // (`rpbc.py` `FunctionsPBCRepr` / `rtyper.py` `convertvar`).
                // InteriorPtrRepr rides the result Variable; do not alias
                // dest to an argument's FieldInterior.
                self.local_var[dest_local] = Some(match (slice_next, dest_scalar_kind) {
                    (Some(LocalValue::SliceIter { items, .. }), _) => LocalValue::SliceIter {
                        items,
                        index: result_var.clone(),
                    },
                    (_, Some(kind)) => LocalValue::ScalarAddress(result_var.clone(), kind),
                    _ => LocalValue::One(result_var.clone()),
                });
            }
            if tyref_is_u8_list(&call.dest.ty, self.llbc)
                && matches!(
                    self.local_var.get(dest_local),
                    Some(Some(LocalValue::One(_)))
                )
            {
                self.bind_list_view_local(dest_local, result_var.clone());
            }
        }
        // A callee whose dest is a W3 window or fat dyn uses the two-word
        // return ABI (`ret_len_slot_local` / `SLICE_LEN_SLOT_NEW`; slice
        // `TAKE` or fat-dyn `DYN_META_SLOT_TAKE`; `rtuple.py` `TupleRepr`;
        // `rclass.py` `ClassRepr.getvtable`). A W2 list dest (`&mut [u8]`)
        // keeps the residual result word; the FunDecl output of Opaque
        // `from_raw_parts_mut` still spells `&mut [T]` and is not this
        // ABI. Identity wrappers returned above, so a W1 source whose
        // output type is also `&[u8]` does not leave a dead slot. A
        // STR-view range index stays two arguments so
        // `front::slice_index` can rewrite it to `__getslice_*`
        // (`rewire_one_slice_index_site` requires `args.len() == 2`).
        let range_index_consumer = matches!(
            &op_kind,
            OpKind::Call { args, .. }
                if args.len() == 2
                    && (self
                        .slice_index_rangefrom_sites
                        .iter()
                        .any(|site| site.range_result == args[1])
                        || self
                            .slice_index_rangeto_sites
                            .iter()
                            .any(|site| site.range_result == args[1])
                        || self
                            .slice_index_range_sites
                            .iter()
                            .any(|site| site.range_result == args[1]))
        );
        if range_index_consumer
            && !first_arg_is_string_byte_view
            && resolved_call_args.len() >= 2
            && !self.var_is_str_repr(&resolved_call_args[0])
        {
            let ptr = resolved_call_args[0].clone();
            if let Some(len) = window_recv_len
                .clone()
                .or_else(|| self.window_len_companion(&ptr))
            {
                let arg_is_range_full = second_arg_ty
                    .as_ref()
                    .is_some_and(|ty| tyref_to_ast_string(ty, self.llbc) == "RangeFull");
                let owner = self.owner_for_window_source(&ptr);
                let (ptr, len) = self.window_subslice(
                    mir_bb,
                    ptr,
                    len,
                    &resolved_call_args[1],
                    arg_is_range_full,
                    true,
                )?;
                let ptr = if tyref_is_u8_window(&call.dest.ty, self.llbc) {
                    self.ensure_window_ccharp(mir_bb, ptr)
                } else {
                    ptr
                };
                if self.len_shadow.get(dest_local).copied().flatten().is_some()
                    && tyref_is_u8_window(&call.dest.ty, self.llbc)
                {
                    self.bind_pair_local(mir_bb, dest_local, ptr, len, owner, None);
                } else {
                    self.local_var[dest_local] = Some(LocalValue::One(ptr));
                }
                let target_bb = self.block_id[target];
                let link_args = self.edge_args(mir_bb, target)?;
                self.graph.set_goto(bb_id, target_bb, link_args);
                return Ok(());
            }
        }
        let window_ret_slot = if let Some(fd) = ret_len_callee
            && !first_arg_is_string_byte_view
            && !range_index_consumer
        {
            if let OpKind::Call { args, .. } = &mut op_kind {
                let slot = self.emit_return_len_slot(mir_bb, fd);
                args.push(crate::model::LinkArg::from(slot.clone()));
                Some(slot)
            } else {
                None
            }
        } else {
            None
        };
        // Dual-gate Skip wipes the ARRAY stamp on the result Variable.
        // `do_fixed_newlist` then recovers from the Call's `result_ty`
        // naming TypedItemsBlock (`newlist_typed_items_block_from_call`).
        // `result_narrow_root` already recovered that pointee for the
        // concretetype stamp above.
        if let OpKind::Call { result_ty, .. } = &mut op_kind
            && matches!(result_ty, ValueType::Ref(None))
            && let Some(root) = result_narrow_root.as_ref()
            && crate::front::mir::type_spelling_is_typed_items_block(root)
        {
            *result_ty = ValueType::Ref(Some(root.clone()));
        }
        self.refuse_unsupported_mut_integer_newtype_word_call(
            mir_bb,
            &call_arg_tys,
            &look_inside_fds,
            inout_hasher_index,
        )?;
        let inout_hasher = if let Some(i) = inout_hasher_index {
            match &mut op_kind {
                OpKind::Call {
                    args, result_ty, ..
                } => {
                    *result_ty = ValueType::Int;
                    args.get(i)
                        .and_then(crate::model::LinkArg::as_variable)
                        .cloned()
                }
                OpKind::IndirectCall {
                    args, result_ty, ..
                } => {
                    *result_ty = ValueType::Int;
                    args.get(i).cloned()
                }
                _ => None,
            }
        } else {
            None
        };
        // Later rewrites may change `op_kind.result_ty` after the
        // Variable was allocated. Stamp from the emitted op so a
        // successor Discriminant reads `getkind(var.concretetype)`
        // (`rtyper.py` `setconcretetype`). The in-out hasher word is
        // Int (`rint.py` `IntegerRepr`) while the unit dest stays `()`.
        // `set_concretetype_of_inline` preserves a richer header when
        // `getkind` already matches; a collapsed `Signed` rewrite is
        // replaced from `FUNC.RESULT` again.
        let emit_stamp = concretetype_for_op_kind(&op_kind, &self.raw_alloc_flavor_structs);
        crate::model::FunctionGraph::set_concretetype_of_inline(&result_var, emit_stamp);
        stamp_int_result(&result_var, &op_kind);
        self.note_rust_heap_string_attr_call(
            &op_kind,
            &resolved_call_args,
            &call_arg_tys,
            &call_formals,
            result_var.id(),
        );
        if let Some(len) = f1_option_len
            && let OpKind::Call { args, .. } = &mut op_kind
        {
            args.push(crate::model::LinkArg::Value(len));
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result_var.clone()),
            kind: op_kind,
        });
        self.emit_converted_window_owner_keepalives(mir_bb, converted_window_owners);
        if dest_is_cell {
            self.emit_cell_store(mir_bb, dest_local, result_var.clone())?;
        }
        if !dest_is_cell && let Some(slot) = window_ret_slot {
            let len = self.emit_path_call(
                mir_bb,
                pair_out_slot_take_path(&call.dest.ty, self.llbc),
                vec![slot],
                pair_len_input_value_type(&call.dest.ty, self.llbc),
            );
            if let Some(last) = self.result_exc_call_results.last_mut()
                && last.result == result_var
            {
                last.ok_len = Some(len.clone());
            }
            self.string_byte_view_locals
                .retain(|&local| local != dest_local);
            if callee_output_is_fat_dyn {
                if self.len_shadow.get(dest_local).copied().flatten().is_some() {
                    self.bind_fat_dyn_pair(dest_local, result_var.clone(), len);
                } else {
                    self.local_var[dest_local] = Some(LocalValue::One(result_var.clone()));
                }
            } else if callee_output_is_f1_pair {
                if self.len_shadow.get(dest_local).copied().flatten().is_some() {
                    self.bind_pair_local(mir_bb, dest_local, result_var.clone(), len, None, None);
                } else {
                    self.local_var[dest_local] = Some(LocalValue::One(result_var.clone()));
                }
            } else {
                let ptr = self.ensure_window_ccharp(mir_bb, result_var.clone());
                if self.len_shadow.get(dest_local).copied().flatten().is_some() {
                    self.bind_pair_local(mir_bb, dest_local, ptr, len, None, None);
                } else {
                    self.local_var[dest_local] = Some(LocalValue::One(ptr));
                }
            }
        }
        if self.len_shadow.get(dest_local).copied().flatten().is_some()
            && (tyref_is_u8_window(&call.dest.ty, self.llbc)
                || tyref_is_mut_u8_slice(&call.dest.ty, self.llbc))
            && let Some(var) = self
                .local_var
                .get(dest_local)
                .and_then(|slot| slot.as_ref())
                .and_then(|value| value.one().ok())
        {
            // `from_raw_parts{,_mut}` already takes `(ptr, len)`. Treating
            // its dest as a list owner would emit
            // `nonmoving_raw_ptr_for_resizable_list` of a CCHARP window
            // (`rffi.ptradd` / `rgc.ll_arraycopy` / `rlist.py`
            // `ll_listsetslice`). A pair is never returned.
            let from_raw_parts = callee_name_path.as_deref().is_some_and(|path| {
                path == "core::slice::raw::from_raw_parts"
                    || path == "core::slice::raw::from_raw_parts_mut"
            });
            if !from_raw_parts {
                let src_ty = if tyref_is_mut_u8_slice(&call.dest.ty, self.llbc) {
                    Some(&call.dest.ty)
                } else {
                    first_arg_ty.as_ref()
                };
                self.convert_one_word_owner_to_window_dest(mir_bb, dest_local, var, src_ty)?;
            }
        }
        self.copy_out_gc_mut_ref(mir_bb, &gc_mut_ref_copies)?;
        // Reload before `edge_args` so the successor sees the word the
        // callee wrote through the raw out-parameter. The trailing
        // copy-out / free is a `finally` bundle: `split_ops_after_raising`
        // clones it onto every LastException successor (`rdtoa.strtod`,
        // `FinallyBlock.handle`).
        self.reload_raw_scalar_addresses(mir_bb, &raw_scalar_reloads)?;
        // Narrow a call result whose declared pointee differs from the
        // target class (`recast_result_root`), and `null_mut` / `null`
        // of a named pointee (`lltype.nullptr(T)`). Identity at jitcode
        // (`__cast_instance_intrinsic` → cast_pointer → `same_as`) when
        // the roots already match on an interned producer, so the Call dest
        // is the value — except residual `*mut ModuleDictStrategy` and residual
        // `Vec<T>` list dests, which still intern, and `null_mut` / `null` of
        // a named pointee (`lltype.nullptr(T)`).
        //
        // The narrowed Variable keeps the Call dest's `concretetype`
        // (`Variable.copy`, `flowspace/model.py`): `do_fixed_newlist`
        // reads `op.result.concretetype.TO` and
        // `do_fixed_list_ll_arraycopy` reads the dest ARRAY, and without
        // it the residual `OS_ARRAYCOPY` lands on
        // `WriteAnalyzer.top_result` (`EF_RANDOM_EFFECTS`).
        if !dest_is_cell && let Some(root) = recast_result_root {
            let root = if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
                "GCREF".to_string()
            } else {
                root
            };
            let narrowed = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            copy_concretetype(&result_var, &narrowed);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(narrowed.clone()),
                kind: crate::model::cast_instance_call(root, result_var.clone()),
            });
            self.local_var[dest_local] = Some(LocalValue::One(narrowed));
        }
        // `from_raw_parts{,_mut}` of a pointer slice returns the data
        // address. `getkind` of that raw word is `int`, while every
        // `&[PyObjectRef]` / `&mut [PyObjectRef]` parameter stays `ref`.
        // Put the address back on the ref bank before the slice is passed.
        if callee_name_path.as_deref().is_some_and(|path| {
            path == "core::slice::raw::from_raw_parts"
                || path == "core::slice::raw::from_raw_parts_mut"
        }) && borrow_pointee_is_ptr_slice(&call.dest.ty, self.llbc, self.gc_struct_ids)
        {
            let source = match &self.local_var[dest_local] {
                Some(LocalValue::One(v) | LocalValue::Impossible(v)) => v.clone(),
                _ => result_var.clone(),
            };
            let casted = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(casted.clone()),
                kind: cast_int_to_ptr_call(source),
            });
            self.local_var[dest_local] = Some(LocalValue::One(casted));
        }

        // Close the block: forward to the success target. The call's
        // `on_unwind` successor is a Rust panic-cleanup path (destructor
        // drop-glue terminating in UnwindResume / Abort) with no Python
        // meaning — a Python exception raised by the callee rides the
        // SUCCESS edge as a `Result::Err` value, matched downstream as
        // ordinary control flow, not this unwind edge. The residual-call
        // `guard_no_exception` is re-derived op-locally from the callee
        // graph (`codewriter/call.rs` `_canraise`), so dropping the
        // front-graph unwind edge keeps the can-raise signal. A real
        // try/except handler would need a `LastException` edge here; the
        // interpreter expresses exceptions as `Result`, so none arises.
        if let Some(reroot) = self.owner_root_reroot.take() {
            // The producer value is bound to the destination; `new` reads it
            // there and rebinds the destination to the handle.
            return self.lower_call(mir_bb, reroot, target, on_unwind);
        }
        if let Some(i) = inout_hasher_index {
            if let Some(hasher) = inout_hasher {
                self.rebind_locals_holding(&hasher, result_var.clone());
            }
            self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
            // rustc may pass a reborrow; dest may be the unit return
            // place. Rebind the local whose borrow was passed, following
            // copies / reborrows to that root (`PtrRepr.rtype_setattr`).
            let root = arg_operands
                .get(i)
                .and_then(|op| self.mut_integer_newtype_operand_root_local(op))
                .or_else(|| arg_locals.get(i).copied().flatten());
            if let Some(local) = root {
                self.refuse_mut_integer_newtype_copy_back_to_non_inout_formal(mir_bb, local)?;
                self.rebind_mut_integer_newtype_local(local, result_var.clone());
            }
        }
        let _ = on_unwind;
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// Lower a field op of `template`. A `Deref` root swaps `local_var[L]`
    /// to the parent captured at the borrow; a pinned root needs no
    /// parent (`rptr.py InteriorPtrRepr`). Each `DynIndex` operand is
    /// rewritten to `Copy` of the index slot captured at that position
    /// (`rptr.py rtype_getitem`). Restores the swapped root, including
    /// on error.
    fn fold_atomic_field_on_captured_parent<T>(
        &mut self,
        template: Place,
        parent: Option<Variable>,
        recv: Option<usize>,
        f: impl FnOnce(&mut Self, Place) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        let slots = recv
            .and_then(|local| self.atomic_shadow.get(local))
            .map(|shadow| shadow.indexes.clone())
            .unwrap_or_default();
        let concrete = rewrite_interior_index_slots(template, &slots);
        let swap = if let Some(root) = interior_deref_root_local(&concrete) {
            let Some(parent) = parent else {
                return Err(LowerError::Unsupported(
                    "atomic field place parent was not captured; requires address-preserving ordered lowering"
                        .to_string(),
                ));
            };
            if root >= self.local_var.len() {
                return Err(LowerError::Unsupported(
                    "atomic field place local is out of range".to_string(),
                ));
            }
            let prev = self.local_var[root].clone();
            self.local_var[root] = Some(LocalValue::One(parent));
            Some((root, prev))
        } else {
            None
        };
        let result = f(self, concrete);
        if let Some((root, prev)) = swap {
            self.local_var[root] = prev;
        }
        result
    }

    /// Preceding `FieldRead` whose result is `addr` of a field place, not
    /// the field's value. `Cell::get` / `Cell::set` of a struct field rewrite
    /// to that field on the owner (`jtransform.py` `rewrite_op_getfield` /
    /// `rewrite_op_setfield`). The borrow can sit in a predecessor block
    /// of the `set` terminator, so the SSA def is the whole graph.
    pub(in crate::front::mir) fn address_field_read_of(
        &self,
        bb_id: crate::model::BlockId,
        addr: &Variable,
    ) -> Option<OpKind> {
        let matches = |op: &SpaceOperation| -> Option<OpKind> {
            let OpKind::FieldRead { field, .. } = &op.kind else {
                return None;
            };
            if op.result.as_ref() == Some(addr)
                && field.taken_by_address
                && field.vec_part.is_none()
                && !field.inline_vec
            {
                Some(op.kind.clone())
            } else {
                None
            }
        };
        if let Some(kind) = self
            .graph
            .block(bb_id)
            .operations
            .iter()
            .rev()
            .find_map(matches)
        {
            return Some(kind);
        }
        self.graph
            .blocks
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != bb_id.0)
            .find_map(|(_, block)| block.operations.iter().rev().find_map(matches))
    }

    pub(in crate::front::mir) fn set_spec(
        &mut self,
        spec: &'a std::cell::RefCell<crate::front::clause_spec::SpecQueue>,
    ) {
        self.spec = Some(spec);
    }

    pub(in crate::front::mir) fn set_gc_root_effects(
        &mut self,
        cache: &'a gc_root_registration::EffectMemo,
    ) {
        self.gc_root_effects = Some(cache);
    }

    pub(in crate::front::mir) fn set_string_return_classes(
        &mut self,
        classes: &'a StringReturnClasses,
    ) {
        self.string_return_classes = Some(classes);
    }

    pub(in crate::front::mir) fn set_defining_crate_body_cache(
        &mut self,
        cache: &'a std::cell::RefCell<Vec<u8>>,
    ) {
        self.defining_crate_body_cache = Some(cache);
    }

    pub(in crate::front::mir) fn set_spec_body(&mut self) {
        self.spec_body = true;
    }

    pub(in crate::front::mir) fn set_cross_crate(
        &mut self,
        cross: &'a dyn crate::front::clause_spec::CrossCrateLookup,
    ) {
        self.cross_crate = Some(cross);
    }

    /// BindingKey of the graph this call names (`find_all_graphs` /
    /// `callparse`). Look-inside or an Opaque import whose defining
    /// crate has the body (`bookkeeper.py` `getdesc`) selects
    /// `call_bindings` when `recursivecall` returned a binding. Failed
    /// analysis and residual stay all-One: no address word, no postfix.
    fn binding_graph_key_of_call(
        &self,
        func: &CallFunc,
        look_inside_fds: &[&FunDecl],
        callee_return_binding: Option<&crate::model::GraphReturnBinding>,
        call_bindings: &crate::front::repr_binding::BindingKey,
    ) -> crate::front::repr_binding::BindingKey {
        if callee_return_binding.is_none() || call_bindings.is_all_one() {
            return crate::front::repr_binding::BindingKey::all_one();
        }
        if !look_inside_fds.is_empty() || self.call_names_defining_crate_body(func) {
            return call_bindings.clone();
        }
        crate::front::repr_binding::BindingKey::all_one()
    }

    /// Opaque import whose defining crate carries the unstructured body
    /// (`unique_local_unstructured` / `FunctionDesc.cachedgraph`).
    /// `find_all_graphs` / `JitPolicy.look_inside_graph` refuse the same
    /// residual families `enqueue_spec` does, so BindingKey args, dest
    /// and the Call postfix stay residual (`FunctionReprBase.call`).
    fn call_names_defining_crate_body(&self, func: &CallFunc) -> bool {
        let Some(cross) = self.cross_crate else {
            return false;
        };
        let CallFunc::Regular(RegularCall {
            kind: CallKind::Fun(FunId::Regular { id }),
            ..
        }) = func
        else {
            return false;
        };
        let idx = *id as usize;
        if let Some(cache) = self.defining_crate_body_cache
            && let Some(&cached) = cache.borrow().get(idx)
            && cached != 0
        {
            return cached == 2;
        }
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let defining = if self.spec_graph_refused(fd) {
            false
        } else {
            let path = fd.item_meta.name_path_str();
            let mut found = false;
            cross.with_crates(&mut |crates| {
                found = self.unique_defining_spec_fun(crates, path).is_ok();
            });
            found
        };
        if let Some(cache) = self.defining_crate_body_cache {
            let mut c = cache.borrow_mut();
            if idx >= c.len() {
                c.resize(idx + 1, 0);
            }
            c[idx] = if defining { 2 } else { 1 };
        }
        defining
    }

    /// Defining-crate FunDecl `unique_local_unstructured` names when
    /// `dont_look_inside_residual_on` does not refuse it. `find_all_graphs` /
    /// `JitPolicy.look_inside_graph` share this with `enqueue_spec`
    /// (`FunctionReprBase.call`).
    fn unique_defining_spec_fun<'c>(
        &self,
        crates: &[crate::front::clause_spec::CrateView<'c>],
        path: &str,
    ) -> Result<(usize, &'c FunDecl), &'static str> {
        let Some((def_idx, def_fd)) =
            crate::front::clause_spec::unique_local_unstructured(crates, path)
        else {
            return Err("no-defining-fun");
        };
        // Blanket `Into` and host builtin were decided on the caller's Opaque
        // decl (`spec_graph_refused`); `dont_look_inside` membership is the
        // defining crate's harvest (`JitPolicy.look_inside_graph` reads it
        // off the defining funcobj).
        if self.dont_look_inside_residual_on(
            crates[def_idx].llbc,
            def_fd,
            crates[def_idx].dont_look_inside,
        ) {
            return Err("spec-graph-refused");
        }
        Ok((def_idx, def_fd))
    }

    /// FunDecls this call looks inside (`find_all_graphs`). Empty is
    /// residual: no body in this artefact, or a family that mixes residual
    /// candidates (`FunctionsPBCRepr.call`). Direct `Fun` and resolved
    /// `Trait` are one candidate; `CallKind::Ptr` is not a lowerable graph
    /// yet.
    fn look_inside_call_fun_decls(
        &self,
        func: &CallFunc,
        first_arg_ty: Option<&TyRef>,
    ) -> Vec<&'a FunDecl> {
        let ids: Vec<u64> = match func {
            CallFunc::Regular(RegularCall {
                kind: CallKind::Fun(FunId::Regular { id }),
                ..
            }) => vec![*id],
            CallFunc::Regular(RegularCall {
                kind: CallKind::Trait(v),
                ..
            }) => {
                if let Some((fn_id, _)) =
                    crate::front::clause_spec::trait_impl_method(v, None, self.llbc)
                {
                    vec![fn_id]
                } else if let Some((fn_id, _, _)) =
                    trait_method_on_known_receiver(first_arg_ty, v, self.llbc)
                {
                    vec![fn_id]
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        let mut fds = Vec::new();
        for id in ids {
            let Some(fd) = self.llbc.fn_by_id(id) else {
                return Vec::new();
            };
            // `ensure_cached_graph` lowers this artefact's own body; an import of another
            // crate's graph takes the cross-crate BindingKey call instead.
            if !fd.has_unstructured_body()
                || fun_decl_is_residual(self.llbc, fd, self.dont_look_inside, self.struct_fields)
            {
                return Vec::new();
            }
            fds.push(fd);
        }
        fds
    }

    /// `SomePtr.union` of the family's `binding(getreturnvar())`.
    /// Disagreeing Reprs are `Unsupported`.
    fn union_look_inside_return_bindings(
        &self,
        fds: &[&FunDecl],
        bindings: &crate::front::repr_binding::BindingKey,
        generics: Option<&serde_json::Value>,
    ) -> Result<Option<crate::model::GraphReturnBinding>, LowerError> {
        let mut acc = crate::model::GraphReturnBinding::Impossible;
        let mut member_impossible = false;
        for fd in fds {
            let Some(binding) = self.ensure_cached_graph(fd, bindings, generics)? else {
                return Ok(None);
            };
            if binding.is_impossible() {
                member_impossible = true;
            }
            acc = acc.union(binding).map_err(|_| {
                LowerError::Unsupported(
                    "look-inside family return bindings disagree (SomePtr.union)".to_string(),
                )
            })?;
        }
        // `unionof(s_ImpossibleValue, s)`; the join is reflowed when the member finishes.
        if member_impossible && !acc.is_one() && !acc.is_impossible() {
            self.note_impossible_union();
        }
        Ok(Some(acc))
    }

    /// `RPythonAnnotator.recursivecall` of the defining crate's graph
    /// (`FunctionReprBase.call` / `getrresult`). Opaque import: the body
    /// is `unique_local_unstructured` on that crate's
    /// `FunctionDesc.cachedgraph`. Failed analysis is residual (`None`).
    /// Remapping that result into the caller (`remap_return_binding_to_llbc`)
    /// is part of the same decision: a remap error is `LowerError`
    /// (`FunctionReprBase.call` / `RPythonAnnotator.processblock`).
    fn defining_crate_return_binding(
        &self,
        func: &CallFunc,
        call_bindings: &crate::front::repr_binding::BindingKey,
        generics: Option<&serde_json::Value>,
    ) -> Result<Option<crate::model::GraphReturnBinding>, LowerError> {
        let Some(cross) = self.cross_crate else {
            return Ok(None);
        };
        let CallFunc::Regular(RegularCall {
            kind: CallKind::Fun(FunId::Regular { id }),
            ..
        }) = func
        else {
            return Ok(None);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(None);
        };
        let path = fd.item_meta.name_path();
        let caller = crate::front::repr_binding::BindingCacheKey {
            fn_id: self.fn_id,
            leaf: self.cache_leaf.clone(),
            bindings: self.input_bindings.clone(),
        };
        let mut result: Result<Option<crate::model::GraphReturnBinding>, LowerError> = Ok(None);
        cross.with_crates(&mut |crates| {
            let Some((def_idx, def_fd)) =
                crate::front::clause_spec::unique_local_unstructured(crates, &path)
            else {
                return;
            };
            let def_llbc = crates[def_idx].llbc;
            let empty = serde_json::json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            });
            let g = generics.unwrap_or(&empty);
            let Some(trait_refs) =
                crate::front::clause_spec::concrete_trait_refs_or_empty(g, self.llbc)
            else {
                return;
            };
            let Some((types, const_generics)) =
                crate::front::clause_spec::concrete_type_args(g, self.llbc)
            else {
                return;
            };
            let Ok((trait_refs, types, const_generics)) =
                crate::front::clause_spec::remap_generics_to_llbc(
                    self.llbc,
                    def_llbc,
                    crates,
                    &trait_refs,
                    &types,
                    &const_generics,
                )
            else {
                return;
            };
            let Ok(remapped_bindings) = crate::front::clause_spec::remap_binding_key_to_llbc(
                self.llbc,
                def_llbc,
                crates,
                call_bindings,
            ) else {
                return;
            };
            let mut generics = serde_json::Map::new();
            generics.insert("types".into(), serde_json::Value::Array(types));
            generics.insert(
                "const_generics".into(),
                serde_json::Value::Array(const_generics),
            );
            generics.insert("trait_refs".into(), serde_json::Value::Array(trait_refs));
            let remapped_generics = serde_json::Value::Object(generics);
            let (key, spec) = crate::front::clause_spec::binding_cache_identity(
                def_fd,
                def_llbc,
                remapped_bindings,
                Some(&remapped_generics),
            );
            let notify = crates
                .iter()
                .find(|view| std::ptr::eq(view.llbc, self.llbc))
                .map(|view| {
                    if view.id == crates[def_idx].id {
                        crate::front::repr_binding::NotifySite::Local(caller.clone())
                    } else {
                        crate::front::repr_binding::NotifySite::Foreign {
                            crate_id: view.id,
                            key: caller.clone(),
                        }
                    }
                });
            let mut cache = crates[def_idx].binding_graphs.borrow_mut();
            if cache.get(&key).is_some_and(|entry| entry.failed) {
                if let Some(site) = notify {
                    cache.register_notify(&key, site);
                }
                result = Ok(None);
                return;
            }
            if cache.get(&key).is_none() {
                cache.insert_in_progress(key.clone(), spec);
                cache.enqueue_pending(key.clone());
            }
            if let Some(site) = notify {
                cache.register_notify(&key, site);
            }
            let return_binding = cache
                .get(&key)
                .map(|entry| entry.return_binding.clone())
                .unwrap_or(crate::model::GraphReturnBinding::Impossible);
            result = match crate::front::clause_spec::remap_return_binding_to_llbc(
                def_llbc,
                self.llbc,
                crates,
                return_binding,
            ) {
                Ok(binding) => Ok(Some(binding)),
                Err(e) => Err(LowerError::Unsupported(format!("{path}: {e}"))),
            };
        });
        result
    }

    pub(in crate::front::mir) fn set_spec_instantiation(
        &mut self,
        types: &'a [serde_json::Value],
        const_generics: &'a [serde_json::Value],
    ) {
        self.spec_types = types;
        self.spec_const_generics = const_generics;
    }
    /// Specialized path for a direct call whose type args are concrete,
    /// or whose `generics.trait_refs` name impls. The bare path is
    /// unchanged when the callee is not generic or the call still
    /// carries a `Clause` / `TypeVar`.
    pub(in crate::front::mir) fn specialized_fun_segments(
        &self,
        fd: &FunDecl,
        reg: &RegularCall,
        bindings: &crate::front::repr_binding::BindingKey,
    ) -> Option<Vec<String>> {
        self.enqueue_spec(fd, &reg.generics, bindings.clone())
    }

    /// Residual call path for a generic `dont_look_inside` helper.
    ///
    /// `enqueue_spec` refuses that body so the call is not named
    /// `leaf__spec_<hash>`. `annlowlevel.specialize` / `getfunctionptr`
    /// give each specialized graph its own address; name the residual
    /// `leaf__inst_<types>` from the call site's type arguments, and
    /// enqueue the `SpecRequest` `declare_spec` stamps from
    /// `substituted_signature` (inputs and output). A remap of those
    /// arguments into the defining crate that cannot be established is
    /// `LowerError` (`FunctionReprBase.call` /
    /// `MixLevelHelperAnnotator.finish_annotate`).
    pub(in crate::front::mir) fn residual_generic_fun_segments(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
    ) -> Result<Option<Vec<String>>, LowerError> {
        if !crate::front::clause_spec::decl_is_generic(fd) {
            return Ok(None);
        }
        // A HOST_ENV ExtRegistry object is one builtin. Naming each
        // instantiation `leaf__inst_<types>` crate-strips to a prefix
        // `HOST_ENV.import_module` does not carry (`["jit", leaf]`), so
        // Layer-3b misses and Layer-1 / leaf-match walk the unique
        // template. Keep the unspecialized path (`enqueue_spec` already
        // refuses a host builtin).
        if self.callee_is_host_builtin(fd) || fun_decl_is_host_env_jit(fd) {
            return Ok(None);
        }
        // Opaque import: `JitPolicy.look_inside_graph` reads
        // `_jit_look_inside_` off the defining funcobj. The caller's
        // harvest does not carry that marker.
        if !crate::front::clause_spec::decl_has_unstructured_body(fd)
            && let Some(cross) = self.cross_crate
        {
            let path = fd.item_meta.name_path();
            let mut residual_free = false;
            cross.with_crates(&mut |crates| {
                let Some((def_idx, def_fd)) =
                    crate::front::clause_spec::unique_local_unstructured(crates, &path)
                else {
                    return;
                };
                residual_free = self.dont_look_inside_residual_on(
                    crates[def_idx].llbc,
                    def_fd,
                    crates[def_idx].dont_look_inside,
                ) && impl_method_owner_for_fundecl(crates[def_idx].llbc, def_fd)
                    .is_none();
            });
            if !residual_free {
                return Ok(None);
            }
        } else {
            if !fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside) {
                return Ok(None);
            }
            // Impl methods go through `enqueue_spec` (`cachedgraph`). A free
            // function is the residual whose address `jit_fnaddr` publishes
            // per instantiation.
            if impl_method_owner_for_fundecl(self.llbc, fd).is_some() {
                return Ok(None);
            }
        }
        let Some(names) = crate::front::clause_spec::residual_inst_type_names(generics, self.llbc)
        else {
            return Ok(None);
        };
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let leaf = fd
            .item_meta
            .name_path_str()
            .rsplit("::")
            .next()
            .unwrap_or("fn");
        let leaf = format!(
            "{leaf}{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&name_refs)
        );
        self.enqueue_residual_inst(fd, generics, leaf.clone())?;
        // `FunctionDesc.cachedgraph` / `getfunctionptr(graph)`: one
        // specialized graph, named by the FunDecl identity walk
        // (`SemanticFunctionHeader.call_segments`).
        Ok(Some(identity_segments(self.llbc, fd, &leaf)))
    }

    /// `FunctionDesc.cachedgraph` for a residual `leaf__inst_*` copy.
    /// `LowLevelAnnotatorPolicy.lowlevelspecialize` / `specialize_argtype`
    /// key one graph per tuple of argument annotations; `FunctionReprBase.call`
    /// builds the call from that same specialized graph. Every instantiation
    /// whose `concrete_type_args` succeeds therefore enqueues a `SpecRequest`.
    /// There is no output-type veto and no representation whitelist:
    /// `declare_spec` stamps the substituted signature, so an unrooted
    /// `ref` output and a function-pointer (`"fn:..."`) output each get
    /// their own graph when the inputs differ. A local unstructured
    /// FunDecl enqueues on `self.spec`; an Opaque import enqueues on the
    /// defining crate's `CrateView.spec` (`bookkeeper.py` `getdesc` /
    /// `annlowlevel.specialize`). Remapping the caller's generics into
    /// the defining crate is the same decision as `FunctionReprBase.call`
    /// / `MixLevelHelperAnnotator.finish_annotate`: a substitution that
    /// cannot be established is a lowering error, not a template stub.
    fn enqueue_residual_inst(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
        leaf: String,
    ) -> Result<(), LowerError> {
        let Some((types, const_generics)) =
            crate::front::clause_spec::concrete_type_args(generics, self.llbc)
        else {
            return Ok(());
        };
        let trait_refs =
            crate::front::clause_spec::concrete_trait_refs_or_empty(generics, self.llbc)
                .unwrap_or_default();
        if crate::front::clause_spec::decl_has_unstructured_body(fd) {
            let Some(spec) = self.spec else {
                return Ok(());
            };
            spec.borrow_mut()
                .enqueue(crate::front::clause_spec::SpecRequest {
                    fn_id: fd.def_id,
                    leaf,
                    trait_refs,
                    types,
                    const_generics,
                    bindings: crate::front::repr_binding::BindingKey::all_one(),
                });
            return Ok(());
        }
        let Some(cross) = self.cross_crate else {
            return Ok(());
        };
        let path = fd.item_meta.name_path();
        let mut result = Ok(());
        cross.with_crates(&mut |crates| {
            let Some((def_idx, def_fd)) =
                crate::front::clause_spec::unique_local_unstructured(crates, &path)
            else {
                return;
            };
            let remapped = crate::front::clause_spec::remap_generics_to_llbc(
                self.llbc,
                crates[def_idx].llbc,
                crates,
                &trait_refs,
                &types,
                &const_generics,
            );
            let (trait_refs, types, const_generics) = match remapped {
                Ok(args) => args,
                Err(e) => {
                    result = Err(LowerError::Unsupported(format!("{path}: {e}")));
                    return;
                }
            };
            crates[def_idx]
                .spec
                .borrow_mut()
                .enqueue(crate::front::clause_spec::SpecRequest {
                    fn_id: def_fd.def_id,
                    leaf: leaf.clone(),
                    trait_refs,
                    types,
                    const_generics,
                    bindings: crate::front::repr_binding::BindingKey::all_one(),
                });
        });
        result
    }

    /// Impl method named by a `TraitImpl` trait ref, specialized when that
    /// impl's own clauses are concrete. A method the impl does not override
    /// uses the trait's provided default, specialized at that `Self`
    /// (`trait_impl_method`). A `Clause` ref returns `None` so
    /// the call keeps the trait-declaration path, unless the receiver
    /// type is a known ADT ([`trait_method_on_known_receiver`]).
    ///
    /// `description.py` `ClassDesc.lookup` / `MethodDesc`: rustc has
    /// already selected the impl, so the call is that impl's graph.
    /// A provided default is still that class's method
    /// (`specialize_argtype`): `trait_impl_method` supplies Self and
    /// the TraitSelf clause so `substituted_unstructured` rewrites
    /// `self.method()` to the impl override. Specialization identity is
    /// those args merged with the call's method generics
    /// (`specialize.py default_specialize` / `FunctionDesc.cachedgraph` /
    /// `recursivecall`): a resolved impl method or inherited default with
    /// concrete type arguments is its own graph, including from a non-spec
    /// caller, so `opcode_build_list::<H>` inside
    /// `OpcodeStepExecutor::build_list` sees a concrete `H`, and the same
    /// `SpecRequest` / `spec_leaf` names the graph return inference
    /// analyzed and the emitted target (`rpbc.py` call family).
    pub(in crate::front::mir) fn specialized_trait_target(
        &self,
        payload: &serde_json::Value,
        method_generics: &serde_json::Value,
        bindings: &crate::front::repr_binding::BindingKey,
    ) -> Option<(Vec<String>, Option<(String, String, Option<String>)>)> {
        let (fn_id, impl_generics) = crate::front::clause_spec::trait_impl_method(
            payload,
            Some(method_generics),
            self.llbc,
        )?;
        let fd = self.llbc.fn_by_id(fn_id)?;
        // TraitDefault already splices call generics
        // (`provided_trait_default_generics` / `import_from_mixin`).
        // Other impl methods merge them here (`FunctionDesc.cachedgraph`).
        let generics = if fd.is_trait_default() {
            impl_generics
        } else {
            merge_impl_and_method_generics(&impl_generics, method_generics)
        };
        // Blanket `Into` is `U::from(self)` (`blanket_into_devirt`).
        // Naming that graph residualizes the unspecialized Into path;
        // Identity / Target run at `lower_call` / `call_target_segments`.
        // Blanket `TryInto` is `U::try_from(self)` the same way.
        if fun_decl_is_convert_into_impl(self.llbc, fd)
            || fun_decl_is_blanket_try_into(self.llbc, fd)
        {
            return None;
        }
        // No unstructured body here. `enqueue_spec` names
        // `FunctionDesc.cachedgraph`: the identity body of the reflexive
        // `impl<T> From<T> for T` (`description.py` `getuniquegraph`), or
        // the defining crate's copy of an Opaque import when that crate
        // is loaded. Any other selected `From` impl names its registered
        // path, not the generic trait residual `["From", "from"]`. A
        // zero-arg opaque impl method names the path
        // `collect_foreign_opaque_method_externals` registers
        // (`Default::default` on an opaque `Self`).
        if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
            if let Some(segments) = self.enqueue_spec(fd, &generics, bindings.clone()) {
                return Some((segments, None));
            }
            if fun_decl_is_convert_from_impl(self.llbc, fd) {
                let path = fd.item_meta.name_path();
                let leaf = path.rsplit("::").next().unwrap_or("fn");
                return Some((spec_segments(self.llbc, fd, leaf), None));
            }
            // The override a provided method reaches through `self` when the
            // impl is in a crate that depends on this one
            // (`apply_published_trait_impls`). That crate registers its body
            // under this path.
            if fd.published_impl_method {
                let leaf = crate::front::clause_spec::harvest_leaf(fd);
                return Some((spec_segments(self.llbc, fd, &leaf), None));
            }
            return self.opaque_nullary_impl_target(fd);
        }
        if let Some(segments) = self.enqueue_spec(fd, &generics, bindings.clone()) {
            return Some((segments, None));
        }
        let path = fd.item_meta.name_path();
        let leaf = path.rsplit("::").next().unwrap_or("fn");
        Some((spec_segments(self.llbc, fd, leaf), None))
    }

    /// Impl path of a zero-arg method whose declaration has no body.
    ///
    /// The call still has to name the path
    /// `collect_foreign_opaque_method_externals` registers, or a
    /// specialized caller keeps the unregistered trait path. A method
    /// with a receiver is left on that trait path: retargeting it would
    /// resolve graphs the prepass does not annotate. Primitive Self
    /// (no TypeDecl) is still this path: `opaque_nullary_impl_segments`
    /// names the impl identity `spec_segments` already uses.
    pub(in crate::front::mir) fn opaque_nullary_impl_target(
        &self,
        fd: &FunDecl,
    ) -> Option<(Vec<String>, Option<(String, String, Option<String>)>)> {
        let segments = opaque_nullary_impl_segments(self.llbc, fd, self.struct_fields)?;
        Some((segments, None))
    }

    /// Residual families `enqueue_spec` refuses before
    /// `enqueue_cross_crate_spec`. `find_all_graphs` /
    /// `JitPolicy.look_inside_graph`: a `dont_look_inside` function has
    /// no graph; `FunctionReprBase.call` keeps residual argument and
    /// result Reprs.
    fn spec_graph_refused(&self, fd: &FunDecl) -> bool {
        // Blanket `Into` is `U::from(self)` (`blanket_into_devirt`).
        // Copying that body residualizes `["From", "from"]`; the
        // selected From impl is the graph (`description.py`
        // `ClassDesc.lookup`). Blanket `TryInto` is the same forward
        // to the selected `TryFrom::try_from`.
        fun_decl_is_convert_into_impl(self.llbc, fd)
            || fun_decl_is_blanket_try_into(self.llbc, fd)
            // A builtin is not a `FunctionDesc` (`BUILTIN_ANALYZERS`); it gets no specialized graph.
            || self.callee_is_host_builtin(fd)
            || self.dont_look_inside_residual_on(self.llbc, fd, self.dont_look_inside)
    }

    fn dont_look_inside_residual_on(
        &self,
        llbc: &Llbc,
        fd: &FunDecl,
        dont_look_inside: &std::collections::HashSet<String>,
    ) -> bool {
        // A free-function `dont_look_inside` helper is a residual call
        // (`residual_generic_fun_segments` / the monomorph's funcptr).
        // An impl method has no HELPER_FNADDRS row (`HelperFnAddrSkip::Generic`
        // and the impl-path split), so `FunctionDesc.cachedgraph` is its
        // specialized graph.
        fun_decl_is_dont_look_inside(llbc, fd, dont_look_inside)
            && (impl_method_owner_for_fundecl(llbc, fd).is_none()
                || fun_decl_is_translator_residual(llbc, fd))
    }

    /// Depth-0 `TypeVar`s in a nested call's `generics` are this
    /// `cachedgraph` copy's type arguments. Substitute them before
    /// `concrete_type_args` / `call_site_generic_rust_args` so a call
    /// `popvalues::<H>` inside `opcode_build_list::<PyFrame>` carries `PyFrame`.
    pub(in crate::front::mir) fn instantiate_call_generics(
        &self,
        generics: &serde_json::Value,
    ) -> serde_json::Value {
        let mut g = generics.clone();
        if self.spec_body && !(self.spec_types.is_empty() && self.spec_const_generics.is_empty()) {
            crate::front::clause_spec::substitute_type_vars(
                &mut g,
                self.llbc,
                self.spec_types,
                self.spec_const_generics,
            );
        }
        g
    }

    pub(in crate::front::mir) fn attach_call_generics(
        &self,
        target: CallTarget,
        fd: &FunDecl,
        generics: &serde_json::Value,
        fallback_arg_ty: Option<&TyRef>,
    ) -> CallTarget {
        let generics = self.instantiate_call_generics(generics);
        let target = attach_call_generic_instance(target, fd, &generics, self.llbc);
        if !target.generic_rust_args().is_empty() {
            return target;
        }
        match self.generic_args_from_arg_ty(fd, fallback_arg_ty) {
            Some(args) => target.with_generic_rust_args(args),
            None => target,
        }
    }

    /// When the call's `generics.types` are still TypeVars, the first
    /// argument's (peeled) type is the instantiation of a single type
    /// parameter (`popvalues::<H>(&mut H, ...)`).
    pub(in crate::front::mir) fn generic_args_from_arg_ty(
        &self,
        fd: &FunDecl,
        ty: Option<&TyRef>,
    ) -> Option<Vec<String>> {
        if !fd.generics.as_ref()?.has_types {
            return None;
        }
        let ty = ty?;
        let peeled = self
            .tyref_peel_ref_to_pointee(ty)
            .unwrap_or_else(|| ty.clone());
        let value = tyref_to_spec_json(&peeled);
        let name = crate::front::clause_spec::spec_type_name(&value, self.llbc, 0, false);
        if name.is_empty() || name.starts_with('?') || name.starts_with('v') {
            return None;
        }
        Some(vec![name])
    }

    pub(in crate::front::mir) fn enqueue_spec(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
        bindings: crate::front::repr_binding::BindingKey,
    ) -> Option<Vec<String>> {
        let spec = self.spec?;
        // `specialize_argtype`: a non-all-One BindingKey is its own
        // `FunctionDesc.cachedgraph` even when the FunDecl is not generic,
        // ScalarAddress-only included. A generic keeps the type-key spec
        // (`spec_leaf`) and the BindingKey; `spec_header_graph` applies
        // the parentptrtype formals (`callparse.getrinputs`).
        // A numeric `From` is not generic either, but its Opaque body is one
        // `declare_spec` builds.
        let int_from = fun_decl_is_widening_int_from(self.llbc, fd);
        if !crate::front::clause_spec::decl_is_generic(fd) && bindings.is_all_one() && !int_from {
            return None;
        }
        let generics_owned = self.instantiate_call_generics(generics);
        let generics = &generics_owned;
        if self.spec_graph_refused(fd) {
            return None;
        }
        // Only a body this LLBC extracted can be copied here. An Opaque
        // import is the same function object in the defining crate
        // (`bookkeeper.py` `getdesc`); enqueue on that crate's queue.
        // Three synthetic bodies are the exception and `declare_spec`
        // builds them (`FunctionDesc.getuniquegraph`):
        //   * the reflexive `impl<T> From<T> for T`
        //   * a numeric `From` between register integers
        //   * `ToString::to_string` whose substituted receiver is
        //     string-family (`unaryop.py` `SomeObject.str`,
        //     `rmodel.py` `Repr.rtype_str`,
        //     `rstr.py` `AbstractStringRepr.ll_str`)
        let path = fd.item_meta.name_path();
        if !crate::front::clause_spec::decl_has_unstructured_body(fd)
            && !fun_decl_is_reflexive_from(self.llbc, fd)
            && !int_from
            && !fun_decl_to_string_is_string_str(self.llbc, fd, generics)
        {
            return self.enqueue_cross_crate_spec(fd, generics, &path, bindings);
        }
        // `FunctionDesc.cachedgraph`: each concrete instantiation is
        // its own graph, including a look-inside generic whose body
        // names no `Clause`. The inner residual then sees the type
        // arguments. A leftover `Clause` ref (`T: ?Sized` MetaSized /
        // Pointee) does not refuse once the type arguments are
        // concrete: `residual_generic_fun_segments` already uses
        // `unwrap_or_default`, and `substitute_clauses` no-ops when
        // the replacement is missing. `loop_unrolling_heuristic` is
        // that shape (`rlib/jit.py` `specialize.call_location`).
        let mut generics_norm = generics.clone();
        crate::front::clause_spec::normalize_trait_impl_projections(&mut generics_norm, self.llbc);
        let (types, const_generics) =
            crate::front::clause_spec::concrete_type_args(&generics_norm, self.llbc)?;
        let trait_refs =
            crate::front::clause_spec::concrete_trait_refs_or_empty(&generics_norm, self.llbc)
                .unwrap_or_default();
        // `FunctionDesc.cachedgraph` / `FunctionReprBase.call`: the leaf
        // `binding_cache_identity` puts on the BindingCacheKey is the
        // graph this call names.
        // `binding_cache_identity` keys a function that is not generic by its
        // FunDecl and leaves the leaf empty; the impls of a numeric `From`
        // share the leaf `from`, so theirs names the impl (`spec_fn_name`).
        let leaf = if int_from {
            crate::front::clause_spec::spec_leaf(
                &crate::front::clause_spec::harvest_leaf(fd),
                fd.def_id,
                &generics_norm,
                self.llbc,
            )
        } else {
            crate::front::clause_spec::binding_cache_identity(
                fd,
                self.llbc,
                bindings.clone(),
                Some(&generics_norm),
            )
            .0
            .leaf
        };
        spec.borrow_mut()
            .enqueue(crate::front::clause_spec::SpecRequest {
                fn_id: fd.def_id,
                leaf: leaf.clone(),
                trait_refs,
                types,
                const_generics,
                bindings,
            });
        Some(spec_segments(self.llbc, fd, &leaf))
    }

    /// `FunctionDesc.cachedgraph(key)` for an Opaque import: the body
    /// lives on the defining crate, so the spec is declared there under
    /// the leaf `binding_cache_identity` names from that crate's remapped
    /// generics and remapped BindingKey (`FunctionReprBase.call`).
    fn enqueue_cross_crate_spec(
        &self,
        _fd: &FunDecl,
        generics: &serde_json::Value,
        path: &str,
        bindings: crate::front::repr_binding::BindingKey,
    ) -> Option<Vec<String>> {
        let cross = self.cross_crate?;
        // A leftover `Clause` ref (`T: ?Sized` MetaSized / Pointee) does
        // not refuse once the type arguments are concrete: the
        // unstructured path (`enqueue_spec`) already uses
        // `unwrap_or_default`, and `substitute_clauses` no-ops when the
        // replacement is missing. `loop_unrolling_heuristic` is that
        // shape (`rlib/jit.py` `specialize.call_location`).
        let mut generics_norm = generics.clone();
        crate::front::clause_spec::normalize_trait_impl_projections(&mut generics_norm, self.llbc);
        let (types, const_generics) =
            crate::front::clause_spec::concrete_type_args(&generics_norm, self.llbc)?;
        let trait_refs =
            crate::front::clause_spec::concrete_trait_refs_or_empty(&generics_norm, self.llbc)
                .unwrap_or_default();
        let mut result = None;
        let mut decline: Option<&'static str> = None;
        cross.with_crates(&mut |crates| {
            let (def_idx, def_fd) = match self.unique_defining_spec_fun(crates, path) {
                Ok(found) => found,
                Err(reason) => {
                    decline = Some(reason);
                    return;
                }
            };
            let def_llbc = crates[def_idx].llbc;
            let remapped = crate::front::clause_spec::remap_generics_to_llbc(
                self.llbc,
                def_llbc,
                crates,
                &trait_refs,
                &types,
                &const_generics,
            );
            let (trait_refs, types, const_generics) = match remapped {
                Ok(args) => args,
                Err(reason) => {
                    decline = Some(reason);
                    return;
                }
            };
            let remapped_bindings = match crate::front::clause_spec::remap_binding_key_to_llbc(
                self.llbc, def_llbc, crates, &bindings,
            ) {
                Ok(key) => key,
                Err(reason) => {
                    decline = Some(reason);
                    return;
                }
            };
            let mut generics = serde_json::Map::new();
            generics.insert("types".into(), serde_json::Value::Array(types.clone()));
            generics.insert(
                "const_generics".into(),
                serde_json::Value::Array(const_generics.clone()),
            );
            generics.insert(
                "trait_refs".into(),
                serde_json::Value::Array(trait_refs.clone()),
            );
            let remapped_generics = serde_json::Value::Object(generics);
            let leaf = crate::front::clause_spec::binding_cache_identity(
                def_fd,
                def_llbc,
                remapped_bindings.clone(),
                Some(&remapped_generics),
            )
            .0
            .leaf;
            // Un-postfixed leaf, same as same-crate `enqueue_spec`.
            // `apply_binding_key_to_call_target` names the BindingKey
            // graph (`FunctionDesc.specialize` / `cachedgraph`).
            let segments = spec_segments(def_llbc, def_fd, &leaf);
            crates[def_idx]
                .spec
                .borrow_mut()
                .enqueue(crate::front::clause_spec::SpecRequest {
                    fn_id: def_fd.def_id,
                    leaf,
                    trait_refs,
                    types,
                    const_generics,
                    bindings: remapped_bindings,
                });
            result = Some(segments);
        });
        if result.is_none() {
            crate::decline::record_named(
                crate::decline::gate::CROSS_CRATE_SPEC,
                decline.unwrap_or("no-defining-fun"),
                path,
            );
        }
        result
    }

    /// `HOST_ENV` resolves the bare call segments, or the crate-qualified
    /// dotted path (`name_path` with `::` rewritten to `.`).
    ///
    /// `rlib/jit.py` oopspec / hint / marker FunDecls (`isconstant`,
    /// `isvirtual`, `we_are_jitted`, …) are the same builtin: `spec_segments`
    /// crate-strips a two-segment `jit::leaf` harvest to a bare leaf that
    /// `host_env_callable` does not carry. `fun_decl_is_host_env_jit` keys
    /// the FunDecl `name_path` so `spec_graph_refused` / `enqueue_spec`
    /// refuse those bodies (`jtransform.py` `rewrite_op_direct_call` names
    /// them before `guess_call_kind` mints a residual).
    pub(in crate::front::mir) fn callee_is_host_builtin(&self, fd: &FunDecl) -> bool {
        let (segments, _) = self.unspecialized_fun_segments(fd);
        crate::flowspace::model::host_env_callable(&segments).is_some()
            || fun_decl_name_path_is_host_env(fd)
            || fun_decl_is_host_env_jit(fd)
    }

    /// Segments and method hint `call_target_segments` emits for a direct
    /// call once specialization and blanket `Into` devirtualization decline.
    pub(in crate::front::mir) fn unspecialized_fun_segments(
        &self,
        fd: &FunDecl,
    ) -> (Vec<String>, Option<(String, String, Option<String>)>) {
        let method_hint = self.impl_method_owner(fd);
        // A `#[dont_look_inside]` inherent method is a residual call, not a
        // trace target. Routing it as `CallTarget::Method` surfaces
        // `getattr(recv, method)` on a classed receiver whose classdict
        // carries no method source, which blocks at annotate
        // (`complete_pending_blocks failed: Blocked block`). Decline the
        // Method hint for such a callee so it routes as a `FunctionPath`.
        let method_hint = if method_hint.is_some()
            && fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside)
        {
            None
        } else {
            method_hint
        };
        // Declined-Method impl-owned callees still name the FunDecl
        // Charon recorded. `spec_segments` is that harvest/registry key
        // (inherent `for_impl_method`, trait-impl identity path, inherent
        // Self identity) so std matchers keep `[.., "<Impl>", leaf]` only
        // on the `name_path` branch below. A primitive-Self trait impl
        // whose `name_path` another impl shares takes the same identity
        // (`primitive_trait_impl_callee_identity`).
        let segments: Vec<String> = if method_hint.is_none() {
            if let Some((_, leaf)) = impl_method_owner_for_fundecl(self.llbc, fd) {
                spec_segments(self.llbc, fd, &leaf)
            } else {
                let leaf = fd
                    .item_meta
                    .name_path_str()
                    .rsplit("::")
                    .next()
                    .unwrap_or("fn")
                    .to_string();
                if inherent_impl_callee_identity(self.llbc, fd, &leaf).is_some()
                    || primitive_trait_impl_callee_identity(self.llbc, fd, &leaf).is_some()
                {
                    spec_segments(self.llbc, fd, &leaf)
                } else {
                    fd.item_meta
                        .name_path()
                        .split("::")
                        .map(|s| s.to_string())
                        .collect()
                }
            }
        } else {
            fd.item_meta
                .name_path_str()
                .split("::")
                .map(|s| s.to_string())
                .collect()
        };
        (segments, method_hint)
    }

    /// Resolve a Charon `CallKind` to a flattened path segment list the
    /// codewriter consumes as `CallTarget::FunctionPath`, plus an
    /// optional `(owner_root_leaf, method_leaf, trait_impl_identity)`
    /// triple for impl methods, plus the `[Owner, leaf]` registration
    /// spelling when the callee is an inherent-impl *associated function*
    /// (no receiver). `trait_impl_identity` is `render_trait_impl` of the
    /// FunDecl's trait-impl id (`None` for an inherent method).
    ///
    /// The method hint is `Some` when the FunDecl's raw name segments
    /// encode an `Impl` block immediately before the leaf `Ident` —
    /// the standard Charon shape for inherent / trait-impl methods
    /// (e.g. `pyre_interpreter::pyframe::<Impl>::locals_w_mut`).  The
    /// caller uses the hint to pick `CallTarget::Method` over
    /// `CallTarget::FunctionPath` so the annotator can prepend a
    /// classdef-bound `SomeInstance` for `self`; see the comment at
    /// the use site in [`Self::lower_call`].
    ///
    /// The associated-function spelling is computed only when the
    /// method hint is `None` (a receiver-shaped callee never consumes
    /// it), and only the `CallTarget::FunctionPath` construction in
    /// `lower_call` applies it — the raw `name_path()` segments stay
    /// untouched for the std special-case matchers (`checked_neg` /
    /// `try_from` / `into` / `expect`) that key on the
    /// `[.., "<Impl>", leaf]` shape.
    #[expect(
        clippy::type_complexity,
        reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
    )]
    pub(in crate::front::mir) fn call_target_segments(
        &self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        bindings: &crate::front::repr_binding::BindingKey,
    ) -> Result<(Vec<String>, Option<(String, String, Option<String>)>), LowerError> {
        match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => {
                let fd = self.llbc.fn_by_id(*id).ok_or_else(|| {
                    LowerError::Schema(format!(
                        "bb{mir_bb}: Call references unknown FunDecl id {id}"
                    ))
                })?;
                // A Charon-monomorphized callee is its own instance; its
                // generics were substituted before the call was emitted.
                if let Some(leaf) = instance_leaf(self.llbc, fd) {
                    return Ok((spec_segments(self.llbc, fd, &leaf), None));
                }
                // Blanket `impl<T, U: From<T>> Into<U> for T`
                // (core::convert) — `x.into()` is `U::from(x)`.
                // The callsite's resolved `U: From<T>` obligation
                // names the concrete From impl, so devirtualize to
                // that impl's `from` the way rustc's
                // monomorphization does.  The blanket body itself
                // is generic-trait shaped and never lifts: run this
                // before `enqueue_spec` copies it.  (The reflexive
                // `Identity` outcome is intercepted at `lower_call`
                // before reaching here.)
                // Blanket `TryInto::try_into` is the same forward
                // to `U::try_from(self)` (`ClassDesc.lookup`).
                if let Some(IntoDevirt::Target { segments, .. }) = self.blanket_into_devirt(reg) {
                    return Ok((segments, None));
                }
                if let Some(segments) = self.specialized_fun_segments(fd, reg, bindings) {
                    return Ok((segments, None));
                }
                if let Some(segments) = self.residual_generic_fun_segments(fd, &reg.generics)? {
                    return Ok((segments, None));
                }
                if let Some(segments) = trait_default_call_segments(self.llbc, fd, &reg.generics) {
                    return Ok((segments, None));
                }
                Ok(self.unspecialized_fun_segments(fd))
            }
            CallKind::Fun(FunId::Other(v)) => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: CallKind::Fun(Other) not yet supported: {v}"
            ))),
            // `CallKind::Trait([trait_ref, method_idx, fn_decl_id])` —
            // generic-trait method call.  Charon's `arr[2]` is the
            // `def_id` of the trait method declaration itself
            // (e.g. `pyre_interpreter::shared_opcode::SharedOpcodeHandler::
            // push_value`).
            //
            // `extract_trait_impls` parses the trait declaration's
            // default-body and registers it under BOTH
            // `["<default methods of <Trait>>", <method>]` (the
            // selfclassdef-bound `register_trait_method` path) and the
            // direct path `[<Trait>, <method>]` (lib.rs —
            // `register_function_graph(direct_path, …)`).  The direct
            // path is the call-site shape Rust code emits when calling
            // `<Trait>::<method>(receiver, …)` and the BFS-driven
            // `find_all_graphs` reaches it as a regular candidate.
            //
            // To stay PyPy-orthodox for generic-trait dispatch, route
            // the call through that same `[<Trait>, <method>]` path so:
            //   1. BFS discovers the trait default body as a
            //      candidate, which transitively pulls in the helpers
            //      it calls (e.g. `opcode_load_const`).
            //   2. `flowspace_adapter` emits a `simple_call(<
            //      callable>, args…)` shape (no `getattr` surface) so
            //      the classdef-less receiver does not surface as a
            //      panicking `SomeInstance.getattr`.
            //
            // Falls back to the `["__trait_method", <label>]` synthetic
            // path when the fn_decl cannot be resolved or does not have
            // the trait-method shape (e.g. when arr[2] is missing or
            // points at an `Impl` block).
            CallKind::Trait(v) => {
                // Same Target-before-spec as the Fun arm: a Trait
                // `into` is still `U::from(self)`, and `try_into` is
                // `U::try_from(self)` (`ClassDesc.lookup`).
                if let Some(IntoDevirt::Target { segments, .. }) = self.blanket_into_devirt(reg) {
                    return Ok((segments, None));
                }
                if let Some(target) = self.specialized_trait_target(v, &reg.generics, bindings) {
                    return Ok(target);
                }
                // `Vec<T>` as `Clone::clone` is `rlist.py` `ll_copy` when
                // `copy_nonoverlapping` copies the element word
                // (`ll_arraycopy` never calls `T::clone`). Bind it here so
                // the call never becomes `["Clone","clone"]`.
                if let Some(target) = specialized_trait_clone_list_target(v, self.llbc) {
                    return Ok(target);
                }
                // `description.py` `ClassDesc.lookup` / `MethodDesc`: a
                // `Clause` ref still names the impl once the receiver
                // ADT is known. rustc selected that impl; there is no
                // runtime dispatch.
                if let Some((fn_id, segments, impl_generics)) =
                    trait_method_on_known_receiver(first_arg_ty, v, self.llbc)
                {
                    if self.spec_body
                        && let Some(fd) = self.llbc.fn_by_id(fn_id)
                        && !fd.is_trait_default()
                    {
                        let combined =
                            merge_impl_and_method_generics(&impl_generics, &reg.generics);
                        if let Some(spec) = self.enqueue_spec(fd, &combined, bindings.clone()) {
                            return Ok((spec, None));
                        }
                    }
                    return Ok((segments, None));
                }
                if let Some((trait_path, method_leaf)) = trait_payload_path_and_method(v, self.llbc)
                {
                    // `extract_trait_impls` registers default bodies under
                    // `[<Trait leaf>, <method>]`. The residual path keeps
                    // that two-segment shape; recognizers compare the full
                    // Charon path separately.
                    let trait_leaf = trait_path
                        .rsplit("::")
                        .next()
                        .unwrap_or(trait_path.as_str())
                        .to_string();
                    Ok((vec![trait_leaf, method_leaf], None))
                } else {
                    let label = trait_call_label(v);
                    Ok((vec!["__trait_method".to_string(), label], None))
                }
            }
            CallKind::Ptr(v) => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: CallKind::Ptr not yet supported: {v}"
            ))),
            CallKind::Unknown => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: CallKind::Unknown"
            ))),
        }
    }

    /// Class root of an inherent `&self` method whose owner ADT is opaque
    /// in this crate. `dont_look_inside` callees stay residual and are
    /// not painted. `core`/`std`/`alloc` owners are not struct classes.
    /// `&mut self` of a GC handle is a MutRef cell, not this payload class.
    pub(in crate::front::mir) fn opaque_traced_method_self_root(
        &self,
        reg: &RegularCall,
    ) -> Option<String> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        if fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside) {
            return None;
        }
        if fd.first_arg_local_name().is_some_and(|n| n != "self") {
            return None;
        }
        let segs = &fd.item_meta.name;
        let last_idx = segs
            .iter()
            .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
        if last_idx == 0 {
            return None;
        }
        let impl_seg = &segs[last_idx - 1];
        if !impl_seg.is_impl() {
            return None;
        }
        let adt_def_id = self.resolve_impl_owner_adt_def_id(impl_seg)?;
        if !self.first_input_is_adt(fd, adt_def_id) {
            return None;
        }
        let td = self.llbc.type_by_id(adt_def_id)?;
        if !matches!(td.kind, TypeDeclKind::Opaque) && !td.published_struct_copy {
            return None;
        }
        // `&mut self` of a GC handle occupies a MutRef cell
        // (`mut_ref_cell_root_of`). Painting the payload class here
        // replaces that cell with `T`, and `install_gc_mut_ref_call`
        // then skips wrap because args[0] is no longer the resolved
        // operand (`expand_pop_roots`).
        if fd.signature.inputs.first().is_some_and(|ty| {
            tyref_gc_mut_ref_cell_root(
                ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .is_some()
        }) {
            return None;
        }
        // A fieldless enum is an int. Painting `self` as an instance
        // makes `eq` compare `InstanceRepr` with the `ConstInt` tag.
        if type_decl_is_fieldless_enum(td, self.llbc) {
            return None;
        }
        let name = td.item_meta.name_path_str();
        let crate_root = name.split("::").next().unwrap_or(&name);
        if matches!(crate_root, "core" | "std" | "alloc") {
            return None;
        }
        // `MethodDesc.func_args` prepends the receiver's own classdef, and
        // `Bookkeeper.getuniqueclassdef` keys one per instantiation: read
        // `self` from the call's substituted signature.
        let self_ty = super::super::address::call_substituted_inputs(fd, &reg.generics, self.llbc)
            .and_then(|inputs| inputs.into_iter().next());
        tyref_input_class_root(
            self_ty.as_ref().or(fd.signature.inputs.first())?,
            self.llbc,
            self.tombstoned_leaves,
            self.struct_fields,
        )
    }

    /// Return `(owner_root_leaf, method_leaf, trait_impl_identity)` when
    /// the FunDecl's name path encodes an impl block (inherent or
    /// trait-impl) whose owner type is resolvable through the LLBC
    /// tables. `trait_impl_identity` is `render_trait_impl` of the
    /// FunDecl's trait-impl id; an inherent method leaves it `None`.
    ///
    /// Charon serialises an impl method's name as:
    ///   `[Ident("crate"), Ident("mod"), Impl…, Ident("method_name")]`
    /// where the impl segment carries `skip_binder` (inherent `Self`)
    /// and/or a trait-impl id. Trait-impl lookups indirect through the
    /// top-level `trait_impls` table.
    pub(in crate::front::mir) fn impl_method_owner(
        &self,
        fd: &FunDecl,
    ) -> Option<(String, String, Option<String>)> {
        let segs = &fd.item_meta.name;
        let last_idx = segs
            .iter()
            .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
        let leaf = match &segs[last_idx] {
            NameSeg::Ident { ident: (s, _) } => s.clone(),
            _ => return None,
        };
        if last_idx == 0 {
            return None;
        }
        let impl_seg = &segs[last_idx - 1];
        if !impl_seg.is_impl() {
            return None;
        }
        let owner_leaf = match self.resolve_impl_owner_adt_def_id(impl_seg) {
            Some(adt_def_id) => {
                // The hint is only valid when the fn actually receives
                // the impl owner as `self` (`Owner` / `&Owner` /
                // `*mut Owner` first input).  Associated functions —
                // `PyError::type_error(msg)` — have no receiver;
                // routing them as `Method` makes the adapter getattr
                // the method name off `args[0]` (the message string).
                if !self.first_input_is_adt(fd, adt_def_id) {
                    return None;
                }
                // Drop glue names one statically selected `Drop::drop`
                // implementation: a direct `simple_call` of its
                // FunctionDesc (`flowcontext.py` `direct_call`), not
                // `getattr(self, "drop")`. The receiver may be an erased
                // scalar newtype with no classdict to look `drop` up on.
                if leaf == "drop"
                    && crate::front::mir::gc_root_registration::impl_is_drop_trait(fd, self.llbc)
                {
                    return None;
                }
                let td = self.llbc.type_by_id(adt_def_id)?;
                // A compiler-generated closure env is a unique known
                // function (`{closure#N}` → its `call` / `call_once` /
                // `call_mut` body). RPython has no closures: a known
                // callee is `simple_call` of a constant FunctionsPBC
                // (`description.py` `FunctionDesc`, `rpbc.py`
                // `FunctionReprBase.call`). Routing as Method spells
                // `getattr(recv, leaf)` + `simple_call`; a captured
                // closure field is a classdef-less `SomeInstance` and
                // that getattr panics. Decline the Method hint so Fun
                // of the closure body is FunctionPath with the env as
                // arg[0] — the same form Trait-resolved Fn::call
                // already takes (`specialized_trait_target`).
                if type_decl_is_closure_env(td) {
                    return None;
                }
                // An opaque owner from a dependency artefact has no extracted
                // body in that LLBC, so the annotator never
                // mints a `ClassDef` for it — the receiver lands as a
                // classdef-less `SomeInstance` and a `CallTarget::Method`
                // getattr panics ("SomeInstance.getattr on classdef-less
                // instance").  The interpreter's overflow→long arms are the
                // cold `@jit.dont_look_inside` bailouts that operate on this
                // opaque value, so the faithful treatment is to residualize
                // the call, not trace into an unavailable body —
                // the `register_external` analog.  Declining the Method hint
                // routes the call through the `FunctionPath` form, which the
                // call registry resolves to an opaque external
                // (`register_foreign_opaque_method_externals`) and the
                // codewriter emits as a residual fnaddr call.
                if matches!(td.kind, TypeDeclKind::Opaque) || td.published_struct_copy {
                    return None;
                }
                // A thin `Arc<T>` / `Rc<T>` handle or `ArcInner` header intern's
                // `lltype.py` `SomePtr`. `SomePtr.getattr` is struct fields
                // and `_adtmeths`; `Deref::deref` is a registered function
                // (`rpbc.py` `FunctionsPBCRepr` → `direct_call`).
                if is_refcount_header_or_thin_handle_path(td.item_meta.name_path_str()) {
                    return None;
                }
                // A FunDecl with no unstructured body cannot be getattr'd
                // off the receiver: Charon left the method Opaque, so
                // Method's `getattr(recv, leaf)` + simple_call finds no
                // classdict source. Keep Method for Enum combinators
                // (`Option::unwrap_or`) whose folds key on
                // `CallTarget::Method`. A Struct owner is minted as a
                // field-only class (`Range<i64>` has start/end); route as
                // FunctionPath so `Range::contains` reaches the graph of its
                // Charon-included body (`Bookkeeper.getdesc`).
                if !fd.has_unstructured_body() && matches!(td.kind, TypeDeclKind::Struct(_)) {
                    return None;
                }
                // A raw struct or enum is an address, not a GC instance.
                // `CallTarget::Method` would getattr the leaf off that
                // address. The direct path is the fun-decl itself.
                //
                // A configured JIT-driver receiver is the exception:
                // `jit_marker_key_from_target` keys on `CallTarget::Method`
                // plus `receiver_root`, and `ExtEnterLeaveMarker.specialize_call`
                // keeps the marker as a method on that receiver.
                let mut raw_stack = Vec::new();
                if adt_def_is_raw_storage(
                    adt_def_id,
                    self.llbc,
                    self.gc_struct_ids,
                    self.immutable_fields,
                    &self.raw_alloc_flavor_structs,
                    &mut raw_stack,
                ) {
                    let owner = td
                        .item_meta
                        .name_path_str()
                        .rsplit("::")
                        .next()
                        .unwrap_or("")
                        .to_string();
                    if !self
                        .jitdriver_receiver_roots
                        .iter()
                        .any(|root| root == &owner)
                    {
                        return None;
                    }
                }
                // A method whose name collides with a field of the owner ADT
                // cannot route as `CallTarget::Method`: the adapter spells
                // the call as `getattr(recv, leaf)` + `simple_call`, and
                // `SomeInstance.getattr` answers the projected field row — a
                // scalar — so the call walls at "Cannot prove that the
                // object is callable" on an `Integer`/`Bool`.  Rust
                // distinguishes `self.f` from `self.f()` syntactically; the
                // flat attr namespace does not.  Route through the
                // `FunctionPath` form, which resolves the callee by path.
                if adt_declares_field(td, &leaf) {
                    return None;
                }
                let owner = td
                    .item_meta
                    .name_path_str()
                    .rsplit("::")
                    .next()
                    .unwrap_or("")
                    .to_string();
                // Only an actual method (first signature input is the
                // owner ADT, possibly behind `&`/`&mut`) may route as
                // `CallTarget::Method`.  An associated function with
                // arguments (`PyError::type_error(msg)`) would
                // otherwise thread its first argument as the getattr
                // receiver and the annotator resolves the method name
                // against that argument's type.  Compared by nominal ADT,
                // not name leaf, so generic owners (`Result::branch` —
                // `?`'s Try::branch) still match.
                let first_is_self = fd
                    .signature
                    .inputs
                    .first()
                    .and_then(|t| tyref_node(t, self.llbc))
                    .and_then(|n| strip_ty_wrappers(n, self.llbc))
                    .and_then(adt_node_def_id)
                    .is_some_and(|id| same_nominal_adt(self.llbc, id, adt_def_id));
                if !first_is_self {
                    return None;
                }
                // The first input being the owner ADT is necessary but not
                // sufficient: an associated constructor
                // (`W_Range::allocate(payload: Self)` /
                // `allocate_stable(payload: Self)`) also presents the owner as
                // its first input, yet routing it as `Method` threads the
                // payload as the getattr receiver and blocks on
                // `getattr(payload, "allocate")`.  Only a genuine `self`
                // receiver may route as `Method`.  Rust forbids naming a
                // parameter `self`, so a receiver's local is the `self` keyword
                // (Charon names it `"self"`, or leaves it unnamed for a
                // monomorphised trait method), whereas a constructor's
                // `Self`-typed parameter keeps its source name (`payload`).
                // Decline the Method hint for an explicitly-named non-`self`
                // first input so the call routes as `FunctionPath` and the
                // call registry resolves the constructor (an associated
                // function, called through `FunctionPath`).
                if fd.first_arg_local_name().is_some_and(|n| n != "self") {
                    return None;
                }
                // A Rust inherent method is statically dispatched. When the
                // receiver is a primitive word (`IntegerRepr.lowleveltype`),
                // `CallTarget::Method` would `getattr` that integer
                // (`unaryop.py` `SomeObject.getattr`). The FunDecl is a
                // `simple_call` of a function constant (`description.py`
                // `FunctionDesc`) with the receiver as argument zero.
                if fd.signature.inputs.first().is_some_and(|ty| {
                    tyref_is_primitive_word(
                        ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                }) {
                    return None;
                }
                // `SomePtr.getattr` (`unaryop.py`) resolves struct fields and
                // `_adtmeths` only. An inherent method is neither, so
                // `CallTarget::Method`'s `getattr` + `simple_call` panics on a
                // raw-pointer receiver. A function that takes the pointer is a
                // `simple_call` of that constant (`rpbc.py` `FunctionsPBCRepr`
                // → `direct_call`), pointer first — the `FunctionPath` route.
                if fd.signature.inputs.first().is_some_and(|ty| {
                    ty_is_raw_address(
                        ty,
                        self.llbc,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                    )
                }) {
                    return None;
                }
                // `&mut self` of a GC handle occupies a MutRef cell
                // (`mut_ref_cell_root_of`). MethodDesc.func_args prepends
                // SomeInstance(selfclassdef) of the owner, so the callee's
                // getattr(self, "value") blocks on that instance. Decline
                // the Method hint so the call stays FunctionPath and
                // FunctionDesc.parse_arguments sees the cell
                // `install_gc_mut_ref_call` already constructs.
                if fd.signature.inputs.first().is_some_and(|ty| {
                    tyref_gc_mut_ref_cell_root(
                        ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                }) {
                    return None;
                }
                // A `repr(transparent)` GC handle intern's as a subclass
                // of `Deref::Target` (`error::PyError` under
                // `error::PyErrorObject`). `CallTarget::Method` getattr
                // looks at the payload class after `MutRef.value` / `.0`
                // unwrap, and that classdict has no method source — the
                // blocked `getattr(recv, leaf)` wall. The `&mut self`
                // MutRef decline above does not cover `&self` methods
                // (`resolved_w_type`) called from a MutRef cell. Route
                // as FunctionPath so the FunDecl graph is a RegularCall
                // (`call.py` `guess_call_kind` when `graphs_from` is set).
                let owner_ty = type_decl_adt_tyref(adt_def_id);
                // An erased owner (FrameBox → the PyFrame instance) has
                // no classdict. Inherent methods lift as FunctionPath
                // over the frame; PyFrame `&mut self` methods stay
                // Method on the PyFrame classdef.
                if super::super::frame_box::erased_tyref_lowering(&owner_ty, self.llbc).is_some() {
                    return None;
                }
                if transparent_deref_target_class(
                    &owner_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                )
                .is_some()
                {
                    return None;
                }
                // The ADT id above is still the wrapper. The name the
                // codewriter falls back to is the class the value carries.
                gc_handle_method_class_root(self.llbc, fd, adt_def_id, no_tombstoned_leaves())
                    .unwrap_or(owner)
            }
            // Non-ADT `Self` (primitive / raw pointer / slice): Charon leaves
            // the impl owner type unresolved, so the ADT table has no entry.
            // Do not invent a `CallTarget::Method` owner from the module
            // Ident — `core::ptr::{const_ptr,mut_ptr}::<Impl>::is_null` is
            // lowered by pointee gckind (`is_raw_ptr_is_null`) before this
            // hint is consulted, and every other primitive
            // method stays on the `FunctionPath` form.
            None => return None,
        };
        if owner_leaf.is_empty() {
            return None;
        }
        // A window or pair return uses the two-word ABI
        // (`pair_or_window_fun_inputs` / `SLICE_LEN_SLOT_NEW`). `getattr`
        // on the receiver would drop the length word
        // (`jtransform.py` `handle_regular_call` keeps the target graph).
        if self.pair_slice_kind(&fd.signature.output).is_some()
            || tyref_is_u8_window(&fd.signature.output, self.llbc)
        {
            return None;
        }
        Some((
            owner_leaf,
            leaf,
            trait_impl_id_for_fundecl(fd)
                .and_then(|id| crate::front::clause_spec::render_trait_impl(self.llbc, id)),
        ))
    }

    /// Record `result_id` when this call passes a by-value `String`
    /// exception attr into a rust-heap `String` ABI. Identity views
    /// (`as_str`, `deref`, `clone`) return before the call is pushed, so
    /// they are not recorded. Format collapse deletes `new_display`
    /// afterwards; a call that is still a `Call` fails in `finish`.
    fn note_rust_heap_string_attr_call(
        &mut self,
        op_kind: &OpKind,
        resolved_call_args: &[Variable],
        call_arg_tys: &[Option<TyRef>],
        call_formals: &[TyRef],
        result_id: u64,
    ) {
        if self.exception_rstr_attr_vars.is_empty() {
            return;
        }
        let OpKind::Call { args, .. } = op_kind else {
            return;
        };
        for arg in args {
            let Some(var) = arg.as_variable() else {
                continue;
            };
            if !self
                .exception_rstr_attr_vars
                .iter()
                .any(|marked| marked == var)
            {
                continue;
            }
            let Some(index) = resolved_call_args.iter().position(|orig| orig == var) else {
                continue;
            };
            let formal = call_formals.get(index);
            let place = call_arg_tys.get(index).and_then(|ty| ty.as_ref());
            if passes_attr_as_rust_heap(formal, place, self.llbc) {
                self.rust_heap_string_attr_call_results.push(result_id);
                return;
            }
        }
    }
}

/// Whether this argument position expects a rust-heap `String`
/// (`{cap, ptr, len}`), not an rstr `&str` / `str` / `Wtf8` / `Wtf8Buf`.
///
/// A formal that is already an rstr view is not recorded, even when the
/// place is still `&String`. A generic formal (`&T`) falls back to the
/// place type, which is how `Argument::new_display` is recorded before
/// format collapse deletes it.
fn passes_attr_as_rust_heap(formal: Option<&TyRef>, place: Option<&TyRef>, llbc: &Llbc) -> bool {
    if let Some(formal) = formal {
        if tyref_strips_to_str(formal, llbc) || tyref_is_string_value(formal, llbc) {
            return false;
        }
        if tyref_is_rust_heap_string(formal, llbc) {
            return true;
        }
    }
    place.is_some_and(|place| {
        !tyref_strips_to_str(place, llbc)
            && !tyref_is_string_value(place, llbc)
            && tyref_is_rust_heap_string(place, llbc)
    })
}

impl Lowering<'_> {
    /// Class root of the first type argument of
    /// `gc_rawrefcount_{from_obj,to_obj,next_dead}` (`rawrefcount.py`
    /// `Entry` constant type argument). `None` when the callee is
    /// another function. Open generics are [`LowerError::Unsupported`].
    fn rawrefcount_typed_type_root(&self, reg: &RegularCall) -> Result<Option<String>, LowerError> {
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(None);
        };
        if !is_rawrefcount_typed_path(&path) {
            return Ok(None);
        }
        let Some((type_args, _)) =
            crate::front::clause_spec::concrete_type_args(&*reg.generics, self.llbc)
        else {
            return Err(LowerError::Unsupported(format!(
                "{path}: open type arguments"
            )));
        };
        let first = type_args
            .first()
            .ok_or_else(|| LowerError::Unsupported(format!("{path}: missing type argument")))?;
        let ty: TyRef = serde_json::from_value(first.clone())
            .map_err(|err| LowerError::Unsupported(format!("{path}: type argument: {err}")))?;
        tyref_class_root_with(&ty, self.llbc, self.tombstoned_leaves)
            .map(Some)
            .ok_or_else(|| LowerError::Unsupported(format!("{path}: no class root")))
    }

    /// `Wtf8CodePoints::nth(s, n)` → look-inside `ll_wtf8_nth` then dest
    /// `Option` (`unicodeobject.py` `_index_to_byte`, `rutf8.py`
    /// `next_codepoint_pos` / `codepoint_at_pos`). `None` when `n` is at
    /// or past the code-point count. Declines when dest is not a
    /// resolvable `Option` (residual `nth` stays).
    fn try_lower_wtf8_code_points_nth(
        &mut self,
        mir_bb: usize,
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some((option_owner, some_owner, payload_ty)) = self.resolve_option_dest_owners(dest_ty)
        else {
            return Ok(false);
        };
        let Some(nth_payload) = self.nth_payload_shape(dest_ty, &payload_ty) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let cp = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(cp.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([crate::front::wtf8_nth::LL_WTF8_NTH]),
                args: crate::model::call_args(vec![args[0].clone(), args[1].clone()]),
                result_ty: ValueType::Int,
            },
        });
        let neg1 = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(neg1.clone()),
            kind: OpKind::ConstInt(-1),
        });
        let found = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(found.clone()),
            kind: OpKind::BinOp {
                op: "ne".to_string(),
                lhs: cp.clone(),
                rhs: neg1,
                result_ty: ValueType::Bool,
            },
        });
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let option_owner_some = option_owner.clone();
        let some_owner_some = some_owner.clone();
        let payload_ty_some = payload_ty.clone();
        let nth_payload_some = nth_payload;
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            found,
            false,
            false,
            std::slice::from_ref(&cp),
            &[],
            move |this, some_bb, mapped| {
                let payload = crate::front::wtf8_nth::emit_nth_payload(
                    &mut this.graph,
                    some_bb,
                    mapped[0].clone(),
                    &nth_payload_some,
                );
                let stored_ty = match &nth_payload_some {
                    crate::front::wtf8_nth::NthPayload::Instance { owner, .. } => {
                        ValueType::Ref(Some(owner.clone()))
                    }
                    crate::front::wtf8_nth::NthPayload::Word => payload_ty_some.clone(),
                };
                crate::front::option_variant::emit_option_variant(
                    &mut this.graph,
                    some_bb,
                    &option_owner_some,
                    1,
                    Some((some_owner_some.as_str(), payload, stored_ty)),
                    some_vsid,
                )
            },
            move |this, none_bb, _| {
                crate::front::option_variant::emit_option_variant(
                    &mut this.graph,
                    none_bb,
                    &option_owner,
                    0,
                    None,
                    none_vsid,
                )
            },
        )?;
        Ok(true)
    }

    /// Dest `Option<T>` payload shape. Inner `T` is [`Self::tyref_adt_type_arg`]
    /// (serde through [`TyRef`], so a `Deduplicated` generic peels the same
    /// way [`Self::tyref_option_payload_value_type`] already does).
    /// `None` declines: a `Ref` payload whose TypeDecl is Opaque (or Alias
    /// of Opaque), or otherwise cannot carry a field, must not intern an
    /// empty shell (`ClassDef.generalize_attr` / `unionof`).
    fn nth_payload_shape(
        &self,
        dest_ty: &TyRef,
        payload_ty: &ValueType,
    ) -> Option<crate::front::wtf8_nth::NthPayload> {
        if !matches!(payload_ty, ValueType::Ref(_)) {
            return Some(crate::front::wtf8_nth::NthPayload::Word);
        }
        self.code_point_shape(&self.tyref_adt_type_arg(dest_ty, 0)?)
    }

    /// Whether `ty` is `Wtf8CodePoints`, by value or behind a reference.
    fn tyref_is_code_point_iter(&self, ty: &TyRef) -> bool {
        adt_path_of_tyref(ty, self.llbc)
            .or_else(|| self.tyref_ref_adt_path(ty))
            .is_some_and(|path| is_wtf8_code_points_path(&path))
    }

    fn note_code_point_item(&mut self, item: &TyRef) {
        if self.code_point_payload.is_none() {
            self.code_point_payload = self.code_point_shape(item);
        }
    }

    /// `I::Item` of the iterator `iter_ty` consumed by the callable `f_ty`
    /// (a closure or a function item that takes `I::Item`). An iterator
    /// with no type argument (`Chars`, `Wtf8CodePoints`) names its item
    /// only in the callable's signature. `takes_ref` says that the callable
    /// is a predicate over `&I::Item` (`find`).
    fn iterator_item_tyref(&mut self, iter_ty: &TyRef, f_ty: &TyRef, takes_ref: bool) -> TyRef {
        if let Some(item) = self.tyref_adt_type_arg(iter_ty, 0) {
            return item;
        }
        let mut item = crate::front::mir::std_call::callable_item_tyref(f_ty, self.llbc);
        if takes_ref {
            item = item.map(|item| self.tyref_peel_ref_to_pointee(&item).unwrap_or(item));
        }
        if self.tyref_is_code_point_iter(iter_ty)
            && let Some(item) = &item
        {
            self.note_code_point_item(item);
        }
        item.unwrap_or_else(|| clone_tyref(iter_ty))
    }

    /// The struct built around an integer code point; see
    /// [`Self::nth_payload_shape`].
    fn code_point_shape(&self, inner: &TyRef) -> Option<crate::front::wtf8_nth::NthPayload> {
        let node =
            tyref_node(inner, self.llbc).and_then(|n| strip_ty_indirections(n, self.llbc))?;
        if node.as_object().is_some_and(|obj| {
            obj.contains_key("Scalar") || obj.contains_key("Ref") || obj.contains_key("RawPtr")
        }) {
            return Some(crate::front::wtf8_nth::NthPayload::Word);
        }
        let def_id = adt_node_def_id(node)?;
        let td = self.llbc.type_by_id(def_id)?;
        let name_path = td.item_meta.name_path_str();
        let owner = class_identity_spelling(name_path, self.tombstoned_leaves);
        if owner.is_empty() {
            return None;
        }
        if let Some(fields) = type_decl_struct_fields(td, self.llbc) {
            let mut found = None;
            for (index, field) in fields.iter().enumerate() {
                if field_is_zst(&field.ty, self.llbc) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                let name = field
                    .name
                    .clone()
                    .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(index));
                found = Some((name, self.value_type_of(&field.ty)));
            }
            return Some(crate::front::wtf8_nth::NthPayload::Instance {
                owner,
                field: found,
            });
        }
        // Opaque TypeDecl (and Alias of Opaque, which
        // `type_decl_struct_fields` does not peel) has no published
        // field. An empty instance would drop the code point. Decline
        // (`try_lower_wtf8_code_points_nth` → `Ok(false)`).
        None
    }

    /// `vec![e0, …, eN-1]` → `ll_vec_newlist_{kind}(N)` +
    /// `ll_vec_setitem_fast_{kind}` per item (`rlist.py` `rtype_newlist`).
    /// The leftover `new_uninit` box and Array ctor are swept by
    /// `prune_dead_boxing_remnants`.
    fn try_lower_vec_literal_into_vec(
        &mut self,
        mir_bb: usize,
        original_segments: &[String],
        arg_locals: &[Option<usize>],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !is_box_assume_init_into_vec_unsafe_path(original_segments) {
            return Ok(false);
        }
        let Some(box_local) = arg_locals.first().copied().flatten() else {
            return Ok(false);
        };
        let Some(kind) = tyref_rust_vec_item_kind(dest_ty, self.llbc) else {
            return Ok(false);
        };
        let Some(cluster) = vec_literal_cluster(self.llbc, self.body, box_local) else {
            return Ok(false);
        };
        if cluster.item_kind != kind {
            return Ok(false);
        }
        let operands = cluster.operands.to_vec();
        let n = operands.len();
        let n_var = self.emit_const_uint(mir_bb, n as u64);
        let v = self.emit_path_call(
            mir_bb,
            &rust_vec_helper_segments(majit_ir::rvec::VecOp::NewFixed, kind).join("::"),
            vec![n_var],
            ValueType::Int,
        );
        stamp_rust_vec_header(
            &v,
            dest_ty,
            self.llbc,
            self.struct_fields,
            &self.struct_layouts,
        );
        let one_word = rust_vec_one_word_copy_struct_item(dest_ty, self.llbc);
        for (i, op) in operands.into_iter().enumerate() {
            let idx = self.emit_const_uint(mir_bb, i as u64);
            let elem = self.resolve_operand(mir_bb, op)?;
            let elem = if let Some(item) = &one_word {
                self.unwrap_one_word_struct_item(mir_bb, elem, item)
            } else {
                elem
            };
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::function_path(rust_vec_helper_segments(
                        majit_ir::rvec::VecOp::SetItem,
                        kind,
                    )),
                    args: crate::model::call_args(vec![v.clone(), idx, elem]),
                    result_ty: ValueType::Void,
                },
            });
        }
        self.local_var[dest_local] = Some(LocalValue::One(v));
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Successor terminator is `Drop` of `dest_local` with no intervening
    /// runtime statements: the MIR of `let _ = vec.drain(a..b)` /
    /// `vec.drain(a..b);`.
    fn mir_successor_is_immediate_drop_of_local(&self, target: usize, dest_local: usize) -> bool {
        let Some(bb) = self.body.body().get(target) else {
            return false;
        };
        let Ok(TermKind::Drop { place, .. }) = bb.term_ref(self.llbc) else {
            return false;
        };
        match place.kind {
            PlaceKind::Local(local) if local as usize == dest_local => {}
            _ => return false,
        }
        bb.statements.iter().all(|stmt| {
            matches!(
                stmt.stmt_kind_ref(),
                Ok(StmtKind::StorageLive(_)
                    | StmtKind::StorageDead(_)
                    | StmtKind::Borrowck(_)
                    | StmtKind::PlaceMention(_))
            )
        })
    }

    /// Recast `value` onto the class root of `dest_ty` when that type
    /// names an instance (`lltype.py` `ann_cast_opaque_ptr`).
    fn recast_onto_dest_class_root(
        &mut self,
        bb_id: crate::model::BlockId,
        value: Variable,
        dest_ty: &TyRef,
    ) -> Variable {
        let Some(root) = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves) else {
            return value;
        };
        let narrowed = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(narrowed.clone()),
            kind: crate::model::cast_instance_call(&root, value),
        });
        narrowed
    }

    /// Signed-word `raw_load` at `offset` (`FnPtrCell::get` at 0,
    /// `OnceLock<fn>::get` at the LLBC payload offset).
    fn emit_signed_word_load(
        &mut self,
        bb_id: crate::model::BlockId,
        base: Variable,
        offset: i64,
    ) -> Variable {
        let offset_v = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(offset_v.clone()),
            kind: OpKind::ConstInt(offset),
        });
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::RawLoad {
                base,
                offset: offset_v,
                item_ty: ValueType::Int,
                itemsize: crate::layout::target_word_size(),
                is_item_signed: true,
            },
        });
        res
    }

    /// Signed-word `raw_load` of a fn-pointer niche (`FnPtrCell::get` at
    /// offset 0, `OnceLock<fn>::get` at the LLBC payload offset).
    fn emit_signed_word_fn_ptr_load(
        &mut self,
        bb_id: crate::model::BlockId,
        base: Variable,
        offset: i64,
        stamp_ty: &TyRef,
    ) -> Variable {
        let res = self.emit_signed_word_load(bb_id, base, offset);
        stamp_fn_ptr(
            &res,
            stamp_ty,
            self.llbc,
            self.static_addrs.error_carrier,
            self.struct_fields,
        );
        res
    }
}

/// `Extend::extend` of a one-word `Vec` receiver from a concrete `Vec` of
/// the same item kind. `tyref_is_vec_value` is `I = Vec<T>`; an `IntoIter`
/// / Map / Range source is not that ADT and stays residual.
fn regular_call_vec_extend_same_item_kind(
    func: &CallFunc,
    first_arg_ty: Option<&TyRef>,
    second_arg_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let CallFunc::Regular(reg) = func else {
        return None;
    };
    if !regular_call_is_vec_extend_leaf(reg, llbc) {
        return None;
    }
    let dest_kind = tyref_rust_vec_item_kind(first_arg_ty?, llbc)?;
    let src_ty = second_arg_ty?;
    if !tyref_is_vec_value(src_ty, llbc) {
        return None;
    }
    let src_kind = tyref_rust_vec_item_kind(src_ty, llbc)?;
    (dest_kind == src_kind).then_some(dest_kind)
}

/// Leaf `extend` of `alloc::vec::Vec`, including a trait-impl identity
/// segment (`rust_vec_std_leaf`) and `CallKind::Trait` `Extend::extend`.
fn regular_call_is_vec_extend_leaf(reg: &RegularCall, llbc: &Llbc) -> bool {
    match &reg.kind {
        CallKind::Fun(FunId::Regular { id }) => llbc
            .fn_by_id(*id)
            .is_some_and(|fd| rust_vec_std_leaf(&fun_decl_name_segments(fd)) == Some("extend")),
        CallKind::Trait(payload) => {
            trait_payload_path_and_method(payload, llbc).is_some_and(|(path, method)| {
                method == "extend" && path.rsplit("::").next() == Some("Extend")
            })
        }
        _ => false,
    }
}

/// FunDecl template segments: Idents plus Charon's `"<Impl>"` token.
/// A trait-impl identity stored as one Ident (`"<impl Extend<…>>"`) stays
/// one segment so `rust_vec_std_leaf` can peel it. `name_path().split("::")`
/// would split inside the identity.
fn fun_decl_name_segments(fd: &FunDecl) -> Vec<String> {
    fd.item_meta
        .template_name()
        .filter_map(|seg| match seg {
            majit_charon_reader::ullbc::NameSeg::Ident { ident: (s, _) } => Some(s.clone()),
            majit_charon_reader::ullbc::NameSeg::Impl { .. } => Some("<Impl>".to_string()),
            _ => None,
        })
        .collect()
}

/// `Result::unwrap_or` as a Method or as the static `result::Result::unwrap_or`
/// FunctionPath (including a specialized leaf). Two arguments: the Result and
/// the default.
pub(in crate::front::mir) fn is_result_unwrap_or_call(op_kind: &OpKind) -> bool {
    let OpKind::Call { target, args, .. } = op_kind else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match target {
        CallTarget::Method { name, .. } => name == "unwrap_or",
        CallTarget::FunctionPath { segments, .. } => {
            let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
            let Some((leaf, owner)) = segs.split_last() else {
                return false;
            };
            crate::front::clause_spec::unspecialized_leaf(leaf) == "unwrap_or"
                && matches!(
                    owner,
                    ["core" | "std", "result", "<Impl>" | "Result"] | ["result", "Result"]
                )
        }
        _ => false,
    }
}

/// Exclusive `Range { start, end }` bounds for a dropped `Vec::drain`.
/// rustc MIR is `drain(self, Range)` (two args). A 3-arg `(vec, start, end)`
/// ABI is not produced; those calls stay residual.
fn dropped_vec_drain_range_bounds(
    args: &[Variable],
    range_sites: &[crate::front::slice_index::SliceIndexRangeSite],
) -> Option<(Variable, Variable)> {
    if args.len() != 2 {
        return None;
    }
    range_sites.iter().find_map(|site| {
        (site.range_result == args[1]).then(|| (site.start.clone(), site.end.clone()))
    })
}

fn is_rawrefcount_typed_path(path: &str) -> bool {
    let dotted = path.replace("::", ".");
    use crate::runtime_names::modules;
    dotted == modules::GC_RAWREFCOUNT_FROM_OBJ
        || dotted == modules::GC_RAWREFCOUNT_TO_OBJ
        || dotted == modules::GC_RAWREFCOUNT_NEXT_DEAD
}

fn call_args_with_rawrefcount_type_root(args: Vec<Variable>, root: Option<&str>) -> Vec<LinkArg> {
    let mut out = crate::model::call_args(args);
    if let Some(root) = root {
        out.push(LinkArg::from(ConstValue::byte_str(root)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::dropped_vec_drain_range_bounds;
    use super::{call_args_with_rawrefcount_type_root, is_rawrefcount_typed_path};
    use crate::flowspace::model::Variable;
    use crate::front::slice_index::SliceIndexRangeSite;
    use crate::model::LinkArg;

    #[test]
    fn dropped_vec_drain_rewrites_only_range_start_end() {
        let range = Variable::new();
        let start = Variable::new();
        let end = Variable::new();
        let recv = Variable::new();
        let sites = [SliceIndexRangeSite {
            range_result: range.clone(),
            start: start.clone(),
            end: end.clone(),
        }];
        let two = dropped_vec_drain_range_bounds(&[recv.clone(), range.clone()], &sites);
        assert_eq!(two.as_ref().map(|(s, e)| (s, e)), Some((&start, &end)));
        assert!(
            dropped_vec_drain_range_bounds(
                &[recv.clone(), range, start.clone(), end.clone()],
                &sites
            )
            .is_none(),
            "a 4-arg call is not rustc Vec::drain"
        );
        assert!(
            dropped_vec_drain_range_bounds(&[recv.clone(), start.clone(), end.clone()], &sites)
                .is_none(),
            "3-arg (vec, start, end) is not a proven Range {{ start, end }}"
        );
        assert!(
            dropped_vec_drain_range_bounds(&[recv], &sites).is_none(),
            "1-arg drain stays residual"
        );
    }

    #[test]
    fn dropped_vec_drain_unproven_range_stays_residual() {
        let recv = Variable::new();
        let other = Variable::new();
        let start = Variable::new();
        let end = Variable::new();
        let sites = [SliceIndexRangeSite {
            range_result: Variable::new(),
            start,
            end,
        }];
        assert!(
            dropped_vec_drain_range_bounds(&[recv, other], &sites).is_none(),
            "a 2-arg drain whose operand is not the captured Range stays residual"
        );
    }

    #[test]
    fn rawrefcount_typed_path_matches_runtime_names() {
        assert!(is_rawrefcount_typed_path(
            "majit_gc::gc_rawrefcount_from_obj"
        ));
        assert!(is_rawrefcount_typed_path(
            crate::runtime_names::modules::GC_RAWREFCOUNT_FROM_OBJ
        ));
        assert!(is_rawrefcount_typed_path("majit_gc::gc_rawrefcount_to_obj"));
        assert!(is_rawrefcount_typed_path(
            "majit_gc::gc_rawrefcount_next_dead"
        ));
        assert!(!is_rawrefcount_typed_path(
            crate::runtime_names::modules::GC_RAWREFCOUNT_CREATE_LINK_PYPY
        ));
    }

    #[test]
    fn rawrefcount_typed_call_appends_root_constant_last() {
        let operand = Variable::new();
        let args = call_args_with_rawrefcount_type_root(vec![operand.clone()], Some("CPyObject"));
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].as_variable(), Some(&operand));
        let LinkArg::Const(c) = &args[1] else {
            panic!("last arg must be the type-root Constant");
        };
        assert_eq!(c.value.as_pystr(), Some("CPyObject"));
        let untouched = call_args_with_rawrefcount_type_root(vec![operand.clone()], None);
        assert_eq!(untouched.len(), 1);
        assert_eq!(untouched[0].as_variable(), Some(&operand));
    }
}
