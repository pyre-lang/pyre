//! `pypy/objspace/std/setobject.py`.

use pyre_object::PyObjectRef;

/// `setobject.py UNROLL_CUTOFF`: operand-count ceiling for
/// `W_SetObject._descr_update`'s `loop_unrolling_heuristic`.
const UNROLL_CUTOFF: usize = 5;

/// `setobject.py W_BaseSetObject.descr_issubset`.
pub(crate) fn descr_issubset(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let name = if unsafe { pyre_object::is_frozenset(args[0]) } {
        "frozenset.issubset"
    } else {
        "set.issubset"
    };
    crate::type_methods::arity_exact(args, name, 1)?;
    let mut w_self = args[0];
    let mut w_other = args[1];
    // `setobject.py W_BaseSetObject.descr_issubset` — `space.is_w`
    // short-circuits to True. `is_w` can normalize/collect on int/long, so
    // root both operands across the call.
    if pyre_object::with_roots!(w_self, w_other => crate::baseobjspace::is_w(w_self, w_other)) {
        return Ok(pyre_object::w_bool_from(true));
    }
    let is_subset = if unsafe { pyre_object::is_set_or_frozenset(w_other) } {
        // `setobject.py descr_issubset` — a longer set is no subset, and no
        // element is compared to find that out.
        let fits = unsafe { pyre_object::w_set_len(w_self) <= pyre_object::w_set_len(w_other) };
        fits && crate::typedef::set_is_subset_of(w_self, w_other)?
    } else {
        set_is_subset_of_iterable(w_self, w_other)?
    };
    Ok(pyre_object::w_bool_from(is_subset))
}

/// Whether `w_iterable` gives every element of `w_set`.
///
/// `setobject.py descr_issubset` builds a set from the operand. Here the
/// elements found in `w_set` are gathered until there are as many as it
/// holds, and the iterator is asked for nothing past that
/// (`set_issubset_impl` over `set_intersection`). A hash error stays
/// unwrapped, as in an intersection.
fn set_is_subset_of_iterable(
    w_set: PyObjectRef,
    w_iterable: PyObjectRef,
) -> Result<bool, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let set_slot = pyre_object::gc_roots::pin_roots(&[w_set, w_iterable]);
    let found_slot = pyre_object::gc_roots::pin_roots(&[pyre_object::w_set_new()]);
    let found_all = || unsafe {
        pyre_object::w_set_len(pyre_object::gc_roots::shadow_stack_get(found_slot))
            >= pyre_object::w_set_len(pyre_object::gc_roots::shadow_stack_get(set_slot))
    };
    let iter_slot =
        crate::typedef::pin_iterator_of(pyre_object::gc_roots::shadow_stack_get(set_slot + 1))?;
    loop {
        let w_item =
            crate::baseobjspace::next_or_none(pyre_object::gc_roots::shadow_stack_get(iter_slot))?;
        if w_item.is_null() {
            return Ok(found_all());
        }
        let item_roots = pyre_object::gc_roots::push_roots();
        let item_slot = item_roots.pin_roots(&[w_item]);
        let hash = crate::builtins::try_hash_value(item_roots.get(item_slot))?;
        let contained = unsafe {
            pyre_object::w_set_contains_key_checked(
                pyre_object::gc_roots::shadow_stack_get(set_slot),
                pyre_object::dictmultiobject::object_key_hashed(item_roots.get(item_slot)),
                hash,
            )
        }
        .map_err(|_| crate::baseobjspace::take_pending_hash_error())?;
        if !contained {
            continue;
        }
        unsafe {
            pyre_object::w_set_add_hashed_checked(
                pyre_object::gc_roots::shadow_stack_get(found_slot),
                item_roots.get(item_slot),
                hash,
            )
        }
        .map_err(crate::baseobjspace::map_set_update_error)?;
        if found_all() {
            return Ok(true);
        }
    }
}

/// `setobject.py W_BaseSetObject.descr_issuperset`.
pub(crate) fn descr_issuperset(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let name = if unsafe { pyre_object::is_frozenset(args[0]) } {
        "frozenset.issuperset"
    } else {
        "set.issuperset"
    };
    crate::type_methods::arity_exact(args, name, 1)?;
    let mut w_self = args[0];
    let mut w_other = args[1];
    // `setobject.py W_BaseSetObject.descr_issuperset` — `space.is_w`
    // short-circuits to True. `is_w` can normalize/collect on int/long, so
    // root both operands across the call.
    if pyre_object::with_roots!(w_self, w_other => crate::baseobjspace::is_w(w_self, w_other)) {
        return Ok(pyre_object::w_bool_from(true));
    }
    let contains_all = if unsafe { pyre_object::is_set_or_frozenset(w_other) } {
        // `setobject.py descr_issuperset` — the lengths are compared first,
        // then the subset test runs the other way round.
        let fits = unsafe { pyre_object::w_set_len(w_self) >= pyre_object::w_set_len(w_other) };
        fits && crate::typedef::set_is_subset_of(w_other, w_self)?
    } else {
        !crate::typedef::set_find_membership(w_self, w_other, false)?
    };
    Ok(pyre_object::w_bool_from(contains_all))
}

/// `setobject.py W_SetObject._descr_update`:
/// `@jit.look_inside_iff(lambda self, space, others_w:
///     jit.loop_unrolling_heuristic(others_w, len(others_w), UNROLL_CUTOFF))`.
fn _descr_update_iff(_w_self: PyObjectRef, others_w: &[PyObjectRef]) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(others_w, others_w.len(), UNROLL_CUTOFF)
}

/// `setobject.py W_SetObject.descr_update` — shared by `set.update` and the
/// in-place `|=` slot.
pub(crate) fn descr_update(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    if args.is_empty() {
        return Ok(pyre_object::w_none());
    }
    _descr_update(args[0], &args[1..])?;
    Ok(pyre_object::w_none())
}

/// `setobject.py W_SetObject._descr_update` — a set operand's storage merges
/// in as it stands; only another iterable is walked and hashed element by
/// element.
#[majit_macros::look_inside_iff(_descr_update_iff)]
fn _descr_update(w_self: PyObjectRef, others_w: &[PyObjectRef]) -> Result<(), crate::PyError> {
    // Publish the receiver and every operand before normalizing once, so no
    // raw Rust slice stays invisible across a GC safepoint.
    let _roots = pyre_object::gc_roots::push_roots();
    let set_slot = pyre_object::gc_roots::publish_roots(&[w_self]);
    let operand_base = pyre_object::gc_roots::publish_roots(others_w);
    pyre_object::gc_roots::normalize_roots(set_slot, 1 + others_w.len());
    for index in 0..others_w.len() {
        crate::typedef::set_update_from_operand(
            pyre_object::gc_roots::shadow_stack_get(set_slot),
            pyre_object::gc_roots::shadow_stack_get(operand_base + index),
        )?;
    }
    Ok(())
}

/// `setobject.py` `update_set_driver`.
///
/// The metainterp recognizes `update_set_driver.jit_merge_point(...)`
/// (a `CallTarget::Method` on this receiver type) and lowers it to a
/// `BC_JIT_MERGE_POINT` once this graph is registered as a portal.
struct UpdateSetJitDriver;

impl UpdateSetJitDriver {
    /// `setobject.py` `_update_from_iterable`
    /// `update_set_driver.jit_merge_point(strategy=..., tp=...)`.
    /// Upstream's greens are `['tp', 'strategy']`; `strategy` is an Int
    /// here, and `decode_hp_hint_args` wants ints first.
    /// Marker reds are `w_iter`, `w_set`, `w_item`, `wrap_hash_error`
    /// (`reds='auto'`).
    #[inline]
    fn jit_merge_point(
        &self,
        strategy: i64,
        tp: PyObjectRef,
        w_iter: PyObjectRef,
        w_set: PyObjectRef,
        w_item: PyObjectRef,
        wrap_hash_error: i64,
    ) -> Option<Box<crate::call::UpdateSetJitExit>> {
        crate::call::update_set_merge_point(strategy, tp, w_iter, w_set, w_item, wrap_hash_error)
    }
}

/// `setobject.py` `update_set_driver`.
#[allow(non_upper_case_globals)]
const update_set_driver: UpdateSetJitDriver = UpdateSetJitDriver;

/// Address of `W_SetObject.strategy` (`setobject.py` `w_set.strategy`).
///
/// Re-read before every merge point: Empty becomes Integer on the first
/// add, and the next merge point is another green key.
///
/// # Safety
/// `w_set` must point at a live `W_SetObject`.
#[inline]
pub unsafe fn w_set_strategy_addr(w_set: PyObjectRef) -> i64 {
    unsafe {
        (*(w_set as *const pyre_object::setobject::W_SetObject)).strategy
            as *const pyre_object::setobject::SetStrategyRef as i64
    }
}

/// `W_BaseSetObject.add` with the `_update_from_iterable` error mapping.
/// `w_set_add_checked` can collect and move the item, so both the add and
/// `map_set_add_status` read from the live shadow-stack slots.
fn update_set_add_item(
    w_set: PyObjectRef,
    w_item: PyObjectRef,
    wrap_hash_error: i64,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[w_set, w_item]);
    let status = unsafe {
        pyre_object::setobject::w_set_add_checked(
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
        )
    };
    if status == pyre_object::setobject::SET_ADD_OK {
        Ok(())
    } else {
        Err(if wrap_hash_error != 0 {
            crate::baseobjspace::map_set_add_status(
                pyre_object::gc_roots::shadow_stack_get(base + 1),
                status,
            )
        } else {
            match pyre_object::setobject::set_update_error_from_status(status) {
                Some(err) => crate::baseobjspace::map_set_update_error(err),
                None => crate::PyError::runtime_error("set add status 0"),
            }
        })
    }
}

/// `setobject.py _update_from_iterable` prologue: `iterator_greenkey` on
/// `w_iterable` before `space.iter`, the first `space.next`, then the
/// split portal (`warmspot.py rewrite_jit_merge_point` → `portal_runner`).
/// StopIteration from that first `next` returns; any other error is raised.
pub(crate) fn _update_from_iterable(
    w_set: PyObjectRef,
    w_iterable: PyObjectRef,
    wrap_hash_error: bool,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let set_slot = pyre_object::gc_roots::pin_roots(&[w_set, w_iterable]);
    let tp = crate::baseobjspace::iterator_greenkey(pyre_object::gc_roots::shadow_stack_get(
        set_slot + 1,
    ));
    let tp_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(tp);
    let w_iter = crate::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(set_slot + 1))?;
    let iter_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_iter);
    let it_pinned = pyre_object::gc_roots::shadow_stack_get(iter_slot);
    // Dict-view iterators are off-GC carriers (`builtins::collect_iterator`);
    // keep the backing dict rooted for the duration of the loop.
    if unsafe { pyre_object::dictmultiobject::is_dict_view_iterator(it_pinned) } {
        let w_dict =
            unsafe { pyre_object::dictmultiobject::w_dict_view_iterator_get_dict(it_pinned) };
        let _ = pyre_object::gc_roots::pin_root(w_dict);
    }
    let w_item = match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(iter_slot))
    {
        Ok(w_item) => w_item,
        Err(e) => {
            let (stop, e) = e.matches_stop_iteration_keep();
            if stop {
                return Ok(());
            }
            return Err(e);
        }
    };
    crate::call::update_set_portal_runner(
        pyre_object::gc_roots::shadow_stack_get(tp_slot),
        pyre_object::gc_roots::shadow_stack_get(iter_slot),
        pyre_object::gc_roots::shadow_stack_get(set_slot),
        w_item,
        wrap_hash_error as i64,
    )
}

/// Split-portal body of `_update_from_iterable`: the loop that starts
/// at `jit_merge_point` with the item already live. Pin order
/// `[w_iter, w_set, w_item, tp]`; marker reds are those objects plus
/// `wrap_hash_error`.
///
/// `strategy` is re-read each iteration (`w_set.strategy`): Empty switches
/// to Integer on the first add and the next merge-point is a new green.
pub fn update_set_portal(
    tp: PyObjectRef,
    w_iter: PyObjectRef,
    w_set: PyObjectRef,
    w_item: PyObjectRef,
    wrap_hash_error: i64,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[w_iter, w_set, w_item, tp]);
    let mut wrap_hash_error = wrap_hash_error;
    loop {
        let strategy =
            unsafe { w_set_strategy_addr(pyre_object::gc_roots::shadow_stack_get(base + 1)) };
        if let Some(exit) = update_set_driver.jit_merge_point(
            strategy,
            pyre_object::gc_roots::shadow_stack_get(base + 3),
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::gc_roots::shadow_stack_get(base + 2),
            wrap_hash_error,
        ) {
            match *exit {
                crate::call::UpdateSetJitExit::DoneWithThisFrameVoid => return Ok(()),
                crate::call::UpdateSetJitExit::ExitFrameWithExceptionRef(err) => return Err(err),
                crate::call::UpdateSetJitExit::ContinueRunningNormally {
                    tp,
                    w_iter,
                    w_set,
                    w_item,
                    wrap_hash_error: next_wrap,
                } => {
                    // The portal starts at the merge point (`split_before_jit_merge_point`):
                    // continuing the loop with the new values is `portal_ptr(*args)`
                    // after `warmspot.py handle_jitexception` unwound this activation.
                    // Each store can collect, so the four values are rooted together first
                    // (`framework.py gct_direct_call` push_roots / pop_roots).
                    {
                        let _fresh = pyre_object::gc_roots::push_roots();
                        let fresh = pyre_object::gc_roots::pin_roots(&[w_iter, w_set, w_item, tp]);
                        pyre_object::gc_roots::shadow_stack_set(
                            base,
                            pyre_object::gc_roots::shadow_stack_get(fresh),
                        );
                        pyre_object::gc_roots::shadow_stack_set(
                            base + 1,
                            pyre_object::gc_roots::shadow_stack_get(fresh + 1),
                        );
                        pyre_object::gc_roots::shadow_stack_set(
                            base + 2,
                            pyre_object::gc_roots::shadow_stack_get(fresh + 2),
                        );
                        pyre_object::gc_roots::shadow_stack_set(
                            base + 3,
                            pyre_object::gc_roots::shadow_stack_get(fresh + 3),
                        );
                    }
                    wrap_hash_error = next_wrap;
                    continue;
                }
            }
        }
        update_set_add_item(
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::gc_roots::shadow_stack_get(base + 2),
            wrap_hash_error,
        )?;
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(base)) {
            Ok(w_item) => pyre_object::gc_roots::shadow_stack_set(base + 2, w_item),
            Err(e) => {
                let (stop, e) = e.matches_stop_iteration_keep();
                if stop {
                    return Ok(());
                }
                return Err(e);
            }
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__objspace__std__setobject.rs"
    ));
}
