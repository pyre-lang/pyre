//! `pypy/objspace/std/setobject.py`.

use pyre_object::PyObjectRef;

/// `setobject.py _update_from_iterable`: alternate `space.next` and
/// `w_set.add` so side effects, exceptions, and unhashable elements take
/// effect element-by-element rather than draining the whole iterable first.
pub(crate) fn _update_from_iterable(
    w_set: PyObjectRef,
    w_iterable: PyObjectRef,
    wrap_hash_error: bool,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let set_slot = pyre_object::gc_roots::pin_roots(&[w_set, w_iterable]);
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
    loop {
        let w_item =
            match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(iter_slot)) {
                Ok(w_item) => w_item,
                Err(e) => {
                    let (stop, e) = e.matches_stop_iteration_keep();
                    if stop {
                        return Ok(());
                    }
                    return Err(e);
                }
            };
        let item_roots = pyre_object::gc_roots::push_roots();
        let item_slot = item_roots.base();
        let _ = item_roots.pin_root(w_item);
        let status = unsafe {
            pyre_object::setobject::w_set_add_checked(
                pyre_object::gc_roots::shadow_stack_get(set_slot),
                item_roots.get(item_slot),
            )
        };
        if status != pyre_object::setobject::SET_ADD_OK {
            let item = item_roots.get(item_slot);
            return Err(if wrap_hash_error {
                crate::baseobjspace::map_set_add_status(item, status)
            } else {
                match pyre_object::setobject::set_update_error_from_status(status) {
                    Some(err) => crate::baseobjspace::map_set_update_error(err),
                    None => crate::PyError::runtime_error("set add status 0"),
                }
            });
        }
    }
}
