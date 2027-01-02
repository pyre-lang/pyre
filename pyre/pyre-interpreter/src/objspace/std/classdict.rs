//! `pypy/objspace/std/classdict.py` — `ClassDictStrategy`.
//!
//! Exposes a `W_TypeObject` namespace as a dict. `dstorage` erases the type
//! (`strategy.erase(self)`); get/set/del go through `getdictvalue` /
//! `setdictvalue` / `deldictvalue`.

use crate::PyError;
use crate::baseobjspace::{ObjSpace, SpaceCacheClass, SpaceCacheInstance, SpaceHandle};
use pyre_object::dictmultiobject::{DictStrategy, DictStrategyMethods, StrategyKind};
use pyre_object::*;
use rustpython_wtf8::Wtf8;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `classdict.py ClassDictStrategy`.
///
/// `InternalSpaceCache._build` constructs one per space
/// (`callable(self.space)`). The instance is the dict's
/// `W_DictObject.dstrategy` (`typeobject.py W_TypeObject.getdict`).
#[repr(C)]
#[majit_macros::jit_immutable_fields("space")]
pub struct ClassDictStrategy {
    pub base: DictStrategy,
    /// DictStrategy.__init__ `self.space`.
    // InstanceRepr publishes the immutable space field.
    space: SpaceHandle,
}

impl ClassDictStrategy {
    /// The process-wide space is prebuilt, and so is its strategy. An isolated
    /// space builds an ordinary collected object: its destructor drops
    /// `space`. The address is stable, so a reference stays valid while a
    /// [`ClassDictStrategyRoot`] or a dict's `dstrategy` holds the instance.
    fn new(space: SpaceHandle) -> &'static Self {
        let prebuilt = matches!(space, SpaceHandle::ProcessWide);
        let instance = Self {
            base: DictStrategy::new(&class_dict_class::VTABLE),
            space,
        };
        let strategy = if prebuilt {
            pyre_object::lltype::malloc_typed_immortal(instance)
        } else {
            pyre_object::lltype::malloc_typed_young_nonmoving(instance)
        };
        unsafe { strategy.as_ref() }.expect("ClassDictStrategy allocation failed")
    }

    /// Instance prefix this space's class dicts store in `W_DictObject.dstrategy`.
    #[inline(always)]
    pub fn strategy_ref(&'static self) -> &'static DictStrategy {
        &self.base
    }
}

/// The reference a [`ClassDictStrategyCache`] owns: a registered root slot,
/// released with the cache. The collector does not trace the `Arc` that
/// carries the cache, and a handle can outlive `ObjSpace.finish`.
struct ClassDictStrategyRoot(Option<Box<AtomicUsize>>);

impl ClassDictStrategyRoot {
    /// Registers the slot while it is empty, so `build` may collect.
    /// `None` when no collector is installed: `build` then allocates an
    /// object nothing reclaims.
    fn new(
        build: impl FnOnce() -> &'static ClassDictStrategy,
    ) -> (Self, &'static ClassDictStrategy) {
        let slot = Box::new(AtomicUsize::new(0));
        let registered = unsafe { pyre_object::gc_hook::try_gc_add_root(slot.as_ptr().cast()) };
        // Owned before `build` runs, so an unwind unregisters the slot.
        let root = Self(registered.then_some(slot));
        let strategy = build();
        if let Some(slot) = &root.0 {
            slot.store(std::ptr::from_ref(strategy) as usize, Ordering::Release);
        }
        (root, strategy)
    }
}

impl Drop for ClassDictStrategyRoot {
    fn drop(&mut self) {
        if let Some(slot) = &self.0 {
            pyre_object::gc_hook::try_gc_remove_root(slot.as_ptr().cast());
        }
    }
}

/// Native `Cache.getorbuild` ownership. Dicts retain `strategy`, never this Arc.
/// The cache owner keeps isolated spaces alive; the instance holds the
/// construction-time weak space handle so `ObjSpace.finish` can release it.
/// `strategy` lives as long as this cache or a dict that uses it.
#[majit_macros::jit_immutable_fields("strategy")]
pub struct ClassDictStrategyCache {
    #[expect(
        dead_code,
        reason = "Cache.getorbuild owns the isolated space lifetime"
    )]
    space: SpaceHandle,
    strategy: &'static ClassDictStrategy,
    #[expect(dead_code, reason = "Dropping it releases `strategy`")]
    root: ClassDictStrategyRoot,
}

#[expect(non_upper_case_globals, reason = "rclass getgcflavor marker")]
pub const _alloc_flavor_ClassDictStrategyCache: &str = "raw";

impl ClassDictStrategyCache {
    pub fn new(space: SpaceHandle, owner: SpaceHandle) -> Self {
        let (root, strategy) = ClassDictStrategyRoot::new(|| ClassDictStrategy::new(space));
        Self {
            space: owner,
            strategy,
            root,
        }
    }
    pub fn strategy_ref(&self) -> &'static DictStrategy {
        self.strategy.strategy_ref()
    }
}

/// `baseobjspace.py ObjSpace.fromcache` / `cache.py Cache.getorbuild`.
/// A separate graph so leftover MixLevel of `class_dict_for_type`
/// `direct_call`s this with a constant `ClassDictStrategy` key
/// (`specialize.py` `all_values`).
#[inline(never)]
fn class_dict_strategy_from_space(space: &ObjSpace) -> Arc<ClassDictStrategyCache> {
    match space.fromcache(SpaceCacheClass::ClassDictStrategy) {
        SpaceCacheInstance::ClassDictStrategy(strategy) => strategy,
        SpaceCacheInstance::SysState(_)
        | SpaceCacheInstance::AppReCache(_)
        | SpaceCacheInstance::PyPyJitCache(_) => {
            unreachable!("ClassDictStrategy fromcache")
        }
    }
}

/// The PREBUILT space's `fromcache(ClassDictStrategy)` holder.
///
/// JIT/GC bind and stamp this address (`jit_static_ref_addrs`,
/// `stamp_prebuilt_dict_strategy`). `Cache.getorbuild` specialize:memo
/// folds `space.fromcache(X)` for the prebuilt space to this constant.
#[inline(always)]
pub fn class_dict_strategy_ref() -> &'static DictStrategy {
    class_dict_strategy_from_space(crate::baseobjspace::object_space()).strategy_ref()
}

// `ClassDictStrategy` dispatch uses the instance's class word.
pyre_object::dict_strategy_class!(class_dict_class, ClassDictStrategy);

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for ClassDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Class
    }

    fn get_empty_storage(&self) -> pyre_object::gc_hook::GCREF {
        std::ptr::null_mut()
    }

    unsafe fn getitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef {
        if pyre_object::is_str(w_key) {
            return self.getitem_wtf8(w_dict, pyre_object::w_str_get_wtf8(w_key));
        }
        // [3.14-spec] type() may leave a non-string key in the type
        // namespace. ClassDictStrategy.getitem returns None for non-text
        // keys; the live dict_w still has to answer a key it already stored.
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return PY_NULL;
        }
        let Some(w_value) = pyre_object::w_dict_lookup(ns, w_key) else {
            return PY_NULL;
        };
        pyre_object::celldict::unwrap_cell(w_value)
    }

    unsafe fn getitem_str(
        &self,
        w_dict: PyObjectRef,
        key: *mut pyre_object::unicodeobject::Utf8Str,
    ) -> PyObjectRef {
        self.getitem_wtf8(w_dict, pyre_object::unicodeobject::utf8_payload_wtf8(key))
    }

    unsafe fn setitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef, w_value: PyObjectRef) {
        if pyre_object::is_exact_type(w_key, &pyre_object::STR_TYPE) {
            self.setitem_wtf8(w_dict, pyre_object::w_str_get_wtf8(w_key), w_value);
            return;
        }
        crate::call::set_call_error(PyError::type_error(
            "cannot add non-string keys to dict of a type",
        ));
    }

    unsafe fn setitem_str(
        &self,
        w_dict: PyObjectRef,
        key: *mut pyre_object::unicodeobject::Utf8Str,
        w_value: PyObjectRef,
    ) {
        self.setitem_wtf8(
            w_dict,
            pyre_object::unicodeobject::utf8_payload_wtf8(key),
            w_value,
        )
    }

    unsafe fn delitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> bool {
        if !pyre_object::is_exact_type(w_key, &pyre_object::STR_TYPE) {
            return false;
        }
        match type_deldictvalue_wtf8(unerase(w_dict), pyre_object::w_str_get_wtf8(w_key)) {
            Ok(removed) => removed,
            Err(err) => {
                crate::call::set_call_error(err);
                false
            }
        }
    }

    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            0
        } else {
            unsafe { pyre_object::dictmultiobject::w_dict_len(ns) }
        }
    }

    unsafe fn length_of(&self, dstorage: pyre_object::gc_hook::GCREF) -> usize {
        let ns = type_namespace(dstorage as PyObjectRef);
        if ns.is_null() {
            0
        } else {
            unsafe { pyre_object::dictmultiobject::w_dict_len(ns) }
        }
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            Vec::new()
        } else {
            pyre_object::dictmultiobject::w_dict_get_strategy(ns).w_keys(ns)
        }
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return Vec::new();
        }
        let raw = pyre_object::dictmultiobject::w_dict_get_strategy(ns).values(ns);
        let n = raw.len();
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&raw);
        drop(raw);
        // `classdict.py` `values` is a list of `unwrap_cell`. Leave every
        // unwrapped word in one shadow-stack run until the last safepoint,
        // then copy into the host `Vec` with no further alloc in between.
        let out_base = pyre_object::gc_roots::shadow_stack_len();
        let mut i = 0;
        while i < n {
            let unwrapped = pyre_object::celldict::unwrap_cell(
                pyre_object::gc_roots::shadow_stack_get(base + i),
            );
            let _ = pyre_object::gc_roots::pin_root(unwrapped);
            i += 1;
        }
        let mut result = Vec::with_capacity(n);
        i = 0;
        while i < n {
            result.push(pyre_object::gc_roots::shadow_stack_get(out_base + i));
            i += 1;
        }
        result
    }

    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return Vec::new();
        }
        let raw = pyre_object::dictmultiobject::w_dict_get_strategy(ns).items(ns);
        let n = raw.len();
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::shadow_stack_len();
        let mut i = 0;
        while i < n {
            let _ = pyre_object::gc_roots::publish_roots(&[raw[i].0, raw[i].1]);
            i += 1;
        }
        drop(raw);
        pyre_object::gc_roots::normalize_roots(base, n.saturating_mul(2));
        let out_base = pyre_object::gc_roots::shadow_stack_len();
        i = 0;
        while i < n {
            let unwrapped = pyre_object::celldict::unwrap_cell(
                pyre_object::gc_roots::shadow_stack_get(base + 2 * i + 1),
            );
            let _ = pyre_object::gc_roots::pin_root(unwrapped);
            i += 1;
        }
        let mut result = Vec::with_capacity(n);
        i = 0;
        while i < n {
            result.push((
                pyre_object::gc_roots::shadow_stack_get(base + 2 * i),
                pyre_object::gc_roots::shadow_stack_get(out_base + i),
            ));
            i += 1;
        }
        result
    }

    /// `classdict.py getiterkeys` — one slot of the type's `dict_w`.
    /// Keys are already objects in pyre's namespace dict; upstream `wrapkey`
    /// is `space.newtext` because that `dict_w` stores RPython `str`.
    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return PY_NULL;
        }
        pyre_object::dictmultiobject::w_dict_get_strategy(ns).nth_key(ns, index)
    }

    /// `classdict.py getitervalues` then `wrapvalue` = `unwrap_cell`.
    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return PY_NULL;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let ns_slot = pyre_object::gc_roots::pin_roots(&[ns]);
        let raw = pyre_object::dictmultiobject::w_dict_get_strategy(
            pyre_object::gc_roots::shadow_stack_get(ns_slot),
        )
        .nth_value(pyre_object::gc_roots::shadow_stack_get(ns_slot), index);
        if raw.is_null() {
            return PY_NULL;
        }
        let raw_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(raw);
        pyre_object::celldict::unwrap_cell(pyre_object::gc_roots::shadow_stack_get(raw_slot))
    }

    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return -1;
        }
        pyre_object::dictmultiobject::w_dict_get_strategy(ns).next_slot(ns, from)
    }

    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        let ns = type_namespace(unerase(w_dict));
        if ns.is_null() {
            return -1;
        }
        pyre_object::dictmultiobject::w_dict_get_strategy(ns).prev_slot(ns, before)
    }

    unsafe fn clear(&self, w_dict: PyObjectRef) {
        let mut w_type = unerase(w_dict);
        if !pyre_object::w_type_is_heaptype(w_type) {
            crate::call::set_call_error(PyError::type_error(format!(
                "can't clear dictionary of type '{}'",
                pyre_object::w_type_get_name(w_type),
            )));
            return;
        }
        let ns = type_namespace(w_type);
        if !ns.is_null() {
            pyre_object::with_roots!(w_type =>
                pyre_object::dictmultiobject::w_type_dict_clear(ns));
        }
        crate::baseobjspace::mutated_absent(w_type);
    }

    unsafe fn switch_to_object_strategy(&self, _w_dict: PyObjectRef) -> bool {
        true
    }

    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let dstorage_field =
            std::ptr::addr_of_mut!((*(w_dict as *mut pyre_object::W_DictObject)).dstorage)
                as *mut PyObjectRef;
        if (*dstorage_field).is_null() {
            return;
        }
        visitor(dstorage_field);
    }
}

impl ClassDictStrategy {
    unsafe fn getitem_wtf8(&self, w_dict: PyObjectRef, key: &Wtf8) -> PyObjectRef {
        let w_type = unerase(w_dict);
        let Some(w_value) = crate::type_dict_lookup_wtf8(w_type, key) else {
            return PY_NULL;
        };
        pyre_object::celldict::unwrap_cell(w_value)
    }

    unsafe fn setitem_wtf8(&self, w_dict: PyObjectRef, key: &Wtf8, w_value: PyObjectRef) {
        // `setitem_str` additionally catches the TypeError and stores raw
        // into `dict_w` when `w_type.is_cpytype()`; pyre has no cpytype
        // concept, so the refusal propagates unconditionally.
        if let Err(err) = type_setdictvalue_wtf8(unerase(w_dict), key, w_value) {
            crate::call::set_call_error(err);
        }
    }
}

/// rerased unerase (`classdict.py`): `dstorage` is the type.
unsafe fn unerase(w_dict: PyObjectRef) -> PyObjectRef {
    (*(w_dict as *const pyre_object::W_DictObject)).dstorage as PyObjectRef
}

fn type_namespace(w_type: PyObjectRef) -> PyObjectRef {
    let ptr = unsafe { pyre_object::w_type_get_dict_ptr(w_type) };
    if ptr.is_null() {
        PY_NULL
    } else {
        ptr as PyObjectRef
    }
}

/// `W_TypeObject.setdictvalue`.
///
/// When the type has a version tag, `write_cell` (`typeobject.py`) either
/// updates an existing `MutableCell` in place and returns `None`, or returns
/// the object the namespace must store (the raw value on the first write, a
/// fresh `ObjectMutableCell` or `IntMutableCell` once the previous value
/// cannot absorb the new one).  `None` skips `mutated()`, so `_version_tag`
/// does not move.  A type with no tag stores the raw value and always mutates.
pub(crate) unsafe fn type_setdictvalue_wtf8(
    mut w_type: PyObjectRef,
    name: &Wtf8,
    mut w_value: PyObjectRef,
) -> Result<(), PyError> {
    if !pyre_object::w_type_is_heaptype(w_type) {
        return Err(PyError::type_error(format!(
            "cannot set '{}' attribute of immutable type '{}'",
            name.as_str().unwrap_or("\\ud800"),
            pyre_object::w_type_get_name(w_type),
        )));
    }
    // `version_tag()` is `None` when the field is 0.
    let version_tag = crate::baseobjspace::w_type_version_tag(w_type);
    // A type that already has a C mirror publishes this very block through
    // `tp_dict` (`stamp_tp_dict`), and `PyType_GetDict` hands it back
    // unchanged.  There is no `unwrap_cell` in front of an extension's
    // `PyDict_GetItemString`, so such a type keeps the value raw and pays the
    // `mutated()` every store instead of parking a cell an extension would
    // read as the attribute.
    let has_c_mirror = !pyre_object::w_type_get_cpy_ref(w_type).is_null();
    if version_tag != 0 && !has_c_mirror {
        // `W_TypeObject.setdictvalue` reads through
        // `_pure_getdictvalue_no_unwrapping`, which does not unwrap.
        // `name` is an RPython `str` (`Ptr(STR)`): on the trace
        // `prebuilt_wtf8_storage` is the operand itself.  The interpreter reads
        // the namespace directly, which is the elidable's own body.
        let raw = if majit_metainterp::jit::we_are_jitted() {
            let name_str = pyre_object::unicodeobject::prebuilt_wtf8_storage(name);
            crate::baseobjspace::_pure_getdictvalue_no_unwrapping(w_type, name_str, version_tag)
        } else {
            crate::type_dict_lookup_wtf8_no_unwrapping(w_type, name).unwrap_or(std::ptr::null_mut())
        };
        let w_curr = if raw.is_null() { None } else { Some(raw) };
        match pyre_object::with_roots!(w_type => pyre_object::celldict::write_cell(w_curr, w_value))
        {
            None => {
                // The cell already holds `w_value`; the store is done.  What the
                // early return skips is `mutated()`, and keeping `_version_tag`
                // still is the whole point of it -- otherwise every
                // class-attribute store in a hot loop revokes the loop.
                //
                // For these two names that silence is observable twice over.
                // `uses_object_getattribute` / `uses_object_setattr` are
                // memoised by `getattribute_if_not_from_object` /
                // `setattr_if_not_from_object` and cleared nowhere else, and a
                // `MapdictCacheEntry` filled by a `STORE_ATTR` site carries
                // `valid_for_store` keyed on the tag, so `store_attr_slowpath`
                // writes the instance slot without ever asking
                // `setattr_if_not_from_object` again.  Both keep answering "this
                // type inherits object's accessor" for a type that stopped
                // inheriting it.
                //
                // [3.15-spec] PyPy returns here unconditionally and leaves both
                // stale, while 3.15's `type_setattro` re-fixes the accessor slots
                // on every store, so the rebound hook runs
                // (`parity_tests/absorbed_class_store_reaches_the_accessor_hooks.py`
                // passes on 3.15.2 and fails on `pypy3`).  Running `mutated()` for
                // these two names reaches that answer, and it is what the first
                // rebind of the same name already does -- that one replaces a
                // plain value, so `write_cell` builds a cell and the store falls
                // through below.  Every other name still returns with the tag
                // untouched, which is the case the early return exists for.
                //
                // `W_TypeObject._immutable_fields_` lists `_version_tag?`, so
                // the tag is quasi-immutable and a write to it is what revokes
                // the code that folded it -- the field's own invalidation path,
                // which `mutated()` already takes on every store that is not
                // absorbed.  The two flags carry no hint at all
                // (`uses_object_getattribute` / `uses_object_setattr` are plain
                // class attributes there), so clearing them alone would be
                // free; it would also leave the store cache answering for the
                // old hook, which is the wrong answer this exists to remove.
                if matches!(name.as_str(), Ok("__getattribute__" | "__setattr__")) {
                    crate::baseobjspace::mutated(w_type, name);
                }
                return Ok(());
            }
            Some(stored) => w_value = stored,
        }
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_value);
    crate::baseobjspace::mutated(pyre_object::gc_roots::shadow_stack_get(type_slot), name);
    crate::type_dict_store_wtf8(
        pyre_object::gc_roots::shadow_stack_get(type_slot),
        name,
        pyre_object::gc_roots::shadow_stack_get(value_slot),
    );
    Ok(())
}

/// `W_TypeObject.deldictvalue`.
unsafe fn type_deldictvalue_wtf8(w_type: PyObjectRef, name: &Wtf8) -> Result<bool, PyError> {
    if !pyre_object::w_type_is_heaptype(w_type) {
        return Err(PyError::type_error(format!(
            "cannot delete attributes on immutable type object '{}'",
            pyre_object::w_type_get_name(w_type),
        )));
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let removed =
        crate::type_dict_delete_wtf8(pyre_object::gc_roots::shadow_stack_get(type_slot), name);
    if removed {
        crate::baseobjspace::mutated(pyre_object::gc_roots::shadow_stack_get(type_slot), name);
    }
    Ok(removed)
}

/// Replace every `MutableCell` in `w_type`'s namespace with the value it holds.
///
/// [`type_setdictvalue_wtf8`] keeps a type that already has a C mirror
/// cell-free, because `tp_dict` publishes this very block and nothing puts an
/// `unwrap_cell` in front of an extension's `PyDict_GetItemString`.  A type
/// rebound before its mirror existed still holds the cells those stores parked,
/// so the same boundary has to be closed from the mirror side as well —
/// otherwise `PyType_GetDict` answers with the private wrapper.
///
/// Cells only ever sit under text keys, since [`type_setdictvalue_wtf8`] is the
/// only thing that creates one and it is keyed by `&Wtf8`.
///
/// The keys are copied out of the namespace before anything else runs, and the
/// type is re-read from the shadow stack on every iteration: `unwrap_cell` on an
/// `IntMutableCell` boxes the value (`space.newint`), so the loop below holds no
/// namespace reference across a collection point.
///
/// `mutated()` runs once when anything changed: a trace that promoted a cell
/// payload resolved against a cell this removes.
///
/// # Safety
/// `w_type` must be a valid `PyObjectRef` pointing at a `W_TypeObject`
/// (null tolerated).
// `stamp_tp_dict` is the only caller and the `cpyext` module carries this same
// cfg, so without it a build with no C-API layer has nothing to publish and
// nothing to de-cell.
#[cfg(all(
    feature = "cpyext",
    not(feature = "sandbox"),
    any(target_os = "macos", target_os = "linux")
))]
pub(crate) unsafe fn uncell_type_namespace(w_type: PyObjectRef) {
    if w_type.is_null() || !pyre_object::is_type(w_type) {
        return;
    }
    // [`type_setdictvalue_wtf8`] is the only thing that parks a cell and it
    // refuses a type that is not a heaptype, so a non-heaptype cannot hold one
    // and needs no scan.  This is what keeps the mirror path off the namespaces
    // of the static types, which are the large ones.
    //
    // Not `version_tag != 0`: the tag being 0 today does not mean it always was.
    // `compute_and_set_mro` runs a metaclass `mro()` while the nascent type
    // still carries its initial tag -- so a rebind there parks a cell -- and
    // `w_type_set_mro` then demotes the tag to 0 for an MRO that is not purely
    // of types.  That type reaches this function with a parked cell and a zero
    // tag.
    if !pyre_object::w_type_is_heaptype(w_type) {
        return;
    }
    let ns = type_namespace(w_type);
    if ns.is_null() {
        return;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_type);
    let names: Vec<rustpython_wtf8::Wtf8Buf> = pyre_object::w_dict_items(ns)
        .into_iter()
        .filter(|&(w_key, w_value)| {
            pyre_object::is_str(w_key) && pyre_object::celldict::is_mutable_cell(w_value)
        })
        .map(|(w_key, _)| pyre_object::w_str_get_wtf8(w_key).to_owned())
        .collect();
    if names.is_empty() {
        return;
    }
    let mut changed = false;
    for name in &names {
        let w_type = pyre_object::gc_roots::shadow_stack_get(type_slot);
        let Some(stored) = crate::type_dict_lookup_wtf8_no_unwrapping(w_type, name) else {
            continue;
        };
        if !pyre_object::celldict::is_mutable_cell(stored) {
            continue;
        }
        let unwrapped = pyre_object::celldict::unwrap_cell(stored);
        if unwrapped.is_null() {
            continue;
        }
        // The boxing above may have moved the type, so the store reads it back.
        let w_type = pyre_object::gc_roots::shadow_stack_get(type_slot);
        crate::type_dict_store_wtf8(w_type, name, unwrapped);
        changed = true;
    }
    if changed {
        crate::baseobjspace::mutated_absent(pyre_object::gc_roots::shadow_stack_get(type_slot));
    }
}

/// `W_TypeObject.getdict` — `space.fromcache(ClassDictStrategy)` then
/// `W_DictObject(space, strategy, strategy.erase(self))`.
pub fn class_dict_for_type(w_type: PyObjectRef) -> PyObjectRef {
    let space = crate::baseobjspace::object_space();
    let _roots = pyre_object::gc_roots::push_roots();
    let type_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let strategy = class_dict_strategy_from_space(space);
    // `fromcache` may collect, so read the type back from its root slot.
    pyre_object::w_dict_new_with(
        strategy.strategy_ref(),
        pyre_object::gc_roots::shadow_stack_get(type_slot) as pyre_object::gc_hook::GCREF,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseobjspace::ObjSpace;
    use indexmap::IndexMap;
    use pyre_object::typedef::{TypeDef, TypeDefValue};

    fn sk(s: &str) -> *mut pyre_object::unicodeobject::Utf8Str {
        pyre_object::unicodeobject::prebuilt_str_storage(s)
    }

    #[test]
    fn fromcache_returns_one_class_dict_strategy_per_space() {
        crate::typedef::init_typeobjects();
        let a = ObjSpace::new();
        let b = ObjSpace::new();
        let SpaceCacheInstance::ClassDictStrategy(first) =
            a.fromcache(SpaceCacheClass::ClassDictStrategy)
        else {
            panic!("expected ClassDictStrategy");
        };
        let SpaceCacheInstance::ClassDictStrategy(again) =
            a.fromcache(SpaceCacheClass::ClassDictStrategy)
        else {
            panic!("expected ClassDictStrategy");
        };
        assert!(Arc::ptr_eq(&first, &again));
        assert!(std::ptr::eq(first.strategy_ref(), again.strategy_ref()));
        let SpaceCacheInstance::ClassDictStrategy(other) =
            b.fromcache(SpaceCacheClass::ClassDictStrategy)
        else {
            panic!("expected ClassDictStrategy");
        };
        assert!(!Arc::ptr_eq(&first, &other));
        assert!(!std::ptr::eq(first.strategy_ref(), other.strategy_ref()));

        let prebuilt = class_dict_strategy_from_space(crate::baseobjspace::object_space());
        assert!(std::ptr::eq(
            prebuilt.strategy_ref(),
            class_dict_strategy_ref()
        ));
        assert!(!std::ptr::eq(
            first.strategy_ref(),
            class_dict_strategy_ref()
        ));
        assert!(!std::ptr::eq(
            other.strategy_ref(),
            class_dict_strategy_ref()
        ));

        let list_type = crate::typedef::gettypeobject(&pyre_object::LIST_TYPE);
        let w_dict = class_dict_for_type(list_type);
        unsafe {
            let dict = &*(w_dict as *const pyre_object::W_DictObject);
            assert!(std::ptr::eq(dict.dstrategy, class_dict_strategy_ref()));
            assert!(std::ptr::eq(dict.dstrategy, prebuilt.strategy_ref()));
            let hdr = majit_gc::header::header_of(dict.dstrategy as *const _ as usize);
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
        }
        a.finish();
        b.finish();
    }

    #[test]
    fn type_getdict_uses_class_dict_strategy_and_reads_live_namespace() {
        crate::typedef::init_typeobjects();
        let list_type = crate::typedef::gettypeobject(&pyre_object::LIST_TYPE);
        let w_dict = crate::baseobjspace::getdict(list_type).unwrap();
        unsafe {
            assert!(!pyre_object::is_dict_proxy(w_dict));
            assert_eq!(
                pyre_object::w_dict_get_strategy(w_dict).strategy_kind(),
                StrategyKind::Class
            );
            assert!(
                !class_dict_strategy_ref()
                    .getitem_str(w_dict, sk("append"))
                    .is_null()
            );
            let before = pyre_object::w_type_get_version_tag(list_type);
            class_dict_strategy_ref().setitem_str(w_dict, sk("append"), pyre_object::w_int_new(1));
            assert!(crate::call::take_call_error().is_some());
            assert_eq!(pyre_object::w_type_get_version_tag(list_type), before);
        }
    }

    #[test]
    fn heaptype_class_dict_store_goes_through_setdictvalue() {
        crate::typedef::init_typeobjects();
        unsafe {
            let definition = crate::typedef::typedef_from_rawdict(
                "HeapOwner",
                vec![],
                IndexMap::from([("__doc__".into(), TypeDefValue::Text("doc".into()))]),
                &INSTANCE_TYPE,
            );
            let w_type = ObjSpace::new().gettypeobject(definition).unwrap();
            pyre_object::w_type_set_heaptype(w_type, true);
            let w_dict = class_dict_for_type(w_type);
            let before = pyre_object::w_type_get_version_tag(w_type);
            class_dict_strategy_ref().setitem_str(w_dict, sk("attr"), pyre_object::w_int_new(7));
            assert!(crate::call::take_call_error().is_none());
            assert_eq!(
                class_dict_strategy_ref().getitem_str(w_dict, sk("attr")),
                crate::type_dict_lookup(w_type, "attr").unwrap()
            );
            assert_ne!(pyre_object::w_type_get_version_tag(w_type), before);
        }
    }

    #[test]
    fn class_dict_getitem_reads_surrogate_and_non_string_keys() {
        crate::typedef::init_typeobjects();
        unsafe {
            let definition = crate::typedef::typedef_from_rawdict(
                "SurrogateOwner",
                vec![],
                IndexMap::new(),
                &INSTANCE_TYPE,
            );
            let w_type = ObjSpace::new().gettypeobject(definition).unwrap();
            pyre_object::w_type_set_heaptype(w_type, true);
            let w_dict = class_dict_for_type(w_type);
            let mut name = rustpython_wtf8::Wtf8Buf::new();
            name.push(rustpython_wtf8::CodePoint::from_u32(0xDCFF).unwrap());
            let w_name = pyre_object::w_str_from_wtf8(name);
            class_dict_strategy_ref().setitem(w_dict, w_name, pyre_object::w_int_new(1));
            assert!(crate::call::take_call_error().is_none());
            assert_eq!(
                pyre_object::w_int_get_value(class_dict_strategy_ref().getitem(w_dict, w_name)),
                1
            );
            let ns = type_namespace(w_type);
            pyre_object::w_dict_store(ns, pyre_object::w_int_new(1), pyre_object::w_int_new(2));
            assert_eq!(
                pyre_object::w_int_get_value(
                    class_dict_strategy_ref().getitem(w_dict, pyre_object::w_int_new(1))
                ),
                2
            );
        }
    }

    #[test]
    fn class_dict_values_and_items_copy_after_last_unwrap_safepoint() {
        crate::typedef::init_typeobjects();
        unsafe {
            let definition = crate::typedef::typedef_from_rawdict(
                "CellOwner",
                vec![],
                IndexMap::new(),
                &INSTANCE_TYPE,
            );
            let w_type = ObjSpace::new().gettypeobject(definition).unwrap();
            pyre_object::w_type_set_heaptype(w_type, true);
            let w_dict = class_dict_for_type(w_type);
            const N: i64 = 32;
            let mut i = 0;
            while i < N {
                let name = format!("a{i}");
                class_dict_strategy_ref().setitem_str(w_dict, sk(&name), pyre_object::w_int_new(0));
                assert!(crate::call::take_call_error().is_none());
                class_dict_strategy_ref().setitem_str(
                    w_dict,
                    sk(&name),
                    pyre_object::w_int_new(i + 1),
                );
                assert!(crate::call::take_call_error().is_none());
                i += 1;
            }
            let ns = type_namespace(w_type);
            let raw = pyre_object::dictmultiobject::w_dict_get_strategy(ns).values(ns);
            let mut cells = 0;
            i = 0;
            while i < raw.len() as i64 {
                if pyre_object::celldict::is_int_mutable_cell(raw[i as usize]) {
                    cells += 1;
                }
                i += 1;
            }
            assert!(cells > 0, "expected IntMutableCell values in the namespace");
            let values = class_dict_strategy_ref().values(w_dict);
            i = 0;
            while i < N {
                let mut found = false;
                let mut j = 0;
                while j < values.len() {
                    if pyre_object::is_int(values[j])
                        && pyre_object::w_int_get_value(values[j]) == i + 1
                    {
                        found = true;
                        break;
                    }
                    j += 1;
                }
                assert!(found, "missing unwrapped int {}", i + 1);
                i += 1;
            }
            let items = class_dict_strategy_ref().items(w_dict);
            i = 0;
            while i < N {
                let want = format!("a{i}");
                let mut found = false;
                let mut j = 0;
                while j < items.len() {
                    let (key, value) = items[j];
                    if pyre_object::is_str(key)
                        && pyre_object::w_str_get_wtf8(key).as_str().unwrap_or("") == want
                    {
                        assert!(pyre_object::is_int(value));
                        assert_eq!(pyre_object::w_int_get_value(value), i + 1);
                        found = true;
                        break;
                    }
                    j += 1;
                }
                assert!(found, "missing item {want}");
                i += 1;
            }
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__objspace__std__classdict.rs"
    ));
}
