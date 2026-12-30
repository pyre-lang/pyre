//! `pypy/interpreter/module.py` — Python `module` type.
//!
//! A module holds its wrapped name and backing dict objects.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::pyobject::*;

/// Python module object.
///
/// Layout: `[ob_type | w_name | w_dict | w_initialdict | startup_called | lifeline]`
///
/// `w_dict` mirrors PyPy `module.py self.w_dict = w_dict` — every
/// Module owns a non-null `W_DictObject` (or dict subclass instance
/// for the user-supplied wrap case at `moduledef.py:102-103`).  For
/// ordinary Modules pyre constructs a `W_ModuleDictObject`, so
/// `getdict(space)` returns a stable identity across calls. For the user-supplied
/// case `w_dict` is the caller's object directly, preserving subclass
/// identity for `space.finditem_str` dispatch.
///
/// `module.py Module._immutable_fields_ = ["w_dict", "w_userclass?"]`.
/// pyre has no `w_userclass` analog; `w_dict` is allocation-immutable.
#[repr(C)]
#[majit_macros::jit_immutable_fields("w_dict")]
pub struct Module {
    pub ob_header: PyObject,
    /// `module.py:22 self.w_name = w_name`. `PY_NULL` is the anonymous
    /// sentinel installed by `module.__new__` before `module.__init__` runs.
    pub w_name: PyObjectRef,
    /// Authoritative dict object (`PyPy module.w_dict`).  Always non-null
    /// after construction. Listed in `Module._immutable_fields_`.
    pub w_dict: PyObjectRef,
    /// `mixedmodule.py MixedModule.w_initialdict`: `PY_NULL` as long as the
    /// builtin module has not been imported yet, and when it has been, its
    /// `__dict__.copy()` taken just after `startup()`. Stays `PY_NULL` on a
    /// module that is not a builtin.
    pub w_initialdict: PyObjectRef,
    /// `module.py Module.startup_called`.
    pub startup_called: bool,
    /// `typedef.py make_weakref_descr(Module)` `_lifeline_`.
    pub lifeline: PyObjectRef,
}

/// GC type id assigned to `Module` at JitDriver init time.
pub const W_MODULE_GC_TYPE_ID: u32 = 36;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `Module`.
pub static W_MODULE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_MODULE_GC_TYPE_ID);

/// Fixed payload size (`framework.py:811`).
pub const W_MODULE_OBJECT_SIZE: usize = std::mem::size_of::<Module>();

/// Byte offsets of the inline `PyObjectRef` slots the GC must trace.
///
/// `w_dict` — the aliased `W_DictObject` (`pypy/interpreter/module.py:22
/// self.w_dict = w_dict`) so a Module surviving a collection keeps its
/// dict alive.
///
/// `w_class` — the module's class. For a `types.ModuleType` subclass
/// instance this is a heap-allocated (GC-managed, collectible)
/// `W_TypeObject`; if the module were its only reference, an untraced
/// slot would let a major collection sweep the class and leave
/// `type(m)` / slot dispatch pointing at freed memory. `W_ObjectObject`
/// traces its `w_class` for the same reason (`object_object_custom_trace`).
///
/// `w_initialdict` — the saved builtin dict a later import copies from.
///
pub const W_MODULE_GC_PTR_OFFSETS: [usize; 5] = [
    std::mem::offset_of!(Module, ob_header.w_class),
    std::mem::offset_of!(Module, w_name),
    std::mem::offset_of!(Module, w_dict),
    std::mem::offset_of!(Module, w_initialdict),
    std::mem::offset_of!(Module, lifeline),
];

impl crate::lltype::GcType for Module {
    fn type_id() -> u32 {
        W_MODULE_GC_TYPE_ID
    }
    const SIZE: usize = W_MODULE_OBJECT_SIZE;
}

/// Allocate a new Module backed by a fresh `W_ModuleDictObject`. Use this
/// for `space.builtin`, freshly-imported modules, REPL `__main__`, and
/// other Modules whose authoritative namespace is their dict object.
///
/// `module.py` — `if w_name is not None: setitem(w_dict, '__name__',
/// w_name)`. Pyre seeds `__name__` through `w_dict_setitem_str`.
///
/// `name` — the module name (e.g. "math", "os.path"); empty string is
///   the anonymous-name sentinel for `pick_builtin`'s default Module
///   case (`moduledef.py:106-108`, PyPy `Module(space, None, ...)`)
///   in which `Module.__init__` skips the `__name__` setitem.
///
fn module_from_parts(w_name: PyObjectRef, w_dict: PyObjectRef) -> Module {
    Module {
        ob_header: PyObject {
            ob_type: &MODULE_TYPE as *const PyType,
            w_class: get_instantiate(&MODULE_TYPE),
        },
        w_name,
        w_dict,
        w_initialdict: PY_NULL,
        startup_called: false,
        lifeline: PY_NULL,
    }
}

/// Bootstrap/import allocation. `init_gc_object_immortal`
/// (`GCFLAG_NO_HEAP_PTRS | GCFLAG_TRACK_YOUNG_PTRS`). The construction
/// write barrier enrolls the module in `prebuilt_root_objects`
/// (`incminimark.py` `remember_young_pointer`), and the collector traces
/// it through `W_MODULE_GC_TYPE_ID` / `W_MODULE_GC_PTR_OFFSETS`.
pub fn w_module_new(name: &str) -> PyObjectRef {
    let w_name = if name.is_empty() {
        PY_NULL
    } else {
        crate::w_str_new(name)
    };
    let w_dict = crate::dictmultiobject::w_module_dict_new();
    // The dict header and strategy are `malloc_fixedsize` and can
    // move. Reload both locals after `setitem` (`framework.py` `pop_roots`)
    // before the immortal birth stores them.
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_dict, w_name]);
    if !crate::gc_roots::shadow_stack_get(base + 1).is_null() {
        unsafe {
            crate::dictmultiobject::w_dict_setitem_str(
                crate::gc_roots::shadow_stack_get(base),
                "__name__",
                crate::gc_roots::shadow_stack_get(base + 1),
            );
        }
    }
    let obj = crate::lltype::malloc_typed_immortal(module_from_parts(
        crate::gc_roots::shadow_stack_get(base + 1),
        crate::gc_roots::shadow_stack_get(base),
    )) as PyObjectRef;
    // Construction wrote the pointer fields with no per-store barrier.
    // One barrier behind the bulk write enrolls the immortal module in
    // `prebuilt_root_objects` (`incminimark.py` `remember_young_pointer`),
    // matching `w_type_init_builtin`.
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    obj
}

/// Python-visible module allocation (`types.ModuleType.__new__`).
///
/// The holder belongs to the collector, carries `W_MODULE_GC_TYPE_ID`, and is
/// traced through `W_MODULE_GC_PTR_OFFSETS`, so a minor collection forwards
/// `w_dict`. The allocation itself is stable (non-moving old gen): module
/// objects flow into JIT traces as promoted constants (globals lookups,
/// attribute caches), and a baked pointer must survive later collections.
pub fn w_module_new_managed(name: &str) -> PyObjectRef {
    let w_name = if name.is_empty() {
        PY_NULL
    } else {
        crate::w_str_new(name)
    };
    let w_dict = crate::dictmultiobject::w_module_dict_new();
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_dict, w_name]);
    if !crate::gc_roots::shadow_stack_get(base + 1).is_null() {
        unsafe {
            crate::dictmultiobject::w_dict_setitem_str(
                crate::gc_roots::shadow_stack_get(base),
                "__name__",
                crate::gc_roots::shadow_stack_get(base + 1),
            );
        }
    }
    crate::lltype::malloc_typed_stable(module_from_parts(
        crate::gc_roots::shadow_stack_get(base + 1),
        crate::gc_roots::shadow_stack_get(base),
    )) as PyObjectRef
}

/// `typedef.py` `_getusercls(Module)`. The base payload stays at offset 0,
/// including the typed `w_dict`; `MapdictStorageMixin` contributes `map`
/// and `storage` for `__slots__`. `Module.typedef` is weakrefable, so the
/// weakref lifeline stays out of that storage.
#[repr(C)]
pub struct ModuleUser {
    pub base: Module,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(ModuleUser, storage)
            == std::mem::offset_of!(ModuleUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_MODULE_USER_MAPDICT_ACCESS for ModuleUser;
}

/// User-subclass module layout. Appended after the closed ids, ahead of
/// the target-gated tail (`build_gc`).
pub const W_MODULE_USER_GC_TYPE_ID: u32 = 203;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `ModuleUser`.
pub static W_MODULE_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_MODULE_USER_GC_TYPE_ID);
pub const W_MODULE_USER_OBJECT_SIZE: usize = std::mem::size_of::<ModuleUser>();

impl crate::lltype::GcType for ModuleUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_MODULE_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_MODULE_USER_OBJECT_SIZE;
}

/// Subclass module (`module.py` `Module.descr_module__new__` →
/// `space.allocate_instance(Module, w_subtype)`). Stable, like
/// [`w_module_new_managed`]: the typed namespace is born with the instance
/// and a later minor collection has to forward it. The caller enqueues a
/// finalizer when the subtype defines `__del__`.
pub fn w_module_user_new(w_class: PyObjectRef) -> PyObjectRef {
    let w_dict = crate::dictmultiobject::w_module_dict_new();
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_class, PY_NULL, w_dict]);
    let mut value = module_from_parts(
        crate::gc_roots::shadow_stack_get(base + 1),
        crate::gc_roots::shadow_stack_get(base + 2),
    );
    let (map, header_class) = unsafe {
        crate::objectobject::instantiate_user_layout(
            &MODULE_USER_TYPE,
            crate::gc_roots::shadow_stack_get(base),
        )
    };
    value.ob_header = PyObject {
        ob_type: &MODULE_USER_TYPE as *const PyType,
        w_class: header_class,
    };
    crate::lltype::malloc_typed_stable(ModuleUser {
        base: value,
        map,
        storage: std::ptr::null_mut(),
    }) as PyObjectRef
}

/// Allocate a `Module` aliasing a user-supplied `W_DictObject`.
/// Mirrors `pypy/module/__builtin__/moduledef.py
/// module.Module(space, None, w_builtin)`: the Module's dict identity
/// IS the user dict (PyPy `module.w_dict = w_builtin`).
///
/// This is the direct port of PyPy's `Module(space, None, w_builtin)` for dict subclasses:
/// `LOAD_GLOBAL` falls through to `space.finditem_str(module.w_dict,
/// name)` so subclass `__getitem__` overrides are not bypassed.
///
/// `w_name` seeding (`Module.__init__`): `self.w_name = w_name`, and when
/// `w_name is not None` `space.setitem(w_dict, space.new_interned_str('__name__'),
/// w_name)`.  Callers that have only a host string mint a wrapped name first
/// (`space.newtext` / `w_str_new`); `PY_NULL` is the anonymous sentinel
/// (`Module(space, None, w_builtin)`).  When `w_dict` is a non-`W_DictObject`
/// (dict subclass instance), the setitem is skipped — the subclass's own
/// `__init__` is responsible for seeding `__name__` (matching
/// `moduledef.py Module(space, None, w_builtin)` where `w_name=None`).
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`):
/// the body performs a `lltype::malloc_typed_immortal` allocation (`Module`)
/// that `fuse_boxing_alloc` leaves unfused, so the JIT residualises the whole
/// call to a stable runtime fnaddr instead of tracing the allocation. The
/// `-> PyObjectRef` result is a plain GCREF with no discriminant to erase.
#[majit_macros::dont_look_inside]
pub fn w_module_new_aliasing_dict(w_name: PyObjectRef, w_dict_object: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_name, w_dict_object]);
    seed_module_dunder_name(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let obj = crate::lltype::malloc_typed_immortal(module_aliasing_dict_value(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    )) as PyObjectRef;
    // Construction wrote the pointer fields with no per-store barrier.
    // One barrier behind the bulk write enrolls the immortal module in
    // `prebuilt_root_objects` (`incminimark.py` `remember_young_pointer`),
    // matching `w_type_init_builtin`.
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    obj
}

/// GC-managed counterpart of [`w_module_new_aliasing_dict`].
///
/// Once `sys.modules` exists it is the ordinary object-graph owner of imported
/// modules, exactly as `space.sys.modules` is in PyPy.  A builtin module made
/// after that point must therefore be collectible when its cache entry and
/// every application reference disappear; in particular its
/// module -> dict -> builtin function -> module cycle is not a process root.
/// `allocate_and_init_instance` is `malloc_fixedsize`; the young-nonmoving
/// birth keeps the address stable for `load_source_module`'s raw locals
/// without asking `threshold_reached` (`malloc_fixedsize` only collects on
/// nursery overflow via `collect_and_reserve`).
/// Shares [`module_aliasing_dict_value`] with the immortal constructor, so the
/// wrapped-name parameter is the same (`Module.__init__` `w_name`).
#[majit_macros::dont_look_inside]
pub fn w_module_new_aliasing_dict_managed(
    w_name: PyObjectRef,
    w_dict_object: PyObjectRef,
) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let base = crate::gc_roots::pin_roots(&[w_name, w_dict_object]);
    seed_module_dunder_name(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    let value = module_aliasing_dict_value(
        crate::gc_roots::shadow_stack_get(base),
        crate::gc_roots::shadow_stack_get(base + 1),
    );
    crate::lltype::malloc_typed_young_nonmoving(value) as PyObjectRef
}

/// `Module.__init__` `if w_name is not None: space.setitem(w_dict, '__name__', w_name)`.
fn seed_module_dunder_name(w_name: PyObjectRef, w_dict_object: PyObjectRef) {
    if !w_name.is_null() && !w_dict_object.is_null() && unsafe { crate::is_dict(w_dict_object) } {
        unsafe {
            crate::dictmultiobject::w_dict_setitem_str(w_dict_object, "__name__", w_name);
        }
    }
}

fn module_aliasing_dict_value(w_name: PyObjectRef, w_dict_object: PyObjectRef) -> Module {
    Module {
        ob_header: PyObject {
            ob_type: &MODULE_TYPE as *const PyType,
            w_class: get_instantiate(&MODULE_TYPE),
        },
        w_name,
        w_dict: w_dict_object,
        w_initialdict: PY_NULL,
        startup_called: false,
        lifeline: PY_NULL,
    }
}

/// Get the module name.
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_get_name(obj: PyObjectRef) -> PyObjectRef {
    let module = &*(obj as *const Module);
    module.w_name
}

/// Replace the wrapped module name (`module.py:22 self.w_name = w_name`). Used
/// by `module.__init__(name, doc)` after `module.__new__` allocates an
/// anonymous module. Barrier first, as the emitted `COND_CALL_GC_WB`
/// precedes its `SETFIELD_GC`; an immortal holder is enrolled in
/// `prebuilt_root_objects` (`incminimark.py` `remember_young_pointer`).
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_set_name(obj: PyObjectRef, w_name: PyObjectRef) {
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    let module = &mut *(obj as *mut Module);
    module.w_name = w_name;
}

/// `MixedModule.w_initialdict`.
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_get_initialdict(obj: PyObjectRef) -> PyObjectRef {
    (*(obj as *const Module)).w_initialdict
}

/// `mixedmodule.py save_module_content_for_future_reload` stores the copy.
/// Barrier first, as the emitted `COND_CALL_GC_WB` precedes its
/// `SETFIELD_GC`; an immortal holder is enrolled in `prebuilt_root_objects`
/// (`incminimark.py` `remember_young_pointer`).
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_set_initialdict(obj: PyObjectRef, w_initialdict: PyObjectRef) {
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    (*(obj as *mut Module)).w_initialdict = w_initialdict;
}

/// `Module.startup_called`.
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_startup_called(obj: PyObjectRef) -> bool {
    (*(obj as *const Module)).startup_called
}

/// `Module.init` sets `startup_called` before it runs `startup()`.
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_set_startup_called(obj: PyObjectRef) {
    (*(obj as *mut Module)).startup_called = true;
}

/// Get the aliased `W_DictObject` (`PY_NULL` when storage-only).
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_get_w_dict(obj: PyObjectRef) -> PyObjectRef {
    let module = &*(obj as *const Module);
    module.w_dict
}

/// pypy/interpreter/module.py:Module.getdictvalue —
/// `space.finditem_str(self.w_dict, attr)`.  When `w_dict` is a real
/// `W_DictObject` pyre routes through `w_dict_getitem_str` (which
/// honours the storage-proxy read-through, so storage-only Modules
/// surface storage entries via the same call).  When `w_dict` is a
/// dict subclass instance the caller must take the
/// `space.finditem_str` dispatch path itself (subclass `__getitem__`
/// override) — pyre-object can't reach the interpreter's dispatcher,
/// so we return `None` and rely on the storage fallback at the
/// caller (`eval.rs:load_global_value`).
///
/// # Safety
/// `obj` must point to a valid `Module`.
pub unsafe fn w_module_alias_getitem_str(obj: PyObjectRef, name: &str) -> Option<PyObjectRef> {
    let module = &*(obj as *const Module);
    if module.w_dict.is_null() {
        return None;
    }
    // `W_ModuleDictObject` (`module.py newdict(module=True)`) joins
    // `W_DictObject` here so `w_dict_getitem_str` (which dispatches via
    // the strategy slot) reaches both module-strategy and object-strategy
    // backings.  Subclass instances still fall through to None so the
    // caller (`eval.rs:load_global_value`) takes the
    // `space.finditem_str` dispatch path with the subclass's own
    // `__getitem__`.
    if !crate::is_dict(module.w_dict) && !crate::dictmultiobject::is_module_dict(module.w_dict) {
        return None;
    }
    crate::dictmultiobject::w_dict_getitem_str(module.w_dict, name)
}

/// Check if an object is a module.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_module(obj: PyObjectRef) -> bool {
    py_type_check(obj, &MODULE_TYPE) || py_type_check(obj, &MODULE_USER_TYPE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_create_and_check() {
        let obj = w_module_new("test_mod");
        unsafe {
            assert!(is_module(obj));
            assert!(!is_int(obj));
            let w_name = w_module_get_name(obj);
            assert_eq!(crate::w_str_get_wtf8(w_name), "test_mod");
            let header = majit_gc::header::header_of(obj as usize);
            assert!((*header).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*header).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__module.rs"
    ));
}
