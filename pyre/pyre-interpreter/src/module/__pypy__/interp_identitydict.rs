//! `pypy/module/__pypy__/interp_identitydict.py` — `W_IdentityDict`.

use pyre_object::DictStrategyMethods;
use pyre_object::PyObjectRef;
use pyre_object::identitydict::{IdentityDictStorage, IdentityDictStrategy, IdentityKey};

use crate::PyError;

/// `self.dict = {}`: identity-keyed table. The class name is unqualified so
/// `identity_dict.__module__` is `builtins`.
#[crate::pyre_class("identity_dict", user_layout)]
pub struct W_IdentityDict {
    /// `self.dict = {}`: the erased `IdentityDictStorage` table. Declared as `PyObjectRef` because that is the
    /// spelling `pyre_class` traces. The table does not move.
    dict: PyObjectRef,
}

/// The GIL makes each dict operation atomic in PyPy; the stripe does it when
/// there is no GIL.
static IDENTITY_DICT_LOCKS: pyre_object::objlock::LockFamily =
    pyre_object::objlock::LockFamily::new();

type ObjectLockGuard = pyre_object::objlock::ObjectLockGuard;

/// The guard is the zero word while `gil_disabled` is unpublished.
unsafe fn w_identity_dict_lock(obj: PyObjectRef) -> ObjectLockGuard {
    let disabled = pyre_object::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        w_identity_dict_lock_acquire(obj)
    } else {
        0
    };
    pyre_object::objlock::ObjectLockGuard::from_word(lock)
}

/// # Safety
/// `obj` must be a live `identity_dict`. The caller must release the returned
/// handle exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
unsafe fn w_identity_dict_lock_acquire(obj: PyObjectRef) -> usize {
    // The key is the instance itself: `LockFamily::acquire` then names the
    // stripe by that object's GC identity hash.
    IDENTITY_DICT_LOCKS.acquire(obj as usize)
}

pub fn identity_dict_locks_after_fork_child() {
    IDENTITY_DICT_LOCKS.after_fork_child();
}

/// `self.dict` as its table.
unsafe fn table<'a>(w_self: PyObjectRef) -> &'a mut IdentityDictStorage {
    let dict = W_IdentityDict::from_obj(w_self)
        .expect("identity_dict")
        .dict;
    unsafe { &mut *(dict as *mut IdentityDictStorage) }
}

/// `W_IdentityDict(space)`: an empty identity dict of the exact class.
pub(crate) fn new_identity_dict() -> crate::PyResult {
    allocate(pyre_object::PY_NULL)
}

fn allocate(w_subtype: PyObjectRef) -> crate::PyResult {
    let roots = pyre_object::gc_roots::push_roots();
    let subtype_slot = if w_subtype.is_null() {
        None
    } else {
        Some(roots.pin_roots(&[w_subtype]))
    };
    let dict = IdentityDictStrategy::cached().get_empty_storage() as PyObjectRef;
    if dict.is_null() {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    // `allocate` / the exact arm of `allocate_instance` copy payload refs
    // onto the stack without pinning them; the table does not move, and
    // this pin keeps it alive across the malloc.
    let dict_slot = roots.pin_roots(&[dict]);
    let w_subtype = match subtype_slot {
        Some(slot) => roots.get(slot),
        None => pyre_object::PY_NULL,
    };
    let obj = W_IdentityDict::allocate_instance(
        W_IdentityDict {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            dict: roots.get(dict_slot),
        },
        w_subtype,
    );
    if obj.is_null() {
        Err(crate::runtime_ops::fetch_memory_error())
    } else {
        Ok(obj)
    }
}

/// `OperationError(space.w_KeyError, w_key)`: normalization takes a None key as
/// no argument, a tuple as the argument list and a KeyError instance as the
/// exception itself. Done here and not through `PyError::from_type_and_value`,
/// which reads any exception instance as the already normalized value, while a
/// key can be an instance of another exception class. It is not looked inside
/// because normalization calls the exception class.
#[majit_macros::dont_look_inside]
fn raise_missing_key(w_key: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let w_key_error = pyre_object::interp_exceptions::lookup_exc_class_for_kind(
        pyre_object::interp_exceptions::ExcKind::KeyError,
    );
    let mut operr = crate::error::ExceptionNormalization::new(w_key_error, w_key);
    match operr.normalize_exception(pyre_object::PY_NULL) {
        Ok(w_value) => Err(unsafe { PyError::from_exc_object(w_value) }),
        Err(err) => Err(err),
    }
}

/// `interp_identitydict.py W_IdentityDict.descr_setitem`.
#[majit_macros::dont_look_inside]
pub(crate) fn w_identity_dict_setitem(
    w_self: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) -> Result<(), PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self, w_key, w_value]);
    // A contended stripe wait can collect: read the operands back after it.
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    unsafe { table(roots.get(base)) }.insert(IdentityKey(roots.get(base + 1)), roots.get(base + 2));
    drop(guard);
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    Ok(())
}

/// `interp_identitydict.py W_IdentityDict.descr_getitem`. `PY_NULL` is
/// absent: a `dont_look_inside` residual is one word.
#[majit_macros::dont_look_inside]
fn w_identity_dict_getitem(w_self: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self, w_key]);
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    // `IdentityKey` compares by address, so the probe runs no user code.
    let found = unsafe { table(roots.get(base)).getitem(&IdentityKey(roots.get(base + 1))) }
        .unwrap_or(pyre_object::PY_NULL);
    drop(guard);
    found
}

/// `interp_identitydict.py W_IdentityDict.descr_contains`.
#[majit_macros::dont_look_inside]
pub(crate) fn w_identity_dict_contains(w_self: PyObjectRef, w_key: PyObjectRef) -> bool {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self, w_key]);
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    let found = unsafe { table(roots.get(base)) }.contains_key(&IdentityKey(roots.get(base + 1)));
    drop(guard);
    found
}

/// `interp_identitydict.py W_IdentityDict.descr_delitem`.
#[majit_macros::dont_look_inside]
pub(crate) fn w_identity_dict_delitem(
    w_self: PyObjectRef,
    w_key: PyObjectRef,
) -> Result<(), PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self, w_key]);
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    let found = unsafe { table(roots.get(base)) }
        .remove(&IdentityKey(roots.get(base + 1)))
        .is_some();
    drop(guard);
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    if found {
        Ok(())
    } else {
        raise_missing_key(roots.get(base + 1))?;
        Ok(())
    }
}

/// `interp_identitydict.py W_IdentityDict.keys`. `PY_NULL` is a failed
/// allocation: a `dont_look_inside` residual is one word.
#[majit_macros::dont_look_inside]
fn w_identity_dict_keys(w_self: PyObjectRef) -> PyObjectRef {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self]);
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    let items: Vec<PyObjectRef> = unsafe { table(roots.get(base)) }
        .keys()
        .map(|k| k.0)
        .collect();
    drop(guard);
    pyre_object::w_list_new(items)
}

/// `interp_identitydict.py W_IdentityDict.values`. `PY_NULL` is a failed
/// allocation: a `dont_look_inside` residual is one word.
#[majit_macros::dont_look_inside]
fn w_identity_dict_values(w_self: PyObjectRef) -> PyObjectRef {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_self]);
    let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
    let items: Vec<PyObjectRef> = unsafe { table(roots.get(base)) }
        .values()
        .copied()
        .collect();
    drop(guard);
    pyre_object::w_list_new(items)
}

#[crate::pyre_methods(doc = "\
A dictionary that considers keys by object identity.
Distinct objects will have separate entries even if they
compare equal.  All objects can be used as keys, even
non-hashable ones --- but avoid using immutable objects
like integers: two int objects 42 may or may not be
internally the same object.
")]
impl W_IdentityDict {
    #[staticmethod]
    fn __new__(cls: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let roots = pyre_object::gc_roots::push_roots();
        let cls_slot = roots.pin_roots(&[cls]);
        crate::typedef::check_user_subclass(type_object(), roots.get(cls_slot))?;
        allocate(roots.get(cls_slot))
    }

    fn __len__(&self) -> i64 {
        let w_self = self as *const _ as PyObjectRef;
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[w_self]);
        let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
        let n = unsafe { table(roots.get(base)) }.len();
        drop(guard);
        n as i64
    }

    fn __contains__(&self, w_key: PyObjectRef) -> bool {
        let w_self = self as *const _ as PyObjectRef;
        w_identity_dict_contains(w_self, w_key)
    }

    fn __setitem__(&self, w_key: PyObjectRef, w_value: PyObjectRef) -> Result<(), PyError> {
        let w_self = self as *const _ as PyObjectRef;
        w_identity_dict_setitem(w_self, w_key, w_value)
    }

    fn __getitem__(&self, w_key: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let w_self = self as *const _ as PyObjectRef;
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[w_self, w_key]);
        let found = w_identity_dict_getitem(roots.get(base), roots.get(base + 1));
        if found.is_null() {
            raise_missing_key(roots.get(base + 1))
        } else {
            Ok(found)
        }
    }

    fn __delitem__(&self, w_key: PyObjectRef) -> Result<(), PyError> {
        let w_self = self as *const _ as PyObjectRef;
        w_identity_dict_delitem(w_self, w_key)
    }

    fn __iter__(&self) -> Result<PyObjectRef, PyError> {
        let _ = self;
        Err(PyError::type_error(
            "'identity_dict' object does not support iteration; iterate over x.keys()",
        ))
    }

    fn get(
        &self,
        w_key: PyObjectRef,
        #[default(pyre_object::w_none())] w_default: PyObjectRef,
    ) -> PyObjectRef {
        let w_self = self as *const _ as PyObjectRef;
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[w_self, w_key, w_default]);
        let found = w_identity_dict_getitem(roots.get(base), roots.get(base + 1));
        if found.is_null() {
            roots.get(base + 2)
        } else {
            found
        }
    }

    fn keys(&self) -> Result<PyObjectRef, PyError> {
        crate::runtime_ops::obj_or_memory_error(w_identity_dict_keys(
            self as *const _ as PyObjectRef,
        ))
    }

    fn values(&self) -> Result<PyObjectRef, PyError> {
        crate::runtime_ops::obj_or_memory_error(w_identity_dict_values(
            self as *const _ as PyObjectRef,
        ))
    }

    fn clear(&self) -> Result<(), PyError> {
        let w_self = self as *const _ as PyObjectRef;
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[w_self]);
        let guard = unsafe { w_identity_dict_lock(roots.get(base)) };
        unsafe { table(roots.get(base)) }.clear();
        drop(guard);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        Ok(())
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module____pypy____interp_identitydict.rs"
    ));
}
