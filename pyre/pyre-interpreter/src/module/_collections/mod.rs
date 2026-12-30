//! _collections module — PyPy: `pypy/module/_collections/`.
//!
//! Provides the C-accelerated `deque` / `defaultdict` / `OrderedDict`
//! types.  `deque` is an interp-level typed-payload `#[pyre_class]` backed
//! by the same doubly-linked list of fixed-size blocks as PyPy's `W_Deque`.
//! `defaultdict` and `OrderedDict` are
//! app-level `dict` subclasses in `app_defaultdict.py` / `app_odict.py`,
//! mirroring PyPy (neither runtime can subclass the app-level `dict` from
//! interp-level).

use crate::objspace::std::mapdict::instance_getclass;
use pyre_object::*;

const BLOCKLEN: i64 = 62;
const CENTER: i64 = (BLOCKLEN - 1) / 2;

/// `interp_deque.py Block`: links and element storage are GC-visible object
/// references, exactly like the RPython object's three attributes.
pub mod deque_block {
    use pyre_object::*;

    #[crate::pyre_class("_collections._deque_block")]
    pub struct W_DequeBlock {
        pub leftlink: PyObjectRef,
        pub rightlink: PyObjectRef,
        /// `interp_deque.py Block.data`: fixed `GcArray(GCREF)` of length
        /// `BLOCKLEN`. Tid-9 `ItemsBlock`; `block_get` / `block_set` are
        /// `getarrayitem_gc` / `setarrayitem_gc`.
        pub data: *mut ItemsBlock,
    }

    const _: () = assert!(W_DEQUEBLOCK_GC_PTR_OFFSETS.len() == 4);

    pub fn new(mut leftlink: PyObjectRef, mut rightlink: PyObjectRef) -> PyObjectRef {
        // `interp_deque.py Block.data = [None] * BLOCKLEN` rtypes as a
        // fixed list of W_Root and lowers to `malloc(GcArray, BLOCKLEN,
        // zero=True)`. Empty slots are NULL (list spare-slot convention);
        // live slots are the only readers.
        let data = pyre_object::with_roots!(leftlink, rightlink => unsafe {
            pyre_object::lltype::malloc_varsize_clear::<ItemsBlock>(super::BLOCKLEN)
        });
        if data.is_null() {
            pyre_object::object_array::items_block_alloc_failed(super::BLOCKLEN as usize);
        }
        W_DequeBlock::allocate_stable(W_DequeBlock {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            leftlink,
            rightlink,
            data,
        })
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module___collections__deque_block.rs"
        ));
    }
}

use deque_block::W_DequeBlock;

/// `interp_deque.py Lock`: a fieldless GC object used only as an identity
/// token.  It is deliberately an object, not a counter — `W_Deque.lock` and
/// each iterator hold the same token until a mutation replaces the deque field
/// with `None`, exactly like PyPy.
pub mod deque_lock {
    use pyre_object::*;

    #[crate::pyre_class("_collections._deque_lock")]
    pub struct W_DequeLock {}

    pub fn new() -> PyObjectRef {
        W_DequeLock::allocate_stable(W_DequeLock {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
        })
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module___collections__deque_lock.rs"
        ));
    }
}

/// `pypy/module/_collections/interp_deque.py` — `W_Deque` surface
/// (append / appendleft / pop / popleft / clear / extend / extendleft /
/// rotate / count / remove / reverse / index / copy + container and repr
/// protocols, with `maxlen` bounding).
// CPython 3.14 Modules/_collectionsmodule.c:collections_exec ADD_TYPEs
// deque_spec through a module heap type; the spec is immutable.
#[crate::pyre_class("collections.deque", cpython_heaptype, user_layout, weakrefable)]
pub struct W_Deque {
    leftblock: PyObjectRef,
    rightblock: PyObjectRef,
    leftindex: i64,
    rightindex: i64,
    len: i64,
    /// Bound: `-1` = unbounded, `>= 0` = the maxlen. Validated non-negative at `__init__`.
    maxlen: i64,
    /// `interp_deque.py W_Deque.lock`: `None` until observed, then a unique
    /// fieldless `Lock` identity; every mutation stores `None` again.
    lock: PyObjectRef,
}

// PyPy's deque block/endpoint transitions execute atomically under its GIL.
// The stripe covers a mutator that has dropped the GIL (see pyre_object::objlock).
static DEQUE_LOCKS: pyre_object::objlock::LockFamily = pyre_object::objlock::LockFamily::new();

type DequeGuard = pyre_object::objlock::ObjectLockGuard;

/// The guard is the zero word while `gil_disabled` is unpublished.
unsafe fn w_deque_lock(obj: PyObjectRef) -> DequeGuard {
    let disabled = pyre_object::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        w_deque_lock_acquire(obj)
    } else {
        0
    };
    pyre_object::objlock::ObjectLockGuard::from_word(lock)
}

/// # Safety
/// `obj` must be a live deque. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
unsafe fn w_deque_lock_acquire(obj: PyObjectRef) -> usize {
    // Key the stripe on the class's identity hash, which survives a move of
    // the instance or of a heap class, so every operation on one deque
    // continues to acquire the same lock after collection.
    DEQUE_LOCKS.acquire(pyre_object::mapdict::instance_getclass(obj) as usize)
}

pub fn deque_locks_after_fork_child() {
    DEQUE_LOCKS.after_fork_child();
}

fn block(block: PyObjectRef) -> &'static mut W_DequeBlock {
    W_DequeBlock::from_obj(block).expect("deque block")
}

fn block_get(block_obj: PyObjectRef, index: i64) -> PyObjectRef {
    debug_assert!((index as u64) < (BLOCKLEN as u64));
    unsafe { *items_block_items_base(block(block_obj).data).add(index as usize) }
}

fn block_set(block_obj: PyObjectRef, index: i64, value: PyObjectRef) {
    debug_assert!((index as u64) < (BLOCKLEN as u64));
    unsafe { items_block_set_ref(block(block_obj).data, index as usize, value) };
}

fn deque_len(self_obj: PyObjectRef) -> i64 {
    W_Deque::from_obj(self_obj).map(|d| d.len).unwrap_or(0)
}

/// Whether `obj` has PyPy's `W_Deque` layout, including a Python subclass
/// (`typedef.py` `_getusercls`).
pub(crate) fn is_deque(obj: PyObjectRef) -> bool {
    W_Deque::from_obj(obj).is_some()
}

/// `typedef.py _install_shortcuts` `shortcut___iter__` of a deque
/// (`W_Deque.iter`).
pub(crate) fn deque_descr_iter(obj: PyObjectRef) -> PyObjectRef {
    deque_iter::make(obj, 0)
}

/// `typedef.py _install_shortcuts` `shortcut___next__` for the exact deque
/// iterators: whether `obj` is a deque (reverse) iterator, and its
/// `descr_next`.
pub(crate) fn is_deque_iter(obj: PyObjectRef) -> bool {
    deque_iter::W_DequeIter::from_obj(obj).is_some()
}

pub(crate) fn deque_iter_descr_next(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    deque_iter::W_DequeIter::from_obj(obj)
        .expect("deque iterator")
        .__next__()
}

pub(crate) fn is_deque_rev_iter(obj: PyObjectRef) -> bool {
    deque_rev_iter::W_DequeRevIter::from_obj(obj).is_some()
}

pub(crate) fn deque_rev_iter_descr_next(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    deque_rev_iter::W_DequeRevIter::from_obj(obj)
        .expect("deque reverse iterator")
        .__next__()
}

/// `interp_deque.py W_Deque._find_or_count`: walk the blocks from the left,
/// compare every entry with `x` and check the lock after each `eq_w`.
/// Answers the first matching position (`-1` when there is none) when
/// `is_find`, otherwise the number of matches. `mutation_is_index_error`
/// picks the exception a detected mutation raises; only `remove` sets it.
fn find_or_count(
    self_obj: PyObjectRef,
    x: PyObjectRef,
    is_find: bool,
    mutation_is_index_error: bool,
) -> Result<i64, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // slot: the deque, slot + 1: the lock, slot + 2: `x`, slot + 3: the
    // current block. `getlock` and `eq_w` can collect.
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj, PY_NULL, x, PY_NULL]);
    let deque = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(slot)).expect("deque");
    let leftblock = deque.leftblock;
    let mut index = deque.leftindex;
    pyre_object::gc_roots::shadow_stack_set(slot + 3, leftblock);
    let lock = getlock(pyre_object::gc_roots::shadow_stack_get(slot));
    pyre_object::gc_roots::shadow_stack_set(slot + 1, lock);
    let len = deque_len(pyre_object::gc_roots::shadow_stack_get(slot));
    let mut result = 0i64;
    for i in 0..len {
        let w_item = block_get(pyre_object::gc_roots::shadow_stack_get(slot + 3), index);
        let equal =
            crate::baseobjspace::eq_w(w_item, pyre_object::gc_roots::shadow_stack_get(slot + 2))?;
        if !lock_valid(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
        ) {
            let message = "deque mutated during iteration";
            return Err(if mutation_is_index_error {
                crate::PyError::index_error(message)
            } else {
                crate::PyError::runtime_error(message)
            });
        }
        if is_find {
            if equal {
                return Ok(i);
            }
        } else {
            result += equal as i64;
        }
        // Advance the block/index pair.
        index += 1;
        if index >= BLOCKLEN {
            let next = block(pyre_object::gc_roots::shadow_stack_get(slot + 3)).rightlink;
            pyre_object::gc_roots::shadow_stack_set(slot + 3, next);
            index = 0;
        }
    }
    Ok(if is_find { -1 } else { result })
}

fn clear_blocks(self_obj: PyObjectRef) {
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = pyre_object::gc_roots::shadow_stack_len();
    let self_obj = pyre_object::gc_roots::pin_root(self_obj);
    let _deque_guard = unsafe { w_deque_lock(self_obj) };
    let self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let new_block = deque_block::new(PY_NULL, PY_NULL);
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    deque.leftblock = new_block;
    deque.rightblock = new_block;
    deque.leftindex = CENTER + 1;
    deque.rightindex = CENTER;
    deque.len = 0;
    modified(self_obj);
}

/// `W_Deque(space)` with `maxlen` set: an empty exact deque on one fresh
/// block.
fn new_deque(maxlen: i64) -> PyObjectRef {
    let initial_block = deque_block::new(PY_NULL, PY_NULL);
    W_Deque::allocate_instance(
        W_Deque {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            leftblock: initial_block,
            rightblock: initial_block,
            leftindex: CENTER + 1,
            rightindex: CENTER,
            len: 0,
            maxlen,
            lock: PY_NULL,
            lifeline: PY_NULL,
        },
        PY_NULL,
    )
}

/// `interp_deque.py modified`: invalidate the current identity token.
fn modified(self_obj: PyObjectRef) {
    let base = self_obj as *mut W_Deque;
    if base.is_null() {
        return;
    }
    unsafe { (*base).lock = PY_NULL };
}

/// `interp_deque.py getlock`: lazily install and return one identity token.
///
/// This STORES into `self.lock` on the first call, exactly as upstream's
/// `self.lock = Lock()` does, so every method that reaches it owns the deque
/// mutably — `_find_or_count`, `index`, `iter` and `compare` all call
/// `self.getlock()` upstream.  A `&self` receiver here would let rustc mark
/// the parameter `noalias readonly` and then store through it.
fn getlock(self_obj: PyObjectRef) -> PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj]);
    // A contended stripe wait may collect: pin the deque before the wait and reload after it.
    let _deque_guard = unsafe { w_deque_lock(pyre_object::gc_roots::shadow_stack_get(slot)) };
    getlock_unlocked(pyre_object::gc_roots::shadow_stack_get(slot))
}

fn getlock_unlocked(self_obj: PyObjectRef) -> PyObjectRef {
    let base = self_obj as *mut W_Deque;
    if base.is_null() {
        return PY_NULL;
    }
    let current = unsafe { (*base).lock };
    if !current.is_null() {
        return current;
    }
    let token = deque_lock::new();
    unsafe { (*base).lock = token };
    token
}

/// `lock is not self.lock` — the identity test inside `interp_deque.py`'s
/// `checklock`, split out so the raise can stay in the caller.
// Keep the native interpreter's post-callback read out of the caller's alias
// scope.  This is not a JIT opacity hint: source translation still sees the
// ordinary field read below, exactly like PyPy's `lock is self.lock`.
#[inline(never)]
fn lock_valid(self_obj: PyObjectRef, lock: PyObjectRef) -> bool {
    let current = if self_obj.is_null() {
        PY_NULL
    } else {
        unsafe { (*(self_obj as *const W_Deque)).lock }
    };
    current == lock
}

/// `interp_deque.py checklock` — raise `RuntimeError` if the deque was
/// mutated since `lock` was taken.
fn checklock(self_obj: PyObjectRef, lock: PyObjectRef) -> Result<(), crate::PyError> {
    if !lock_valid(self_obj, lock) {
        return Err(crate::PyError::runtime_error(
            "deque mutated during iteration",
        ));
    }
    Ok(())
}

/// `self.maxlen`: `None` (unbounded) or a non-negative bound.  The
/// bound is validated non-negative at construction, so the stored
/// value is read back directly.
fn maxlen_bound(self_obj: PyObjectRef) -> Option<usize> {
    let m = W_Deque::from_obj(self_obj)?.maxlen;
    if m < 0 { None } else { Some(m as usize) }
}

fn maxlen_obj(self_obj: PyObjectRef) -> PyObjectRef {
    match W_Deque::from_obj(self_obj) {
        Some(d) if d.maxlen >= 0 => w_int_new(d.maxlen),
        _ => w_none(),
    }
}

/// `dequerepr` item-list body. The name and maxlen are formatted after
/// `repr_leave`.
fn deque_repr_items_inner(
    self_obj: PyObjectRef,
) -> Result<rustpython_wtf8::Wtf8Buf, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // slot: the deque, slot + 1: its iterator. `iter`, `next` and each
    // item's `repr` can collect.
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj, PY_NULL]);
    let w_iter = crate::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(slot))?;
    pyre_object::gc_roots::shadow_stack_set(slot + 1, w_iter);
    let mut listrepr = rustpython_wtf8::Wtf8Buf::new();
    listrepr.push_str("[");
    let mut first = true;
    loop {
        let w_x = match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(slot + 1))
        {
            Ok(w_x) => w_x,
            Err(error) => {
                let (stop_iteration, error) = error.matches_stop_iteration_keep();
                if stop_iteration {
                    break;
                }
                return Err(error);
            }
        };
        if !first {
            listrepr.push_str(", ");
        }
        first = false;
        listrepr.push_wtf8(&unsafe { crate::py_repr_wtf8(w_x) }?);
    }
    listrepr.push_str("]");
    Ok(listrepr)
}

// Re-exported so `build_gc` can register the traced fields of the two deque
// iterators.
pub use deque_iter::W_DequeIter;
pub use deque_rev_iter::W_DequeRevIter;

// `W_DequeIter`: the iterator owns the deque, current position, number
// of remaining entries, and a snapshot of the deque mutation lock.
pub mod deque_iter {
    use super::{BLOCKLEN, W_Deque, block, block_get, getlock, instance_getclass, lock_valid};
    use pyre_object::*;

    // `collections_exec` ADD_TYPEs dequeiter_spec as an immutable heap type.
    #[crate::pyre_class("collections._deque_iterator", cpython_heaptype)]
    pub struct W_DequeIter {
        deque: PyObjectRef,
        block: PyObjectRef,
        index: i64,
        counter: i64,
        lock: PyObjectRef,
    }

    fn constructor_args(args: &[PyObjectRef]) -> Result<(PyObjectRef, i64), crate::PyError> {
        // `__new__`'s descriptor ABI leaves the requested class at the front
        // of the varargs slice (the typed `_cls` slot is the descriptor
        // receiver).  PyPy's W_DequeIter__new__ starts parsing after it.
        let positional = args.get(1..).unwrap_or(&[]);
        if positional.is_empty() || positional.len() > 2 {
            return Err(crate::PyError::type_error(format!(
                "_deque_iterator expected 1 or 2 arguments, got {}",
                positional.len()
            )));
        }
        let mut deque = positional[0];
        if W_Deque::from_obj(deque).is_none() {
            let name = crate::type_methods::clinic_arg_type_name(deque);
            return Err(crate::PyError::type_error(format!(
                "must be collections.deque, not {name}"
            )));
        }
        let index = match positional.get(1) {
            Some(&value) => {
                pyre_object::with_roots!(deque => crate::builtins::space_index_w(value))?
            }
            None => 0,
        };
        Ok((deque, index))
    }

    #[crate::pyre_methods]
    impl W_DequeIter {
        #[staticmethod]
        fn __new__(_cls: PyObjectRef, args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
            let (deque, requested) = constructor_args(args)?;
            Ok(make(deque, requested))
        }

        fn __iter__(&self) -> PyObjectRef {
            self as *const W_DequeIter as PyObjectRef
        }

        fn __length_hint__(&self) -> i64 {
            self.counter.max(0)
        }

        pub(crate) fn __next__(&mut self) -> Result<PyObjectRef, crate::PyError> {
            if !lock_valid(self.deque, self.lock) {
                self.counter = 0;
                return Err(crate::PyError::runtime_error(
                    "deque mutated during iteration",
                ));
            }
            if self.counter <= 0 {
                return Err(crate::PyError::stop_iteration());
            }
            self.counter -= 1;
            let item = block_get(self.block, self.index);
            self.index += 1;
            if self.index >= BLOCKLEN {
                self.block = block(self.block).rightlink;
                self.index = 0;
            }
            Ok(item)
        }

        fn __reduce__(&self) -> PyObjectRef {
            let self_obj = self as *const W_DequeIter as PyObjectRef;
            let _roots = pyre_object::gc_roots::push_roots();
            let self_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(self_obj);
            let ty =
                unsafe { instance_getclass(pyre_object::gc_roots::shadow_stack_get(self_slot)) };
            let ty_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(ty);
            let deque = unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(self_slot) as *const W_DequeIter)).deque
            };
            let deque_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(deque);
            let counter = unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(self_slot) as *const W_DequeIter))
                    .counter
            };
            let consumed = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(deque_slot))
                .map(|deque| deque.len - counter)
                .unwrap_or(0);
            let consumed_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_int_new(consumed));
            let state = w_tuple_new_from_slice(&[
                pyre_object::gc_roots::shadow_stack_get(deque_slot),
                pyre_object::gc_roots::shadow_stack_get(consumed_slot),
            ]);
            let state_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(state);
            w_tuple_new_from_slice(&[
                pyre_object::gc_roots::shadow_stack_get(ty_slot),
                pyre_object::gc_roots::shadow_stack_get(state_slot),
            ])
        }
    }

    pub fn make(deque: PyObjectRef, requested: i64) -> PyObjectRef {
        let _ = type_object();
        // `W_DequeIter.__init__` receives an already-checked W_Deque and reads
        // these attributes directly; do not manufacture an Option/tuple
        // side-shape that has no counterpart in the RPython graph.
        let deque_ref = unsafe { &*(deque as *const W_Deque) };
        let len = deque_ref.len;
        let mut block_obj = deque_ref.leftblock;
        let mut index = deque_ref.leftindex;
        let mut counter = len;
        // `W_DequeIter._move_to`: a negative pickle index leaves the freshly
        // initialized iterator alone; a live position is located in one step.
        if requested >= 0 {
            counter = len - requested;
            if counter > 0 {
                (block_obj, index) = super::locate(deque, requested);
            }
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let deque_slot = pyre_object::gc_roots::pin_roots(&[deque, block_obj]);
        let block_slot = deque_slot + 1;
        let lock = getlock(pyre_object::gc_roots::shadow_stack_get(deque_slot));
        // `malloc_typed_managed` does not collect; the iterator can move at the
        // next minor collection, like every other sequence iterator.
        lltype::malloc_typed_managed(W_DequeIter {
            ob: PyObject {
                ob_type: &DEQUEITER_TYPE as *const PyType,
                w_class: pyobject::get_instantiate(&DEQUEITER_TYPE),
            },
            deque: pyre_object::gc_roots::shadow_stack_get(deque_slot),
            block: pyre_object::gc_roots::shadow_stack_get(block_slot),
            index,
            counter,
            lock,
        }) as PyObjectRef
    }

    pub fn public_type() -> PyObjectRef {
        let ty = type_object();
        // `interp_deque.py`: W_DequeIter.typedef explicitly sets
        // acceptable_as_base_class=False.
        unsafe { pyre_object::w_type_set_acceptable_as_base_class(ty, false) };
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module___collections__deque_iter.rs"
        ));
    }
}

// PyPy `W_DequeRevIter`, with the same state shape and reverse indexing into
// pyre's list-backed deque payload.
pub mod deque_rev_iter {
    use super::{BLOCKLEN, W_Deque, block, block_get, getlock, instance_getclass, lock_valid};
    use pyre_object::*;

    // `collections_exec` ADD_TYPEs dequereviter_spec as an immutable heap type.
    #[crate::pyre_class("collections._deque_reverse_iterator", cpython_heaptype)]
    pub struct W_DequeRevIter {
        deque: PyObjectRef,
        block: PyObjectRef,
        index: i64,
        counter: i64,
        lock: PyObjectRef,
    }

    #[crate::pyre_methods]
    impl W_DequeRevIter {
        #[staticmethod]
        fn __new__(_cls: PyObjectRef, args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
            let positional = args.get(1..).unwrap_or(&[]);
            if positional.is_empty() || positional.len() > 2 {
                return Err(crate::PyError::type_error(format!(
                    "_deque_reverse_iterator expected 1 or 2 arguments, got {}",
                    positional.len()
                )));
            }
            let mut deque = positional[0];
            if W_Deque::from_obj(deque).is_none() {
                let name = crate::type_methods::clinic_arg_type_name(deque);
                return Err(crate::PyError::type_error(format!(
                    "must be collections.deque, not {name}"
                )));
            }
            let requested = match positional.get(1) {
                Some(&value) => {
                    pyre_object::with_roots!(deque => crate::builtins::space_index_w(value))?
                }
                None => 0,
            };
            Ok(make(deque, requested))
        }

        fn __iter__(&self) -> PyObjectRef {
            self as *const W_DequeRevIter as PyObjectRef
        }

        fn __length_hint__(&self) -> i64 {
            self.counter.max(0)
        }

        pub(crate) fn __next__(&mut self) -> Result<PyObjectRef, crate::PyError> {
            if !lock_valid(self.deque, self.lock) {
                self.counter = 0;
                return Err(crate::PyError::runtime_error(
                    "deque mutated during iteration",
                ));
            }
            if self.counter <= 0 {
                return Err(crate::PyError::stop_iteration());
            }
            self.counter -= 1;
            let item = block_get(self.block, self.index);
            self.index -= 1;
            if self.index < 0 {
                self.block = block(self.block).leftlink;
                self.index = BLOCKLEN - 1;
            }
            Ok(item)
        }

        fn __reduce__(&self) -> PyObjectRef {
            let self_obj = self as *const W_DequeRevIter as PyObjectRef;
            let _roots = pyre_object::gc_roots::push_roots();
            let self_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(self_obj);
            let ty =
                unsafe { instance_getclass(pyre_object::gc_roots::shadow_stack_get(self_slot)) };
            let ty_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(ty);
            let deque = unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(self_slot) as *const W_DequeRevIter))
                    .deque
            };
            let deque_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(deque);
            let counter = unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(self_slot) as *const W_DequeRevIter))
                    .counter
            };
            let consumed = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(deque_slot))
                .map(|deque| deque.len - counter)
                .unwrap_or(0);
            let consumed_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_int_new(consumed));
            let state = w_tuple_new_from_slice(&[
                pyre_object::gc_roots::shadow_stack_get(deque_slot),
                pyre_object::gc_roots::shadow_stack_get(consumed_slot),
            ]);
            let state_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(state);
            w_tuple_new_from_slice(&[
                pyre_object::gc_roots::shadow_stack_get(ty_slot),
                pyre_object::gc_roots::shadow_stack_get(state_slot),
            ])
        }
    }

    pub fn make(deque: PyObjectRef, requested: i64) -> PyObjectRef {
        let _ = type_object();
        // PyPy's reverse iterator likewise reads its checked deque directly.
        let deque_ref = unsafe { &*(deque as *const W_Deque) };
        let len = deque_ref.len;
        let mut block_obj = deque_ref.rightblock;
        let mut index = deque_ref.rightindex;
        let mut counter = len;
        // `W_DequeRevIter._move_to` locates from the left using the remaining
        // length, rather than maintaining a second reverse block walk.
        if requested >= 0 {
            counter = len - requested;
            if counter > 0 {
                (block_obj, index) = super::locate(deque, counter - 1);
            }
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let deque_slot = pyre_object::gc_roots::pin_roots(&[deque, block_obj]);
        let block_slot = deque_slot + 1;
        let lock = getlock(pyre_object::gc_roots::shadow_stack_get(deque_slot));
        // `malloc_typed_managed` does not collect; the iterator can move at the
        // next minor collection, like every other sequence iterator.
        lltype::malloc_typed_managed(W_DequeRevIter {
            ob: PyObject {
                ob_type: &DEQUEREVITER_TYPE as *const PyType,
                w_class: pyobject::get_instantiate(&DEQUEREVITER_TYPE),
            },
            deque: pyre_object::gc_roots::shadow_stack_get(deque_slot),
            block: pyre_object::gc_roots::shadow_stack_get(block_slot),
            index,
            counter,
            lock,
        }) as PyObjectRef
    }

    pub fn public_type() -> PyObjectRef {
        let ty = type_object();
        // `interp_deque.py`: W_DequeRevIter.typedef explicitly sets
        // acceptable_as_base_class=False.
        unsafe { pyre_object::w_type_set_acceptable_as_base_class(ty, false) };
        ty
    }

    #[cfg(majit_fnaddr_fragments)]
    pub(crate) mod __majit_fnaddr {
        include!(concat!(
            env!("MAJIT_FNADDR_PUBLICATION_DIR"),
            "/pyre_interpreter__module___collections__deque_rev_iter.rs"
        ));
    }
}

/// `interp_deque.py W_Deque._extend`: iterate `iterable` and append every
/// item on the right (`is_extend_right`) or on the left, one at a time.
/// Extending a deque by itself first copies it into a list.
pub fn extend_from_iterable(
    self_obj: PyObjectRef,
    iterable: PyObjectRef,
    is_extend_right: bool,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // slot: the deque, slot + 1: the iterable, then its iterator. `list`,
    // `iter`, `next` and every append can collect.
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj, iterable]);
    if crate::baseobjspace::is_w(
        pyre_object::gc_roots::shadow_stack_get(slot),
        pyre_object::gc_roots::shadow_stack_get(slot + 1),
    ) {
        let w_list_type = crate::typedef::gettypeobject(&pyre_object::pyobject::LIST_TYPE);
        let w_list = crate::call::call_function_impl_result(
            w_list_type,
            &[pyre_object::gc_roots::shadow_stack_get(slot + 1)],
        )?;
        pyre_object::gc_roots::shadow_stack_set(slot + 1, w_list);
    }
    let w_iter = crate::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(slot + 1))?;
    pyre_object::gc_roots::shadow_stack_set(slot + 1, w_iter);
    loop {
        let w_obj =
            match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(slot + 1)) {
                Ok(w_obj) => w_obj,
                Err(error) => {
                    let (stop_iteration, error) = error.matches_stop_iteration_keep();
                    if stop_iteration {
                        break;
                    }
                    return Err(error);
                }
            };
        let deque = pyre_object::gc_roots::shadow_stack_get(slot);
        // interp_deque.py:_extend keeps `is_extend_right` as the green
        // direction and performs the direct append/appendleft dispatch in
        // the loop.  Preserve that shape instead of passing a Rust function
        // pointer, which invents an indirect call that RPython never has.
        if is_extend_right {
            append_right(deque, w_obj);
        } else {
            append_left(deque, w_obj);
        }
    }
    Ok(())
}

/// `W_Deque.append` + `trimleft`, ported from `interp_deque.py`.
fn append_right(self_obj: PyObjectRef, item: PyObjectRef) {
    let _roots = pyre_object::gc_roots::push_roots();
    // root_base: the deque, root_base + 1: the item. Both are written before
    // the slots are normalized: the caller may hold the item nowhere else
    // (`_extend` takes it from `next`, `rotate` from a pop).
    let root_base = pyre_object::gc_roots::pin_roots(&[self_obj, item]);
    let self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let _deque_guard = unsafe { w_deque_lock(self_obj) };
    let mut self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let item = pyre_object::gc_roots::shadow_stack_get(root_base + 1);
    let mut ri = W_Deque::from_obj(self_obj).expect("deque").rightindex + 1;
    if ri >= BLOCKLEN {
        let old_right = W_Deque::from_obj(self_obj).expect("deque").rightblock;
        let old_right = pyre_object::gc_roots::pin_root(old_right);
        let new_right = deque_block::new(old_right, PY_NULL);
        self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
        let old_right = pyre_object::gc_roots::shadow_stack_get(root_base + 2);
        block(old_right).rightlink = new_right;
        W_Deque::from_obj(self_obj).expect("deque").rightblock = new_right;
        ri = 0;
    }
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    deque.rightindex = ri;
    block_set(
        deque.rightblock,
        ri,
        pyre_object::gc_roots::shadow_stack_get(root_base + 1),
    );
    deque.len += 1;
    if maxlen_bound(self_obj).is_some_and(|maxlen| deque.len > maxlen as i64) {
        let _ = pop_left(self_obj).expect("trimleft on non-empty deque");
    }
    modified(self_obj);
}

fn append_left(self_obj: PyObjectRef, item: PyObjectRef) {
    let _roots = pyre_object::gc_roots::push_roots();
    // root_base: the deque, root_base + 1: the item. Both are written before
    // the slots are normalized: the caller may hold the item nowhere else
    // (`_extend` takes it from `next`, `rotate` from a pop).
    let root_base = pyre_object::gc_roots::pin_roots(&[self_obj, item]);
    let self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let _deque_guard = unsafe { w_deque_lock(self_obj) };
    let mut self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let item = pyre_object::gc_roots::shadow_stack_get(root_base + 1);
    let mut li = W_Deque::from_obj(self_obj).expect("deque").leftindex - 1;
    if li < 0 {
        let old_left = W_Deque::from_obj(self_obj).expect("deque").leftblock;
        let old_left = pyre_object::gc_roots::pin_root(old_left);
        let new_left = deque_block::new(PY_NULL, old_left);
        self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
        let old_left = pyre_object::gc_roots::shadow_stack_get(root_base + 2);
        block(old_left).leftlink = new_left;
        W_Deque::from_obj(self_obj).expect("deque").leftblock = new_left;
        li = BLOCKLEN - 1;
    }
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    deque.leftindex = li;
    block_set(
        deque.leftblock,
        li,
        pyre_object::gc_roots::shadow_stack_get(root_base + 1),
    );
    deque.len += 1;
    if maxlen_bound(self_obj).is_some_and(|maxlen| deque.len > maxlen as i64) {
        let _ = pop_right(self_obj).expect("trimright on non-empty deque");
    }
    modified(self_obj);
}

fn pop_right(self_obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = pyre_object::gc_roots::shadow_stack_len();
    let self_obj = pyre_object::gc_roots::pin_root(self_obj);
    let _deque_guard = unsafe { w_deque_lock(self_obj) };
    let self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    if deque.len == 0 {
        return Err(crate::PyError::index_error("pop from an empty deque"));
    }
    deque.len -= 1;
    let item = block_get(deque.rightblock, deque.rightindex);
    block_set(deque.rightblock, deque.rightindex, PY_NULL);
    let mut ri = deque.rightindex - 1;
    if ri < 0 {
        if deque.len == 0 {
            deque.leftindex = CENTER + 1;
            ri = CENTER;
        } else {
            let old_right = deque.rightblock;
            let new_right = block(old_right).leftlink;
            deque.rightblock = new_right;
            block(new_right).rightlink = PY_NULL;
            ri = BLOCKLEN - 1;
        }
    }
    deque.rightindex = ri;
    modified(self_obj);
    Ok(item)
}

fn pop_left(self_obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = pyre_object::gc_roots::shadow_stack_len();
    let self_obj = pyre_object::gc_roots::pin_root(self_obj);
    let _deque_guard = unsafe { w_deque_lock(self_obj) };
    let self_obj = pyre_object::gc_roots::shadow_stack_get(root_base);
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    if deque.len == 0 {
        return Err(crate::PyError::index_error("pop from an empty deque"));
    }
    deque.len -= 1;
    let item = block_get(deque.leftblock, deque.leftindex);
    block_set(deque.leftblock, deque.leftindex, PY_NULL);
    let mut li = deque.leftindex + 1;
    if li >= BLOCKLEN {
        if deque.len == 0 {
            li = CENTER + 1;
            deque.rightindex = CENTER;
        } else {
            let old_left = deque.leftblock;
            let new_left = block(old_left).rightlink;
            deque.leftblock = new_left;
            block(new_left).leftlink = PY_NULL;
            li = 0;
        }
    }
    deque.leftindex = li;
    modified(self_obj);
    Ok(item)
}

/// `space.decode_index4` index-only case — reject a slice with a
/// `TypeError`, route any `__index__`-able object through
/// `getindex_w`, apply the negative-index wrap and the in-range
/// check, and return the resolved element position.
fn deque_index(index: PyObjectRef, mut self_obj: PyObjectRef) -> Result<usize, crate::PyError> {
    if unsafe { pyre_object::is_slice(index) } {
        return Err(crate::PyError::type_error("deque[:] is not supported"));
    }
    let mut idx = pyre_object::with_roots!(self_obj => crate::builtins::getindex_w(index))?;
    // PyPy `decode_index4(w_index, self)` bounds the converted index against
    // the deque as it stands *after* `__index__` ran.  Read the owner directly
    // at that point, rather than manufacturing a closure for the length read,
    // so the translated graph keeps PyPy's ordinary owner/value shape.
    let len = deque_len(self_obj);
    if idx < 0 {
        idx += len;
    }
    if idx < 0 || idx >= len {
        return Err(crate::PyError::index_error("index out of range"));
    }
    Ok(idx as usize)
}

/// Re-bound a converted index against the deque as it stands *under* the
/// stripe guard.
///
/// `deque_index` bounds against the length it read while `__index__` was still
/// running, so by the time the guard is held another thread may have shortened
/// the deque. `locate` would then walk past the end of the chain and
/// `Vec::remove` would panic instead of raising, so every indexed accessor
/// re-checks here before it addresses storage.
fn check_index_under_guard(self_obj: PyObjectRef, idx: i64) -> Result<(), crate::PyError> {
    if idx < 0 || idx >= deque_len(self_obj) {
        return Err(crate::PyError::index_error("index out of range"));
    }
    Ok(())
}

/// `W_Deque.locate`: choose the nearer endpoint and walk whole blocks.
pub fn locate(self_obj: PyObjectRef, mut index: i64) -> (PyObjectRef, i64) {
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    if index < (deque.len >> 1) {
        index += deque.leftindex;
        let mut block_obj = deque.leftblock;
        while index >= BLOCKLEN {
            block_obj = block(block_obj).rightlink;
            index -= BLOCKLEN;
        }
        (block_obj, index)
    } else {
        index = index - deque.len + 1 + deque.rightindex;
        let mut block_obj = deque.rightblock;
        while index < 0 {
            block_obj = block(block_obj).leftlink;
            index += BLOCKLEN;
        }
        (block_obj, index)
    }
}

/// `W_Deque.compare`: `NotImplemented` unless the other operand has the
/// deque layout, then `space.compare_by_iteration`.
pub fn deque_compare(
    self_obj: PyObjectRef,
    other: PyObjectRef,
    op: crate::baseobjspace::CompareOp,
) -> Result<PyObjectRef, crate::PyError> {
    if !is_deque(other) {
        return Ok(pyre_object::w_not_implemented());
    }
    crate::baseobjspace::compare_by_iteration(self_obj, other, op)
}

/// `interp_deque.py W_Deque.imul` once the count is unwrapped: an empty
/// deque or `* 1` is the deque itself, a count `<= 0` clears it, and
/// otherwise a copy of the deque is appended `num - 1` times. Every append
/// trims to `maxlen`.
fn inplace_repeat(self_obj: PyObjectRef, num: i64) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // slot: the deque, slot + 1: the copy.
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj, PY_NULL]);
    // Only deque iterators and appends run below, never Python, so the
    // stripe covers the whole repeat. A contended stripe wait may collect:
    // pin the deque before the wait and reload after it.
    let _deque_guard = unsafe { w_deque_lock(pyre_object::gc_roots::shadow_stack_get(slot)) };
    let len = deque_len(pyre_object::gc_roots::shadow_stack_get(slot));
    if len == 0 || num == 1 {
        return Ok(pyre_object::gc_roots::shadow_stack_get(slot));
    }
    if num <= 0 {
        clear_blocks(pyre_object::gc_roots::shadow_stack_get(slot));
        return Ok(pyre_object::gc_roots::shadow_stack_get(slot));
    }
    // `ovfcheck(self.len * num)` raises MemoryError. `ovfcheck` guards the
    // machine-signed word, so on a 32-bit target the edge is `isize::MAX`.
    let Some(product) = len.checked_mul(num) else {
        return Err(crate::PyError::memory_error(""));
    };
    if product > isize::MAX as i64 {
        return Err(crate::PyError::memory_error(""));
    }
    let maxlen = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(slot))
        .expect("deque")
        .maxlen;
    let copy = new_deque(maxlen);
    pyre_object::gc_roots::shadow_stack_set(slot + 1, copy);
    let w_iter = deque_iter::make(pyre_object::gc_roots::shadow_stack_get(slot), 0);
    extend_from_iterable(
        pyre_object::gc_roots::shadow_stack_get(slot + 1),
        w_iter,
        true,
    )?;
    for _ in 0..num - 1 {
        extend_from_iterable(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
            true,
        )?;
    }
    Ok(pyre_object::gc_roots::shadow_stack_get(slot))
}

/// `W_Deque.mul`.
pub fn deque_repeat(self_obj: PyObjectRef, n: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    // PyPy's W_Deque.mul receives `w_int` and starts with `space.int_w`.
    // CPython v3.14.6 routes the public sq_repeat slot through
    // abstract.c sequence_repeat first, so only __index__ is admitted and an
    // oversized result names an index-sized integer.  Keep PyPy's body below
    // after applying that observable gateway contract.
    let _roots = pyre_object::gc_roots::push_roots();
    let roots = pyre_object::gc_roots::pin_roots(&[self_obj, n]);
    let w_count =
        crate::baseobjspace::getindex_repeat(pyre_object::gc_roots::shadow_stack_get(roots + 1))?;
    let num = crate::baseobjspace::int_w(w_count)?;
    // [3.15-spec] `deque_repeat` repeats a `deque_copy` of the receiver in
    // place, so a subclass answers its own type; `interp_deque.py
    // W_Deque.mul` extends a fresh exact `W_Deque` `num` times. Evidence:
    // `type(Sub([1]) * 2)` is `Sub` on 3.15.0 and `deque` on pypy3. The
    // repeat itself is `W_Deque.imul`.
    let copy = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(roots))
        .expect("deque")
        .copy()?;
    inplace_repeat(copy, num)
}

pub fn reverse_unlocked(self_obj: PyObjectRef) {
    let deque = W_Deque::from_obj(self_obj).expect("deque");
    let mut li = deque.leftindex;
    let mut lb = deque.leftblock;
    let mut ri = deque.rightindex;
    let mut rb = deque.rightblock;
    for _ in 0..(deque.len >> 1) {
        let left = block_get(lb, li);
        let right = block_get(rb, ri);
        block_set(lb, li, right);
        block_set(rb, ri, left);
        li += 1;
        if li >= BLOCKLEN {
            lb = block(lb).rightlink;
            li = 0;
        }
        ri -= 1;
        if ri < 0 {
            rb = block(rb).leftlink;
            ri = BLOCKLEN - 1;
        }
    }
}

fn getitem_unlocked(self_obj: PyObjectRef, idx: i64) -> Result<PyObjectRef, crate::PyError> {
    check_index_under_guard(self_obj, idx)?;
    let (block_obj, block_index) = locate(self_obj, idx);
    Ok(block_get(block_obj, block_index))
}

fn setitem_unlocked(
    self_obj: PyObjectRef,
    idx: i64,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    check_index_under_guard(self_obj, idx)?;
    let (block_obj, block_index) = locate(self_obj, idx);
    block_set(block_obj, block_index, value);
    Ok(())
}

fn rotate_unlocked(self_obj: PyObjectRef, n: i64) {
    let _roots = pyre_object::gc_roots::push_roots();
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj]);
    let len = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(slot))
        .expect("deque")
        .len;
    if len <= 1 {
        return;
    }
    let halflen = len >> 1;
    let mut n = n;
    if n > halflen || n < -halflen {
        // `n %= len` (`rint.py ll_int_py_mod`).
        n = pyre_object::rint::ll_int_py_mod(n, len);
        if n > halflen {
            n -= len;
        }
    }
    let mut i = 0;
    while i < n {
        let item = pop_right(pyre_object::gc_roots::shadow_stack_get(slot))
            .expect("rotate on a deque of len > 1");
        append_left(pyre_object::gc_roots::shadow_stack_get(slot), item);
        i += 1;
    }
    while i > n {
        let item = pop_left(pyre_object::gc_roots::shadow_stack_get(slot))
            .expect("rotate on a deque of len > 1");
        append_right(pyre_object::gc_roots::shadow_stack_get(slot), item);
        i -= 1;
    }
}

fn insert_unlocked(
    self_obj: PyObjectRef,
    index: i64,
    x: PyObjectRef,
) -> Result<(), crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj, x]);
    let n = W_Deque::from_obj(pyre_object::gc_roots::shadow_stack_get(slot))
        .expect("deque")
        .len;
    if maxlen_bound(pyre_object::gc_roots::shadow_stack_get(slot)).is_some_and(|m| n as usize >= m)
    {
        return Err(crate::PyError::index_error(
            "deque already at its maximum size",
        ));
    }
    if index >= n {
        append_right(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
        );
        return Ok(());
    }
    if index <= -n || index == 0 {
        append_left(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
        );
        return Ok(());
    }
    rotate_unlocked(pyre_object::gc_roots::shadow_stack_get(slot), -index);
    if index < 0 {
        append_right(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
        );
    } else {
        append_left(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 1),
        );
    }
    rotate_unlocked(pyre_object::gc_roots::shadow_stack_get(slot), index);
    Ok(())
}

/// `W_Deque.del_item`: rotate the item to the left end, pop it, rotate back.
fn del_item_unlocked(self_obj: PyObjectRef, i: i64) {
    let _roots = pyre_object::gc_roots::push_roots();
    let slot = pyre_object::gc_roots::pin_roots(&[self_obj]);
    rotate_unlocked(pyre_object::gc_roots::shadow_stack_get(slot), -i);
    let _ =
        pop_left(pyre_object::gc_roots::shadow_stack_get(slot)).expect("del_item on a valid index");
    rotate_unlocked(pyre_object::gc_roots::shadow_stack_get(slot), i);
}

// [3.14-spec] PyPy `W_Deque.typedef` owns the older constructor-oriented doc;
// CPython 3.14 `_collectionsmodule.c` `deque_init__doc__` is the observable
// type doc.  Keep PyPy's TypeDef owner and project only that string.
#[crate::pyre_methods(
    doc = "A list-like sequence optimized for data accesses near its endpoints.",
    weakrefable,
    unhashable
)]
impl W_Deque {
    // `deque_new` allocates an empty unbounded payload; the construction
    // arguments (`iterable`, `maxlen`) are consumed by `__init__`, so they
    // are accepted and ignored here — the type-call protocol forwards them
    // (and any keywords) to `__new__` as well.
    #[staticmethod]
    fn __new__(cls: PyObjectRef, _args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
        // Construction arguments are consumed/validated by `__init__`; accept
        // (and ignore) any positional or keyword args here via the whole-slice
        // catch-all so a subclass with its own `__init__` keyword parameters
        // does not trip an unknown-keyword error in `__new__`.
        let _ = _args;
        // `objspace.py` `allocate_instance` validates the requested subtype.
        // The builtin is the base layout; a subclass is `typedef.py`
        // `_getusercls` (`interp_deque.py` `W_Deque.descr__new__`).
        // `check_user_subclass` can collect. The slot is the live word;
        // this pin's argument is not read again.
        let _roots = pyre_object::gc_roots::push_roots();
        let cls_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(cls);
        crate::typedef::check_user_subclass(
            type_object(),
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        )?;
        // `deque_block::new` allocates the block and its tid-9 data array. The
        // requested class stays rooted across that allocation. The block
        // itself is `allocate_stable`, so the exact deque path can store it
        // without a reload; a subclass `allocate_instance` pins it.
        let initial_block = deque_block::new(PY_NULL, PY_NULL);
        Ok(W_Deque::allocate_instance(
            W_Deque {
                ob: pyre_object::PyObject {
                    ob_type: std::ptr::null(),
                    w_class: std::ptr::null_mut(),
                },
                leftblock: initial_block,
                rightblock: initial_block,
                leftindex: CENTER + 1,
                rightindex: CENTER,
                len: 0,
                maxlen: -1,
                lock: PY_NULL,
                lifeline: PY_NULL,
            },
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        ))
    }

    // interp_deque.py:619-620 — exact classmethod binding preserves a deque
    // subclass as the GenericAlias origin.
    #[classmethod]
    fn __class_getitem__(
        cls: PyObjectRef,
        item: PyObjectRef,
    ) -> Result<PyObjectRef, crate::PyError> {
        crate::_pypy_generic_alias::generic_alias_class_getitem(&[cls, item])
    }

    // `init(iterable=None, maxlen=None)` — remember maxlen, then
    // extend so the bound is enforced while filling.
    fn __init__(
        &mut self,
        #[default(None)] iterable: Option<PyObjectRef>,
        #[default(None)] maxlen: Option<PyObjectRef>,
    ) -> Result<(), crate::PyError> {
        // `interp_deque.py init`: `gateway_nonnegint_w(w_maxlen)` after the
        // `is_none` arm.  Conversion goes through `gateway_int_w`.
        // [3.15-spec] a negative bound is `maxlen must be non-negative`
        // (`_collectionsmodule.c deque_init`), not gateway_nonnegint_w's
        // `expected a non-negative integer`.
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        let has_iterable = iterable.is_some();
        let mut iterable_obj = iterable.unwrap_or(PY_NULL);
        let mut maxlen_obj = maxlen.unwrap_or(PY_NULL);
        let maxlen_val = if maxlen_obj.is_null() || unsafe { is_none(maxlen_obj) } {
            -1
        } else {
            let v = pyre_object::with_roots!(self_obj, iterable_obj, maxlen_obj => {
                crate::baseobjspace::gateway_int_w(maxlen_obj)
            })?;
            if v < 0 {
                return Err(crate::PyError::value_error("maxlen must be non-negative"));
            }
            v
        };
        W_Deque::from_obj(self_obj).expect("deque").maxlen = maxlen_val;
        // Reinitialize by clearing, but only when non-empty (`init`:
        // `if self.len > 0: self.clear()`). `clear_blocks` bumps the iteration lock
        // (`modified`) so an outstanding scan of an existing deque detects the
        // reset; an already-empty deque leaves `lock` untouched, so re-init
        // while iterating an empty deque yields StopIteration, not a mutation
        // RuntimeError.
        if deque_len(self_obj) > 0 {
            pyre_object::with_roots!(self_obj, iterable_obj => clear_blocks(self_obj));
        }
        if has_iterable {
            extend_from_iterable(self_obj, iterable_obj, true)?;
        }
        Ok(())
    }
    fn append(&mut self, item: PyObjectRef, __slash__: ()) {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        append_right(self_obj, item);
    }
    fn appendleft(&mut self, item: PyObjectRef, __slash__: ()) {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        append_left(self_obj, item);
    }
    fn pop(&mut self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        pop_right(self_obj)
    }
    fn popleft(&mut self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        pop_left(self_obj)
    }
    fn clear(&mut self) {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        clear_blocks(self_obj);
    }
    fn extend(&mut self, iterable: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        extend_from_iterable(self_obj, iterable, true)
    }
    fn extendleft(&mut self, iterable: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        // Each element is appended on the left, so the result is
        // the reverse of `iterable`.
        extend_from_iterable(self_obj, iterable, false)
    }
    fn count(&mut self, value: PyObjectRef, __slash__: ()) -> Result<i64, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        find_or_count(self_obj, value, false, false)
    }
    fn remove(&mut self, value: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::pin_roots(&[self_obj, PY_NULL, value]);
        // The token `_find_or_count` checks against: `getlock` answers the
        // installed token until a mutation clears it, so the re-check below
        // sees the same identity.
        let lock = getlock(pyre_object::gc_roots::shadow_stack_get(slot));
        pyre_object::gc_roots::shadow_stack_set(slot + 1, lock);
        // [3.15-spec] `deque_remove_impl` raises IndexError
        // ("deque mutated during iteration") at both mutation
        // checks. `interp_deque.py checklock` / `_find_or_count`
        // raise RuntimeError. `find_jmp` greens are `is_find` and
        // `tp`; they do not govern the exception type.
        // lib-python/3/test/test_deque.py `test_remove` accepts both.
        let i = find_or_count(
            pyre_object::gc_roots::shadow_stack_get(slot),
            pyre_object::gc_roots::shadow_stack_get(slot + 2),
            true,
            true,
        )?;
        if i < 0 {
            return Err(crate::PyError::value_error(
                "deque.remove(x): x not in deque",
            ));
        }
        // The guard cannot span the search: `eq_w` runs arbitrary Python
        // while the stripe is held. It does cover `del_item`, and the lock
        // is re-read under it so a mutation that landed after the last
        // comparison is reported rather than silently deleted at a stale
        // index.
        let _deque_guard = unsafe { w_deque_lock(pyre_object::gc_roots::shadow_stack_get(slot)) };
        let self_obj = pyre_object::gc_roots::shadow_stack_get(slot);
        if !lock_valid(self_obj, pyre_object::gc_roots::shadow_stack_get(slot + 1)) {
            return Err(crate::PyError::index_error(
                "deque mutated during iteration",
            ));
        }
        del_item_unlocked(self_obj, i);
        Ok(())
    }
    fn __contains__(&mut self, key: PyObjectRef, __slash__: ()) -> Result<bool, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        Ok(find_or_count(self_obj, key, true, false)? >= 0)
    }
    fn reverse(&mut self) {
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        // `interp_deque.py reverse`: swap entries from both endpoints without
        // invalidating iterators. No Python runs inside the swap loop, so the
        // stripe covers the whole transition.
        pyre_object::with_objlock!(w_deque_lock_acquire; self_obj => reverse_unlocked(self_obj))
    }
    fn rotate(
        &mut self,
        #[default(pyre_object::w_int_new(1))] n: PyObjectRef,
        __slash__: (),
    ) -> Result<(), crate::PyError> {
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        // Rotate right by n (negative rotates left).  The count goes
        // through `__index__` so non-integers raise `TypeError`.
        let n = pyre_object::with_roots!(self_obj => crate::builtins::getindex_w(n))?;
        // The stripe is held across the whole pop/append sequence, so no
        // other thread observes the deque half-rotated. No Python runs from
        // here on.
        pyre_object::with_objlock!(w_deque_lock_acquire; self_obj => rotate_unlocked(self_obj, n));
        Ok(())
    }
    fn insert(
        &mut self,
        index: PyObjectRef,
        mut value: PyObjectRef,
        __slash__: (),
    ) -> Result<(), crate::PyError> {
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        // `W_Deque.insert(i, x)` — the index goes through `__index__` (converted
        // before the deque is inspected), then a bounded deque that is already
        // full raises before the element is placed.
        let index =
            pyre_object::with_roots!(self_obj, value => crate::builtins::getindex_w(index))?;
        // See `rotate`: the stripe covers the whole rotate/append/rotate sequence.
        pyre_object::with_objlock!(w_deque_lock_acquire; self_obj, value => insert_unlocked(self_obj, index, value))
    }
    fn index(
        &mut self,
        x: PyObjectRef,
        start: Option<PyObjectRef>,
        stop: Option<PyObjectRef>,
    ) -> Result<i64, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        let has_start = start.is_some();
        let has_stop = stop.is_some();
        let _roots = pyre_object::gc_roots::push_roots();
        // own_base: the deque, +1: its iterator, +2: the lock, +3: start,
        // +4: stop, +5: `x`. `space.iter`, `getlock`, `getindex_w`, `next`
        // and `eq_w` can all collect.
        let own_base = pyre_object::gc_roots::pin_roots(&[
            self_obj,
            PY_NULL,
            PY_NULL,
            start.unwrap_or(PY_NULL),
            stop.unwrap_or(PY_NULL),
            x,
        ]);
        let x_slot = own_base + 5;
        let w_iter = crate::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(own_base))?;
        pyre_object::gc_roots::shadow_stack_set(own_base + 1, w_iter);
        let len = deque_len(pyre_object::gc_roots::shadow_stack_get(own_base));
        let lock = getlock(pyre_object::gc_roots::shadow_stack_get(own_base));
        pyre_object::gc_roots::shadow_stack_set(own_base + 2, lock);
        let clamp = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) };
        // `start` and `stop` are read back from their slots: `getindex_w`
        // on the first may run `__index__` and collect.
        let start = clamp(if has_start {
            crate::builtins::getindex_w(pyre_object::gc_roots::shadow_stack_get(own_base + 3))?
        } else {
            0
        });
        let stop = clamp(if has_stop {
            crate::builtins::getindex_w(pyre_object::gc_roots::shadow_stack_get(own_base + 4))?
        } else {
            len
        });
        for i in 0..len.min(stop) {
            let w_obj = match crate::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(
                own_base + 1,
            )) {
                Ok(w_obj) => w_obj,
                Err(error) => {
                    let (stop_iteration, error) = error.matches_stop_iteration_keep();
                    if stop_iteration {
                        continue;
                    }
                    return Err(error);
                }
            };
            if i < start {
                continue;
            }
            if crate::baseobjspace::eq_w(w_obj, pyre_object::gc_roots::shadow_stack_get(x_slot))? {
                return Ok(i);
            }
            checklock(
                pyre_object::gc_roots::shadow_stack_get(own_base),
                pyre_object::gc_roots::shadow_stack_get(own_base + 2),
            )?;
        }
        Err(crate::PyError::value_error(crate::display::wtf8_format!(
            unsafe {
                crate::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(x_slot))?
            },
            " is not in deque"
        )))
    }
    fn copy(&self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        // slot: the deque, slot + 1: its maxlen. `maxlen_obj` allocates and
        // the constructor runs Python.
        let slot = pyre_object::gc_roots::pin_roots(&[self_obj, PY_NULL]);
        let m = maxlen_obj(pyre_object::gc_roots::shadow_stack_get(slot));
        pyre_object::gc_roots::shadow_stack_set(slot + 1, m);
        // `type(self)(self)` or `type(self)(self, maxlen)`.
        let self_obj = pyre_object::gc_roots::shadow_stack_get(slot);
        let ty = unsafe { instance_getclass(self_obj) };
        let result = if unsafe { is_none(pyre_object::gc_roots::shadow_stack_get(slot + 1)) } {
            crate::call::call_function_impl_result(ty, &[self_obj])
        } else {
            crate::call::call_function_impl_result(
                ty,
                &[self_obj, pyre_object::gc_roots::shadow_stack_get(slot + 1)],
            )
        }?;
        // [3.15-spec] `_collectionsmodule.c deque_copy_impl` raises TypeError
        // when `type(self)(...)` answers a non-deque; `interp_deque.py
        // W_Deque.copy` returns it unchecked. Evidence: with `X.__new__`
        // answering `[42]`, `copy.copy(d)`, `d.copy()`, `d * 2` and
        // `d + deque()` raise `TypeError: X() must return a deque, not list`
        // on 3.15.0, and pypy3 answers `[42]`.
        // lib-python/3/test/test_deque.py `test_bug_31608`.
        if !is_deque(result) {
            return Err(crate::PyError::type_error(format!(
                "{}() must return a deque, not {}",
                crate::error::type_name_of(pyre_object::gc_roots::shadow_stack_get(slot)),
                crate::error::type_name_of(result),
            )));
        }
        Ok(result)
    }
    fn __copy__(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_deque.py typedef: `__copy__ = interp2app(W_Deque.copy)`.
        self.copy()
    }
    fn __reduce__(&self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        // `interp_deque.py W_Deque.reduce` / `deque___reduce___impl`:
        // `__getstate__` (method lookup), then `iter(self)`, then the
        // `((), maxlen)` / `()` argument tuple.  `args` is `((), maxlen)`
        // when the deque is bounded so the bound survives the round-trip.
        // Items ride the 4th-element iterator.
        //
        // `call_method` / `iter` run Python; the deque and every nursery
        // tuple built here have to sit on one open set.
        let _roots = pyre_object::gc_roots::push_roots();
        let self_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let self_obj = || pyre_object::gc_roots::shadow_stack_get(self_slot);
        let ty_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(unsafe { instance_getclass(self_obj()) });
        let state = crate::baseobjspace::call_method_result(self_obj(), "__getstate__", &[])?;
        let state_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(state);
        // `W_Deque.reduce` calls `space.iter(self)`, preserving subclass
        // `__iter__` overrides (including an override that raises).
        let items = crate::baseobjspace::iter(self_obj())?;
        let items_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(items);
        let m = maxlen_obj(self_obj());
        let m_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(m);
        let args_slot;
        if unsafe { is_none(pyre_object::gc_roots::shadow_stack_get(m_slot)) } {
            args_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_tuple_new_from_slice(&[]));
        } else {
            let empty_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_tuple_new_from_slice(&[]));
            let args = w_tuple_new_from_slice(&[
                pyre_object::gc_roots::shadow_stack_get(empty_slot),
                pyre_object::gc_roots::shadow_stack_get(m_slot),
            ]);
            args_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(args);
        }
        Ok(w_tuple_new_from_slice(&[
            pyre_object::gc_roots::shadow_stack_get(ty_slot),
            pyre_object::gc_roots::shadow_stack_get(args_slot),
            pyre_object::gc_roots::shadow_stack_get(state_slot),
            pyre_object::gc_roots::shadow_stack_get(items_slot),
        ]))
    }
    fn __len__(&self) -> i64 {
        let self_obj = self as *const W_Deque as PyObjectRef;
        deque_len(self_obj)
    }
    fn __iter__(&mut self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        Ok(deque_iter::make(self_obj, 0))
    }
    fn __reversed__(&mut self) -> PyObjectRef {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_rev_iter::make(self_obj, 0)
    }
    fn __getitem__(&self, key: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let mut self_obj = self as *const W_Deque as PyObjectRef;
        let idx = pyre_object::with_roots!(self_obj => deque_index(key, self_obj))? as i64;
        // `locate` walks the chain and the caller then reads through the block
        // it returns, so the pair has to exclude a concurrent mutation. The
        // index conversion runs Python and stays outside.
        pyre_object::with_objlock!(w_deque_lock_acquire; self_obj => getitem_unlocked(self_obj, idx))
    }
    fn __setitem__(
        &mut self,
        key: PyObjectRef,
        mut value: PyObjectRef,
        __slash__: (),
    ) -> Result<(), crate::PyError> {
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        let idx = pyre_object::with_roots!(self_obj, value => deque_index(key, self_obj))? as i64;
        // interp_deque.py W_Deque.setitem replaces the block entry in place
        // and deliberately does not call `modified()`: deque iterators remain
        // valid and observe subsequently assigned elements (including after
        // pickle reconstruction).
        pyre_object::with_objlock!(w_deque_lock_acquire; self_obj, value => setitem_unlocked(self_obj, idx, value))
    }
    fn __delitem__(&mut self, key: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        let idx = pyre_object::with_roots!(self_obj => deque_index(key, self_obj))?;
        // The stripe covers the whole rotate/popleft/rotate
        // of `W_Deque.del_item`.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::pin_roots(&[self_obj]);
        // A contended stripe wait may collect: pin the deque before the wait and reload after it.
        let _deque_guard = unsafe { w_deque_lock(pyre_object::gc_roots::shadow_stack_get(slot)) };
        let self_obj = pyre_object::gc_roots::shadow_stack_get(slot);
        check_index_under_guard(self_obj, idx as i64)?;
        del_item_unlocked(self_obj, idx as i64);
        Ok(())
    }
    fn __eq__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Eq)
    }
    fn __ne__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Ne)
    }
    fn __lt__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Lt)
    }
    fn __le__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Le)
    }
    fn __gt__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Gt)
    }
    fn __ge__(&mut self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        deque_compare(self_obj, value, crate::baseobjspace::CompareOp::Ge)
    }
    fn __add__(
        &self,
        mut value: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        if W_Deque::from_obj(value).is_none() {
            return Err(crate::PyError::type_error(format!(
                "can only concatenate deque (not \"{}\") to deque",
                crate::error::type_name_of(value),
            )));
        }

        // CPython 3.14 deque_concat copies the left operand, preserving its
        // concrete subtype, then extends that copy with the right deque.
        // The right deque is then read through `deque.iter()`.
        let copy = pyre_object::with_roots!(value => self.copy())?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::pin_roots(&[copy, value]);
        let w_iter = deque_iter::make(pyre_object::gc_roots::shadow_stack_get(slot + 1), 0);
        extend_from_iterable(pyre_object::gc_roots::shadow_stack_get(slot), w_iter, true)?;
        Ok(pyre_object::gc_roots::shadow_stack_get(slot))
    }
    fn __iadd__(
        &mut self,
        value: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_deque.py W_Deque.iadd: extend in place and return self.
        let mut self_obj = self as *mut W_Deque as PyObjectRef;
        pyre_object::with_roots!(self_obj => self.extend(value))?;
        Ok(self_obj)
    }
    fn __mul__(&self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        deque_repeat(self_obj, value)
    }
    fn __rmul__(&self, value: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        deque_repeat(self_obj, value)
    }
    fn __imul__(
        &mut self,
        value: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *mut W_Deque as PyObjectRef;
        // `W_Deque.imul`. As in `deque_repeat`, the public descriptor applies
        // CPython 3.14's sq_repeat __index__ contract before the PyPy body.
        let _roots = pyre_object::gc_roots::push_roots();
        let roots = pyre_object::gc_roots::pin_roots(&[self_obj, value]);
        let w_count = crate::baseobjspace::getindex_repeat(
            pyre_object::gc_roots::shadow_stack_get(roots + 1),
        )?;
        let num = crate::baseobjspace::int_w(w_count)?;
        inplace_repeat(pyre_object::gc_roots::shadow_stack_get(roots), num)
    }
    fn __repr__(&self) -> Result<PyObjectRef, crate::PyError> {
        let self_obj = self as *const W_Deque as PyObjectRef;
        // `dequerepr` — a deque reachable from its own items renders
        // the inner reference as `[...]` instead of recursing.  The `finally`
        // covers only the item list; the name and maxlen are read after the
        // delete.
        let roots = pyre_object::gc_roots::push_roots();
        let slot = roots.pin_roots(&[self_obj]);
        if !crate::display::repr_enter(roots.get(slot))? {
            return Ok(pyre_object::w_str_new_managed("[...]"));
        }
        let result = deque_repr_items_inner(roots.get(slot));
        let listrepr = crate::display::repr_leave(roots.get(slot), result)?;
        let self_obj = roots.get(slot);
        // The repr uses the short class name, so strip any dotted
        // module prefix from the builtin tp_name (`collections.deque`
        // → `deque`); a user subclass name has no dot.
        let full = unsafe { w_type_get_name(instance_getclass(self_obj)) };
        let name = full.rsplit('.').next().unwrap_or(full);
        let mut out = rustpython_wtf8::Wtf8Buf::new();
        out.push_str(name);
        out.push_str("(");
        out.push_wtf8(&listrepr);
        match maxlen_bound(self_obj) {
            Some(m) => out.push_str(&format!(", maxlen={m})")),
            None => out.push_str(")"),
        }
        Ok(pyre_object::w_str_from_wtf8_managed(out))
    }

    #[getter]
    fn maxlen(&self) -> PyObjectRef {
        let self_obj = self as *const W_Deque as PyObjectRef;
        maxlen_obj(self_obj)
    }
}

crate::py_module! {
    "_collections",
    interpleveldefs: {
        "deque"                   => {
            let w_deque_type = type_object();
            // [3.15-spec] `_collectionsmodule.c` `deque_spec` has
            // `Py_TPFLAGS_SEQUENCE`; PyPy's deque starts "X" and `MATCH_SEQUENCE`
            // falls back to `issequence_w`.  Evidence:
            // `parity_tests/abc_weak_cache_membership.py`
            // `collection_markers_follow_the_type_flags` passes on 3.15.2t and
            // fails on pypy3.  The `flag_patma_collection?` hint is untouched:
            // this store runs once when the module builds the type, before any
            // trace can read the field.
            unsafe {
                pyre_object::typeobject::w_type_set_flag_patma_collection(w_deque_type, b'S');
            }
            w_deque_type
        },
        "_deque_iterator"         => deque_iter::public_type(),
        "_deque_reverse_iterator" => deque_rev_iter::public_type(),
    },
    // `defaultdict` and `OrderedDict` are app-level `dict` subclasses —
    // see the module header and `app_defaultdict.py` / `app_odict.py`
    // (PyPy `app_defaultdict.defaultdict` / `app_odict.OrderedDict`).
    appleveldefs: {
        "app_defaultdict.py" => ["defaultdict"],
        "app_odict.py" => ["OrderedDict"],
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyre_object::PY_NULL;

    #[test]
    fn deque_subclass_instance_uses_user_typeptr() {
        // A non-null subtype that is not the builtin type object takes
        // `typedef.py` `_getusercls`. No live VM: the finalizer hook is unset.
        static SUB: pyre_object::PyObject = pyre_object::PyObject {
            ob_type: std::ptr::null(),
            w_class: std::ptr::null_mut(),
        };
        let sub = &SUB as *const pyre_object::PyObject as PyObjectRef;
        let block = deque_block::new(PY_NULL, PY_NULL);
        let obj = W_Deque::allocate_instance(
            W_Deque {
                ob: pyre_object::PyObject {
                    ob_type: std::ptr::null(),
                    w_class: std::ptr::null_mut(),
                },
                leftblock: block,
                rightblock: block,
                leftindex: super::CENTER + 1,
                rightindex: super::CENTER,
                len: 0,
                maxlen: -1,
                lock: PY_NULL,
                lifeline: PY_NULL,
            },
            sub,
        );
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &DEQUE_USER_TYPE));
            assert!(crate::objspace::std::mapdict::has_mapdict_layout(obj));
        }
        let exact_block = deque_block::new(PY_NULL, PY_NULL);
        let exact = W_Deque::allocate_instance(
            W_Deque {
                ob: pyre_object::PyObject {
                    ob_type: std::ptr::null(),
                    w_class: std::ptr::null_mut(),
                },
                leftblock: exact_block,
                rightblock: exact_block,
                leftindex: super::CENTER + 1,
                rightindex: super::CENTER,
                len: 0,
                maxlen: -1,
                lock: PY_NULL,
                lifeline: PY_NULL,
            },
            PY_NULL,
        );
        unsafe {
            assert!(std::ptr::eq((*exact).ob_type, &DEQUE_TYPE));
            assert!(!crate::objspace::std::mapdict::has_mapdict_layout(exact));
        }
    }

    #[test]
    fn weakref_lifeline_roundtrip_set_type_and_deque_subclass() {
        crate::typedef::init_typeobjects();
        let set_obj = pyre_object::w_set_new();
        let type_obj = pyre_object::w_type_new("LifelineRoundTrip", PY_NULL, std::ptr::null_mut());
        let w_class = pyre_object::w_type_new("DequeSubLifeline", PY_NULL, std::ptr::null_mut());
        unsafe { pyre_object::w_type_set_weakrefable(w_class, true) };
        let block = deque_block::new(PY_NULL, PY_NULL);
        let deque_obj = W_Deque::allocate_instance(
            W_Deque {
                ob: pyre_object::PyObject {
                    ob_type: std::ptr::null(),
                    w_class: std::ptr::null_mut(),
                },
                leftblock: block,
                rightblock: block,
                leftindex: super::CENTER + 1,
                rightindex: super::CENTER,
                len: 0,
                maxlen: -1,
                lock: PY_NULL,
                lifeline: PY_NULL,
            },
            w_class,
        );
        for obj in [set_obj, type_obj, deque_obj] {
            unsafe {
                assert_ne!((*(*obj).ob_type).weakref_offset, 0);
            }
            let lifeline = pyre_object::w_instance_new(PY_NULL);
            assert!(crate::baseobjspace::getweakref(obj).is_none());
            crate::baseobjspace::setweakref(obj, lifeline).unwrap();
            assert_eq!(crate::baseobjspace::getweakref(obj), Some(lifeline));
            crate::baseobjspace::delweakref(obj);
            assert!(crate::baseobjspace::getweakref(obj).is_none());
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module___collections.rs"
    ));
}
