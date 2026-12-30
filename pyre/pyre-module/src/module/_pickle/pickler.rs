//! `_pickle.Pickler` — `interp_pickle.py W_Pickler` (atom + container subset).

use majit_rlib::rbigint::RBigInt as BigInt;
use pyre_object::PyObjectRef;

use pyre_interpreter::PyError;

use super::{
    BATCHSIZE, DEFAULT_PROTOCOL, FRAME_SIZE_MIN, FRAME_SIZE_TARGET, HIGHEST_PROTOCOL, call_fn,
    call_meth, encode_long, getattribute_dotted, import_module, mangle_dotted_path, op,
    pickling_error,
};

/// Clear `running` on the relocated live pickler, not an interior pointer into
/// the pre-collection copy.  The owning shadow-stack scope outlives this guard.
struct RunningGuard {
    self_slot: usize,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        let current = pyre_object::gc_roots::shadow_stack_get(self.self_slot);
        unsafe {
            let pickler = &mut *(current as *mut W_Pickler);
            pickler.running = false;
            // `_pickle.c dump` clears both on every exit. A null store needs no barrier.
            pickler.pers_func = pyre_object::PY_NULL;
            pickler.w_reducer_override = pyre_object::PY_NULL;
        };
    }
}

#[inline]
fn cur_pickler(slot: usize) -> &'static mut W_Pickler {
    unsafe { &mut *(pyre_object::gc_roots::shadow_stack_get(slot) as *mut W_Pickler) }
}

/// Old-to-young / incremental-mark write barrier for a store into the
/// pickler's own GC-pointer fields (`memo` / `str_memo` / `bytes_memo` /
/// `w_dispatch_table` / `w_pers_func` / …). The GC transform emits
/// `ll_writebarrier` after every such store (`rpython/memory/gctransform/framework.py`); the
/// hand-written port must call it, or an incremental major collection sweeps
/// a freshly stored (white) child that the already-marked pickler still
/// references — leaving a dangling field the next mark trips over.
#[inline]
fn pickler_write_barrier(obj: PyObjectRef) {
    pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
}

// CPython 3.14 Modules/_pickle.c:pickle_exec CREATE_TYPEs pickler_type_spec;
// the spec is an immutable heap type.
#[pyre_interpreter::pyre_class("_pickle.Pickler", cpython_heaptype, user_layout)]
pub struct W_Pickler {
    /// Output file (has a `write` method). `PY_NULL` until `__init__` sets
    /// the output stream (and for `dumps`).
    w_file: PyObjectRef,
    /// Bound `file.write`, resolved once by `__init__` and reused for every
    /// write. `PY_NULL` until `__init__` sets the output stream (and for
    /// `dumps`). `interp_pickle.py` resolves it at `:555-560` only to validate,
    /// discards the result, and re-resolves per write in `_Framer.file_write`
    /// (`:353`); measured on 3.14.5, rebinding `file.write` after construction
    /// is *not* observed by a later `dump()`, and `pickle.py` captures the
    /// callable the same way. Reusing the resolution is what matches.
    w_write: PyObjectRef,
    proto: i64,
    /// Writable C int (`Pickler_members bin`); non-zero selects binary opcodes.
    bin: i64,
    framing: bool,
    /// Apply the `_compat_pickle` py3→py2 name remap at protocol < 3.
    fix_imports: bool,
    /// `buffer_callback` for proto-5 out-of-band buffers, or `None`.
    buffer_callback: PyObjectRef,
    /// `interp_pickle.py W_Pickler.__init__` `self.memo = {}`: identity-keyed
    /// `{W_Root: int}`. Declared as `PyObjectRef` because that is the spelling
    /// `pyre_class` traces. The table does not move.
    memo: PyObjectRef,
    /// `interp_pickle.py W_Pickler.__init__` `self.str_memo = {}`.
    str_memo: PyObjectRef,
    /// `interp_pickle.py W_Pickler.__init__` `self.bytes_memo = {}`.
    bytes_memo: PyObjectRef,
    /// `interp_pickle.py W_Pickler.__init__` `self.memo_size = 0`.
    memo_size: i64,
    /// `fast` mode — when non-zero, memoization is skipped. Stored as the
    /// assigned integer (`space.int_w`) so `Pickler.fast` round-trips.
    fast: i64,
    /// `dispatch_table` mapping, set by the user or read from the subclass by
    /// `__init__`; `PY_NULL` when unset, and `dump` then uses
    /// `copyreg.dispatch_table`.
    w_dispatch_table: PyObjectRef,
    /// `persistent_id` callable set on the instance, or `PY_NULL` when unset
    /// (a subclass may instead override the `persistent_id` method).
    w_pers_func: PyObjectRef,
    /// `interp_pickle.py W_Pickler.pers_func`: the `persistent_id` hook of the
    /// running `dump`; `PY_NULL` when there is none.
    pers_func: PyObjectRef,
    /// `interp_pickle.py W_Pickler.w_reducer_override`: the hook of the
    /// running `dump`; `PY_NULL` when there is none.
    w_reducer_override: PyObjectRef,
    /// Depth of nested containers in fast mode (`_pickle.c PicklerObject.fast_nesting`).
    fast_nesting: i64,
    /// Containers being saved past `FAST_NESTING_LIMIT` (`_pickle.c
    /// PicklerObject.fast_memo`), an identity-keyed table like `memo`;
    /// `PY_NULL` until needed.
    fast_memo: PyObjectRef,
    /// CPython `_pickle.c:648` `running`: guards `__init__` and `dump`
    /// against re-entering the same pickler from a reducer or stream method.
    running: bool,
}

/// `interp_pickle.py W_Pickler.memo`.
unsafe fn memo_table<'a>(slot: usize) -> &'a mut pyre_object::dictmultiobject::IdentityMemoStorage {
    unsafe {
        &mut *(cur_pickler(slot).memo as *mut pyre_object::dictmultiobject::IdentityMemoStorage)
    }
}

/// `interp_pickle.py W_Pickler.str_memo`.
unsafe fn str_memo_table<'a>(
    slot: usize,
) -> &'a mut pyre_object::dictmultiobject::UnicodeMemoStorage {
    unsafe {
        &mut *(cur_pickler(slot).str_memo as *mut pyre_object::dictmultiobject::UnicodeMemoStorage)
    }
}

/// `interp_pickle.py W_Pickler.bytes_memo`.
unsafe fn bytes_memo_table<'a>(
    slot: usize,
) -> &'a mut pyre_object::dictmultiobject::BytesMemoStorage {
    unsafe {
        &mut *(cur_pickler(slot).bytes_memo as *mut pyre_object::dictmultiobject::BytesMemoStorage)
    }
}

fn pin_or_memory_error(storage: pyre_object::gc_hook::GCREF) -> Result<usize, PyError> {
    if storage.is_null() {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    let _ = pyre_object::gc_roots::pin_root(storage as PyObjectRef);
    Ok(pyre_object::gc_roots::shadow_stack_len() - 1)
}

/// Allocate empty `memo` / `str_memo` / `bytes_memo` and store them on the
/// pickler (`interp_pickle.py W_Pickler.clear_memo` / `__init__`).
fn install_new_memo(slot: usize) -> Result<(), PyError> {
    let memo_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_identity_memo())?;
    let str_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_unicode_memo())?;
    let bytes_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_bytes_memo())?;
    let current = cur_pickler(slot);
    current.memo = pyre_object::gc_roots::shadow_stack_get(memo_slot);
    current.str_memo = pyre_object::gc_roots::shadow_stack_get(str_slot);
    current.bytes_memo = pyre_object::gc_roots::shadow_stack_get(bytes_slot);
    current.memo_size = 0;
    pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
    Ok(())
}

/// Exact `Pickler` / subclass instance with empty memo tables
/// (`interp_identitydict.py W_IdentityDict` allocate: storages first).
fn allocate_pickler(w_subtype: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let subtype_slot = if w_subtype.is_null() {
        None
    } else {
        Some(roots.pin_roots(&[w_subtype]))
    };
    let memo_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_identity_memo())?;
    let str_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_unicode_memo())?;
    let bytes_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_bytes_memo())?;
    let w_subtype = match subtype_slot {
        Some(slot) => roots.get(slot),
        None => pyre_object::PY_NULL,
    };
    let obj = W_Pickler::allocate_instance(
        W_Pickler {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_file: pyre_object::PY_NULL,
            w_write: pyre_object::PY_NULL,
            proto: 0,
            bin: 0,
            framing: false,
            fix_imports: true,
            buffer_callback: pyre_object::w_none(),
            memo: roots.get(memo_slot),
            str_memo: roots.get(str_slot),
            bytes_memo: roots.get(bytes_slot),
            memo_size: 0,
            fast: 0,
            w_dispatch_table: pyre_object::PY_NULL,
            w_pers_func: pyre_object::PY_NULL,
            pers_func: pyre_object::PY_NULL,
            w_reducer_override: pyre_object::PY_NULL,
            fast_nesting: 0,
            fast_memo: pyre_object::PY_NULL,
            running: false,
        },
        w_subtype,
    );
    if obj.is_null() {
        Err(pyre_interpreter::runtime_ops::fetch_memory_error())
    } else {
        Ok(obj)
    }
}

/// `_Pickler_SetProtocol`, `_Pickler_SetOutputStream` when `file_slot` is
/// set, `_Pickler_SetBufferCallback`.
fn configure_pickler_io(
    pickler_slot: usize,
    file_slot: Option<usize>,
    protocol_slot: usize,
    fix_imports: bool,
    buffer_callback_slot: usize,
) -> Result<(), PyError> {
    let proto = normalize_protocol(pyre_object::gc_roots::shadow_stack_get(protocol_slot))?;
    let current = cur_pickler(pickler_slot);
    current.proto = proto;
    current.bin = (proto >= 1) as i64;
    current.framing = proto >= 4;
    current.fix_imports = fix_imports;
    if let Some(fs) = file_slot {
        let Some(w_write) = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(fs),
            "write",
        )?
        else {
            return Err(PyError::type_error("file must have a 'write' attribute"));
        };
        let _ = pyre_object::gc_roots::pin_root(w_write);
        let write_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let current = cur_pickler(pickler_slot);
        current.w_file = pyre_object::gc_roots::shadow_stack_get(fs);
        current.w_write = pyre_object::gc_roots::shadow_stack_get(write_slot);
        pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
    }
    check_buffer_callback(
        pyre_object::gc_roots::shadow_stack_get(buffer_callback_slot),
        proto,
    )?;
    let current = cur_pickler(pickler_slot);
    current.buffer_callback = pyre_object::gc_roots::shadow_stack_get(buffer_callback_slot);
    pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
    Ok(())
}

/// `_pickle_dump_impl` / `_pickle_dumps_impl`: a fresh exact pickler, then
/// `pickle_core`. `w_file` is `PY_NULL` for `dumps`.
pub(super) fn dump_to(
    w_obj: PyObjectRef,
    w_file: PyObjectRef,
    protocol: PyObjectRef,
    fix_imports: PyObjectRef,
    buffer_callback: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_file);
    let file_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(protocol);
    let protocol_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(fix_imports);
    let fix_imports_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(buffer_callback);
    let buffer_callback_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let fix_imports = pyre_interpreter::baseobjspace::is_true(
        pyre_object::gc_roots::shadow_stack_get(fix_imports_slot),
    )?;
    let pickler = allocate_pickler(pyre_object::PY_NULL)?;
    let _ = pyre_object::gc_roots::pin_root(pickler);
    let pickler_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let file_opt = if pyre_object::gc_roots::shadow_stack_get(file_slot).is_null() {
        None
    } else {
        Some(file_slot)
    };
    configure_pickler_io(
        pickler_slot,
        file_opt,
        protocol_slot,
        fix_imports,
        buffer_callback_slot,
    )?;
    pickle_core(
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
        pickler_slot,
    )
}

fn bin(pickler_slot: usize) -> bool {
    cur_pickler(pickler_slot).bin != 0
}

fn fast(pickler_slot: usize) -> bool {
    cur_pickler(pickler_slot).fast != 0
}

/// The table is read for each object that needs a reducer; an explicit
/// None is honoured, subscripting it raises TypeError.
fn dispatch_table(pickler_slot: usize) -> PyObjectRef {
    let w_table = cur_pickler(pickler_slot).w_dispatch_table;
    if !w_table.is_null() {
        return w_table;
    }
    copyreg_dispatch_table()
}

/// `interp_pickle.py W_Pickler.save`'s value-based memo lookup, which
/// precedes the identity memo.
fn value_memo_get(pickler_slot: usize, w_obj: PyObjectRef) -> Option<i64> {
    unsafe {
        if pyre_object::is_exact_type(w_obj, &pyre_object::STR_TYPE) {
            str_memo_table(pickler_slot).getitem(&pyre_object::dictmultiobject::UnicodeKey(w_obj))
        } else if pyre_object::is_exact_type(w_obj, &pyre_object::bytesobject::BYTES_TYPE) {
            bytes_memo_table(pickler_slot).getitem(&pyre_object::dictmultiobject::BytesKey(
                pyre_object::bytesobject::w_bytes_block(w_obj) as *mut _,
            ))
        } else {
            None
        }
    }
}

fn memo_get(pickler_slot: usize, w_obj: PyObjectRef) -> Option<i64> {
    unsafe { memo_table(pickler_slot).getitem(&pyre_object::identitydict::IdentityKey(w_obj)) }
}

/// `pickle.py:_T` — the display name used by the pickler's PEP 678 notes.
///
/// Keep this as an attribute-based lookup rather than using the Rust type
/// descriptor's short name: local classes need their Python `__module__` and
/// `__qualname__` in notes such as
/// `when serializing test.pickletester.REX object`.
fn pickle_type_name(w_obj: PyObjectRef) -> Result<String, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_type =
        pyre_interpreter::typedef::r#type(pyre_object::gc_roots::shadow_stack_get(obj_slot))
            .ok_or_else(|| PyError::type_error("object has no type"))?
            .as_ptr();
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let type_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    let w_module = pyre_interpreter::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(type_slot),
        "__module__",
    )?;
    let module = if unsafe { pyre_object::is_none(w_module) } {
        None
    } else {
        Some(pyre_interpreter::baseobjspace::text_w(w_module)?.to_string())
    };
    let w_qualname = pyre_interpreter::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(type_slot),
        "__qualname__",
    )?;
    let qualname = pyre_interpreter::baseobjspace::text_w(w_qualname)?.to_string();
    match module.as_deref() {
        None | Some("builtins") | Some("__main__") => Ok(qualname),
        Some(module) => Ok(format!("{module}.{qualname}")),
    }
}

/// Attach one of pickle.py's contextual PEP 678 notes without losing the
/// original exception object. The carrier is pinned across the type-name
/// lookup and `add_note` call; `expand_pop_roots` reloads it before the
/// instance is written back.
fn add_pickle_object_note(
    err: PyError,
    w_obj: PyObjectRef,
    role: &rustpython_wtf8::Wtf8,
) -> PyError {
    let _roots = pyre_object::gc_roots::push_roots();
    let mut err = err;
    let err_slot = err.pin(&_roots);
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_exc = err.to_exc_object();
    let _ = pyre_object::gc_roots::pin_root(w_exc);
    let exc_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    if let Ok(type_name) = pickle_type_name(pyre_object::gc_roots::shadow_stack_get(obj_slot)) {
        let w_note = pyre_object::w_str_from_wtf8_managed(pyre_interpreter::display::wtf8_format!(
            format!("when serializing {type_name} "),
            role
        ));
        let _ = pyre_object::gc_roots::pin_root(w_note);
        let note_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        if let Ok(w_add_note) = pyre_interpreter::baseobjspace::getattr_str(
            pyre_object::gc_roots::shadow_stack_get(exc_slot),
            "add_note",
        ) {
            let _ = pyre_object::gc_roots::pin_root(w_add_note);
            let add_note_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            // The original exception remains authoritative. A pathological
            // overridden `add_note` must not turn serializer context handling
            // into a second, unrelated exception in the native pickler.
            let _ = call_fn(
                pyre_object::gc_roots::shadow_stack_get(add_note_slot),
                &[pyre_object::gc_roots::shadow_stack_get(note_slot)],
            );
        }
    }
    err.reload(&_roots, err_slot);
    err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
    err
}

fn add_reduce_note(
    err: PyError,
    w_obj_slot: Option<usize>,
    role: &rustpython_wtf8::Wtf8,
) -> PyError {
    match w_obj_slot {
        Some(slot) => {
            add_pickle_object_note(err, pyre_object::gc_roots::shadow_stack_get(slot), role)
        }
        None => err,
    }
}

/// `interp_pickle.py _Framer` — emits output as frames and streams them to the
/// file's `write` as they are produced. Bytes are appended to the active frame;
/// once a frame reaches `FRAME_SIZE_TARGET` it is committed (FRAME opcode +
/// 8-byte little-endian length + body when the body is at least
/// `FRAME_SIZE_MIN` bytes) into `pending` and `pending` is flushed to the file.
/// Large payloads bypass the frame and are written directly
/// (`write_large_bytes`). When framing is off (protocol < 4) the active frame
/// is `None` and bytes accumulate in `pending` until the final flush.
///
/// `push` / `extend_from_slice` mirror the `Vec<u8>` methods the save routines
/// call. They never touch Python, so the deep save tree stays GC-inert; the
/// only nursery-relocation points are the `commit_frame` at each `save`
/// boundary, `write_large_bytes`, and the end flush — and those callers pin the
/// objects they still need across the `file.write` (arbitrary Python).
///
/// `file_slot` is the shadow-stack slot of the destination file and
/// `write_slot` is the cached bound `file.write` (both pinned by the caller for
/// the whole dump). When `file_slot` is `None` (the `dumps` path) nothing is
/// flushed: `pending` accumulates the entire pickle and the caller takes it.
struct Framer {
    current_frame: Option<Vec<u8>>,
    pending: Vec<u8>,
    file_slot: Option<usize>,
    write_slot: Option<usize>,
}

impl Framer {
    fn new(file_slot: Option<usize>, write_slot: Option<usize>) -> Self {
        Framer {
            current_frame: None,
            pending: Vec::new(),
            file_slot,
            write_slot,
        }
    }

    /// `_Framer.write` (single byte).
    fn push(&mut self, byte: u8) {
        match &mut self.current_frame {
            Some(f) => f.push(byte),
            None => self.pending.push(byte),
        }
    }

    /// `_Framer.write` (slice).
    fn extend_from_slice(&mut self, data: &[u8]) {
        match &mut self.current_frame {
            Some(f) => f.extend_from_slice(data),
            None => self.pending.extend_from_slice(data),
        }
    }

    /// `_Framer.start_framing`.
    fn start_framing(&mut self) {
        self.current_frame = Some(Vec::new());
    }

    fn frame_is_full(&self) -> bool {
        self.current_frame
            .as_ref()
            .is_some_and(|f| f.len() >= FRAME_SIZE_TARGET)
    }

    /// Write the buffered `pending` bytes to the file in a single `write`. A
    /// no-op when there is no file (`dumps`) or nothing is pending. The file is
    /// re-read from its pin because `write` (arbitrary Python) can relocate it.
    fn flush(&mut self) -> Result<(), PyError> {
        if let Some(slot) = self.file_slot
            && !self.pending.is_empty()
        {
            let w_bytes = pyre_object::w_bytes_from_bytes(&self.pending);
            // Pin the freshly-built bytes and re-read both it and the
            // cached callable from their roots before arbitrary Python.
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(w_bytes);
            let bytes_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if let Some(write_slot) = self.write_slot {
                call_fn(
                    pyre_object::gc_roots::shadow_stack_get(write_slot),
                    &[pyre_object::gc_roots::shadow_stack_get(bytes_slot)],
                )?;
            } else {
                let w_file = pyre_object::gc_roots::shadow_stack_get(slot);
                call_meth(
                    w_file,
                    "write",
                    &[pyre_object::gc_roots::shadow_stack_get(bytes_slot)],
                )?;
            }
            self.pending.clear();
        }
        Ok(())
    }

    /// `_Framer.end_framing` — commit any remaining frame and stop framing.
    fn end_framing(&mut self) -> Result<(), PyError> {
        if matches!(&self.current_frame, Some(f) if !f.is_empty()) {
            self.commit_frame(true)?;
        }
        self.current_frame = None;
        Ok(())
    }

    /// `_Framer.commit_frame` — commit the active frame into `pending` when it
    /// has reached the target size (or `force`), then flush `pending` to the
    /// file. Only ever called at a `save` boundary or `end_framing`.
    fn commit_frame(&mut self, force: bool) -> Result<(), PyError> {
        let commit = self.frame_is_full() || (force && self.current_frame.is_some());
        if !commit {
            return Ok(());
        }
        let data = std::mem::take(self.current_frame.as_mut().unwrap());
        if data.len() >= FRAME_SIZE_MIN {
            self.pending.push(op::FRAME);
            self.pending
                .extend_from_slice(&(data.len() as u64).to_le_bytes());
        }
        self.pending.extend_from_slice(&data);
        self.flush()
    }

    /// `_Framer.write_large_bytes` — terminate the active frame, then write the
    /// header (with the committed frame) and the payload as separate `write`s,
    /// avoiding buffering the large payload. The payload is copied to
    /// GC-stable storage first because the `write` calls below run arbitrary
    /// Python and can relocate the (managed) source the slice borrows from.
    fn write_large_bytes(&mut self, header: &[u8], payload: &[u8]) -> Result<(), PyError> {
        let owned = payload.to_vec();
        if matches!(&self.current_frame, Some(f) if !f.is_empty()) {
            self.commit_frame(true)?;
        }
        self.pending.extend_from_slice(header);
        match self.file_slot {
            Some(slot) => {
                self.flush()?;
                let w_payload = pyre_object::w_bytes_from_bytes(&owned);
                // Pin the freshly-built payload and re-read the cached
                // callable from its outer root before arbitrary Python.
                let _roots = pyre_object::gc_roots::push_roots();
                let _ = pyre_object::gc_roots::pin_root(w_payload);
                let payload_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                if let Some(write_slot) = self.write_slot {
                    call_fn(
                        pyre_object::gc_roots::shadow_stack_get(write_slot),
                        &[pyre_object::gc_roots::shadow_stack_get(payload_slot)],
                    )?;
                } else {
                    let w_file = pyre_object::gc_roots::shadow_stack_get(slot);
                    call_meth(
                        w_file,
                        "write",
                        &[pyre_object::gc_roots::shadow_stack_get(payload_slot)],
                    )?;
                }
            }
            None => self.pending.extend_from_slice(&owned),
        }
        Ok(())
    }
}

/// `PyMember_SetOne` for `Py_T_INT`: the value of `__index__` as a C `int`,
/// and whether it was truncated.
/// [3.15-spec] `__index__` then C `int` truncation <-> `interp_pickle.py`
/// `W_Pickler.set_fast_w` `space.int_w`; evidence: v3.15.0
/// `Python/structmember.c PyMember_SetOne`.
fn int_member_w(w_value: PyObjectRef) -> Result<(i32, bool), PyError> {
    let long_overflow = || PyError::overflow_error("Python int too large to convert to C long");
    let value = match pyre_interpreter::baseobjspace::int_w(
        pyre_interpreter::baseobjspace::space_index(w_value)?,
    ) {
        Err(err) if err.kind == pyre_interpreter::PyErrorKind::OverflowError => {
            return Err(long_overflow());
        }
        value => value?,
    };
    let long = std::ffi::c_long::try_from(value).map_err(|_| long_overflow())?;
    let truncated = i32::try_from(long).is_err();
    Ok((long as i32, truncated))
}

#[pyre_interpreter::pyre_methods(
    doc = "Pickler(file, protocol=None) -> pickler writing to file.",
    _text_signature_ = "(file, protocol=None, fix_imports=True, buffer_callback=None)"
)]
impl W_Pickler {
    #[staticmethod]
    fn __new__(cls: PyObjectRef, _args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
        // Construction arguments are consumed/validated by `__init__`; accept
        // (and ignore) any positional or keyword args here via the whole-slice
        // catch-all so the ctor keyword parameters (protocol/fix_imports/
        // buffer_callback) do not trip an unknown-argument error in `__new__`.
        let _ = _args;
        // `objspace.py` `allocate_instance` validates the requested subtype.
        // The builtin is the base layout; a subclass is `typedef.py`
        // `_getusercls` (`interp_pickle.py` `descr__new__`).
        pyre_interpreter::typedef::check_user_subclass(type_object(), cls)?;
        allocate_pickler(cls)
    }

    fn __init__(
        &mut self,
        file: PyObjectRef,
        #[default(pyre_object::w_none())] protocol: PyObjectRef,
        #[default(pyre_object::boolobject::w_bool_from(true))] fix_imports: PyObjectRef,
        #[default(pyre_object::w_none())] buffer_callback: PyObjectRef,
    ) -> Result<(), PyError> {
        // `_pickle.c:711-721` BEGIN/END_USING_PICKLER.  In particular,
        // `file.write` lookup and protocol coercion may execute Python.
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *mut W_Pickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(file);
        let file_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(protocol);
        let protocol_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(fix_imports);
        let fix_imports_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(buffer_callback);
        let buffer_callback_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        // Argument conversion: when `is_true` raises, nothing is cleared
        // (`_pickle_Pickler___init___impl` receives `fix_imports` already converted).
        let fix_imports = pyre_interpreter::baseobjspace::is_true(
            pyre_object::gc_roots::shadow_stack_get(fix_imports_slot),
        )?;
        if cur_pickler(self_slot).running {
            return Err(PyError::runtime_error("Pickler object is already used"));
        }
        cur_pickler(self_slot).running = true;
        let _running = RunningGuard { self_slot };
        // [3.15-spec] only a repeated `__init__` clears the previous state
        // (hooks and memo), so values assigned before `super().__init__()` stay <->
        // `interp_pickle.py W_Pickler.__init__` resets them; evidence: v3.15.0
        // `Modules/_pickle.c _pickle_Pickler___init___impl` (`Pickler_clear`
        // when `write` is set).
        if !cur_pickler(self_slot).w_write.is_null() {
            install_new_memo(self_slot)?;
            let current = cur_pickler(self_slot);
            current.w_file = pyre_object::PY_NULL;
            current.w_write = pyre_object::PY_NULL;
            current.buffer_callback = pyre_object::w_none();
            current.w_dispatch_table = pyre_object::PY_NULL;
            current.w_pers_func = pyre_object::PY_NULL;
            pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
        }
        configure_pickler_io(
            self_slot,
            Some(file_slot),
            protocol_slot,
            fix_imports,
            buffer_callback_slot,
        )?;
        cur_pickler(self_slot).fast = 0;
        // [3.15-spec] the attribute of a subclass is read once, here <->
        // `interp_pickle.py save` reads it when an object needs a reducer;
        // evidence: v3.15.0 `Modules/_pickle.c _pickle_Pickler___init___impl`.
        if cur_pickler(self_slot).w_dispatch_table.is_null() {
            if let Some(w_table) = pyre_interpreter::baseobjspace::findattr_result(
                pyre_object::gc_roots::shadow_stack_get(self_slot),
                "dispatch_table",
            )? {
                let current = cur_pickler(self_slot);
                current.w_dispatch_table = w_table;
                pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
            }
        }
        Ok(())
    }

    /// `Pickler.clear_memo` — reset the memo so the next `dump` starts fresh.
    fn clear_memo(&mut self) -> Result<(), PyError> {
        let self_obj = self as *mut W_Pickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        install_new_memo(slot)
    }

    fn dump(&mut self, w_obj: PyObjectRef) -> Result<(), PyError> {
        // `_pickle.c:4737` BEGIN_USING_PICKLER: reducers, persistent-id
        // hooks, and destination writes must not recursively mutate this
        // pickler's active memo/framer state.
        let self_ptr = self as *mut W_Pickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_ptr);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let current = cur_pickler(self_slot);
        if current.running {
            return Err(PyError::runtime_error("Pickler object is already used"));
        }
        current.running = true;
        // Declared after `_roots`, so Drop runs while `self_slot` is live.
        let _running = RunningGuard { self_slot };

        // A subclass instance whose `__init__` did not initialise the output
        // stream is a PicklingError, before attempting to resolve or call
        // `file.write`.
        if cur_pickler(self_slot).w_write.is_null() {
            return Err(pickling_error(format!(
                "Pickler.__init__() was not called by {}.__init__()",
                pyre_interpreter::baseobjspace::object_functionstr_type_name(
                    pyre_object::gc_roots::shadow_stack_get(self_slot),
                )
            )));
        }

        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

        // `persistent_id` resolves to a subclass method override or the
        // instance value set through the getter (unset, it is the base method);
        // `reducer_override` is a subclass hook only (absent on a base
        // pickler).  An explicit `persistent_id = None` /
        // `reducer_override = None` is kept as the
        // hook: `dump` then calls `None(obj)` and raises `TypeError`, matching
        // `_pickle` (only deleting/leaving it unset disables the hook).
        // Each resolved hook is stored on the pickler before the next lookup.
        // [3.15-spec] the base type has the method, so an AttributeError is the
        // getter's own and propagates; the base method of this pickler is dropped
        // here, so `save` does not call it for every object <->
        // `interp_pickle.py W_Pickler.__init__` uses `space.findattr`; evidence:
        // v3.15.0 `Modules/_pickle.c dump` (`PyObject_GetAttr`, then the
        // `PyCFunction_GET_SELF` / `PyCFunction_GET_FUNCTION` test).
        let pers_func = pyre_interpreter::baseobjspace::getattr_str(
            pyre_object::gc_roots::shadow_stack_get(self_slot),
            "persistent_id",
        )?;
        let is_base_method = unsafe {
            pyre_object::is_method(pers_func)
                && pyre_object::w_method_get_self(pers_func)
                    == pyre_object::gc_roots::shadow_stack_get(self_slot)
                && pyre_interpreter::runtime_ops::type_dict_lookup(
                    type_object(),
                    "__persistent_id_default",
                ) == Some(pyre_object::w_method_get_func(pers_func))
        };
        let pers_func = if is_base_method {
            pyre_object::PY_NULL
        } else {
            pers_func
        };
        let current = cur_pickler(self_slot);
        current.pers_func = pers_func;
        pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
        let reducer_override = pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(self_slot),
            "reducer_override",
        )?
        .unwrap_or(pyre_object::PY_NULL);
        let current = cur_pickler(self_slot);
        current.w_reducer_override = reducer_override;
        pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);

        pickle_core(pyre_object::gc_roots::shadow_stack_get(obj_slot), self_slot)?;
        Ok(())
    }

    /// `Pickler.bin` — writable C int; non-zero selects binary opcodes
    /// (protocol >= 1).
    #[getter]
    fn bin(&self) -> i64 {
        self.bin
    }

    #[setter]
    fn set_bin(&mut self, w_value: PyObjectRef) -> Result<(), PyError> {
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *mut W_Pickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(w_value);
        let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let (value, truncated) = int_member_w(pyre_object::gc_roots::shadow_stack_get(value_slot))?;
        cur_pickler(self_slot).bin = value as i64;
        if truncated {
            pyre_interpreter::warn::warn_category(
                "Truncation of value to int",
                "RuntimeWarning",
                1,
            )?;
        }
        Ok(())
    }

    /// `Pickler.fast` — when non-zero, memoization is skipped.
    #[getter]
    fn fast(&self) -> i64 {
        self.fast
    }

    #[setter]
    fn set_fast(&mut self, w_value: PyObjectRef) -> Result<(), PyError> {
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *mut W_Pickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(w_value);
        let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let (value, truncated) = int_member_w(pyre_object::gc_roots::shadow_stack_get(value_slot))?;
        cur_pickler(self_slot).fast = value as i64;
        if truncated {
            pyre_interpreter::warn::warn_category(
                "Truncation of value to int",
                "RuntimeWarning",
                1,
            )?;
        }
        Ok(())
    }

    /// `Pickler.dispatch_table` — the per-pickler type→reduce mapping. Unset by
    /// default (reading it raises `AttributeError`); when unset the dump path
    /// falls back to `copyreg.dispatch_table`.
    #[getter]
    fn dispatch_table(&self) -> Result<PyObjectRef, PyError> {
        if self.w_dispatch_table.is_null() {
            return Err(PyError::attribute_error(
                "'_pickle.Pickler' object has no attribute 'dispatch_table'".to_string(),
            ));
        }
        Ok(self.w_dispatch_table)
    }

    #[setter]
    fn set_dispatch_table(&mut self, w_value: PyObjectRef) {
        self.w_dispatch_table = w_value;
        pickler_write_barrier(self as *mut W_Pickler as PyObjectRef);
    }

    #[deleter("dispatch_table")]
    fn del_dispatch_table(&mut self) -> Result<(), PyError> {
        if self.w_dispatch_table.is_null() {
            return Err(PyError::attribute_error("dispatch_table".to_string()));
        }
        self.w_dispatch_table = pyre_object::PY_NULL;
        Ok(())
    }

    /// `_pickle.c:persistent_id` — the base implementation deliberately
    /// returns None.  It lives in the type dict (and is therefore GC-rooted)
    /// so the `persistent_id` getset below can bind the same descriptor on
    /// every read, matching CPython's method identity/equality semantics
    /// without an off-object singleton or TLS root.
    fn __persistent_id_default(&self, _obj: PyObjectRef) -> PyObjectRef {
        pyre_object::w_none()
    }

    /// `Pickler.persistent_id` — CPython keeps a base method descriptor and a
    /// separate `persistent_id_attr` instance override.  PyPy's getset stores
    /// the override in `pers_func`.  Keep that owner shape: when unset, bind
    /// the GC-rooted base implementation above; assignment/deletion only
    /// changes this pickler's `w_pers_func`.
    #[getter]
    fn persistent_id(&self) -> Result<PyObjectRef, PyError> {
        if !self.w_pers_func.is_null() {
            return Ok(self.w_pers_func);
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self as *const W_Pickler as PyObjectRef);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let cls = type_object();
        let _ = pyre_object::gc_roots::pin_root(cls);
        let cls_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let descr = pyre_interpreter::runtime_ops::type_dict_lookup(
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
            "__persistent_id_default",
        )
        .ok_or_else(|| PyError::runtime_error("lost Pickler.persistent_id descriptor"))?;
        let _ = pyre_object::gc_roots::pin_root(descr);
        let descr_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        Ok(pyre_object::w_method_new(
            pyre_object::gc_roots::shadow_stack_get(descr_slot),
            pyre_object::gc_roots::shadow_stack_get(self_slot),
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        ))
    }

    #[setter]
    fn set_persistent_id(&mut self, w_value: PyObjectRef) {
        self.w_pers_func = w_value;
        pickler_write_barrier(self as *mut W_Pickler as PyObjectRef);
    }

    #[deleter("persistent_id")]
    fn del_persistent_id(&mut self) {
        self.w_pers_func = pyre_object::PY_NULL;
    }

    /// `Pickler.memo` — a fresh `PicklerMemoProxy` viewing this pickler's memo
    /// (CPython hands back a new proxy on each access).
    #[getter]
    fn memo(&self) -> PyObjectRef {
        let self_obj = self as *const W_Pickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        memo_proxy::type_object();
        let proxy = PicklerMemoProxy::allocate(PicklerMemoProxy {
            ob: pyre_object::PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            w_pickler: pyre_object::PY_NULL,
        });
        // Ordinary young proxy; the pickler stays rooted because allocate does not collect.
        if let Some(px) = PicklerMemoProxy::from_obj(proxy) {
            px.w_pickler = pyre_object::gc_roots::shadow_stack_get(slot);
            pickler_write_barrier(proxy);
        }
        proxy
    }

    /// `Pickler.memo` setter — replace the memo from a `PicklerMemoProxy` or an
    /// `{id: (index, obj)}` mapping. A negative index is accepted
    /// (`Pickler_set_memo` / `PyMemoTable_Set`). Any other type is a `TypeError`.
    #[setter]
    fn set_memo(&mut self, w_value: PyObjectRef) -> Result<(), PyError> {
        let self_obj = self as *mut W_Pickler as PyObjectRef;
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(self_obj);
        let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(w_value);
        let value_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_dict =
            if PicklerMemoProxy::from_obj(pyre_object::gc_roots::shadow_stack_get(value_slot))
                .is_some()
            {
                call_meth(
                    pyre_object::gc_roots::shadow_stack_get(value_slot),
                    "copy",
                    &[],
                )?
            } else if unsafe {
                pyre_object::is_dict(pyre_object::gc_roots::shadow_stack_get(value_slot))
            } {
                pyre_object::gc_roots::shadow_stack_get(value_slot)
            } else {
                return Err(PyError::type_error(format!(
                    "'memo' attribute must be a PicklerMemoProxy object or dict, not {}",
                    pyre_interpreter::baseobjspace::object_functionstr_type_name(
                        pyre_object::gc_roots::shadow_stack_get(value_slot),
                    ),
                )));
            };
        let _ = pyre_object::gc_roots::pin_root(w_dict);
        let dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let memo_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_identity_memo())?;
        let str_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_unicode_memo())?;
        let bytes_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_bytes_memo())?;
        let mut from = 0usize;
        loop {
            let Some((slot, _key, tup)) = (unsafe {
                pyre_object::dictmultiobject::w_dict_next_item(
                    pyre_object::gc_roots::shadow_stack_get(dict_slot),
                    from,
                )
            }) else {
                break;
            };
            from = slot + 1;
            let _it = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(tup);
            let tup_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let tup = pyre_object::gc_roots::shadow_stack_get(tup_slot);
            if !(unsafe { pyre_object::is_tuple(tup) }
                && unsafe { pyre_object::tupleobject::w_tuple_len(tup) } == 2)
            {
                return Err(PyError::type_error("'memo' values must be 2-item tuples"));
            }
            let idx_obj = unsafe { pyre_object::tupleobject::w_tuple_getitem(tup, 0) }.unwrap();
            let _ = pyre_object::gc_roots::pin_root(idx_obj);
            let idx_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let obj = unsafe {
                pyre_object::tupleobject::w_tuple_getitem(
                    pyre_object::gc_roots::shadow_stack_get(tup_slot),
                    1,
                )
            }
            .unwrap();
            let _ = pyre_object::gc_roots::pin_root(obj);
            let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let idx = pyre_interpreter::baseobjspace::int_w(
                pyre_object::gc_roots::shadow_stack_get(idx_slot),
            )?;
            unsafe {
                &mut *(pyre_object::gc_roots::shadow_stack_get(memo_slot)
                    as *mut pyre_object::dictmultiobject::IdentityMemoStorage)
            }
            .insert(
                pyre_object::identitydict::IdentityKey(pyre_object::gc_roots::shadow_stack_get(
                    obj_slot,
                )),
                idx,
            );
            let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
            if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::STR_TYPE) } {
                unsafe {
                    &mut *(pyre_object::gc_roots::shadow_stack_get(str_slot)
                        as *mut pyre_object::dictmultiobject::UnicodeMemoStorage)
                }
                .insert(
                    pyre_object::dictmultiobject::UnicodeKey(
                        pyre_object::gc_roots::shadow_stack_get(obj_slot),
                    ),
                    idx,
                );
            } else if unsafe {
                pyre_object::is_exact_type(
                    pyre_object::gc_roots::shadow_stack_get(obj_slot),
                    &pyre_object::bytesobject::BYTES_TYPE,
                )
            } {
                let block = unsafe {
                    pyre_object::bytesobject::w_bytes_block(
                        pyre_object::gc_roots::shadow_stack_get(obj_slot),
                    )
                } as *mut _;
                unsafe {
                    &mut *(pyre_object::gc_roots::shadow_stack_get(bytes_slot)
                        as *mut pyre_object::dictmultiobject::BytesMemoStorage)
                }
                .insert(pyre_object::dictmultiobject::BytesKey(block), idx);
            }
            if pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
            }
        }
        let memo_size = unsafe {
            (*(pyre_object::gc_roots::shadow_stack_get(memo_slot)
                as *const pyre_object::dictmultiobject::IdentityMemoStorage))
                .len() as i64
        };
        let me = cur_pickler(self_slot);
        me.memo = pyre_object::gc_roots::shadow_stack_get(memo_slot);
        me.str_memo = pyre_object::gc_roots::shadow_stack_get(str_slot);
        me.bytes_memo = pyre_object::gc_roots::shadow_stack_get(bytes_slot);
        me.memo_size = memo_size;
        pickler_write_barrier(me as *mut W_Pickler as PyObjectRef);
        Ok(())
    }

    /// `Pickler.memo` is not deletable.
    #[deleter("memo")]
    fn del_memo(&self) -> Result<(), PyError> {
        Err(PyError::type_error("attribute deletion is not supported"))
    }
}

/// `interp_pickle.py PicklerMemoProxy` — a live view of a pickler's identity
/// memo. `copy` snapshots it as `{id(obj): (memo_index, obj)}`; `clear` empties
/// it.
///
/// Held in its own module so `#[pyre_methods]` emits a `type_object()` that
/// does not clash with `W_Pickler`'s (each impl emits a module-scoped one).
pub use memo_proxy::PicklerMemoProxy;

mod memo_proxy {
    use super::*;

    // Modules/_pickle.c:pickle_exec CREATE_TYPEs memoproxy_spec too.
    #[pyre_interpreter::pyre_class("_pickle.PicklerMemoProxy", cpython_heaptype)]
    pub struct PicklerMemoProxy {
        pub(super) w_pickler: PyObjectRef,
    }

    #[pyre_interpreter::pyre_methods(doc = "Proxy for a Pickler's memo.")]
    impl PicklerMemoProxy {
        /// `PicklerMemoProxy.copy` — `{id(obj): (memo_index, obj)}`.
        fn copy(&self) -> Result<PyObjectRef, PyError> {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(self.w_pickler);
            let pickler_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let result = pyre_object::dictmultiobject::w_dict_new();
            if result.is_null() && pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
            }
            let _ = pyre_object::gc_roots::pin_root(result);
            let res_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let mut from = 0usize;
            loop {
                let (obj, idx) = {
                    let table = unsafe { memo_table(pickler_slot) };
                    let Some(i) = table.next_valid_slot(from) else {
                        break;
                    };
                    from = i + 1;
                    let Some((key, value)) = table.get_slot(i) else {
                        break;
                    };
                    (key.0, *value)
                };
                let _it = pyre_object::gc_roots::push_roots();
                let _ = pyre_object::gc_roots::pin_root(obj);
                let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let key = pyre_interpreter::baseobjspace::id(
                    pyre_object::gc_roots::shadow_stack_get(obj_slot),
                );
                let _ = pyre_object::gc_roots::pin_root(key);
                let key_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let mut fields = pyre_object::gc_roots::RootedItems::new();
                fields.push(pyre_object::w_int_new(idx));
                fields.push(pyre_object::gc_roots::shadow_stack_get(obj_slot));
                let tup = pyre_object::tupleobject::w_tuple_new(fields.take());
                let _ = pyre_object::gc_roots::pin_root(tup);
                let tup_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                unsafe {
                    pyre_object::dictmultiobject::w_dict_store(
                        pyre_object::gc_roots::shadow_stack_get(res_slot),
                        pyre_object::gc_roots::shadow_stack_get(key_slot),
                        pyre_object::gc_roots::shadow_stack_get(tup_slot),
                    );
                }
                if pyre_object::gc_hook::gc_alloc_failed_pending() {
                    return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
                }
            }
            Ok(pyre_object::gc_roots::shadow_stack_get(res_slot))
        }

        /// `PicklerMemoProxy.clear` — empty the pickler's memo.
        fn clear(&self) -> Result<(), PyError> {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(self.w_pickler);
            let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            install_new_memo(slot)
        }
    }
}

/// `State.w_dispatch_table` (`copyreg.dispatch_table`), or `PY_NULL` before
/// `Module.startup` has published the state.
fn copyreg_dispatch_table() -> PyObjectRef {
    match super::pickle_state() {
        Some(state) => unsafe { std::ptr::addr_of!((*state).w_dispatch_table).read() },
        None => pyre_object::PY_NULL,
    }
}

/// `buffer_callback needs protocol >= 5` — reject a non-None callback under
/// an earlier protocol (interp_pickle.py:1818).
pub(crate) fn check_buffer_callback(
    buffer_callback: PyObjectRef,
    proto: i64,
) -> Result<(), PyError> {
    if !unsafe { pyre_object::is_none(buffer_callback) } && proto < 5 {
        return Err(PyError::value_error("buffer_callback needs protocol >= 5"));
    }
    Ok(())
}

/// `interp_pickle.py W_Pickler.__init__` protocol resolution: `None` →
/// `DEFAULT_PROTOCOL`, a negative value → `HIGHEST_PROTOCOL`, and anything
/// above `HIGHEST_PROTOCOL` is rejected.
pub(crate) fn normalize_protocol(w_protocol: PyObjectRef) -> Result<i64, PyError> {
    if unsafe { pyre_object::is_none(w_protocol) } {
        return Ok(DEFAULT_PROTOCOL);
    }
    let p = pyre_interpreter::baseobjspace::int_w(w_protocol)?;
    if p < 0 {
        Ok(HIGHEST_PROTOCOL)
    } else if p > HIGHEST_PROTOCOL {
        Err(PyError::value_error("pickle protocol must be <= 5"))
    } else {
        Ok(p)
    }
}

/// Pickle `w_obj` through `pickler_slot`. When the pickler's `w_write` is
/// `PY_NULL` (`dumps`) the whole pickle is accumulated and returned as `bytes`;
/// otherwise frames are streamed to `file.write` and `None` is returned.
/// PROTO is written before framing begins; STOP is written while framing is
/// active.
fn pickle_core(w_obj: PyObjectRef, pickler_slot: usize) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let proto = cur_pickler(pickler_slot).proto;
    let framing = cur_pickler(pickler_slot).framing;
    let w_write = cur_pickler(pickler_slot).w_write;
    let (file_slot, write_slot) = if w_write.is_null() {
        (None, None)
    } else {
        let _ = pyre_object::gc_roots::pin_root(cur_pickler(pickler_slot).w_file);
        let file_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = pyre_object::gc_roots::pin_root(cur_pickler(pickler_slot).w_write);
        let write_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        (Some(file_slot), Some(write_slot))
    };

    cur_pickler(pickler_slot).fast_nesting = 0;
    cur_pickler(pickler_slot).fast_memo = pyre_object::PY_NULL;
    let mut fr = Framer::new(file_slot, write_slot);
    if proto >= 2 {
        fr.push(op::PROTO);
        fr.push(proto as u8);
    }
    if framing {
        fr.start_framing();
    }
    save(
        pickler_slot,
        &mut fr,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    )?;
    fr.push(op::STOP);
    fr.end_framing()?;
    fr.flush()?;

    if file_slot.is_some() {
        Ok(pyre_object::w_none())
    } else {
        Ok(pyre_object::w_bytes_from_bytes(&fr.pending))
    }
}

/// `_pickle.c FAST_NESTING_LIMIT` — the nested-container depth past which fast
/// mode starts tracking active containers to detect a cycle.
const FAST_NESTING_LIMIT: i64 = 50;

/// `_pickle.c fast_save_enter`. Fast mode skips memoization, so a cyclic
/// container would recurse until the stack overflows. Past `FAST_NESTING_LIMIT`
/// nested containers, track the active container by identity and raise
/// `ValueError` on a repeat. Only the container saves (`save_list` / `save_dict`
/// / `save_set`) call this, so a reducer that re-enters the same custom object
/// keeps the normal recursion behaviour (a `RecursionError`) rather than being
/// misreported as a fast-mode container cycle. `obj_slot` is the container's
/// pinned shadow-stack slot. Returns true when the container was entered in
/// the identity table, so `fast_save_leave` can drop it.
fn fast_save_enter(pickler_slot: usize, obj_slot: usize) -> Result<bool, PyError> {
    if !fast(pickler_slot) {
        return Ok(false);
    }
    cur_pickler(pickler_slot).fast_nesting += 1;
    if cur_pickler(pickler_slot).fast_nesting < FAST_NESTING_LIMIT {
        return Ok(false);
    }
    if cur_pickler(pickler_slot).fast_memo.is_null() {
        let memo_slot = pin_or_memory_error(pyre_object::dictmultiobject::new_identity_memo())?;
        let current = cur_pickler(pickler_slot);
        current.fast_memo = pyre_object::gc_roots::shadow_stack_get(memo_slot);
        pickler_write_barrier(current as *mut W_Pickler as PyObjectRef);
    }
    let key =
        pyre_object::identitydict::IdentityKey(pyre_object::gc_roots::shadow_stack_get(obj_slot));
    let is_cycle = unsafe {
        (&mut *(cur_pickler(pickler_slot).fast_memo
            as *mut pyre_object::dictmultiobject::IdentityMemoStorage))
            .getitem(&key)
            .is_some()
    };
    if is_cycle {
        cur_pickler(pickler_slot).fast_nesting -= 1;
        let type_name = pyre_interpreter::baseobjspace::object_functionstr_type_name(
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
        );
        let w_cur = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        return Err(PyError::value_error(format!(
            "fast mode: can't pickle cyclic objects including object type {} at {}",
            type_name,
            pyre_interpreter::display::repr_gc_addr(w_cur),
        )));
    }
    unsafe {
        (&mut *(cur_pickler(pickler_slot).fast_memo
            as *mut pyre_object::dictmultiobject::IdentityMemoStorage))
            .insert(key, 0);
    }
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    Ok(true)
}

/// `_pickle.c fast_save_leave` — drop the active container from the path on the
/// way out. Must run for both an `Ok` and an `Err` member-save result so
/// `fast_nesting` and `fast_memo` stay balanced.
fn fast_save_leave(pickler_slot: usize, tracked: bool, obj_slot: usize) {
    if tracked {
        unsafe {
            (&mut *(cur_pickler(pickler_slot).fast_memo
                as *mut pyre_object::dictmultiobject::IdentityMemoStorage))
                .remove(&pyre_object::identitydict::IdentityKey(
                    pyre_object::gc_roots::shadow_stack_get(obj_slot),
                ));
        }
    }
    if fast(pickler_slot) {
        cur_pickler(pickler_slot).fast_nesting -= 1;
    }
}

/// `interp_pickle.py W_Pickler.save` with the persistent-id hook: every
/// object is first offered to `persistent_id`; a non-None result is saved
/// as a persistent reference instead of by value.
fn save(pickler_slot: usize, buf: &mut Framer, mut w_obj: PyObjectRef) -> Result<(), PyError> {
    // A frame boundary can only fall at the start of a `save`, never inside an
    // object. Committing streams to the file (arbitrary Python), and the
    // `persistent_id` hook below is too, so the object is rooted around those
    // calls only.
    if buf.frame_is_full() {
        pyre_object::with_roots!(w_obj => buf.commit_frame(false))?;
    }
    if !cur_pickler(pickler_slot).pers_func.is_null() {
        let w_pid = pyre_object::with_roots!(w_obj => call_fn(cur_pickler(pickler_slot).pers_func, &[w_obj]))?;
        if !unsafe { pyre_object::is_none(w_pid) } {
            return save_pers(pickler_slot, buf, w_pid);
        }
    }
    save_object(pickler_slot, buf, w_obj)
}

/// `interp_pickle.py save_pers` — emit a persistent reference. The
/// persistent id itself is saved by value (skipping the persistent-id
/// hook) in binary protocols, or as an ASCII line in protocol 0.
fn save_pers(pickler_slot: usize, buf: &mut Framer, mut w_pid: PyObjectRef) -> Result<(), PyError> {
    if bin(pickler_slot) {
        save_object(pickler_slot, buf, w_pid)?;
        buf.push(op::BINPERSID);
        return Ok(());
    }
    let w_str = if unsafe { pyre_object::is_str(w_pid) } {
        w_pid
    } else {
        let str_fn =
            pyre_object::with_roots!(w_pid => crate::module::_pickle::lookup_builtin("str"))
                .ok_or_else(|| pickling_error("str builtin unavailable"))?;
        call_fn(str_fn, &[w_pid])?
    };
    let s = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_str) }.as_bytes();
    if !s.is_ascii() {
        return Err(pickling_error(
            "persistent IDs in protocol 0 must be ASCII strings",
        ));
    }
    buf.push(op::PERSID);
    buf.extend_from_slice(s);
    buf.push(b'\n');
    Ok(())
}

/// `interp_pickle.py W_Pickler.save` body after the persistent-id hook: atoms
/// (never memoized), then the identity memo, then the type dispatch in
/// [`dispatch_save`].  The memo is consulted before `reducer_override` (a
/// repeated reference becomes a GET, matching CPython 3.14: a second
/// occurrence of the same object never re-enters the hook).
#[pyre_macros::gc_roots]
fn save_object(
    pickler_slot: usize,
    buf: &mut Framer,
    mut w_obj: PyObjectRef,
) -> Result<(), PyError> {
    // Only EXACT atoms skip the memo; an `int`/`float` subclass is a regular
    // object (memoized, saved through the reduce protocol).
    if unsafe { pyre_object::is_none(w_obj) } {
        buf.push(op::NONE);
        return Ok(());
    }
    if unsafe { pyre_object::is_bool(w_obj) } {
        return save_bool(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::INT_TYPE) } {
        save_long(pickler_slot, buf, w_obj)?;
        return Ok(());
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::FLOAT_TYPE) } {
        save_float(pickler_slot, buf, w_obj)?;
        return Ok(());
    }
    // Value memo, then identity memo — a repeated reference becomes a GET
    // back-reference.
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let idx = value_memo_get(
        pickler_slot,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    );
    let idx = idx.or_else(|| {
        memo_get(
            pickler_slot,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
        )
    });
    if let Some(idx) = idx {
        return write_get(pickler_slot, buf, idx);
    }
    w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
    dispatch_save(pickler_slot, buf, w_obj)
}

/// Exact-type dispatch via the `is_*` predicates, starting with bytes (atoms
/// are handled in [`save_object`]). The memo has already been consulted by
/// [`save_object`]. Classes and functions are saved by reference; anything
/// else goes through the `dispatch_table` then the reduce protocol.
fn dispatch_save(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    // Built-in dispatch is by EXACT type (`type(obj) is X`): a subclass of a
    // built-in carries the same `ob_type`/layout but a retagged `w_class`, and
    // must fall through to `save_global_or_reduce` so its subclass identity is
    // preserved.  `is_exact_type` is correct for the specialised arity-2 tuples
    // (distinct `ob_type`, canonical `tuple` `w_class`) where the `ob_type`
    // predicate `is_exact_builtin_instance` is not.
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::bytesobject::BYTES_TYPE) } {
        return save_bytes(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::STR_TYPE) } {
        return save_str(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::DICT_TYPE) } {
        return save_dict(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::setobject::SET_TYPE) } {
        return save_set(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::setobject::FROZENSET_TYPE) } {
        return save_frozenset(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::LIST_TYPE) } {
        return save_list(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::TUPLE_TYPE) } {
        return save_tuple(pickler_slot, buf, w_obj);
    }
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::bytearrayobject::BYTEARRAY_TYPE) } {
        return save_bytearray(pickler_slot, buf, w_obj);
    }
    if pyre_interpreter::module::__pypy__::W_PickleBuffer::from_obj(w_obj).is_some() {
        return save_picklebuffer(pickler_slot, buf, w_obj);
    }

    // `reducer_override` (a Pickler subclass hook) is offered every object not
    // dispatched above as a built-in, before save_global and
    // the reduce protocol. A result other than NotImplemented replaces the
    // default reduction. (interp_pickle.py:619-625 calls it earlier; CPython
    // 3.14 — the behaviour target — dispatches built-in types first, so the
    // hook never sees a list/dict/str and a repeated object hits the memo.)
    if !cur_pickler(pickler_slot).w_reducer_override.is_null() {
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let w_rv = call_fn(
            cur_pickler(pickler_slot).w_reducer_override,
            &[pyre_object::gc_roots::shadow_stack_get(slot)],
        )?;
        if !unsafe { pyre_object::is_not_implemented(w_rv) } {
            return save_reduce_value(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(slot),
                w_rv,
            );
        }
        return save_global_or_reduce(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(slot),
        );
    }
    save_global_or_reduce(pickler_slot, buf, w_obj)
}

/// The tail of [`dispatch_save`] after built-in dispatch and the
/// `reducer_override` hook: classes/functions by reference, then the
/// per-pickler `dispatch_table`, then the `__reduce_ex__` / `__reduce__`
/// protocol.
fn save_global_or_reduce(
    pickler_slot: usize,
    buf: &mut Framer,
    w_obj: PyObjectRef,
) -> Result<(), PyError> {
    // The reduce protocol below runs Python — the `dispatch_table` lookup and
    // `__reduce_ex__` — and the object being pickled can be a `list` or `dict`
    // subclass, whose header moves.  Pin it and re-read it from the slot at the
    // two consumers that sit after one of those calls.
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let w_obj = pyre_object::gc_roots::pin_root(w_obj);
    // CPython 3.14 pickle.py dispatch[type] = save_type: only a class whose
    // exact metaclass is `type` takes this built-in dispatch entry. A class
    // with a custom metaclass must consult dispatch_table first.
    let is_class = unsafe { pyre_object::typeobject::is_type(w_obj) };
    let has_exact_type_metaclass = is_class
        && pyre_interpreter::typedef::r#type(w_obj).is_some_and(|metaclass| {
            pyre_interpreter::baseobjspace::is_w(
                metaclass.as_ptr(),
                pyre_interpreter::typedef::w_type(),
            )
        });
    if has_exact_type_metaclass {
        return save_type(pickler_slot, buf, w_obj);
    }
    // Functions are saved by reference.
    if unsafe { pyre_interpreter::function::is_function(w_obj) } {
        return save_global(pickler_slot, buf, w_obj, None);
    }

    // A `dispatch_table` reduce function registered for this exact type takes
    // precedence over `__reduce_ex__`.
    if let Some(w_rv) = dispatch_table_reduce(pickler_slot, w_obj)? {
        let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        return save_reduce_value(pickler_slot, buf, w_obj, w_rv);
    }
    // The lookup ran Python; re-read the pinned object.
    let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);

    // pickle.py: a class with a custom metaclass and no registered reducer is
    // still a global, but only after the metaclass dispatch-table lookup.
    if is_class {
        return save_global(pickler_slot, buf, w_obj, None);
    }

    // Everything else goes through the reduce protocol.
    let w_rv = match pyre_interpreter::baseobjspace::findattr_result(w_obj, "__reduce_ex__")? {
        Some(reduce_ex) => {
            // A bound method the lookup minted has no other referrer, and
            // boxing the protocol number allocates before the call reaches it.
            let _ = pyre_object::gc_roots::pin_root(reduce_ex);
            let reduce_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let w_proto = pyre_object::w_int_new(cur_pickler(pickler_slot).proto);
            call_fn(
                pyre_object::gc_roots::shadow_stack_get(reduce_slot),
                &[w_proto],
            )?
        }
        None => match pyre_interpreter::baseobjspace::findattr_result(
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            "__reduce__",
        )? {
            Some(reduce) => call_fn(reduce, &[])?,
            None => {
                // [3.15-spec] "Can't pickle <fully qualified type> object" ↔ `interp_pickle.py`
                // `Pickler.save` "Can't pickle %T object: %R"; evidence: v3.15.0
                // `Modules/_pickle.c` `save` (`"Can't pickle %T object"`), and a measured
                // 3.15.0 run.
                let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
                let name = match pyre_interpreter::typedef::r#type(w_obj) {
                    Some(tp) => unsafe {
                        pyre_interpreter::baseobjspace::type_fully_qualified_name(tp.as_ptr())
                    },
                    None => rustpython_wtf8::Wtf8Buf::from("object"),
                };
                return Err(pickling_error(format!("Can't pickle {} object", name)));
            }
        },
    };
    save_reduce_value(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
        w_rv,
    )
}

/// CPython 3.14 `pickle._Pickler.save_type`, line by line.
fn save_type(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    let singleton = [
        pyre_object::w_none(),
        pyre_object::special::w_not_implemented(),
        pyre_object::special::w_ellipsis(),
    ]
    .into_iter()
    .find(|&value| {
        pyre_interpreter::typedef::r#type(value)
            .is_some_and(|w_type| pyre_interpreter::baseobjspace::is_w(w_obj, w_type.as_ptr()))
    });
    let Some(singleton) = singleton else {
        return save_global(pickler_slot, buf, w_obj, None);
    };

    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(singleton);
    let singleton_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_type = builtin_attr("type")?;
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let type_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let mut fields = pyre_object::gc_roots::RootedItems::new();
    fields.push(pyre_object::gc_roots::shadow_stack_get(singleton_slot));
    let w_args = pyre_object::tupleobject::w_tuple_new(fields.take());
    let _ = pyre_object::gc_roots::pin_root(w_args);
    let args_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    save_reduce(
        pickler_slot,
        buf,
        &[
            pyre_object::gc_roots::shadow_stack_get(type_slot),
            pyre_object::gc_roots::shadow_stack_get(args_slot),
        ],
        Some(pyre_object::gc_roots::shadow_stack_get(obj_slot)),
    )
}

/// Save the result of a reduce hook (`reducer_override` / `dispatch_table` /
/// `__reduce_ex__`): a `str` saves the object by global reference, a 2-to-6
/// element tuple drives `save_reduce`.
fn save_reduce_value(
    pickler_slot: usize,
    buf: &mut Framer,
    w_obj: PyObjectRef,
    w_rv: PyObjectRef,
) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_rv);
    let rv_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    let w_rv = pyre_object::gc_roots::shadow_stack_get(rv_slot);
    if unsafe { pyre_object::is_str(w_rv) } {
        return save_global(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            Some(w_rv),
        );
    }
    let result = if unsafe { pyre_object::is_tuple(w_rv) } {
        let n = unsafe { pyre_object::tupleobject::w_tuple_len(w_rv) };
        if !(2..=6).contains(&n) {
            Err(pickling_error(
                "tuple returned by __reduce__ must contain 2 through 6 elements",
            ))
        } else {
            let rv: Vec<PyObjectRef> = (0..n)
                .map(|i| unsafe {
                    pyre_object::tupleobject::w_tuple_getitem(
                        pyre_object::gc_roots::shadow_stack_get(rv_slot),
                        i as i64,
                    )
                    .unwrap()
                })
                .collect();
            save_reduce(
                pickler_slot,
                buf,
                &rv,
                Some(pyre_object::gc_roots::shadow_stack_get(obj_slot)),
            )
        }
    } else {
        Err(pickling_error(format!(
            "__reduce__ must return a string or tuple, not {}",
            pyre_interpreter::error::type_name_of(w_rv)
        )))
    };
    result.map_err(|err| {
        add_pickle_object_note(
            err,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            rustpython_wtf8::Wtf8::new("object"),
        )
    })
}

/// Look up `type(w_obj)` in the effective `dispatch_table` and, if registered,
/// call the reduce function. Returns its result, or `None` when no table or
/// no matching entry applies. The `copyreg.dispatch_table` fallback is a dict;
/// a user-set `dispatch_table` may be any mapping, so a non-dict is consulted
/// via `__getitem__` with `KeyError` meaning "no entry".
fn dispatch_table_reduce(
    pickler_slot: usize,
    w_obj: PyObjectRef,
) -> Result<Option<PyObjectRef>, PyError> {
    let dt = dispatch_table(pickler_slot);
    if dt.is_null() {
        return Ok(None);
    }
    if unsafe { pyre_object::is_none(dt) } {
        // An explicit `dispatch_table = None` is still consulted by subscript;
        // `None[type(obj)]` raises, so surface that rather than silently
        // falling back to `__reduce_ex__`.
        return Err(PyError::type_error(
            "'NoneType' object is not subscriptable",
        ));
    }
    // The common case is an empty `copyreg.dispatch_table`; skip the lookup.
    if unsafe { pyre_object::is_dict(dt) }
        && unsafe { pyre_object::dictmultiobject::w_dict_len(dt) } == 0
    {
        return Ok(None);
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(dispatch_table(pickler_slot));
    let dt_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let type_fn = crate::module::_pickle::lookup_builtin("type")
        .ok_or_else(|| pickling_error("type builtin unavailable"))?;
    let w_type = call_fn(
        type_fn,
        &[pyre_object::gc_roots::shadow_stack_get(obj_slot)],
    )?;
    let _ = pyre_object::gc_roots::pin_root(w_type);
    let type_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let dt = pyre_object::gc_roots::shadow_stack_get(dt_slot);
    let w_type = pyre_object::gc_roots::shadow_stack_get(type_slot);
    let reduce_fn = if unsafe { pyre_object::is_dict(dt) } {
        unsafe { pyre_object::w_dict_lookup(dt, w_type) }
    } else {
        match pyre_interpreter::baseobjspace::getitem(dt, w_type) {
            Ok(reduce_fn) => Some(reduce_fn),
            Err(e) if e.kind == pyre_interpreter::PyErrorKind::KeyError => None,
            Err(e) => return Err(e),
        }
    };
    match reduce_fn {
        Some(reduce_fn) => Ok(Some(call_fn(
            reduce_fn,
            &[pyre_object::gc_roots::shadow_stack_get(obj_slot)],
        )?)),
        None => Ok(None),
    }
}

fn save_bool(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    let truthy = pyre_interpreter::baseobjspace::is_true(w_obj)?;
    if cur_pickler(pickler_slot).proto >= 2 {
        buf.push(if truthy { op::NEWTRUE } else { op::NEWFALSE });
    } else {
        // I00\n / I01\n
        buf.extend_from_slice(if truthy { b"I01\n" } else { b"I00\n" });
    }
    Ok(())
}

fn save_long(pickler_slot: usize, buf: &mut Framer, mut w_obj: PyObjectRef) -> Result<(), PyError> {
    let small = if unsafe { pyre_object::is_long(w_obj) } {
        pyre_object::with_roots!(w_obj => pyre_interpreter::baseobjspace::int_w(w_obj)).ok()
    } else {
        pyre_interpreter::baseobjspace::int_w(w_obj).ok()
    };
    let to_big = |v: Option<i64>| match v {
        Some(v) => BigInt::from(v),
        None => unsafe { pyre_interpreter::builtins::obj_to_bigint(w_obj) },
    };
    // [3.15-spec] a signed 4-byte int is INT text when bin is 0, else
    // BININT1/BININT2/BININT, at every protocol <-> `interp_pickle.py save_long`
    // uses INT only when proto < 2; evidence: v3.15.0 `Modules/_pickle.c save_long`.
    if let Some(v) = small
        && (-0x8000_0000..=0x7fff_ffff).contains(&v)
    {
        if !bin(pickler_slot) {
            buf.push(op::INT);
            buf.extend_from_slice(v.to_string().as_bytes());
            buf.push(b'\n');
        } else if (0..=0xff).contains(&v) {
            buf.push(op::BININT1);
            buf.push(v as u8);
        } else if (0..=0xffff).contains(&v) {
            buf.push(op::BININT2);
            buf.extend_from_slice(&(v as u16).to_le_bytes());
        } else {
            buf.push(op::BININT);
            buf.extend_from_slice(&(v as i32).to_le_bytes());
        }
        return Ok(());
    }
    if cur_pickler(pickler_slot).proto >= 2 {
        write_long(buf, &encode_long(&to_big(small)));
        return Ok(());
    }
    buf.push(op::LONG);
    buf.extend_from_slice(to_big(small).to_string().as_bytes());
    buf.extend_from_slice(b"L\n");
    Ok(())
}

fn write_long(buf: &mut Framer, enc: &[u8]) {
    let n = enc.len();
    if n < 256 {
        buf.push(op::LONG1);
        buf.push(n as u8);
    } else {
        buf.push(op::LONG4);
        buf.extend_from_slice(&(n as i32).to_le_bytes());
    }
    buf.extend_from_slice(enc);
}

/// `interp_pickle.py _Framer.write_binfloat` is `@jit.unroll_safe`.
/// The 8-byte walk is `f.to_be_bytes()` here; the hint matches the decorator.
#[majit_macros::unroll_safe]
fn save_float(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    if bin(pickler_slot) {
        let f = pyre_interpreter::baseobjspace::float_w(w_obj)?;
        // BINFLOAT — 8-byte big-endian IEEE 754.
        buf.push(op::BINFLOAT);
        buf.extend_from_slice(&f.to_be_bytes());
    } else {
        // proto 0: FLOAT + repr(obj) + '\n' (shortest round-trip text).
        let f = pyre_interpreter::baseobjspace::float_w(w_obj)?;
        buf.push(op::FLOAT);
        buf.extend_from_slice(pyre_interpreter::display::format_float_repr(f).as_bytes());
        buf.push(b'\n');
    }
    Ok(())
}

fn save_bytes(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    // proto < 3 emits a `codecs.encode(s, 'latin1')` / `bytes()` reduce
    // instead of a BINBYTES opcode (interp_pickle.py:1349).
    if cur_pickler(pickler_slot).proto < 3 {
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let data = unsafe {
            pyre_object::bytesobject::w_bytes_data(pyre_object::gc_roots::shadow_stack_get(
                obj_slot,
            ))
        }
        .to_vec();
        if data.is_empty() {
            let w_bytes =
                pyre_interpreter::typedef::gettypeobject(&pyre_object::bytesobject::BYTES_TYPE);
            let bytes_type_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_bytes);
            let w_args = pyre_object::tupleobject::w_tuple_new(Vec::new());
            return save_reduce(
                pickler_slot,
                buf,
                &[
                    pyre_object::gc_roots::shadow_stack_get(bytes_type_slot),
                    w_args,
                ],
                Some(pyre_object::gc_roots::shadow_stack_get(obj_slot)),
            );
        }
        let codecs = import_module("codecs")?;
        let encode_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_interpreter::baseobjspace::getattr_str(
            codecs, "encode",
        )?);
        let enc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_new("latin1"));
        let w_decoded = call_meth(
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            "decode",
            &[pyre_object::gc_roots::shadow_stack_get(enc_slot)],
        )?;
        let dec_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_decoded);
        let w_args = pyre_object::tupleobject::w_tuple_new(vec![
            pyre_object::gc_roots::shadow_stack_get(dec_slot),
            pyre_object::gc_roots::shadow_stack_get(enc_slot),
        ]);
        return save_reduce(
            pickler_slot,
            buf,
            &[pyre_object::gc_roots::shadow_stack_get(encode_slot), w_args],
            Some(pyre_object::gc_roots::shadow_stack_get(obj_slot)),
        );
    }
    // A large payload streams via `file.write` (arbitrary Python); pin `w_obj`
    // so the trailing `memoize` reads it at its post-write address, and copy
    // the payload off it before later allocs.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let data = unsafe {
        pyre_object::bytesobject::w_bytes_data(pyre_object::gc_roots::shadow_stack_get(slot))
    }
    .to_vec();
    let n = data.len();
    if n <= 0xff {
        buf.push(op::SHORT_BINBYTES);
        buf.push(n as u8);
        buf.extend_from_slice(&data);
    } else if n > 0xffff_ffff && cur_pickler(pickler_slot).proto >= 4 {
        let mut header = vec![op::BINBYTES8];
        header.extend_from_slice(&(n as u64).to_le_bytes());
        buf.write_large_bytes(&header, &data)?;
    } else if n >= FRAME_SIZE_TARGET {
        let mut header = vec![op::BINBYTES];
        header.extend_from_slice(&(n as u32).to_le_bytes());
        buf.write_large_bytes(&header, &data)?;
    } else {
        buf.push(op::BINBYTES);
        buf.extend_from_slice(&(n as u32).to_le_bytes());
        buf.extend_from_slice(&data);
    }
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(slot),
    )?;
    Ok(())
}

fn save_str(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    // A large payload streams via `file.write` (arbitrary Python); pin `w_obj`
    // so the trailing `memoize` reads it at its post-write address.
    let _roots = pyre_object::gc_roots::push_roots();
    let w_obj = pyre_object::gc_roots::pin_root(w_obj);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    if bin(pickler_slot) {
        // The binary opcodes carry the string's `surrogatepass` UTF-8, which is
        // exactly the backing WTF-8, so the raw buffer is written as-is and a
        // lone surrogate round-trips instead of demanding a `&str` view.
        let data = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_obj) }.as_bytes();
        let n = data.len();
        if n <= 0xff && cur_pickler(pickler_slot).proto >= 4 {
            buf.push(op::SHORT_BINUNICODE);
            buf.push(n as u8);
            buf.extend_from_slice(data);
        } else if n > 0xffff_ffff && cur_pickler(pickler_slot).proto >= 4 {
            let mut header = vec![op::BINUNICODE8];
            header.extend_from_slice(&(n as u64).to_le_bytes());
            buf.write_large_bytes(&header, data)?;
        } else if n >= FRAME_SIZE_TARGET {
            let mut header = vec![op::BINUNICODE];
            header.extend_from_slice(&(n as u32).to_le_bytes());
            buf.write_large_bytes(&header, data)?;
        } else {
            buf.push(op::BINUNICODE);
            buf.extend_from_slice(&(n as u32).to_le_bytes());
            buf.extend_from_slice(data);
        }
    } else {
        // proto 0: UNICODE + raw-unicode-escape. The codec leaves
        // backslash / NUL / newline / CR / EOF-on-DOS literal, so escape
        // those first; the load side reverses with raw-unicode-escape.
        let mut w_tmp_slot = slot;
        for (from, to) in [
            ("\\", "\\u005c"),
            ("\0", "\\u0000"),
            ("\n", "\\u000a"),
            ("\r", "\\u000d"),
            ("\u{1a}", "\\u001a"),
        ] {
            let from_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_new_managed(from));
            let to_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_new_managed(to));
            let replaced = call_meth(
                pyre_object::gc_roots::shadow_stack_get(w_tmp_slot),
                "replace",
                &[
                    pyre_object::gc_roots::shadow_stack_get(from_slot),
                    pyre_object::gc_roots::shadow_stack_get(to_slot),
                ],
            )?;
            w_tmp_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(replaced);
        }
        let encoding_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ =
            pyre_object::gc_roots::pin_root(pyre_object::w_str_new_managed("raw-unicode-escape"));
        let w_enc = call_meth(
            pyre_object::gc_roots::shadow_stack_get(w_tmp_slot),
            "encode",
            &[pyre_object::gc_roots::shadow_stack_get(encoding_slot)],
        )?;
        let data = unsafe { pyre_object::bytesobject::w_bytes_data(w_enc) };
        buf.push(op::UNICODE);
        buf.extend_from_slice(data);
        buf.push(b'\n');
    }
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(slot),
    )?;
    Ok(())
}

/// `interp_pickle.py save_tuple`.
fn save_tuple(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    let n = unsafe { pyre_object::tupleobject::w_tuple_len(w_obj) };
    if n == 0 {
        // [3.15-spec] EMPTY_TUPLE when proto >= 1 <-> `interp_pickle.py save_tuple`
        // uses `self.bin`; evidence: v3.15.0 `Modules/_pickle.c save_tuple`.
        if cur_pickler(pickler_slot).proto >= 1 {
            buf.push(op::EMPTY_TUPLE);
        } else {
            buf.push(op::MARK);
            buf.push(op::TUPLE);
        }
        return Ok(());
    }

    // Pin the tuple; a recursive save below can relocate the elements, so
    // re-read each one (and the tuple itself for the memo) from the
    // GC-walked tuple right before it is used.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let elem = |i: usize| unsafe {
        pyre_object::tupleobject::w_tuple_getitem(
            pyre_object::gc_roots::shadow_stack_get(slot),
            i as i64,
        )
        .unwrap()
    };

    if n <= 3 && cur_pickler(pickler_slot).proto >= 2 {
        for i in 0..n {
            if let Err(err) = save(pickler_slot, buf, elem(i)) {
                return Err(add_pickle_object_note(
                    err,
                    pyre_object::gc_roots::shadow_stack_get(slot),
                    rustpython_wtf8::Wtf8::new(format!("item {i}").as_str()),
                ));
            }
        }
        // Subtle: saving the elements may have memoized this very tuple
        // (a recursive tuple). If so, discard the elements and GET it.
        if let Some(idx) = memo_get(pickler_slot, pyre_object::gc_roots::shadow_stack_get(slot)) {
            for _ in 0..n {
                buf.push(op::POP);
            }
            write_get(pickler_slot, buf, idx)?;
        } else {
            buf.push(op::TUPLESIZE2CODE[n]);
            memoize(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(slot),
            )?;
        }
        return Ok(());
    }

    buf.push(op::MARK);
    for i in 0..n {
        if let Err(err) = save(pickler_slot, buf, elem(i)) {
            return Err(add_pickle_object_note(
                err,
                pyre_object::gc_roots::shadow_stack_get(slot),
                rustpython_wtf8::Wtf8::new(format!("item {i}").as_str()),
            ));
        }
    }
    if let Some(idx) = memo_get(pickler_slot, pyre_object::gc_roots::shadow_stack_get(slot)) {
        // Recursive tuple: throw away the stack contents and GET it.
        if bin(pickler_slot) {
            buf.push(op::POP_MARK);
        } else {
            for _ in 0..(n + 1) {
                buf.push(op::POP);
            }
        }
        return write_get(pickler_slot, buf, idx);
    }
    buf.push(op::TUPLE);
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(slot),
    )?;
    Ok(())
}

/// `interp_pickle.py save_list`. The PyPy ascii/bytes-list fast paths are
/// gated on `pypy_extensions` (off here) so the generic path is used,
/// matching CPython's wire format.
fn save_list(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // The list itself is a GC-walked Python `list`; pin it and append by
    // re-reading each element, so a relocation during a recursive save is
    // observed instead of dereferencing a stale snapshot.
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let tracked = fast_save_enter(pickler_slot, slot)?;
    if bin(pickler_slot) {
        buf.push(op::EMPTY_LIST);
    } else {
        buf.push(op::MARK);
        buf.push(op::LIST);
    }
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(slot),
    )?;
    let result = batch_appends(pickler_slot, buf, slot, Some(slot));
    fast_save_leave(pickler_slot, tracked, slot);
    result
}

/// `interp_pickle.py save_dict`.
fn save_dict(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // Pin the dict so `memoize` sees its current address. PyPy passes the live
    // `dict.items()` view to `_batch_setitems`; retaining that iterator shape
    // is what detects mutation from a persistent-id callback.
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let dict_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let tracked = fast_save_enter(pickler_slot, dict_slot)?;
    if bin(pickler_slot) {
        buf.push(op::EMPTY_DICT);
    } else {
        buf.push(op::MARK);
        buf.push(op::DICT);
    }
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(dict_slot),
    )?;
    let w_items = call_meth(
        pyre_object::gc_roots::shadow_stack_get(dict_slot),
        "items",
        &[],
    )?;
    let _ = pyre_object::gc_roots::pin_root(w_items);
    let items_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let result = batch_setitems(pickler_slot, buf, items_slot, Some(dict_slot));
    fast_save_leave(pickler_slot, tracked, dict_slot);
    result
}

/// `interp_pickle.py save_set`. Sets are unordered, so the wire bytes are
/// not byte-identical to CPython, but the encoding round-trips. The
/// protocol < 4 reduce fallback arrives with `save_reduce`.
fn save_set(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    if cur_pickler(pickler_slot).proto < 4 {
        // save_reduce(set, (list(obj),)).
        // `w_list_new` collects, so publish the set and every already-live
        // member first and rebuild the list from the forwarded slots.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let items = unsafe {
            pyre_object::setobject::w_set_items(pyre_object::gc_roots::shadow_stack_get(obj_slot))
        };
        let mut live = Vec::with_capacity(items.len() + 1);
        live.push(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        live.extend_from_slice(&items);
        let base = pyre_object::gc_roots::publish_roots(&live);
        pyre_object::gc_roots::normalize_roots(base, live.len());
        let reloaded: Vec<_> = (0..items.len())
            .map(|i| pyre_object::gc_roots::shadow_stack_get(base + 1 + i))
            .collect();
        let list_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::listobject::w_list_new(reloaded));
        let w_args =
            pyre_object::tupleobject::w_tuple_new(vec![pyre_object::gc_roots::shadow_stack_get(
                list_slot,
            )]);
        let w_set_type =
            pyre_interpreter::typedef::gettypeobject(&pyre_object::setobject::SET_TYPE);
        return save_reduce(
            pickler_slot,
            buf,
            &[w_set_type, w_args],
            Some(pyre_object::gc_roots::shadow_stack_get(base)),
        );
    }
    buf.push(op::EMPTY_SET);
    // Pin the set so `memoize` records its current address, then snapshot its
    // members into a pinned Python `list` re-read per save (a recursive save
    // can relocate them).
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let set_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let tracked = fast_save_enter(pickler_slot, set_slot)?;
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(set_slot),
    )?;

    let items = unsafe {
        pyre_object::setobject::w_set_items(pyre_object::gc_roots::shadow_stack_get(set_slot))
    };
    let items_slot = pin_published_items(items);
    let result = save_set_items(pickler_slot, buf, items_slot, set_slot);
    fast_save_leave(pickler_slot, tracked, set_slot);
    result
}

/// Emit the ADDITEMS batches for the members of a proto >= 4 set already opened
/// with EMPTY_SET. `items_slot` pins the member snapshot, re-read per save.
fn save_set_items(
    pickler_slot: usize,
    buf: &mut Framer,
    items_slot: usize,
    obj_slot: usize,
) -> Result<(), PyError> {
    let length = pinned_len(items_slot);
    if length == 0 {
        return Ok(());
    }
    buf.push(op::MARK);
    if let Err(err) = save(pickler_slot, buf, pinned_get(items_slot, 0)) {
        return Err(add_pickle_object_note(
            err,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            rustpython_wtf8::Wtf8::new("element"),
        ));
    }
    let mut i = 1;
    while i + 1 < length {
        if i % BATCHSIZE == 0 {
            buf.push(op::ADDITEMS);
            buf.push(op::MARK);
        }
        if let Err(err) = save(pickler_slot, buf, pinned_get(items_slot, i)) {
            return Err(add_pickle_object_note(
                err,
                pyre_object::gc_roots::shadow_stack_get(obj_slot),
                rustpython_wtf8::Wtf8::new("element"),
            ));
        }
        i += 1;
    }
    if length > 1
        && let Err(err) = save(pickler_slot, buf, pinned_get(items_slot, length - 1))
    {
        return Err(add_pickle_object_note(
            err,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            rustpython_wtf8::Wtf8::new("element"),
        ));
    }
    buf.push(op::ADDITEMS);
    Ok(())
}

/// `interp_pickle.py save_frozenset`. Protocol < 4 reduces to
/// `frozenset(list(obj))`; protocol >= 4 uses the FROZENSET opcode.
/// Unordered, so not byte-identical to CPython.
fn save_frozenset(
    pickler_slot: usize,
    buf: &mut Framer,
    w_obj: PyObjectRef,
) -> Result<(), PyError> {
    if cur_pickler(pickler_slot).proto < 4 {
        // save_reduce(frozenset, (list(obj),)).
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let items = unsafe {
            pyre_object::setobject::w_set_items(pyre_object::gc_roots::shadow_stack_get(obj_slot))
        };
        let mut live = Vec::with_capacity(items.len() + 1);
        live.push(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        live.extend_from_slice(&items);
        let base = pyre_object::gc_roots::publish_roots(&live);
        pyre_object::gc_roots::normalize_roots(base, live.len());
        let reloaded: Vec<_> = (0..items.len())
            .map(|i| pyre_object::gc_roots::shadow_stack_get(base + 1 + i))
            .collect();
        let list_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::listobject::w_list_new(reloaded));
        let w_args =
            pyre_object::tupleobject::w_tuple_new(vec![pyre_object::gc_roots::shadow_stack_get(
                list_slot,
            )]);
        let w_frozenset_type =
            pyre_interpreter::typedef::gettypeobject(&pyre_object::setobject::FROZENSET_TYPE);
        return save_reduce(
            pickler_slot,
            buf,
            &[w_frozenset_type, w_args],
            Some(pyre_object::gc_roots::shadow_stack_get(base)),
        );
    }
    // Pin the frozenset and snapshot its members into a pinned Python `list`
    // re-read per save (a recursive save can relocate them); the frozenset
    // itself is re-read for the memo check after the saves.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let fs_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let items = unsafe {
        pyre_object::setobject::w_set_items(pyre_object::gc_roots::shadow_stack_get(fs_slot))
    };
    let slot = pin_published_items(items);
    buf.push(op::MARK);
    let n = pinned_len(slot);
    for i in 0..n {
        if let Err(err) = save(pickler_slot, buf, pinned_get(slot, i)) {
            return Err(add_pickle_object_note(
                err,
                pyre_object::gc_roots::shadow_stack_get(fs_slot),
                rustpython_wtf8::Wtf8::new("element"),
            ));
        }
    }
    if let Some(idx) = memo_get(
        pickler_slot,
        pyre_object::gc_roots::shadow_stack_get(fs_slot),
    ) {
        buf.push(op::POP);
        write_get(pickler_slot, buf, idx)?;
    } else {
        buf.push(op::FROZENSET);
        memoize(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(fs_slot),
        )?;
    }
    Ok(())
}

/// Copy a pinned bytearray's payload. `vec` allocation can collect, so the
/// slice is taken from `slot` again after the alloc.
fn copy_pinned_bytearray(slot: usize) -> Vec<u8> {
    let n = unsafe {
        pyre_object::bytearrayobject::w_bytearray_data(pyre_object::gc_roots::shadow_stack_get(
            slot,
        ))
        .len()
    };
    let mut owned = vec![0u8; n];
    owned.copy_from_slice(unsafe {
        pyre_object::bytearrayobject::w_bytearray_data(pyre_object::gc_roots::shadow_stack_get(
            slot,
        ))
    });
    owned
}

/// `interp_pickle.py save_bytearray` (proto >= 5 raw form; lower protocols
/// reach the generic reduce path).
fn save_bytearray(
    pickler_slot: usize,
    buf: &mut Framer,
    w_obj: PyObjectRef,
) -> Result<(), PyError> {
    if cur_pickler(pickler_slot).proto < 5 {
        // save_reduce(bytearray, ()) for empty, else save_reduce(bytearray, (bytes,)).
        // The bytearray is nursery-movable and `w_bytes_from_bytes` /
        // `w_tuple_new` collect, so pin it before those allocs and copy
        // the payload off the object before the bytes constructor runs.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_obj);
        let w_bytearray_type =
            pyre_interpreter::typedef::gettypeobject(&pyre_object::bytearrayobject::BYTEARRAY_TYPE);
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_bytearray_type);
        let owned = copy_pinned_bytearray(obj_slot);
        let w_args = if owned.is_empty() {
            pyre_object::tupleobject::w_tuple_new(Vec::new())
        } else {
            let bytes_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(pyre_object::w_bytes_from_bytes(&owned));
            pyre_object::tupleobject::w_tuple_new(vec![pyre_object::gc_roots::shadow_stack_get(
                bytes_slot,
            )])
        };
        return save_reduce(
            pickler_slot,
            buf,
            &[pyre_object::gc_roots::shadow_stack_get(type_slot), w_args],
            Some(pyre_object::gc_roots::shadow_stack_get(obj_slot)),
        );
    }
    // interp_pickle.py save_bytearray: `view.as_str()` copies the payload
    // before BYTEARRAY8 / memoize. Holding `w_bytearray_data` across
    // `pin_root` leaves a nursery slice dangling after the object moves.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let owned = copy_pinned_bytearray(slot);
    save_raw_bytearray(buf, &owned)?;
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(slot),
    )?;
    Ok(())
}

/// `interp_pickle.py save_picklebuffer` — serialize a `PickleBuffer`. With
/// no `buffer_callback`, or a callback returning a true value, the contents
/// are written in-band (BINBYTES for a read-only buffer, BYTEARRAY8 for a
/// mutable one). A callback returning a false value writes the data
/// out-of-band: NEXT_BUFFER, plus READONLY_BUFFER for a read-only buffer.
fn save_picklebuffer(
    pickler_slot: usize,
    buf: &mut Framer,
    w_obj: PyObjectRef,
) -> Result<(), PyError> {
    if cur_pickler(pickler_slot).proto < 5 {
        return Err(pickling_error(
            "PickleBuffer can only be pickled with protocol >= 5",
        ));
    }
    // Read the wrapped object out of the buffer, then drop the borrow before
    // any allocation (the callback below) can relocate the wrapper.
    let wrapped = {
        let pb = pyre_interpreter::module::__pypy__::W_PickleBuffer::from_obj(w_obj)
            .ok_or_else(|| pickling_error("save_picklebuffer: not a PickleBuffer"))?;
        pb.wrapped()
    };
    if unsafe { pyre_object::is_none(wrapped) } {
        return Err(pickling_error(
            "PickleBuffer can not be pickled after release",
        ));
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[w_obj, wrapped]);
    let obj_slot = base;
    let wrapped_slot = base + 1;
    if !pyre_interpreter::module::__pypy__::interp_buffer::is_contiguous(
        pyre_object::gc_roots::shadow_stack_get(wrapped_slot),
    )? {
        return Err(pickling_error(
            "PickleBuffer can not be pickled when pointing to a non-contiguous buffer",
        ));
    }
    let (data, readonly) = pyre_interpreter::module::__pypy__::interp_buffer::buffer_view(
        pyre_object::gc_roots::shadow_stack_get(wrapped_slot),
    )?;
    let mut in_band = true;
    if !unsafe { pyre_object::is_none(cur_pickler(pickler_slot).buffer_callback) } {
        let w_ret = call_fn(
            cur_pickler(pickler_slot).buffer_callback,
            &[pyre_object::gc_roots::shadow_stack_get(obj_slot)],
        )?;
        in_band = pyre_interpreter::baseobjspace::is_true(w_ret)?;
    }
    if in_band {
        // In-band buffers memoize the wrapper (`_save_bytes_data` /
        // `_save_bytearray_data`), so a repeated reference becomes a GET.
        if readonly {
            save_raw_bytes(pickler_slot, buf, &data)?;
        } else {
            save_raw_bytearray(buf, &data)?;
        }
        memoize(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
        )?;
    } else {
        buf.push(op::NEXT_BUFFER);
        if readonly {
            buf.push(op::READONLY_BUFFER);
        }
    }
    Ok(())
}

/// `interp_pickle.py save_raw_bytes` — emit raw bytes with the size-appropriate
/// BINBYTES opcode (no memoization). `data` is owned storage, so the streaming
/// `file.write` in `write_large_bytes` cannot dangle it; the caller pins any
/// object it still needs afterwards.
fn save_raw_bytes(pickler_slot: usize, buf: &mut Framer, data: &[u8]) -> Result<(), PyError> {
    let n = data.len();
    if n <= 0xff {
        buf.push(op::SHORT_BINBYTES);
        buf.push(n as u8);
        buf.extend_from_slice(data);
    } else if n > 0xffff_ffff && cur_pickler(pickler_slot).proto >= 4 {
        let mut header = vec![op::BINBYTES8];
        header.extend_from_slice(&(n as u64).to_le_bytes());
        buf.write_large_bytes(&header, data)?;
    } else if n >= FRAME_SIZE_TARGET {
        let mut header = vec![op::BINBYTES];
        header.extend_from_slice(&(n as u32).to_le_bytes());
        buf.write_large_bytes(&header, data)?;
    } else {
        buf.push(op::BINBYTES);
        buf.extend_from_slice(&(n as u32).to_le_bytes());
        buf.extend_from_slice(data);
    }
    Ok(())
}

/// `interp_pickle.py save_raw_bytearray` — emit raw bytes with BYTEARRAY8
/// (no memoization).
fn save_raw_bytearray(buf: &mut Framer, data: &[u8]) -> Result<(), PyError> {
    let n = data.len();
    if n >= FRAME_SIZE_TARGET {
        let mut header = vec![op::BYTEARRAY8];
        header.extend_from_slice(&(n as u64).to_le_bytes());
        buf.write_large_bytes(&header, data)?;
    } else {
        buf.push(op::BYTEARRAY8);
        buf.extend_from_slice(&(n as u64).to_le_bytes());
        buf.extend_from_slice(data);
    }
    Ok(())
}

/// Build a Python `list` from `items` and pin it in the shadow stack,
/// returning its slot.  `w_list_new_object` pins each element across its own
/// allocation, so the snapshot is captured safely; thereafter the GC walks
/// the list and rewrites its entries, so `pinned_get` reads the relocated
/// element even after the recursive `save` calls below trigger collections.
///
/// The Object strategy is what makes `pinned_get` answer the SAME object it
/// was handed: an unboxing strategy stores the payload and wraps a fresh
/// object per read, and `memo_get` resolves its hash bucket by pointer
/// identity, so a container of unboxable elements would miss the memo and
/// write each element again instead of a GET.
fn pin_items(items: Vec<PyObjectRef>) -> usize {
    let w_list = pyre_object::listobject::w_list_new_object(items);
    let _ = pyre_object::gc_roots::pin_root(w_list);
    pyre_object::gc_roots::shadow_stack_len() - 1
}

/// Publish an already-live member slice, then [`pin_items`].  The list
/// constructor is a safepoint, so handing `pin_items` an unpublished
/// `Vec` would freeze forwarding stubs into the snapshot.
fn pin_published_items(items: Vec<PyObjectRef>) -> usize {
    let base = pyre_object::gc_roots::publish_roots(&items);
    pyre_object::gc_roots::normalize_roots(base, items.len());
    let reloaded: Vec<_> = (0..items.len())
        .map(|i| pyre_object::gc_roots::shadow_stack_get(base + i))
        .collect();
    pin_items(reloaded)
}

/// Length of the pinned list at `slot`.
fn pinned_len(slot: usize) -> usize {
    let list = pyre_object::gc_roots::shadow_stack_get(slot);
    unsafe { pyre_object::listobject::w_list_len(list) }
}

/// Element `i` of the pinned list at `slot`, re-read so a relocation of the
/// element (or the list) since the last access is observed.
fn pinned_get(slot: usize, i: usize) -> PyObjectRef {
    let list = pyre_object::gc_roots::shadow_stack_get(slot);
    unsafe { pyre_object::listobject::w_list_getitem(list, i as i64) }.unwrap()
}

/// Advance the iterator pinned at `iter_slot`. A yielded object is stored in
/// `item_slot` because `_batch_appends` fetches its second item before
/// saving the first, exactly like `interp_pickle.py`; the first save
/// may run arbitrary Python and remove the second item from the source list.
fn pinned_iter_next(iter_slot: usize, item_slot: usize) -> Result<bool, PyError> {
    let next_item =
        pyre_interpreter::baseobjspace::next(pyre_object::gc_roots::shadow_stack_get(iter_slot));
    let err = match next_item {
        Ok(item) => {
            pyre_object::gc_roots::shadow_stack_set(item_slot, item);
            return Ok(true);
        }
        Err(e) => e,
    };
    let (stop, err) = err.matches_stop_iteration_keep();
    if stop { Ok(false) } else { Err(err) }
}

/// Snapshot the iterable pinned at `source_slot` into a GC-walked list.
///
/// This is `space.listview(w_list)` from PyPy's protocol-0 `_batch_appends`
/// path. Building the snapshot before calling `save` is observable when a
/// persistent-id hook mutates the source collection.
fn snapshot_pinned_iterable(source_slot: usize) -> Result<usize, PyError> {
    let snapshot_slot = pin_items(Vec::new());
    let w_iter =
        pyre_interpreter::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(source_slot))?;
    let _ = pyre_object::gc_roots::pin_root(w_iter);
    let iter_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    loop {
        let next_item = pyre_interpreter::baseobjspace::next(
            pyre_object::gc_roots::shadow_stack_get(iter_slot),
        );
        let mut stop_err = None;
        let item = match next_item {
            Ok(item) => Some(item),
            Err(e) => {
                stop_err = Some(e);
                None
            }
        };
        if let Some(e) = stop_err {
            let (stop, e) = e.matches_stop_iteration_keep();
            if stop {
                break;
            }
            return Err(e);
        }
        let item = item.unwrap();
        {
            let _item_root = pyre_object::gc_roots::push_roots();
            let _ = pyre_object::gc_roots::pin_root(item);
            let item_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            unsafe {
                pyre_object::listobject::w_list_append(
                    pyre_object::gc_roots::shadow_stack_get(snapshot_slot),
                    pyre_object::gc_roots::shadow_stack_get(item_slot),
                );
            }
        }
    }
    Ok(snapshot_slot)
}

/// `interp_pickle.py _batch_appends`.
///
/// Protocol 0 consumes `space.listview(w_list)`, a pre-save snapshot. Binary
/// protocols keep a live iterator over the original list, so removals can end
/// iteration and appends can extend it. Do not replace this with a fixed
/// length plus indexed reads: `persistent_id` may mutate the list while an
/// item is being saved (CPython gh-92930).
fn batch_appends(
    pickler_slot: usize,
    buf: &mut Framer,
    slot: usize,
    obj_slot: Option<usize>,
) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    if cur_pickler(pickler_slot).proto == 0 {
        // proto 0 — no APPENDS, one APPEND per item. PyPy snapshots through
        // space.listview before the first recursive save.
        // [3.15-spec] proto == 0, not `!bin` <-> `interp_pickle.py
        // W_Pickler._batch_appends` uses `self.bin`; evidence: v3.15.0
        // `Modules/_pickle.c batch_list`.
        let snapshot_slot = snapshot_pinned_iterable(slot)?;
        let n = pinned_len(snapshot_slot);
        for i in 0..n {
            if let Err(err) = save(pickler_slot, buf, pinned_get(snapshot_slot, i)) {
                return Err(add_reduce_note(
                    err,
                    obj_slot,
                    rustpython_wtf8::Wtf8::new(format!("item {i}").as_str()),
                ));
            }
            buf.push(op::APPEND);
        }
        return Ok(());
    }

    // `_batch_appends` keeps `w_it` as a local of this operation.
    // `ShadowStackFrameworkGCTransformer.push_roots` already covers the
    // caller's live set; pin the iterator there.
    let w_iter =
        pyre_interpreter::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(slot))?;
    let _ = pyre_object::gc_roots::pin_root(w_iter);
    let iter_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    // The two slots are the locals `w_firstitem` and `w_item`.
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    let first_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    let item_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let mut index = 0usize;

    loop {
        if !pinned_iter_next(iter_slot, first_slot)? {
            return Ok(());
        }
        if !pinned_iter_next(iter_slot, item_slot)? {
            if let Err(err) = save(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(first_slot),
            ) {
                return Err(add_reduce_note(
                    err,
                    obj_slot,
                    rustpython_wtf8::Wtf8::new(format!("item {index}").as_str()),
                ));
            }
            buf.push(op::APPEND);
            return Ok(());
        }

        buf.push(op::MARK);
        if let Err(err) = save(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(first_slot),
        ) {
            return Err(add_reduce_note(
                err,
                obj_slot,
                rustpython_wtf8::Wtf8::new(format!("item {index}").as_str()),
            ));
        }
        index += 1;
        let mut count = 1;
        loop {
            if let Err(err) = save(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(item_slot),
            ) {
                return Err(add_reduce_note(
                    err,
                    obj_slot,
                    rustpython_wtf8::Wtf8::new(format!("item {index}").as_str()),
                ));
            }
            index += 1;
            count += 1;
            if count == BATCHSIZE {
                break;
            }
            if !pinned_iter_next(iter_slot, item_slot)? {
                buf.push(op::APPENDS);
                return Ok(());
            }
        }
        buf.push(op::APPENDS);
    }
}

/// Advance a dict-items iterator into `item_slot`. The pair stays the
/// 2-tuple the items iterator returned (`interp_pickle.py _batch_setitems`).
fn pinned_pair_next(iter_slot: usize, item_slot: usize) -> Result<bool, PyError> {
    if !pinned_iter_next(iter_slot, item_slot)? {
        return Ok(false);
    }
    let item = pyre_object::gc_roots::shadow_stack_get(item_slot);
    if !unsafe { pyre_object::is_tuple(item) }
        || unsafe { pyre_object::tupleobject::w_tuple_len(item) } != 2
    {
        return Err(PyError::type_error(
            "dict items iterator must return 2-tuples",
        ));
    }
    Ok(true)
}

/// Save one `(key, value)` item and attach pickle.py's value context. Keys are
/// deliberately outside the note wrapper: `_batch_setitems` only annotates a
/// failure while serializing the value, using the already-saved key's repr.
fn save_pair(
    pickler_slot: usize,
    buf: &mut Framer,
    pair_slot: usize,
    obj_slot: Option<usize>,
) -> Result<(), PyError> {
    save(
        pickler_slot,
        buf,
        unsafe {
            pyre_object::tupleobject::w_tuple_getitem(
                pyre_object::gc_roots::shadow_stack_get(pair_slot),
                0,
            )
        }
        .unwrap(),
    )?;
    match save(
        pickler_slot,
        buf,
        unsafe {
            pyre_object::tupleobject::w_tuple_getitem(
                pyre_object::gc_roots::shadow_stack_get(pair_slot),
                1,
            )
        }
        .unwrap(),
    ) {
        Ok(()) => Ok(()),
        Err(err) => {
            // pickle.py only invokes the key's arbitrary __repr__ while
            // annotating a value-save failure. Successful dictionary saves
            // must not gain an observable repr call.
            let _roots = pyre_object::gc_roots::push_roots();
            let mut err = err;
            let slot = err.pin(&_roots);
            let key_repr = unsafe {
                pyre_interpreter::display::py_repr_wtf8(
                    pyre_object::tupleobject::w_tuple_getitem(
                        pyre_object::gc_roots::shadow_stack_get(pair_slot),
                        0,
                    )
                    .unwrap(),
                )
            };
            err.reload(&_roots, slot);
            let key_repr = key_repr?;
            Err(add_reduce_note(
                err,
                obj_slot,
                &pyre_interpreter::display::wtf8_format!("item ", key_repr),
            ))
        }
    }
}

/// `interp_pickle.py _batch_setitems`.
///
/// The iterable remains live while its pairs are saved. In particular a
/// `dict_items` iterator raises its normal "dictionary changed size during
/// iteration" error if a persistent-id hook mutates the source dictionary.
fn batch_setitems(
    pickler_slot: usize,
    buf: &mut Framer,
    slot: usize,
    obj_slot: Option<usize>,
) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // `_batch_setitems` keeps `w_it` as a local of this operation.
    // `ShadowStackFrameworkGCTransformer.push_roots` already covers the
    // caller's live set; pin the iterator there.
    let w_iter =
        pyre_interpreter::baseobjspace::iter(pyre_object::gc_roots::shadow_stack_get(slot))?;
    let _ = pyre_object::gc_roots::pin_root(w_iter);
    let iter_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    // The two slots are the locals `w_firstitem` and `w_item`.
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    let first_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(pyre_object::PY_NULL);
    let item_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    if cur_pickler(pickler_slot).proto == 0 {
        // proto 0 — no SETITEMS, one SETITEM per pair.
        // [3.15-spec] proto == 0, not `!bin` <-> `interp_pickle.py
        // W_Pickler._batch_setitems` uses `self.bin`; evidence: v3.15.0
        // `Modules/_pickle.c batch_dict`.
        loop {
            if !pinned_pair_next(iter_slot, item_slot)? {
                return Ok(());
            }
            save_pair(pickler_slot, buf, item_slot, obj_slot)?;
            buf.push(op::SETITEM);
        }
    }

    loop {
        if !pinned_pair_next(iter_slot, first_slot)? {
            return Ok(());
        }
        if !pinned_pair_next(iter_slot, item_slot)? {
            save_pair(pickler_slot, buf, first_slot, obj_slot)?;
            buf.push(op::SETITEM);
            return Ok(());
        }

        buf.push(op::MARK);
        save_pair(pickler_slot, buf, first_slot, obj_slot)?;
        let mut count = 1;
        loop {
            save_pair(pickler_slot, buf, item_slot, obj_slot)?;
            count += 1;
            if count == BATCHSIZE {
                break;
            }
            if !pinned_pair_next(iter_slot, item_slot)? {
                buf.push(op::SETITEMS);
                return Ok(());
            }
        }
        buf.push(op::SETITEMS);
    }
}

/// `interp_pickle.py W_Pickler.write_get` — emit a GET back-reference.
fn write_get(pickler_slot: usize, buf: &mut Framer, idx: i64) -> Result<(), PyError> {
    if bin(pickler_slot) {
        if idx < 256 {
            buf.push(op::BINGET);
            buf.push(idx as u8);
        } else if let Ok(idx) = u32::try_from(idx) {
            buf.push(op::LONG_BINGET);
            buf.extend_from_slice(&idx.to_le_bytes());
        } else {
            // [3.15-spec] an id over 32 bits raises <-> `interp_pickle.py` `get`
            // writes it with `LONG_BINGET`; evidence: v3.15.0
            // `Modules/_pickle.c memo_get`.
            return Err(pickling_error("memo id too large for LONG_BINGET"));
        }
    } else {
        buf.push(op::GET);
        buf.extend_from_slice(format!("{idx}\n").as_bytes());
    }
    Ok(())
}

/// `interp_pickle.py W_Pickler.memoize` — record the object's identity and
/// write the put opcode. A no-op in `fast` mode (no PUT/GET, no recursion
/// guard).
fn memoize(pickler_slot: usize, buf: &mut Framer, w_obj: PyObjectRef) -> Result<(), PyError> {
    if fast(pickler_slot) {
        return Ok(());
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let idx = {
        let pickler = cur_pickler(pickler_slot);
        let idx = pickler.memo_size;
        pickler.memo_size += 1;
        idx
    };
    unsafe {
        memo_table(pickler_slot).insert(
            pyre_object::identitydict::IdentityKey(pyre_object::gc_roots::shadow_stack_get(
                obj_slot,
            )),
            idx,
        );
    }
    let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
    if unsafe { pyre_object::is_exact_type(w_obj, &pyre_object::STR_TYPE) } {
        unsafe {
            str_memo_table(pickler_slot).insert(
                pyre_object::dictmultiobject::UnicodeKey(pyre_object::gc_roots::shadow_stack_get(
                    obj_slot,
                )),
                idx,
            );
        }
    } else if unsafe {
        pyre_object::is_exact_type(
            pyre_object::gc_roots::shadow_stack_get(obj_slot),
            &pyre_object::bytesobject::BYTES_TYPE,
        )
    } {
        let block = unsafe {
            pyre_object::bytesobject::w_bytes_block(pyre_object::gc_roots::shadow_stack_get(
                obj_slot,
            ))
        } as *mut _;
        unsafe {
            bytes_memo_table(pickler_slot)
                .insert(pyre_object::dictmultiobject::BytesKey(block), idx);
        }
    }
    if pyre_object::gc_hook::gc_alloc_failed_pending() {
        return Err(pyre_interpreter::runtime_ops::fetch_memory_error());
    }
    if cur_pickler(pickler_slot).proto >= 4 {
        buf.push(op::MEMOIZE);
    } else if bin(pickler_slot) {
        if idx < 256 {
            buf.push(op::BINPUT);
            buf.push(idx as u8);
        } else {
            buf.push(op::LONG_BINPUT);
            buf.extend_from_slice(&(idx as u32).to_le_bytes());
        }
    } else {
        buf.push(op::PUT);
        buf.extend_from_slice(format!("{idx}\n").as_bytes());
    }
    Ok(())
}

// ── reduce / global ──────────────────────────────────────────────────

/// Build a PicklingError while preserving the intercepted import/attribute
/// exception as `__context__`, matching the native pickler's exception
/// chaining rather than flattening it to text.
fn pickling_error_with_context(
    message: impl Into<rustpython_wtf8::Wtf8Buf>,
    mut context: PyError,
) -> PyError {
    let _roots = pyre_object::gc_roots::push_roots();
    let w_context = context.to_exc_object();
    let _ = pyre_object::gc_roots::pin_root(w_context);
    let context_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let mut error = pickling_error(message);
    let w_error = error.to_exc_object();
    unsafe {
        pyre_object::interp_exceptions::w_exception_set_context(
            w_error,
            pyre_object::gc_roots::shadow_stack_get(context_slot),
        );
    }
    error
}

/// `whichmodule` — the module an object belongs to. `__module__` takes
/// precedence; otherwise scan `sys.modules` for the module that exposes
/// `name` resolving back to `w_obj`, skipping `__main__` / `__mp_main__` /
/// `None`, and default to `"__main__"`. Then verify (importing the module)
/// that `module_name.name` resolves back to this exact object, raising a
/// PicklingError otherwise — the dump-time check that the wire reference is
/// actually loadable.
enum ModuleName {
    Utf8(String),
    Surrogate(PyObjectRef),
}

fn whichmodule(w_obj: PyObjectRef, name: &str) -> Result<ModuleName, PyError> {
    // Every reporting path below renders `w_obj`'s repr, and the module scan
    // in between runs arbitrary Python; keep the object in a shadow-stack slot
    // so a relocation cannot leave those reads holding a stale address.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    if name.split('.').any(|s| s == "<locals>") {
        let obj_repr = unsafe {
            pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                obj_slot,
            ))?
        };
        return Err(pickling_error(pyre_interpreter::display::wtf8_format!(
            "Can't pickle local object ",
            obj_repr
        )));
    }
    // `interp_pickle.py whichmodule` returns any non-None
    // `__module__`. A non-string module name is invalid; reject it here with
    // `TypeError("module name must be a string")` — the same error it surfaces
    // once used, raised at resolution time rather than deferred to the import.
    let from_attr: Option<ModuleName> = match pyre_interpreter::baseobjspace::findattr_result(
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
        "__module__",
    )? {
        Some(m) if !unsafe { pyre_object::is_none(m) } => {
            if !unsafe { pyre_object::is_str(m) } {
                return Err(PyError::type_error("module name must be a string"));
            }
            match unsafe { pyre_object::unicodeobject::w_str_get_value_opt(m) } {
                Some(module) => Some(ModuleName::Utf8(module.to_string())),
                None => Some(ModuleName::Surrogate(m)),
            }
        }
        _ => None,
    };
    let module_name = match from_attr {
        Some(ModuleName::Utf8(mn)) => mn,
        Some(ModuleName::Surrogate(w_module_name)) => {
            let _roots = pyre_object::gc_roots::push_roots();
            let _ =
                pyre_object::gc_roots::pin_root(pyre_object::gc_roots::shadow_stack_get(obj_slot));
            let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let _ = pyre_object::gc_roots::pin_root(w_module_name);
            let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            let modules = pyre_interpreter::importing::sys_modules_dict();
            let module = unsafe {
                pyre_object::w_dict_lookup(
                    modules,
                    pyre_object::gc_roots::shadow_stack_get(module_slot),
                )
            }
            .ok_or_else(|| pickling_error("Can't pickle object: module is not in sys.modules"))?;
            let resolved = match getattribute_dotted(module, name) {
                Ok((value, _)) => Some(value),
                Err(error)
                    if matches!(error.kind, pyre_interpreter::PyErrorKind::AttributeError) =>
                {
                    None
                }
                Err(error) => return Err(error),
            };
            return match resolved {
                Some(resolved)
                    if pyre_interpreter::baseobjspace::is_w(
                        resolved,
                        pyre_object::gc_roots::shadow_stack_get(obj_slot),
                    ) =>
                {
                    Ok(ModuleName::Surrogate(
                        pyre_object::gc_roots::shadow_stack_get(module_slot),
                    ))
                }
                Some(_) => Err(pickling_error(
                    "Can't pickle object: global identity mismatch",
                )),
                None => Err(pickling_error("Can't pickle object: global is not found")),
            };
        }
        None => {
            // Scan sys.modules; a match here is already verified by identity.
            let modules = pyre_interpreter::importing::sys_modules_dict();
            let mut found: Option<String> = None;
            if !modules.is_null() {
                // `getattribute_dotted` runs Python and can relocate objects, so
                // pin `w_obj` and every candidate module up front (capturing each
                // name as an owned String — GC-independent), then scan via the
                // pinned slots. The snapshot loop itself triggers no collection.
                let _roots = pyre_object::gc_roots::push_roots();
                let _ = pyre_object::gc_roots::pin_root(pyre_object::gc_roots::shadow_stack_get(
                    obj_slot,
                ));
                let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                let mut candidates: Vec<(String, usize)> = Vec::new();
                for (w_modname, w_module) in
                    unsafe { pyre_object::dictmultiobject::w_dict_items(modules) }
                {
                    if !unsafe { pyre_object::is_str(w_modname) }
                        || unsafe { pyre_object::is_none(w_module) }
                    {
                        continue;
                    }
                    let Some(modname) =
                        (unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_modname) })
                    else {
                        continue;
                    };
                    let modname = modname.to_string();
                    if modname == "__main__" || modname == "__mp_main__" {
                        continue;
                    }
                    let _ = pyre_object::gc_roots::pin_root(w_module);
                    candidates.push((modname, pyre_object::gc_roots::shadow_stack_len() - 1));
                }
                for (modname, mod_slot) in candidates {
                    let w_module = pyre_object::gc_roots::shadow_stack_get(mod_slot);
                    if let Ok((resolved, _)) = getattribute_dotted(w_module, name)
                        && pyre_interpreter::baseobjspace::is_w(
                            resolved,
                            pyre_object::gc_roots::shadow_stack_get(obj_slot),
                        )
                    {
                        found = Some(modname);
                        break;
                    }
                }
            }
            match found {
                Some(mn) => return Ok(ModuleName::Utf8(mn)),
                None => String::from("__main__"),
            }
        }
    };
    // Verify `module_name.name` resolves back to `w_obj` (qualnames walked).
    // CPython pickle.whichmodule converts import failures (including the
    // ModuleNotFoundError subclass), an invalid module name, and a missing
    // sys.modules entry into PicklingError.  Other exceptions raised by a
    // module's dynamic attribute machinery still propagate unchanged.
    let module = match import_module(&module_name) {
        Ok(module) => module,
        Err(error)
            if matches!(
                error.kind,
                pyre_interpreter::PyErrorKind::ImportError
                    | pyre_interpreter::PyErrorKind::ModuleNotFoundError
                    | pyre_interpreter::PyErrorKind::ValueError
                    | pyre_interpreter::PyErrorKind::KeyError
            ) =>
        {
            let _roots = pyre_object::gc_roots::push_roots();
            let mut error = error;
            let error_slot = error.pin(&_roots);
            let obj_repr = unsafe {
                pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                    obj_slot,
                ))?
            };
            error.reload(&_roots, error_slot);
            let detail = error.message_wtf8();
            error.reload(&_roots, error_slot);
            return Err(pickling_error_with_context(
                pyre_interpreter::display::wtf8_format!("Can't pickle ", obj_repr, ": ", detail),
                error,
            ));
        }
        Err(error) => return Err(error),
    };
    // Attribute traversal is deliberately outside the import-error
    // conversion above.  A module's PEP 562 __getattr__ may raise KeyError,
    // and that user exception must propagate rather than become PicklingError.
    let resolved = match getattribute_dotted(module, name) {
        Ok((value, _)) => value,
        Err(error) if matches!(error.kind, pyre_interpreter::PyErrorKind::AttributeError) => {
            let _roots = pyre_object::gc_roots::push_roots();
            let mut error = error;
            let error_slot = error.pin(&_roots);
            let obj_repr = unsafe {
                pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                    obj_slot,
                ))?
            };
            error.reload(&_roots, error_slot);
            return Err(pickling_error_with_context(
                pyre_interpreter::display::wtf8_format!(
                    "Can't pickle ",
                    obj_repr,
                    format!(": it's not found as {module_name}.{name}")
                ),
                error,
            ));
        }
        Err(error) => return Err(error),
    };
    if pyre_interpreter::baseobjspace::is_w(
        resolved,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    ) {
        Ok(ModuleName::Utf8(module_name))
    } else {
        let obj_repr = unsafe {
            pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
                obj_slot,
            ))?
        };
        Err(pickling_error(pyre_interpreter::display::wtf8_format!(
            "Can't pickle ",
            obj_repr,
            format!(": it's not the same object as {module_name}.{name}")
        )))
    }
}

/// `interp_pickle.py save_global` / `save_global2` — save an object by
/// qualified reference. `w_name_opt` carries the name when a `__reduce__`
/// returned a string; otherwise it is derived from `__qualname__`.
fn save_global(
    pickler_slot: usize,
    buf: &mut Framer,
    mut w_obj: PyObjectRef,
    w_name_opt: Option<PyObjectRef>,
) -> Result<(), PyError> {
    let w_name = match w_name_opt {
        Some(n) => n,
        None => match pyre_object::with_roots!(w_obj => pyre_interpreter::baseobjspace::findattr_result(w_obj, "__qualname__"))? {
            Some(n) => n,
            None => pyre_object::with_roots!(w_obj => pyre_interpreter::baseobjspace::findattr_result(w_obj, "__name__"))?
                .ok_or_else(|| pickling_error("Can't pickle object: no __qualname__ / __name__"))?,
        },
    };
    // `whichmodule` imports the home module (to verify the reference), so pin
    // `w_obj` / `w_name` and re-read them afterwards.
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_obj);
    let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let _ = pyre_object::gc_roots::pin_root(w_name);
    let name_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

    let w_name = pyre_object::gc_roots::shadow_stack_get(name_slot);
    if !unsafe { pyre_object::is_str(w_name) } {
        return Err(PyError::type_error("global name must be a string"));
    }
    let Some(name) =
        (unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) }).map(str::to_string)
    else {
        return save_global_surrogate_name(pickler_slot, buf, obj_slot, name_slot);
    };
    // `save_global` / `mangle_dotted_path`: a private component of
    // `__qualname__` is mangled before `whichmodule` verifies the reference.
    let mangled = mangle_dotted_path(&name);
    let name_slot = if mangled != name {
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_str_new_managed(&mangled));
        pyre_object::gc_roots::shadow_stack_len() - 1
    } else {
        name_slot
    };
    let name = mangled;
    let module_name = whichmodule(pyre_object::gc_roots::shadow_stack_get(obj_slot), &name)?;
    let module_name = match module_name {
        ModuleName::Utf8(module_name) => module_name,
        ModuleName::Surrogate(w_module_name) => {
            let _ = pyre_object::gc_roots::pin_root(w_module_name);
            let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            return save_global_surrogate_module(
                pickler_slot,
                buf,
                obj_slot,
                name_slot,
                module_slot,
            );
        }
    };

    // protocol >= 2: a `copyreg` extension code is emitted as EXT1/EXT2/EXT4
    // (and the object is not memoized — the reference is idempotent).
    if cur_pickler(pickler_slot).proto >= 2
        && let Some(code) = extension_code(&module_name, &name)?
    {
        write_ext(buf, code)?;
        return Ok(());
    }

    if cur_pickler(pickler_slot).proto >= 4 {
        save(
            pickler_slot,
            buf,
            pyre_object::w_str_new_managed(&module_name),
        )?;
        save(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(name_slot),
        )?;
        buf.push(op::STACK_GLOBAL);
    } else if name.contains('.') {
        // protocol < 4 nested: objects with a multi-part `__qualname__` are
        // represented as `getattr(getattr(..., attrname1), attrname2)`. The
        // top-level name is emitted by GLOBAL and each remaining dotted part
        // by one `getattr(<current>, attrname)` REDUCE. `getattr` and the
        // attrname strings memoize through `save`; the top-level GLOBAL and
        // the intermediate tuples are not memoized, and the final result is
        // memoized by the trailing `memoize(obj)`.
        let parts: Vec<&str> = name.split('.').collect();
        let rest = &parts[1..];
        for _ in rest {
            let w_getattr = builtin_attr("getattr")?;
            save(pickler_slot, buf, w_getattr)?;
            if cur_pickler(pickler_slot).proto < 2 {
                buf.push(op::MARK);
            }
        }
        save_toplevel_by_name(pickler_slot, buf, &module_name, parts[0])?;
        for attrname in rest {
            save(pickler_slot, buf, pyre_object::w_str_new_managed(attrname))?;
            if cur_pickler(pickler_slot).proto < 2 {
                buf.push(op::TUPLE);
            } else {
                buf.push(op::TUPLE2);
            }
            buf.push(op::REDUCE);
        }
    } else {
        save_toplevel_by_name(pickler_slot, buf, &module_name, &name)?;
    }
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    )?;
    Ok(())
}

fn save_global_surrogate_module(
    pickler_slot: usize,
    buf: &mut Framer,
    obj_slot: usize,
    name_slot: usize,
    module_slot: usize,
) -> Result<(), PyError> {
    if cur_pickler(pickler_slot).proto < 4 {
        let encoding = if cur_pickler(pickler_slot).proto < 3 {
            "ascii"
        } else {
            "utf-8"
        };
        return match pyre_interpreter::type_methods::encode_object(
            pyre_object::gc_roots::shadow_stack_get(module_slot),
            encoding,
            "strict",
        ) {
            Ok(_) => Err(pickling_error(
                "surrogate module identifier unexpectedly encoded",
            )),
            Err(error) => Err(identifier_encoding_error(
                error,
                pyre_object::gc_roots::shadow_stack_get(module_slot),
                "module",
                cur_pickler(pickler_slot).proto,
            )),
        };
    }
    save(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(module_slot),
    )?;
    save(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    )?;
    buf.push(op::STACK_GLOBAL);
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    )?;
    Ok(())
}

/// CPython 3.14 `save_global` path for a name containing a lone surrogate.
///
/// Attribute lookup keeps the name as a wrapped Python string, matching
/// `PyObject_GetOptionalAttr(module, name)`. Protocols before STACK_GLOBAL
/// then fail while strictly encoding the GLOBAL identifier; protocol >= 4
/// serializes the surrogatepass UTF-8 through `save_str`.
fn save_global_surrogate_name(
    pickler_slot: usize,
    buf: &mut Framer,
    obj_slot: usize,
    name_slot: usize,
) -> Result<(), PyError> {
    let w_obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
    let w_module_name = match pyre_interpreter::baseobjspace::findattr_result(w_obj, "__module__")?
    {
        Some(module) if !unsafe { pyre_object::is_none(module) } => {
            if !unsafe { pyre_object::is_str(module) } {
                return Err(PyError::type_error("module name must be a string"));
            }
            module
        }
        _ => pyre_object::w_str_new("__main__"),
    };
    let _ = pyre_object::gc_roots::pin_root(w_module_name);
    let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let module_name = unsafe {
        pyre_object::unicodeobject::w_str_get_value_opt(pyre_object::gc_roots::shadow_stack_get(
            module_slot,
        ))
    };
    let module = if let Some(module_name) = module_name {
        import_module(module_name)?
    } else {
        let modules = pyre_interpreter::importing::sys_modules_dict();
        unsafe {
            pyre_object::w_dict_lookup(
                modules,
                pyre_object::gc_roots::shadow_stack_get(module_slot),
            )
        }
        .ok_or_else(|| pickling_error("Can't pickle object: module is not in sys.modules"))?
    };
    let (resolved, _) = crate::module::_pickle::getattribute_dotted_obj(
        module,
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    )?;
    if !pyre_interpreter::baseobjspace::is_w(
        resolved,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    ) {
        return Err(pickling_error(
            "Can't pickle object: global identity mismatch",
        ));
    }

    if cur_pickler(pickler_slot).proto < 4 {
        let encoding = if cur_pickler(pickler_slot).proto < 3 {
            "ascii"
        } else {
            "utf-8"
        };
        if let Err(error) = pyre_interpreter::type_methods::encode_object(
            pyre_object::gc_roots::shadow_stack_get(module_slot),
            encoding,
            "strict",
        ) {
            return Err(identifier_encoding_error(
                error,
                pyre_object::gc_roots::shadow_stack_get(module_slot),
                "module",
                cur_pickler(pickler_slot).proto,
            ));
        }
        return match pyre_interpreter::type_methods::encode_object(
            pyre_object::gc_roots::shadow_stack_get(name_slot),
            encoding,
            "strict",
        ) {
            Ok(_) => Err(pickling_error(
                "surrogate global identifier unexpectedly encoded",
            )),
            Err(error) => Err(identifier_encoding_error(
                error,
                pyre_object::gc_roots::shadow_stack_get(name_slot),
                "global",
                cur_pickler(pickler_slot).proto,
            )),
        };
    }

    save(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(module_slot),
    )?;
    save(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    )?;
    buf.push(op::STACK_GLOBAL);
    memoize(
        pickler_slot,
        buf,
        pyre_object::gc_roots::shadow_stack_get(obj_slot),
    )?;
    Ok(())
}

fn identifier_encoding_error(
    mut context: PyError,
    w_identifier: PyObjectRef,
    kind: &str,
    proto: i64,
) -> PyError {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(w_identifier);
    let identifier_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let context_obj = context.to_exc_object();
    let _ = pyre_object::gc_roots::pin_root(context_obj);
    let context_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let identifier_repr = unsafe {
        pyre_interpreter::display::py_repr_wtf8(pyre_object::gc_roots::shadow_stack_get(
            identifier_slot,
        ))
    }
    .unwrap_or_else(|_| rustpython_wtf8::Wtf8Buf::from_string("<identifier>".to_string()));
    let mut error = pickling_error(pyre_interpreter::display::wtf8_format!(
        format!("can't pickle {kind} identifier "),
        identifier_repr,
        format!(" using pickle protocol {proto}")
    ));
    let exc = error.to_exc_object();
    let _ = pyre_object::gc_roots::pin_root(exc);
    let exc_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    pyre_interpreter::error::chain_context(
        pyre_object::gc_roots::shadow_stack_get(exc_slot),
        pyre_object::gc_roots::shadow_stack_get(context_slot),
    );
    error.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
    error
}

/// `_save_toplevel_by_name` — emit a GLOBAL opcode for a top-level name,
/// applying the protocol-< 3 `fix_imports` py3 → py2 reverse map.
fn save_toplevel_by_name(
    pickler_slot: usize,
    buf: &mut Framer,
    module_name: &str,
    name: &str,
) -> Result<(), PyError> {
    let (module_name, name) =
        if cur_pickler(pickler_slot).proto < 3 && cur_pickler(pickler_slot).fix_imports {
            crate::module::_pickle::compat_map(module_name, name, true)?
        } else {
            (module_name.to_string(), name.to_string())
        };
    let encoding = if cur_pickler(pickler_slot).proto < 3 {
        "ascii"
    } else {
        "utf-8"
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let w_module_name = pyre_object::w_str_new_managed(&module_name);
    let _ = pyre_object::gc_roots::pin_root(w_module_name);
    let module_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let w_name = pyre_object::w_str_new_managed(&name);
    let _ = pyre_object::gc_roots::pin_root(w_name);
    let name_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let module_bytes = pyre_interpreter::type_methods::encode_object(
        pyre_object::gc_roots::shadow_stack_get(module_slot),
        encoding,
        "strict",
    )
    .map_err(|error| {
        identifier_encoding_error(
            error,
            pyre_object::gc_roots::shadow_stack_get(module_slot),
            "module",
            cur_pickler(pickler_slot).proto,
        )
    })?;
    let name_bytes = pyre_interpreter::type_methods::encode_object(
        pyre_object::gc_roots::shadow_stack_get(name_slot),
        encoding,
        "strict",
    )
    .map_err(|error| {
        identifier_encoding_error(
            error,
            pyre_object::gc_roots::shadow_stack_get(name_slot),
            "global",
            cur_pickler(pickler_slot).proto,
        )
    })?;
    buf.push(op::GLOBAL);
    buf.extend_from_slice(&module_bytes);
    buf.push(b'\n');
    buf.extend_from_slice(&name_bytes);
    buf.push(b'\n');
    Ok(())
}

/// `save_global2`: look up `(module_name, name)` in `State.w_extension_registry`.
/// A missing key is `Ok(None)`; a present value is `space.int_w`'d
/// (`object()` TypeError, `2**1000` OverflowError).
fn extension_code(module_name: &str, name: &str) -> Result<Option<i64>, PyError> {
    let Some(state) = super::pickle_state() else {
        return Ok(None);
    };
    // Build the (module, name) key before touching the cached slot, then pin
    // it across `finditem` — the same bracketing `compat_map` uses for its
    // mapping key (`save_global2` `w_mod_and_name`).
    let mut key_items = pyre_object::gc_roots::RootedItems::new();
    key_items.push(pyre_object::w_str_new_managed(module_name));
    key_items.push(pyre_object::w_str_new_managed(name));
    let key = pyre_object::tupleobject::w_tuple_new(key_items.take());
    let _key_root = pyre_object::gc_roots::push_roots();
    let key = pyre_object::gc_roots::pin_root(key);
    let w_registry = unsafe { std::ptr::addr_of!((*state).w_extension_registry).read() };
    match pyre_interpreter::baseobjspace::finditem(w_registry, key)? {
        Some(w_code) => {
            // [3.15-spec] None code raises TypeError (pickletester test_bad_ext_code); W_Pickler.save_global2 skips it.
            let w_code = pyre_object::gc_roots::pin_root(w_code);
            if unsafe { pyre_object::is_none(w_code) } {
                return Err(PyError::type_error(
                    "'NoneType' object cannot be interpreted as an integer",
                ));
            }
            Ok(Some(pyre_interpreter::baseobjspace::int_w(w_code)?))
        }
        None => Ok(None),
    }
}

/// `write_packB` — `opcode + chr(val)`.
fn write_pack_b(buf: &mut Framer, opcode: u8, val: i64) {
    buf.push(opcode);
    buf.push(val as u8);
}

/// `write_packH` — opcode plus two little-endian bytes (`val & 0xff` each).
fn write_pack_h(buf: &mut Framer, opcode: u8, mut val: i64) {
    buf.push(opcode);
    for _ in 0..2 {
        buf.push((val & 0xff) as u8);
        val >>= 8;
    }
}

/// `write_packi` / `packi` — opcode plus four little-endian bytes.
fn write_pack_i(buf: &mut Framer, opcode: u8, mut val: i64) {
    buf.push(opcode);
    for _ in 0..4 {
        buf.push((val & 0xff) as u8);
        val >>= 8;
    }
}

/// `save_global2` EXT1/EXT2/EXT4 after `code = space.int_w(w_code)`.
fn write_ext(buf: &mut Framer, code: i64) -> Result<(), PyError> {
    // save_global2 asserts `code > 0`; test_bad_ext_code observes RuntimeError for <=0 and >0x7fffffff.
    if code <= 0 || code > 0x7fffffff {
        return Err(PyError::runtime_error(format!(
            "extension code {code} is out of range"
        )));
    }
    if code <= 0xff {
        write_pack_b(buf, op::EXT1, code);
    } else if code <= 0xffff {
        write_pack_h(buf, op::EXT2, code);
    } else {
        write_pack_i(buf, op::EXT4, code);
    }
    Ok(())
}

/// `__builtins__.<name>` (e.g. `getattr`), via the execution context's
/// `lookup_builtin` (the `LOAD_GLOBAL` path). Only used on the rare nested
/// protocol < 4 path.
fn builtin_attr(name: &str) -> Result<PyObjectRef, PyError> {
    crate::module::_pickle::lookup_builtin(name)
        .ok_or_else(|| pickling_error(format!("Can't resolve builtin {name:?}")))
}

/// `interp_pickle.py save_reduce`. `rv` is the 2-to-6 element reduce tuple
/// `(func, args[, state[, listitems[, dictitems[, state_setter]]]])`.
fn save_reduce(
    pickler_slot: usize,
    buf: &mut Framer,
    rv: &[PyObjectRef],
    w_obj_opt: Option<PyObjectRef>,
) -> Result<(), PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    // `pin_items` allocates a list.  Publish the reduce object and every
    // reduce value first, then normalize once: a `pin_root` of `w_obj`
    // alone is a safepoint that would leave the still-unpublished `rv`
    // slice invisible to a foreign collection.
    let has_obj = w_obj_opt.is_some();
    let mut live = Vec::with_capacity(rv.len() + usize::from(has_obj));
    if let Some(o) = w_obj_opt {
        live.push(o);
    }
    live.extend_from_slice(rv);
    let base = pyre_object::gc_roots::publish_roots(&live);
    pyre_object::gc_roots::normalize_roots(base, live.len());
    let w_obj_slot = has_obj.then_some(base);
    let rv_off = usize::from(has_obj);
    let rv_reloaded: Vec<_> = (0..rv.len())
        .map(|i| pyre_object::gc_roots::shadow_stack_get(base + rv_off + i))
        .collect();
    // Recursive saves (and the reduce callbacks they invoke) relocate young
    // objects, so pin the reduce values in a GC-walked `list` and re-read each
    // one immediately before it is consumed.
    let rv_len = rv.len();
    let rv_slot = pin_items(rv_reloaded);
    let rv_get = |i: usize| pinned_get(rv_slot, i);
    let present = |i: usize| i < rv_len && !unsafe { pyre_object::is_none(pinned_get(rv_slot, i)) };

    if !pyre_interpreter::baseobjspace::callable_w(rv_get(0)) {
        return Err(pickling_error(format!(
            "first item of the tuple returned by __reduce__ must be callable, not {}",
            pyre_interpreter::error::type_name_of(rv_get(0))
        )));
    }
    if !unsafe { pyre_object::is_tuple(rv_get(1)) } {
        return Err(pickling_error(format!(
            "second item of the tuple returned by __reduce__ must be a tuple, not {}",
            pyre_interpreter::error::type_name_of(rv_get(1))
        )));
    }

    let has_state = present(2);
    let has_listitems = present(3);
    let has_dictitems = present(4);
    let has_state_setter = present(5);

    // CPython's native pickler accepts iterators here, not arbitrary
    // iterables. This is the C implementation's structural counterpart of
    // PyIter_Check in save_reduce; accepting a list silently changes when its
    // contents are observed and misses mutation errors.
    if has_listitems
        && pyre_interpreter::baseobjspace::findattr_result(rv_get(3), "__next__")?.is_none()
    {
        return Err(pickling_error(format!(
            "fourth item of the tuple returned by __reduce__ must be an iterator, not {}",
            pyre_interpreter::error::type_name_of(rv_get(3))
        )));
    }
    if has_dictitems
        && pyre_interpreter::baseobjspace::findattr_result(rv_get(4), "__next__")?.is_none()
    {
        return Err(pickling_error(format!(
            "fifth item of the tuple returned by __reduce__ must be an iterator, not {}",
            pyre_interpreter::error::type_name_of(rv_get(4))
        )));
    }
    if has_state_setter && !pyre_interpreter::baseobjspace::callable_w(rv_get(5)) {
        return Err(pickling_error(format!(
            "sixth item of the tuple returned by __reduce__ must be callable, not {}",
            pyre_interpreter::error::type_name_of(rv_get(5))
        )));
    }

    let func_name = func_name_str(rv_get(0))?;

    // Pin the args tuple; its elements are re-read per save.
    let _ = pyre_object::gc_roots::pin_root(rv_get(1));
    let args_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let args_get = |i: usize| unsafe {
        pyre_object::tupleobject::w_tuple_getitem(
            pyre_object::gc_roots::shadow_stack_get(args_slot),
            i as i64,
        )
        .unwrap()
    };
    let args_len = unsafe {
        pyre_object::tupleobject::w_tuple_len(pyre_object::gc_roots::shadow_stack_get(args_slot))
    };

    if cur_pickler(pickler_slot).proto >= 2 && func_name.as_deref() == Some("__newobj_ex__") {
        if args_len != 3 {
            return Err(pickling_error(format!(
                "__newobj_ex__ expected 3 arguments, got {args_len}"
            )));
        }
        if pyre_interpreter::baseobjspace::findattr_result(args_get(0), "__new__")?.is_none() {
            return Err(pickling_error(
                "first argument to __newobj_ex__() has no __new__",
            ));
        }
        if !unsafe { pyre_object::is_tuple(args_get(1)) } {
            return Err(pickling_error(format!(
                "second argument to __newobj_ex__() must be a tuple, not {}",
                pyre_interpreter::error::type_name_of(args_get(1))
            )));
        }
        if !unsafe { pyre_object::is_dict(args_get(2)) } {
            return Err(pickling_error(format!(
                "third argument to __newobj_ex__() must be a dict, not {}",
                pyre_interpreter::error::type_name_of(args_get(2))
            )));
        }
        if let Some(slot) = w_obj_slot {
            let w_class = pyre_interpreter::baseobjspace::getattr_str(
                pyre_object::gc_roots::shadow_stack_get(slot),
                "__class__",
            )?;
            let _ = pyre_object::gc_roots::pin_root(w_class);
            let class_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if !pyre_interpreter::baseobjspace::is_w(
                args_get(0),
                pyre_object::gc_roots::shadow_stack_get(class_slot),
            ) {
                let cls_repr = unsafe { pyre_interpreter::display::py_repr_wtf8(args_get(0))? };
                let obj_class_repr = unsafe {
                    pyre_interpreter::display::py_repr_wtf8(
                        pyre_object::gc_roots::shadow_stack_get(class_slot),
                    )?
                };
                return Err(pickling_error(pyre_interpreter::display::wtf8_format!(
                    "first argument to __newobj_ex__() must be ",
                    obj_class_repr,
                    ", not ",
                    cls_repr
                )));
            }
        }
        if !unsafe { pyre_object::is_tuple(args_get(1)) } {
            return Err(pickling_error(format!(
                "second argument to __newobj_ex__() must be a tuple, not {}",
                pyre_interpreter::baseobjspace::object_functionstr_type_name(args_get(1)),
            )));
        }
        if !unsafe { pyre_object::is_dict(args_get(2)) } {
            return Err(pickling_error(format!(
                "third argument to __newobj_ex__() must be a dict, not {}",
                pyre_interpreter::baseobjspace::object_functionstr_type_name(args_get(2)),
            )));
        }
        if cur_pickler(pickler_slot).proto >= 4 {
            if let Err(err) = save(pickler_slot, buf, args_get(0)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("class"),
                ));
            }
            if let Err(err) = save(pickler_slot, buf, args_get(1)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("__new__ arguments"),
                ));
            }
            if let Err(err) = save(pickler_slot, buf, args_get(2)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("__new__ arguments"),
                ));
            }
            buf.push(op::NEWOBJ_EX);
        } else {
            // pickle.py. Protocol 2/3 has no NEWOBJ_EX opcode, so
            // construct `partial(cls.__new__, cls, *args, **kwargs)` and
            // reduce that zero-argument callable. Keeping `cls` and `args`
            // inside the partial is observable in both reconstruction and
            // the nested PEP 678 notes emitted while the partial is saved.
            let w_new = pyre_interpreter::baseobjspace::getattr_str(args_get(0), "__new__")?;
            let _ = pyre_object::gc_roots::pin_root(w_new);
            let new_slot = pyre_object::gc_roots::shadow_stack_len() - 1;

            let functools = import_module("functools")?;
            let w_partial = pyre_interpreter::baseobjspace::getattr_str(functools, "partial")?;
            let kw_items = unsafe { pyre_object::dictmultiobject::w_dict_items(args_get(2)) };
            let mut kwargs = Vec::with_capacity(kw_items.len());
            for (k, v) in kw_items {
                if !unsafe { pyre_object::is_str(k) } {
                    return Err(pickling_error("__newobj_ex__ kwargs keys must be strings"));
                }
                kwargs.push((
                    unsafe { pyre_object::unicodeobject::w_str_get_wtf8(k) }.to_owned(),
                    v,
                ));
            }
            let ec = pyre_interpreter::call::getexecutioncontext();
            if ec.is_null() {
                return Err(pickling_error("no execution context for __newobj_ex__"));
            }
            let frame = unsafe { (*ec).gettopframe() };
            if frame.is_null() {
                return Err(pickling_error("no frame for __newobj_ex__ at protocol < 4"));
            }
            // Re-read every positional input from its root after the imports
            // and kwargs conversion above, which may have relocated them.
            let mut partial_args = Vec::with_capacity(2 + tuple_items(args_get(1)).len());
            partial_args.push(pyre_object::gc_roots::shadow_stack_get(new_slot));
            partial_args.push(args_get(0));
            partial_args.extend(tuple_items(args_get(1)));
            let w_func = pyre_interpreter::call::call_with_kwargs(
                unsafe { &mut *frame },
                w_partial,
                &partial_args,
                &kwargs,
            )?;
            let _ = pyre_object::gc_roots::pin_root(w_func);
            let func_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if let Err(err) = save(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(func_slot),
            ) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("reconstructor"),
                ));
            }
            let empty_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ =
                pyre_object::gc_roots::pin_root(pyre_object::tupleobject::w_tuple_new(Vec::new()));
            save(
                pickler_slot,
                buf,
                pyre_object::gc_roots::shadow_stack_get(empty_slot),
            )?;
            buf.push(op::REDUCE);
        }
    } else if cur_pickler(pickler_slot).proto >= 2 && func_name.as_deref() == Some("__newobj__") {
        if args_len == 0 {
            return Err(pickling_error(
                "__newobj__ expected at least 1 argument, got 0",
            ));
        }
        if pyre_interpreter::baseobjspace::findattr_result(args_get(0), "__new__")?.is_none() {
            return Err(pickling_error(
                "first argument to __newobj__() has no __new__",
            ));
        }
        if let Some(slot) = w_obj_slot {
            let w_class = pyre_interpreter::baseobjspace::getattr_str(
                pyre_object::gc_roots::shadow_stack_get(slot),
                "__class__",
            )?;
            let _ = pyre_object::gc_roots::pin_root(w_class);
            let class_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
            if !pyre_interpreter::baseobjspace::is_w(
                args_get(0),
                pyre_object::gc_roots::shadow_stack_get(class_slot),
            ) {
                let cls_repr = unsafe { pyre_interpreter::display::py_repr_wtf8(args_get(0))? };
                let obj_class_repr = unsafe {
                    pyre_interpreter::display::py_repr_wtf8(
                        pyre_object::gc_roots::shadow_stack_get(class_slot),
                    )?
                };
                return Err(pickling_error(pyre_interpreter::display::wtf8_format!(
                    "first argument to __newobj__() must be ",
                    obj_class_repr,
                    ", not ",
                    cls_repr
                )));
            }
        }
        let w_newargs =
            pyre_object::tupleobject::w_tuple_new((1..args_len).map(&args_get).collect());
        let _ = pyre_object::gc_roots::pin_root(w_newargs);
        let newargs_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        if let Err(err) = save(pickler_slot, buf, args_get(0)) {
            return Err(add_reduce_note(
                err,
                w_obj_slot,
                rustpython_wtf8::Wtf8::new("class"),
            ));
        }
        if let Err(err) = save(
            pickler_slot,
            buf,
            pyre_object::gc_roots::shadow_stack_get(newargs_slot),
        ) {
            return Err(add_reduce_note(
                err,
                w_obj_slot,
                rustpython_wtf8::Wtf8::new("__new__ arguments"),
            ));
        }
        buf.push(op::NEWOBJ);
    } else {
        if let Err(err) = save(pickler_slot, buf, rv_get(0)) {
            return Err(add_reduce_note(
                err,
                w_obj_slot,
                rustpython_wtf8::Wtf8::new("reconstructor"),
            ));
        }
        if let Err(err) = save(pickler_slot, buf, rv_get(1)) {
            return Err(add_reduce_note(
                err,
                w_obj_slot,
                rustpython_wtf8::Wtf8::new("reconstructor arguments"),
            ));
        }
        buf.push(op::REDUCE);
    }

    if let Some(slot) = w_obj_slot {
        let w_obj = pyre_object::gc_roots::shadow_stack_get(slot);
        if let Some(idx) = memo_get(pickler_slot, w_obj) {
            buf.push(op::POP);
            write_get(pickler_slot, buf, idx)?;
        } else {
            memoize(pickler_slot, buf, w_obj)?;
        }
    }

    if has_listitems {
        let _ = pyre_object::gc_roots::pin_root(rv_get(3));
        let items_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        batch_appends(pickler_slot, buf, items_slot, w_obj_slot)?;
    }
    if has_dictitems {
        let _ = pyre_object::gc_roots::pin_root(rv_get(4));
        let pairs_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        batch_setitems(pickler_slot, buf, pairs_slot, w_obj_slot)?;
    }
    if has_state {
        if has_state_setter {
            if let Err(err) = save(pickler_slot, buf, rv_get(5)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("state setter"),
                ));
            }
            let state_obj = w_obj_slot
                .map(pyre_object::gc_roots::shadow_stack_get)
                .unwrap_or_else(pyre_object::w_none);
            save(pickler_slot, buf, state_obj)?;
            if let Err(err) = save(pickler_slot, buf, rv_get(2)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("state"),
                ));
            }
            buf.push(op::TUPLE2);
            buf.push(op::REDUCE);
            buf.push(op::POP);
        } else {
            if let Err(err) = save(pickler_slot, buf, rv_get(2)) {
                return Err(add_reduce_note(
                    err,
                    w_obj_slot,
                    rustpython_wtf8::Wtf8::new("state"),
                ));
            }
            buf.push(op::BUILD);
        }
    }
    Ok(())
}

/// The `__name__` of a callable as an owned `String`, if it is a str.
fn func_name_str(w_func: PyObjectRef) -> Result<Option<String>, PyError> {
    let Some(w_name) = pyre_interpreter::baseobjspace::findattr_result(w_func, "__name__")? else {
        return Ok(None);
    };
    if unsafe { pyre_object::is_str(w_name) } {
        Ok(Some(
            pyre_interpreter::baseobjspace::str_utf8_w(w_name)?.to_string(),
        ))
    } else {
        Ok(None)
    }
}

fn tuple_items(w_tuple: PyObjectRef) -> Vec<PyObjectRef> {
    let n = unsafe { pyre_object::tupleobject::w_tuple_len(w_tuple) };
    (0..n)
        .map(|i| unsafe { pyre_object::tupleobject::w_tuple_getitem(w_tuple, i as i64).unwrap() })
        .collect()
}
