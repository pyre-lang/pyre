//! In-memory binary stream — PyPy `pypy/module/_io/interp_bytesio.py`.

use pyre_object::*;

const AT_END: i64 = -1;

// CPython 3.14 Modules/_io/_iomodule.c:ADD_TYPE creates the immutable
// BytesIO heap spec.
#[crate::pyre_class("_io.BytesIO", cpython_heaptype, user_layout, weakrefable)]
pub struct W_BytesIO {
    // rpython/rlib/rStringIO.py:16-23 splits immutable strings between an
    // append-optimized builder and a mutable character list. A bytearray is
    // already mutable and appendable, so this is their single storage object.
    buffer: PyObjectRef,
    pos: i64,
    closed: bool,
    // interp_iobase.py W_IOBase.w_dict — null until getdict.
    pub(crate) w_dict: PyObjectRef,
}

impl Default for W_BytesIO {
    fn default() -> Self {
        Self {
            ob: PyObject::default(),
            buffer: PY_NULL,
            pos: AT_END,
            closed: false,
            w_dict: PY_NULL,
            lifeline: PY_NULL,
        }
    }
}

impl W_BytesIO {
    fn self_obj(&self) -> PyObjectRef {
        self as *const Self as PyObjectRef
    }

    fn check_closed(&self) -> Result<(), crate::PyError> {
        if self.closed {
            Err(crate::PyError::value_error("I/O operation on closed file."))
        } else {
            Ok(())
        }
    }

    fn check_exports(&mut self) -> Result<(), crate::PyError> {
        if self.buffer.is_null() {
            return Ok(());
        }
        // `W_BytesIO._check_exports`. `export_count` lives on the bytearray
        // rather than beside `pos`: `getbuffer` hands out a view of that
        // object, so its own exporter lock already counts the live views and
        // releases them, where `BytesIOView.releasebuffer` has to decrement a
        // counter of its own.
        unsafe { crate::builtins::bytearray_check_exports(self.buffer) }
    }

    fn getsize(&self) -> i64 {
        if self.buffer.is_null() {
            0
        } else {
            unsafe { pyre_object::bytearrayobject::w_bytearray_len(self.buffer) as i64 }
        }
    }

    fn tell_pos(&self) -> i64 {
        if self.pos == AT_END {
            self.getsize()
        } else {
            self.pos
        }
    }

    fn seek_pos(&mut self, mut position: i64, mode: i64) {
        // rpython/rlib/rStringIO.py:103-119 — preserve AT_END rather than
        // materializing the numeric end position.
        if mode == 0 {
            if position == self.getsize() {
                self.pos = AT_END;
                return;
            }
        } else if mode == 1 {
            if self.pos == AT_END {
                self.pos = self.getsize();
            }
            position += self.pos;
        } else if mode == 2 {
            if position == 0 {
                self.pos = AT_END;
                return;
            }
            position += self.getsize();
        }
        if position < 0 {
            position = 0;
        }
        self.pos = position;
    }

    fn read_bytes(&mut self, size: i64) -> Vec<u8> {
        // rpython/rlib/rStringIO.py:129-149.
        let p = self.pos;
        if p == 0 && size < 0 {
            self.pos = AT_END;
            return unsafe { pyre_object::bytearrayobject::w_bytearray_data(self.buffer).to_vec() };
        }
        if p == AT_END || size == 0 {
            return Vec::new();
        }
        let mysize = self.getsize();
        let mut count = mysize - p;
        if size >= 0 {
            count = count.min(size);
        }
        if count <= 0 {
            return Vec::new();
        }
        if p == 0 && count == mysize {
            self.pos = AT_END;
        } else {
            self.pos = p + count;
        }
        unsafe {
            pyre_object::bytearrayobject::w_bytearray_data(self.buffer)
                [p as usize..(p + count) as usize]
                .to_vec()
        }
    }

    fn readline_bytes(&mut self, size: i64) -> Vec<u8> {
        // rpython/rlib/rStringIO.py:151-176.
        let p = self.pos;
        if p == AT_END || size == 0 {
            return Vec::new();
        }
        let length = self.getsize();
        let count = length - p;
        if count <= 0 {
            return Vec::new();
        }
        let mut end = length;
        if size >= 0 && size < count {
            end = p + size;
        }
        let newline = unsafe {
            pyre_object::bytearrayobject::w_bytearray_find(self.buffer, b'\n', p as usize)
        };
        if newline >= 0 && newline < end {
            end = newline + 1;
        }
        self.pos = end;
        unsafe {
            pyre_object::bytearrayobject::w_bytearray_data(self.buffer)[p as usize..end as usize]
                .to_vec()
        }
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<i64, crate::PyError> {
        if data.is_empty() {
            return Ok(0);
        }
        if self.pos == AT_END {
            let vec = unsafe { pyre_object::bytearrayobject::w_bytearray_vec_mut(self.buffer) };
            let old_len = vec.len();
            // rStringIO.py:69-72 `__fast_write` appends to a StringBuilder,
            // whose growth is amortized across the run.  An exact reservation
            // reallocates and copies the whole buffer per write, making a
            // chunked stream quadratic in its length.
            vec.try_reserve(data.len())
                .map_err(|_| crate::PyError::memory_error(""))?;
            vec.extend_from_slice(data);
            unsafe { pyre_object::bytearrayobject::w_bytearray_sync_alloc(self.buffer, old_len) };
            return Ok(data.len() as i64);
        }

        // rpython/rlib/rStringIO.py:72-101 `__slow_write` overwrites in place,
        // extends past EOF, and fills an overseeked gap with NUL bytes.
        let p = self.pos as usize;
        let end = p
            .checked_add(data.len())
            .ok_or_else(|| crate::PyError::overflow_error("new position too large"))?;
        if end > i64::MAX as usize {
            return Err(crate::PyError::overflow_error("new position too large"));
        }
        let vec = unsafe { pyre_object::bytearrayobject::w_bytearray_vec_mut(self.buffer) };
        let old_len = vec.len();
        if end > old_len {
            // `__slow_write` extends `self.__bigbuffer` with `+=`, amortized
            // for the same reason the fast path's builder is.
            vec.try_reserve(end - old_len)
                .map_err(|_| crate::PyError::memory_error(""))?;
            if p > vec.len() {
                vec.resize(p, 0);
            }
            vec.resize(end, 0);
            unsafe { pyre_object::bytearrayobject::w_bytearray_sync_alloc(self.buffer, old_len) };
        }
        vec[p..end].copy_from_slice(data);
        self.pos = if end > old_len { AT_END } else { end as i64 };
        Ok(data.len() as i64)
    }

    fn truncate_to(&mut self, size: i64) {
        // rpython/rlib/rStringIO.py:178-200 never enlarges and always seeks
        // to the resulting end using the AT_END sentinel.
        let vec = unsafe { pyre_object::bytearrayobject::w_bytearray_vec_mut(self.buffer) };
        let old_len = vec.len();
        if size < vec.len() as i64 {
            vec.truncate(size as usize);
        }
        unsafe { pyre_object::bytearrayobject::w_bytearray_sync_alloc(self.buffer, old_len) };
        self.pos = AT_END;
    }

    /// `space.buffer_w(w_data, space.BUF_CONTIG_RO)` — the contiguous
    /// read-only bytes `descr_init` and `write_w` both copy from.
    fn contiguous_bytes(mut w_data: PyObjectRef) -> Result<Vec<u8>, crate::PyError> {
        let Some(data) = pyre_object::with_roots!(w_data =>
            crate::baseobjspace::simple_buffer_bytes(w_data)
                .map(|input| input.map(crate::baseobjspace::SimpleBufferBytes::into_bytes)))?
        else {
            return Err(crate::PyError::type_error(format!(
                "a bytes-like object is required, not '{}'",
                crate::type_methods::arg_type_name(w_data)
            )));
        };
        Ok(data)
    }

    /// Re-read the receiver from `slot` after Python code ran.
    ///
    /// `space.buffer_w` / `space.acquire_writebuf` / `space.r_longlong_w`
    /// each reach a method a Python class may define (`__buffer__`,
    /// `__index__`), and a collection inside one of those moves the stream —
    /// leaving the `&mut self` the method was entered with behind the
    /// forwarding pointer, so a `closed` set by the callback is invisible and
    /// the copy lands in the abandoned body.  Upstream has no counterpart:
    /// RPython's GC transform keeps `self` live across the call for it.
    fn from_slot(slot: usize) -> &'static mut Self {
        super::from_pinned_slot(slot)
    }

    /// Pin the receiver so [`Self::from_slot`] can recover it, and answer the
    /// slot it landed in.
    #[majit_macros::always_inline]
    fn pin_self(&self) -> usize {
        super::pin_io_self(self.self_obj())
    }

    fn reset_buffer(slot: usize) {
        // `w_bytearray_new` can collect; `gct_direct_call` reloads live roots
        // afterwards, which here is `from_slot` before the store.
        let buffer = pyre_object::bytearrayobject::w_bytearray_new(0);
        let this = Self::from_slot(slot);
        this.buffer = buffer;
        this.pos = AT_END;
        this.closed = false;
        pyre_object::gc_hook::try_gc_write_barrier(
            this as *mut Self as pyre_object::gc_hook::GCREF,
        );
    }
}

// interp_bytesio.py W_BytesIO read/write/seek/truncate run under
// PyPy's GIL; the stripe covers a mutator that has dropped the GIL;
// keyed on the class because the receiver can move.
static BYTESIO_LOCKS: pyre_object::objlock::LockFamily = pyre_object::objlock::LockFamily::new();

/// The guard is the zero word while `gil_disabled` is unpublished.
fn bytesio_lock(obj: PyObjectRef) -> pyre_object::objlock::ObjectLockGuard {
    let disabled = pyre_object::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        bytesio_lock_acquire(obj)
    } else {
        0
    };
    unsafe { pyre_object::objlock::ObjectLockGuard::from_word(lock) }
}

/// # Safety
/// `obj` must be a live BytesIO. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
fn bytesio_lock_acquire(obj: PyObjectRef) -> usize {
    BYTESIO_LOCKS.acquire(unsafe { pyre_object::mapdict::instance_getclass(obj) } as usize)
}

pub fn bytesio_locks_after_fork_child() {
    BYTESIO_LOCKS.after_fork_child();
}

#[crate::pyre_methods(
    base = super::buffered_iobase_type(),
    weakrefable,
    doc = "read-write"
)]
impl W_BytesIO {
    #[staticmethod]
    fn __new__(cls: PyObjectRef, _args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
        // `check_user_subclass` can collect. The slot is the live word;
        // this pin's argument is not read again.
        let _roots = pyre_object::gc_roots::push_roots();
        let cls_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(cls);
        crate::typedef::check_user_subclass(
            type_object(),
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        )?;
        let buffer = pyre_object::bytearrayobject::w_bytearray_new(0);
        let _ = pyre_object::gc_roots::pin_root(buffer);
        let slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let obj = W_BytesIO::allocate_instance(
            W_BytesIO {
                buffer: pyre_object::gc_roots::shadow_stack_get(slot),
                ..W_BytesIO::default()
            },
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        );
        // interp_bytesio.py needs_finalizer: only a subclass needs finalization; line
        // 70 also opts this in-memory stream out of the autoflusher.
        let cls = pyre_object::gc_roots::shadow_stack_get(cls_slot);
        let needs_finalizer = !cls.is_null() && !std::ptr::eq(cls, type_object());
        Ok(super::tag_io_instance_without_autoflusher(
            obj,
            cls,
            needs_finalizer,
        ))
    }

    fn __init__(
        &mut self,
        #[default(pyre_object::w_none())] w_initial_bytes: PyObjectRef,
    ) -> Result<(), crate::PyError> {
        // `W_BytesIO.descr_init`. The initial bytes stay live across
        // `reset_buffer` (allocation) and `write`.
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[self.self_obj(), w_initial_bytes]);
        {
            let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
            let this = Self::from_slot(base);
            this.check_exports()?;
            Self::reset_buffer(base);
        }
        let w_initial_bytes = pyre_object::gc_roots::shadow_stack_get(base + 1);
        if !unsafe { pyre_object::is_none(w_initial_bytes) } {
            Self::from_slot(base).write(w_initial_bytes)?;
            let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
            Self::from_slot(base).seek_pos(0, 0);
        }
        Ok(())
    }

    fn read(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py read_w plus interp_iobase.py `convert_size`.
        // [3.15-spec] `_io_BytesIO_read_impl` begins with `CHECK_CLOSED`; clinic
        // `_io_BytesIO_read` (size via `_Py_convert_optional_to_ssize_t`) runs
        // first, identically in v3.15.0 and v3.15.2; a close in `__index__`
        // raises ValueError. PyPy `read_w` returns b"" (`RStringIO.close`
        // leaves AT_END).
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let size = super::iobase_convert_size(size)?;
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let bytes = this.read_bytes(size);
        unsafe { crate::builtins::newbytes_collecting(&bytes) }
    }

    fn read1(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py delegates to read_w.
        self.read(size)
    }

    fn readline(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py readline_w plus interp_iobase.py `convert_size`.
        // [3.15-spec] `_io_BytesIO_readline_impl` begins with `CHECK_CLOSED`;
        // clinic `_io_BytesIO_readline` (size via `_Py_convert_optional_to_ssize_t`)
        // runs first, identically in v3.15.0 and v3.15.2; a close in `__index__`
        // raises ValueError. PyPy `readline_w` returns b"" (`RStringIO.close`
        // leaves AT_END).
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let limit = super::iobase_convert_size(size)?;
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let bytes = this.readline_bytes(limit);
        unsafe { crate::builtins::newbytes_collecting(&bytes) }
    }

    fn readinto(&mut self, buffer: PyObjectRef, __slash__: ()) -> Result<i64, crate::PyError> {
        // interp_bytesio.py readinto_w: hold the writable export through copy.
        // [3.15-spec] `_io_BytesIO_readinto_impl` begins with `CHECK_CLOSED`;
        // clinic `_io_BytesIO_readinto` (`PyObject_GetBuffer`) runs first,
        // identically in v3.15.0 and v3.15.2; a close in `__buffer__` raises
        // ValueError. PyPy `readinto_w` reads 0 from the AT_END closed stream.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let mut output = unsafe { crate::builtins::WritableBuffer::acquire(buffer)? };
        let output = unsafe { output.as_mut_slice() };
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let data = this.read_bytes(output.len() as i64);
        output[..data.len()].copy_from_slice(&data);
        Ok(data.len() as i64)
    }

    fn readinto1(&mut self, w_buffer: PyObjectRef) -> Result<i64, crate::PyError> {
        self.readinto(w_buffer)
    }

    fn write(&mut self, b: PyObjectRef, __slash__: ()) -> Result<i64, crate::PyError> {
        // `W_BytesIO.write_w`: check state before acquiring one contiguous
        // read-only buffer, then copy its bytes once.
        self.check_closed()?;
        self.check_exports()?;
        bytesio_write_body(self.self_obj(), b)
    }

    fn truncate(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<i64, crate::PyError> {
        // [3.15-spec] v3.15.0 `_io_BytesIO_truncate_impl` runs `CHECK_CLOSED` /
        // `CHECK_EXPORTS` before `PyLong_AsLong` only, so a close in `__index__`
        // resizes the released buffer; v3.15.2 (gh-159739, "Recheck BytesIO
        // state after converting truncate size") rechecks both after conversion.
        // Neither writes `self->pos`, so a seek in `__index__` stands
        // (`Lib/test/test_io/test_memoryio.py` `test_truncate_size_changes_stream`
        // at v3.15.2). PyPy `truncate_w` restores the `pos` saved before
        // `r_longlong_w`. The stripe cannot span that `__index__` call.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[self.self_obj(), size]);
        let pos = {
            let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
            let this = Self::from_slot(base);
            this.check_exports()?;
            this.tell_pos()
        };
        let size = pyre_object::gc_roots::shadow_stack_get(base + 1);
        let size = if unsafe { pyre_object::is_none(size) } {
            pos
        } else {
            crate::baseobjspace::index_int_w_preserve_negative(size)?
        };
        if size < 0 {
            return Err(crate::PyError::value_error(format!(
                "negative size value {size:?}"
            )));
        }
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
        let this = Self::from_slot(base);
        this.check_closed()?;
        // First `check_exports` is `truncate_w`'s. This second one is the
        // gh-159739 recheck, which also keeps a view's storage from shrinking
        // (`truncate_to` / `w_bytearray_sync_alloc`).
        this.check_exports()?;
        // Restore the live position: `seek_pos(cur, 0)` stores `cur` when
        // `cur > size` (mode 0 only maps `position == getsize()` to AT_END).
        let cur = this.tell_pos();
        this.truncate_to(size);
        if size == cur {
            this.seek_pos(0, 2);
        } else {
            this.seek_pos(cur, 0);
        }
        Ok(size)
    }

    fn getbuffer(&mut self) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py getbuffer_w. The bytearray exporter owns the release
        // accounting, while the BytesIO remains the view's reported owner.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        crate::builtins::w_memoryview_new_simple_with_owner(this.buffer, this.self_obj())
    }

    fn getvalue(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py getvalue_w.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let data = unsafe { pyre_object::bytearrayobject::w_bytearray_data(this.buffer) };
        unsafe { crate::builtins::newbytes_collecting(data) }
    }

    fn seek(
        &mut self,
        pos: PyObjectRef,
        #[default(0)] whence: PyIndexCInt,
        __slash__: (),
    ) -> Result<i64, crate::PyError> {
        // W_BytesIO.seek_w `@unwrap_spec(pos=r_longlong, whence=int)`.
        // Overflow of pos is OverflowError from `index_int_w` before the
        // negative-seek ValueError arm. `__index__` can collect, so the
        // receiver is recovered from its pin afterwards.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let arg_base = pyre_object::gc_roots::pin_roots(&[pos]);
        let pos =
            crate::baseobjspace::index_int_w(pyre_object::gc_roots::shadow_stack_get(arg_base))?;
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        this.check_closed()?;
        match whence {
            0 if pos < 0 => {
                return Err(crate::PyError::value_error(format!(
                    "negative seek value {pos:?}"
                )));
            }
            0 => {}
            1 => {
                if pos > i64::MAX - this.tell_pos() {
                    return Err(crate::PyError::overflow_error("new position too large"));
                }
            }
            2 => {
                if pos > i64::MAX - this.getsize() {
                    return Err(crate::PyError::overflow_error("new position too large"));
                }
            }
            _ => {
                return Err(crate::PyError::value_error(format!(
                    "invalid whence ({whence:?}, should be 0, 1 or 2)"
                )));
            }
        }
        this.seek_pos(pos, whence as i64);
        Ok(this.tell_pos())
    }

    fn tell(&self) -> Result<i64, crate::PyError> {
        self.check_closed()?;
        Ok(self.tell_pos())
    }

    fn readable(&self) -> Result<bool, crate::PyError> {
        self.check_closed()?;
        Ok(true)
    }

    fn writable(&self) -> Result<bool, crate::PyError> {
        self.check_closed()?;
        Ok(true)
    }

    fn seekable(&self) -> Result<bool, crate::PyError> {
        self.check_closed()?;
        Ok(true)
    }

    // `W_BytesIO.typedef` has no `flush`; `W_IOBase.flush_w` uses `_CLOSED()`
    // (`__IOBase_closed`), so a closed BytesIO still flushes. `BytesIO_flush`
    // lives on the BytesIO type and raises `ValueError` once `.closed` is true
    // (measured on 3.14.6; extra_tests `stdlib_io_bytesio.py` asserts both the
    // type-dict key and the closed raise). `_immutable_` on BytesIOBuffer /
    // BytesIOView does not govern this.
    fn flush(&self) -> Result<(), crate::PyError> {
        self.check_closed()?;
        Ok(())
    }

    fn close(&mut self) -> Result<(), crate::PyError> {
        // Any replacement of the exported bytearray would invalidate the
        // view, so it takes the same resize lock as write/truncate/__init__.
        // `interp_bytesio.py` `close_w` omits the check and drops the
        // storage from under a live `getbuffer()` result; closing an exported
        // buffer has to raise `BufferError: Existing exports of data: object
        // cannot be re-sized`, so the check runs ahead of the store.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
        let this = Self::from_slot(slot);
        if this.closed {
            return Ok(());
        }
        this.check_exports()?;
        let buffer = pyre_object::bytearrayobject::w_bytearray_new(0);
        let this = Self::from_slot(slot);
        this.buffer = buffer;
        this.pos = AT_END;
        this.closed = true;
        pyre_object::gc_hook::try_gc_write_barrier(
            this as *mut Self as pyre_object::gc_hook::GCREF,
        );
        Ok(())
    }

    #[getter]
    fn closed(&self) -> bool {
        self.closed
    }

    fn __getstate__(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_bytesio.py getstate_w, including the instance dictionary.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let sp = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.self_obj());
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(sp));
        let this = Self::from_slot(sp);
        this.check_closed()?;
        let _ = pyre_object::gc_roots::pin_root(this.getvalue()?);
        let this = Self::from_slot(sp);
        let _ = pyre_object::gc_roots::pin_root(w_int_new(this.tell_pos()));
        let dict = crate::baseobjspace::getdict_native(pyre_object::gc_roots::shadow_stack_get(sp));
        let _ = pyre_object::gc_roots::pin_root(if dict.is_null() { w_none() } else { dict });
        Ok(w_tuple_new_from_slice(&[
            pyre_object::gc_roots::shadow_stack_get(sp + 1),
            pyre_object::gc_roots::shadow_stack_get(sp + 2),
            pyre_object::gc_roots::shadow_stack_get(sp + 3),
        ]))
    }

    fn __setstate__(&mut self, object: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        // interp_bytesio.py:212-227.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let state_slot = pyre_object::gc_roots::pin_roots(&[object]);
        let length =
            crate::baseobjspace::len_w(pyre_object::gc_roots::shadow_stack_get(state_slot))?;
        if length != 3 {
            return Err(crate::PyError::type_error(format!(
                "{}.__setstate__ argument should be 3-tuple, got {}",
                crate::type_methods::arg_type_name(Self::from_slot(slot).self_obj()),
                crate::type_methods::arg_type_name(pyre_object::gc_roots::shadow_stack_get(
                    state_slot
                ))
            )));
        }
        let state = crate::baseobjspace::unpackiterable(
            pyre_object::gc_roots::shadow_stack_get(state_slot),
            3,
        )?;
        let sp = pyre_object::gc_roots::pin_roots(&state);
        // Content is installed before the position is validated, as descr_setstate
        // does; the guard never spans the `__buffer__` / `__index__` / `update` calls.
        {
            let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
            let this = Self::from_slot(slot);
            this.check_exports()?;
            this.truncate_to(0);
        }
        Self::from_slot(slot).write(pyre_object::gc_roots::shadow_stack_get(sp))?;
        let pos = crate::baseobjspace::index_int_w_preserve_negative(
            pyre_object::gc_roots::shadow_stack_get(sp + 1),
        )?;
        if pos < 0 {
            return Err(crate::PyError::value_error(
                "position value cannot be negative",
            ));
        }
        {
            let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(slot));
            Self::from_slot(slot).seek_pos(pos, 0);
        }
        let this = Self::from_slot(slot);
        let w_dict = pyre_object::gc_roots::shadow_stack_get(sp + 2);
        if !unsafe { pyre_object::is_none(w_dict) } {
            let own_dict = crate::baseobjspace::getdict_native(this.self_obj());
            super::call_method_result(
                own_dict,
                "update",
                &[pyre_object::gc_roots::shadow_stack_get(sp + 2)],
            )?;
        }
        Ok(())
    }
}

/// `W_BytesIO.write_w` buffer acquisition + locked copy (`interp_bytesio.py`).
/// Kept behind `dont_look_inside` so `buffer_bytes` (`optional_module_hooks`,
/// `SimpleBufferBytes`) and `Vec::extend_from_slice` run as one residual call
/// instead of aborting mid-write after `push_roots`.
#[majit_macros::dont_look_inside]
fn bytesio_write_body(w_self: PyObjectRef, w_data: PyObjectRef) -> Result<i64, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[w_self, w_data]);
    let w_data_live = pyre_object::gc_roots::shadow_stack_get(base + 1);
    if unsafe { pyre_object::bytesobject::is_bytes(w_data_live) } {
        let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
        let this = W_BytesIO::from_slot(base);
        this.check_closed()?;
        this.check_exports()?;
        let data = unsafe {
            pyre_object::bytesobject::w_bytes_data(pyre_object::gc_roots::shadow_stack_get(
                base + 1,
            ))
        };
        return this.write_bytes(data);
    }
    let data = W_BytesIO::contiguous_bytes(w_data_live)?;
    // A `__buffer__` written in Python may have closed or exported the
    // stream, so repeat both checks — against the receiver as it stands
    // now, which that callback may also have moved.
    let _guard = bytesio_lock(pyre_object::gc_roots::shadow_stack_get(base));
    let this = W_BytesIO::from_slot(base);
    this.check_closed()?;
    this.check_exports()?;
    this.write_bytes(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytesio_iobase_w_dict_skips_instance_dict() {
        crate::test_hooks::install_hash_hook();
        // Build the `_io.BytesIO` type first so `%T` below does not depend on
        // whether another test in this process already did.
        crate::typedef::init_typeobjects();
        let _ = type_object();
        unsafe {
            assert!(
                W_BYTESIO_GC_PTR_OFFSETS.contains(&std::mem::offset_of!(W_BytesIO, w_dict)),
                "pyre_class ptr_offsets must include w_dict"
            );
            let obj = W_BytesIO::allocate_stable(W_BytesIO::default());
            assert!(!crate::objspace::std::mapdict::has_mapdict_storage(obj));
            assert!(crate::baseobjspace::getdictvalue_native(obj, "x").is_none());
            assert!(W_BytesIO::from_obj(obj).unwrap().w_dict.is_null());

            let value = pyre_object::w_int_new(1);
            assert!(
                crate::baseobjspace::setdictvalue(obj, rustpython_wtf8::Wtf8::new("x"), value)
                    .unwrap()
            );
            let inst = W_BytesIO::from_obj(obj).unwrap();
            assert!(!inst.w_dict.is_null());
            assert_eq!(
                pyre_object::w_dict_getitem_str(inst.w_dict, "x"),
                Some(value)
            );
            assert_eq!(
                crate::baseobjspace::getdictvalue_native(obj, "x"),
                Some(value)
            );
            let w_dict = crate::baseobjspace::getdict(obj).unwrap();
            assert_eq!(w_dict, W_BytesIO::from_obj(obj).unwrap().w_dict);
            assert_eq!(crate::baseobjspace::getdict(obj).unwrap(), w_dict);

            // baseobjspace.py W_Root.setdict — TypeError, %T is the receiver.
            let refused = "attribute '__dict__' of _io.BytesIO objects is not writable";
            for replacement in [pyre_object::w_dict_new(), pyre_object::w_int_new(5)] {
                let err = crate::baseobjspace::setdict(obj, replacement).unwrap_err();
                assert_eq!(err.kind, crate::PyErrorKind::TypeError);
                assert_eq!(err.message_text(), refused);
            }
            assert_eq!(W_BytesIO::from_obj(obj).unwrap().w_dict, w_dict);

            crate::baseobjspace::object_delattr(
                obj,
                pyre_object::PY_NULL,
                rustpython_wtf8::Wtf8::new("x"),
            )
            .unwrap();
            assert!(crate::baseobjspace::getdictvalue_native(obj, "x").is_none());
            assert_eq!(W_BytesIO::from_obj(obj).unwrap().w_dict, w_dict);
        }
    }

    #[test]
    fn bytesio_concurrent_writes_keep_every_byte() {
        // The stripe is skipped while `gil_disabled` is 0; test threads do not hold the GIL.
        pyre_object::gil_ready::publish_gil_disabled();
        let obj = W_BytesIO::allocate_stable(W_BytesIO::default());
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = W_BytesIO::from_obj(obj).unwrap().pin_self();
        W_BytesIO::reset_buffer(slot);
        let obj_addr = obj as usize;
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let obj = obj_addr as PyObjectRef;
                    for _ in 0..500 {
                        let _guard = bytesio_lock(obj);
                        W_BytesIO::from_obj(obj).unwrap().write_bytes(b"x").unwrap();
                    }
                });
            }
        });
        assert_eq!(W_BytesIO::from_obj(obj).unwrap().getsize(), 1000);
    }

    /// `interp2app._getdefaults` stores the wrapped `whence=0` default on
    /// `Function.defs_w`. `PyIndexCInt` binds as `i32`, so the slot is
    /// `w_int_new(0)`.
    #[test]
    fn bytesio_seek_defs_w_holds_wrapped_whence_zero() {
        crate::typedef::init_typeobjects();
        let _roots = pyre_object::gc_roots::push_roots();
        let tp_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(type_object());
        let seek = unsafe {
            pyre_object::w_dict_getitem_str(
                pyre_object::w_type_get_dict_ptr(pyre_object::gc_roots::shadow_stack_get(tp_slot))
                    as PyObjectRef,
                "seek",
            )
            .expect("_io.BytesIO.seek")
        };
        let seek_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(seek);
        let defs = unsafe {
            crate::function::function_get_defaults(pyre_object::gc_roots::shadow_stack_get(
                seek_slot,
            ))
        };
        let defs_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(defs as PyObjectRef);
        assert_eq!(
            unsafe {
                crate::function::function_list_len(pyre_object::gc_roots::shadow_stack_get(
                    defs_slot,
                )
                    as *mut pyre_object::FixedObjectArray)
            },
            1
        );
        let whence = unsafe {
            crate::function::function_list_getitem(
                pyre_object::gc_roots::shadow_stack_get(defs_slot)
                    as *mut pyre_object::FixedObjectArray,
                0,
            )
        };
        assert!(!whence.is_null(), "BytesIO.seek whence default");
        let whence_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(whence);
        assert!(unsafe {
            pyre_object::is_int(pyre_object::gc_roots::shadow_stack_get(whence_slot))
        });
        assert_eq!(
            unsafe {
                pyre_object::intobject::w_int_get_value(pyre_object::gc_roots::shadow_stack_get(
                    whence_slot,
                ))
            },
            0
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module___io__interp_bytesio.rs"
    ));
}
