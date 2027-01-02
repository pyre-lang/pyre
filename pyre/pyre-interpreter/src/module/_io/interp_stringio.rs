//! In-memory text stream — PyPy `pypy/module/_io/interp_stringio.py`.

use pyre_object::*;
use rustpython_wtf8::{CodePoint, Wtf8Buf};

/// `interp_stringio.py` `_find_end`.
fn find_end(start: i64, size: i64, total: i64) -> i64 {
    let available = total - start;
    let end = if size >= 0 && size <= available {
        start + size
    } else {
        total
    };
    debug_assert!(start >= 0 && end >= 0);
    end
}

/// `interp_stringio.py` `UnicodeIO`. `data` is a list of `r_int32` code points.
/// The storage box and its only field share an address. A borrow of the
/// vector is a pointer cast (jtransform.py rewrite_op_cast_pointer), so
/// resize never needs an interior pointer into a GC object.
#[repr(transparent)]
pub struct UnicodeIO {
    data: Vec<i32>,
}

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`UnicodeIO`].
pub static UNICODE_IO_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for [`UnicodeIO`]. Like the bytes-data
/// box, this is published by `pyre-jit::eval` after the fixed-constant type
/// registrations and is never embedded in a JIT allocation descriptor.
static UNICODE_IO_GC_TYPE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for [`UnicodeIO`].
pub fn set_unicode_io_gc_type_id(id: u32) {
    UNICODE_IO_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for [`UnicodeIO`].
#[majit_macros::dont_look_inside]
pub fn unicode_io_gc_type_id() -> u32 {
    UNICODE_IO_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

impl UnicodeIO {
    fn getdata(&self, i: i64) -> i64 {
        i64::from(self.data[i as usize])
    }

    fn setdata(&mut self, i: i64, val: i64) {
        self.data[i as usize] = val as i32;
    }

    fn getdata_slice(&self, start: i64, end: i64) -> PyObjectRef {
        let mut result = Wtf8Buf::new();
        for index in start..end {
            if let Some(cp) = CodePoint::from_u32(self.getdata(index) as u32) {
                result.push(cp);
            }
        }
        pyre_object::w_str_from_wtf8_managed(result)
    }

    fn resize(&mut self, newlength: i64) -> Result<(), crate::PyError> {
        let newlength = usize::try_from(newlength)
            .map_err(|_| crate::PyError::overflow_error("new position too large"))?;
        if self.data.len() > newlength {
            self.data.truncate(newlength);
        }
        if self.data.len() < newlength {
            self.data
                .try_reserve(newlength - self.data.len())
                .map_err(|_| crate::PyError::memory_error(""))?;
            self.data.resize(newlength, 0);
        }
        Ok(())
    }

    fn read(&self, start: i64, size: i64) -> PyObjectRef {
        let end = find_end(start, size, self.data.len() as i64);
        self.getdata_slice(start, end)
    }

    fn convert_limit(&self, limit: i64, start: i64) -> i64 {
        if limit < 0 || limit > self.data.len() as i64 - start {
            let mut limit = self.data.len() as i64 - start;
            if limit < 0 {
                limit = 0;
            }
            limit
        } else {
            limit
        }
    }

    fn readline_universal(&self, start: i64, limit: i64) -> PyObjectRef {
        // Universal newline search. Find any of \r, \r\n, \n
        let limit = self.convert_limit(limit, start);
        let end = start + limit;
        let mut pos = start;
        let mut result = Wtf8Buf::new();
        while pos < end {
            let ch = self.getdata(pos);
            if let Some(cp) = CodePoint::from_u32(ch as u32) {
                result.push(cp);
            }
            pos += 1;
            if ch == i64::from(b'\n') {
                break;
            }
            if ch == i64::from(b'\r') {
                if pos >= end {
                    break;
                }
                if self.getdata(pos) == i64::from(b'\n') {
                    if let Some(cp) = CodePoint::from_u32(self.getdata(pos) as u32) {
                        result.push(cp);
                    }
                    pos += 1;
                    break;
                } else {
                    break;
                }
            }
        }
        pyre_object::w_str_from_wtf8_managed(result)
    }

    fn readline(&self, marker: PyObjectRef, start: i64, limit: i64) -> PyObjectRef {
        let limit = self.convert_limit(limit, start);
        let end = start + limit;
        let marker = unsafe { pyre_object::w_str_get_wtf8(marker) };
        let marker = marker.as_bytes();
        let mut found = false;
        let mut pos = start;
        while pos < end - marker.len() as i64 + 1 {
            let ch = self.getdata(pos);
            if ch == i64::from(marker[0]) {
                let mut matched = true;
                for j in 1..marker.len() {
                    if self.getdata(pos + j as i64) != i64::from(marker[j]) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    pos += marker.len() as i64;
                    found = true;
                    break;
                }
            }
            pos += 1;
        }
        if !found {
            pos = end;
        }
        self.getdata_slice(start, pos)
    }

    fn write(
        &mut self,
        string: PyObjectRef,
        length: i64,
        start: i64,
    ) -> Result<i64, crate::PyError> {
        let start_usize = usize::try_from(start)
            .map_err(|_| crate::PyError::overflow_error("new position too large"))?;
        let length_usize = usize::try_from(length)
            .map_err(|_| crate::PyError::overflow_error("new position too large"))?;
        let newlen = start_usize
            .checked_add(length_usize)
            .ok_or_else(|| crate::PyError::overflow_error("new position too large"))?;
        if newlen > i64::MAX as usize {
            return Err(crate::PyError::overflow_error("new position too large"));
        }
        if newlen > self.data.len() {
            self.resize(newlen as i64)?;
        }
        let mut start = start;
        unsafe {
            for ch in pyre_object::w_str_get_wtf8(string).code_points() {
                self.setdata(start, i64::from(CodePoint::to_u32(ch)));
                start += 1;
            }
        }
        Ok(length)
    }

    fn truncate(&mut self, size: i64) -> Result<(), crate::PyError> {
        if size < self.data.len() as i64 {
            self.resize(size)?;
        }
        Ok(())
    }

    fn getvalue(&self) -> PyObjectRef {
        self.getdata_slice(0, self.data.len() as i64)
    }
}

// CPython 3.14 Modules/_io/_iomodule.c:ADD_TYPE creates the immutable
// StringIO heap spec.
#[crate::pyre_class("_io.StringIO", cpython_heaptype, user_layout, weakrefable)]
pub struct W_StringIO {
    // interp_stringio.py `W_StringIO.buf`: UnicodeIO in a GC leaf storage box.
    buf: *mut UnicodeIO,
    pos: i64,
    closed: bool,
    readnl: PyObjectRef,
    writenl: PyObjectRef,
    readuniversal: bool,
    readtranslate: bool,
    w_decoder: PyObjectRef,
    // interp_iobase.py W_IOBase.w_dict — null until getdict.
    pub(crate) w_dict: PyObjectRef,
}

impl Default for W_StringIO {
    fn default() -> Self {
        Self {
            ob: PyObject::default(),
            buf: std::ptr::null_mut(),
            pos: 0,
            closed: false,
            readnl: PY_NULL,
            writenl: PY_NULL,
            readuniversal: false,
            readtranslate: false,
            w_decoder: PY_NULL,
            w_dict: PY_NULL,
            lifeline: PY_NULL,
        }
    }
}

impl W_StringIO {
    fn self_obj(&self) -> PyObjectRef {
        self as *const Self as PyObjectRef
    }

    fn from_slot(slot: usize) -> &'static mut Self {
        super::from_pinned_slot(slot)
    }

    #[majit_macros::always_inline]
    fn pin_self(&self) -> usize {
        super::pin_io_self(self.self_obj())
    }

    fn publish_refs(&mut self) {
        pyre_object::gc_hook::try_gc_write_barrier(
            self as *mut Self as pyre_object::gc_hook::GCREF,
        );
    }

    fn check_closed(&self) -> Result<(), crate::PyError> {
        if self.closed {
            // interp_stringio.py _check_closed.
            Err(crate::PyError::value_error("I/O operation on closed file"))
        } else {
            Ok(())
        }
    }

    fn len(&self) -> usize {
        unsafe { (*self.buf).data.len() }
    }

    fn reset_buffer_from(slot: usize, w_value: PyObjectRef) -> Result<(), crate::PyError> {
        if !unsafe { crate::baseobjspace::isinstance_str_w(w_value) } {
            return Err(crate::PyError::type_error(format!(
                "unicode argument expected, got '{}'",
                crate::type_methods::arg_type_name(w_value)
            )));
        }
        let length = unsafe { pyre_object::w_str_len(w_value) } as i64;
        let mut unicode_io = UnicodeIO { data: Vec::new() };
        unicode_io.write(w_value, length, 0)?;
        let buf = pyre_object::gc_storage::gc_alloc_young_storage_box(
            unicode_io,
            unicode_io_gc_type_id(),
        );
        let _ = pyre_object::gc_roots::pin_root(buf as PyObjectRef);
        let this = Self::from_slot(slot);
        this.buf =
            pyre_object::gc_roots::shadow_stack_get(pyre_object::gc_roots::shadow_stack_len() - 1)
                as *mut UnicodeIO;
        this.publish_refs();
        Ok(())
    }

    fn init_newline(slot: usize, w_newline: PyObjectRef) -> Result<(), crate::PyError> {
        // interp_stringio.py _init_newline.
        let newline = if unsafe { pyre_object::is_none(w_newline) } {
            None
        } else if unsafe { crate::baseobjspace::isinstance_str_w(w_newline) } {
            Some(unsafe { pyre_object::w_str_get_wtf8(w_newline) })
        } else {
            return Err(crate::PyError::type_error(format!(
                "newline must be str or None, not {}",
                crate::type_methods::arg_type_name(w_newline)
            )));
        };
        if let Some(value) = newline
            && !matches!(value.as_bytes(), b"" | b"\n" | b"\r" | b"\r\n")
        {
            let shown = unsafe { crate::display::py_repr_wtf8(w_newline) }?;
            return Err(crate::PyError::value_error(crate::display::wtf8_format!(
                "illegal newline value: ",
                shown
            )));
        }

        let this = Self::from_slot(slot);
        this.readnl = w_newline;
        this.writenl = PY_NULL;
        this.readuniversal = newline.is_none_or(|value| value.as_bytes().is_empty());
        this.readtranslate = newline.is_none();
        this.w_decoder = PY_NULL;
        if newline.is_some_and(|value| value.as_bytes().starts_with(b"\r")) {
            this.writenl = w_newline;
        }
        this.publish_refs();

        if this.readuniversal {
            let io = crate::importing::get_builtin_module("_io")
                .ok_or_else(|| crate::PyError::runtime_error("_io module is not initialized"))?;
            let decoder_type = crate::baseobjspace::getattr_str(io, "IncrementalNewlineDecoder")?;
            let decoder = crate::call::call_function_impl_result(
                decoder_type,
                &[w_none(), w_bool_from(this.readtranslate)],
            )?;
            let this = Self::from_slot(slot);
            this.w_decoder = decoder;
            this.publish_refs();
        }
        Ok(())
    }

    fn decode_string(slot: usize, w_obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py _decode_string. Calls are kept at object level so the
        // app-level IncrementalNewlineDecoder owns translation and seennl.
        if !unsafe { crate::baseobjspace::isinstance_str_w(w_obj) } {
            return Err(crate::PyError::type_error(format!(
                "unicode argument expected, got '{}'",
                crate::type_methods::arg_type_name(w_obj)
            )));
        }
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let mut decoded = if this.w_decoder.is_null() {
            w_obj
        } else {
            super::call_method_result(this.w_decoder, "decode", &[w_obj, w_bool_from(true)])?
        };
        let _roots = pyre_object::gc_roots::push_roots();
        let decoded_slot = pyre_object::gc_roots::shadow_stack_len();
        let mut decoded = pyre_object::gc_roots::pin_root(decoded);
        let this = Self::from_slot(slot);
        if !this.writenl.is_null() {
            let writenl_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(this.writenl);
            let nl_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_str_new_managed("\n"));
            decoded = super::call_method_result(
                pyre_object::gc_roots::shadow_stack_get(decoded_slot),
                "replace",
                &[
                    pyre_object::gc_roots::shadow_stack_get(nl_slot),
                    pyre_object::gc_roots::shadow_stack_get(writenl_slot),
                ],
            )?;
        }
        if !unsafe { crate::baseobjspace::isinstance_str_w(decoded) } {
            return Err(crate::PyError::type_error(
                "decoder should return a string result",
            ));
        }
        Ok(decoded)
    }
}

#[crate::pyre_methods(base = super::text_iobase_type(), weakrefable, doc = "In-memory text stream")]
impl W_StringIO {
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
        let buf = pyre_object::gc_storage::gc_alloc_young_storage_box(
            UnicodeIO { data: Vec::new() },
            unicode_io_gc_type_id(),
        );
        let _ = pyre_object::gc_roots::pin_root(buf as PyObjectRef);
        let buf_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let obj = W_StringIO::allocate_instance(
            W_StringIO {
                buf: pyre_object::gc_roots::shadow_stack_get(buf_slot) as *mut UnicodeIO,
                ..W_StringIO::default()
            },
            pyre_object::gc_roots::shadow_stack_get(cls_slot),
        );
        // interp_stringio.py:465-467: only a subclass needs finalization;
        // W_TextIOBase's default autoflusher membership is retained.
        let cls = pyre_object::gc_roots::shadow_stack_get(cls_slot);
        let needs_finalizer = !cls.is_null() && !std::ptr::eq(cls, type_object());
        Ok(super::tag_io_instance_with_finalizer(
            obj,
            cls,
            needs_finalizer,
        ))
    }

    fn __init__(
        &mut self,
        #[default(pyre_object::w_none())] w_initvalue: PyObjectRef,
        #[default(pyre_object::w_str_new("\n"))] w_newline: PyObjectRef,
    ) -> Result<(), crate::PyError> {
        // interp_stringio.py:177-188.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let _ = pyre_object::gc_roots::pin_root(w_initvalue);
        let initvalue_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        Self::init_newline(slot, w_newline)?;
        let decoded = if unsafe {
            pyre_object::is_none(pyre_object::gc_roots::shadow_stack_get(initvalue_slot))
        } {
            w_str_new("")
        } else {
            Self::decode_string(
                slot,
                pyre_object::gc_roots::shadow_stack_get(initvalue_slot),
            )?
        };
        let _ = pyre_object::gc_roots::pin_root(decoded);
        let decoded =
            pyre_object::gc_roots::shadow_stack_get(pyre_object::gc_roots::shadow_stack_len() - 1);
        Self::reset_buffer_from(slot, decoded)?;
        let this = Self::from_slot(slot);
        this.pos = 0;
        this.closed = false;
        Ok(())
    }

    fn write(&mut self, s_: PyObjectRef, __slash__: ()) -> Result<i64, crate::PyError> {
        // interp_stringio.py write_w.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let _ = pyre_object::gc_roots::pin_root(s_);
        let input_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let decoded =
            Self::decode_string(slot, pyre_object::gc_roots::shadow_stack_get(input_slot))?;
        let decoded = pyre_object::gc_roots::pin_root(decoded);
        let original_size = unsafe {
            pyre_object::w_str_len(pyre_object::gc_roots::shadow_stack_get(input_slot)) as i64
        };
        let this = Self::from_slot(slot);
        this.check_closed()?;
        let length = unsafe { pyre_object::w_str_len(decoded) } as i64;
        if length == 0 {
            return Ok(original_size);
        }
        let pos = this.pos;
        let buf = this.buf;
        let written = unsafe { (*buf).write(decoded, length, pos)? };
        let this = Self::from_slot(slot);
        this.pos += written;
        Ok(original_size)
    }

    fn read(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py read_w plus interp_iobase.py `convert_size`.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let size = super::iobase_convert_size(size)?;
        let this = Self::from_slot(slot);
        this.check_closed()?;
        if this.pos >= this.len() as i64 {
            return Ok(w_str_new(""));
        }
        let pos = this.pos;
        let buf = this.buf;
        let result = unsafe { (*buf).read(pos, size) };
        let this = Self::from_slot(slot);
        this.pos += unsafe { pyre_object::w_str_len(result) } as i64;
        Ok(result)
    }

    fn readline(
        &mut self,
        #[default(pyre_object::w_none())] size: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py readline_w.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let limit = super::iobase_convert_size(size)?;
        let this = Self::from_slot(slot);
        this.check_closed()?;
        if this.pos >= this.len() as i64 {
            return Ok(w_str_new(""));
        }
        let pos = this.pos;
        let buf = this.buf;
        let result = if this.readuniversal {
            unsafe { (*buf).readline_universal(pos, limit) }
        } else {
            let marker = this.readnl;
            unsafe { (*buf).readline(marker, pos, limit) }
        };
        let this = Self::from_slot(slot);
        this.pos += unsafe { pyre_object::w_str_len(result) } as i64;
        Ok(result)
    }

    fn seek(
        &mut self,
        pos: PyObjectRef,
        #[default(pyre_object::w_int_new(0))] whence: PyObjectRef,
        __slash__: (),
    ) -> Result<i64, crate::PyError> {
        // W_StringIO.seek_w `@unwrap_spec(pos=int, mode=int)`. Conversion
        // stays inside the pinned region because either argument may execute
        // Python through `__index__`. Overflow of pos is OverflowError from
        // `index_int_w` before the negative-seek ValueError arm. The whence
        // is a C int, so one that does not fit is OverflowError from the
        // converter rather than a value the range check below ever sees.
        // The position conversion runs `__index__`, so whence is reloaded
        // from this pin afterwards.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let arg_base = pyre_object::gc_roots::pin_roots(&[pos, whence]);
        let pos =
            crate::baseobjspace::index_int_w(pyre_object::gc_roots::shadow_stack_get(arg_base))?;
        let whence = crate::baseobjspace::index_c_int_w(pyre_object::gc_roots::shadow_stack_get(
            arg_base + 1,
        ))?;
        let this = Self::from_slot(slot);
        this.check_closed()?;
        if !(0..=2).contains(&whence) {
            return Err(crate::PyError::value_error(format!(
                "Invalid whence ({whence}, should be 0, 1 or 2)"
            )));
        }
        if whence == 0 && pos < 0 {
            return Err(crate::PyError::value_error(format!(
                "Negative seek position {pos}"
            )));
        }
        if whence != 0 && pos != 0 {
            return Err(crate::PyError::os_error(
                "Can't do nonzero cur-relative seeks",
            ));
        }
        let new_pos = match whence {
            1 => this.pos,
            2 => this.len() as i64,
            _ => pos,
        };
        this.pos = new_pos;
        Ok(new_pos)
    }

    fn truncate(
        &mut self,
        #[default(pyre_object::w_none())] pos: PyObjectRef,
        __slash__: (),
    ) -> Result<i64, crate::PyError> {
        // interp_stringio.py truncate_w plus interp_iobase.py `convert_size`.
        self.check_closed()?;
        let current = self.pos;
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let size = if unsafe { pyre_object::is_none(pos) } {
            current
        } else {
            super::iobase_convert_size(pos)?
        };
        let this = Self::from_slot(slot);
        this.check_closed()?;
        if size < 0 {
            return Err(crate::PyError::value_error(format!(
                "Negative size value {size}"
            )));
        }
        let buf = this.buf;
        unsafe { (*buf).truncate(size)? };
        Ok(size)
    }

    fn getvalue(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py getvalue_w.
        self.check_closed()?;
        Ok(unsafe { (*self.buf).getvalue() })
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

    fn close(&mut self) {
        // interp_stringio.py close_w.
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = self.pin_self();
        let this = Self::from_slot(slot);
        this.buf = std::ptr::null_mut();
        this.closed = true;
        this.publish_refs();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.closed
    }

    #[getter]
    fn line_buffering(&self) -> Result<bool, crate::PyError> {
        // `_io_StringIO_line_buffering_get_impl` opens at `CHECK_CLOSED`, so
        // the constant is only the answer while the stream is open.
        self.check_closed()?;
        Ok(false)
    }

    #[getter]
    fn newlines(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py:477-480, with the `CHECK_CLOSED` that
        // `_io_StringIO_newlines_get_impl` states ahead of the decoder test.
        self.check_closed()?;
        if self.w_decoder.is_null() {
            Ok(w_none())
        } else {
            crate::baseobjspace::getattr_str(self.w_decoder, "newlines")
        }
    }

    fn __getstate__(&self) -> Result<PyObjectRef, crate::PyError> {
        // interp_stringio.py descr_getstate.
        self.check_closed()?;
        let _roots = pyre_object::gc_roots::push_roots();
        let sp = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.self_obj());
        let _ = pyre_object::gc_roots::pin_root(self.getvalue()?);
        let own_dict =
            crate::baseobjspace::getdict_native(pyre_object::gc_roots::shadow_stack_get(sp));
        let own_dict = pyre_object::gc_roots::pin_root(own_dict);
        let copied = super::call_method_result(own_dict, "copy", &[])?;
        let _ = pyre_object::gc_roots::pin_root(copied);
        let this = Self::from_slot(sp);
        let readnl = if unsafe { pyre_object::is_none(this.readnl) } {
            w_none()
        } else {
            pyre_object::w_str_from_wtf8_managed(unsafe {
                pyre_object::w_str_get_wtf8(this.readnl).to_wtf8_buf()
            })
        };
        let _ = pyre_object::gc_roots::pin_root(readnl);
        let pos = Self::from_slot(sp).pos;
        let _ = pyre_object::gc_roots::pin_root(w_int_new(pos));
        Ok(w_tuple_new_from_slice(&[
            pyre_object::gc_roots::shadow_stack_get(sp + 1),
            pyre_object::gc_roots::shadow_stack_get(sp + 4),
            pyre_object::gc_roots::shadow_stack_get(sp + 5),
            pyre_object::gc_roots::shadow_stack_get(sp + 3),
        ]))
    }

    fn __setstate__(&mut self, state: PyObjectRef, __slash__: ()) -> Result<(), crate::PyError> {
        let w_state = state;
        // interp_stringio.py descr_setstate, including acceptance of future state
        // tuples longer than four items.
        self.check_closed()?;
        if !unsafe { pyre_object::is_tuple(w_state) }
            || unsafe { pyre_object::w_tuple_len(w_state) } < 4
        {
            return Err(crate::PyError::type_error(format!(
                "{}.__setstate__ argument should be a 4-tuple, got {}",
                crate::type_methods::arg_type_name(self.self_obj()),
                crate::type_methods::arg_type_name(w_state)
            )));
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(w_state);
        let slot = self.pin_self();
        let state_slot = slot - 1;
        let state = pyre_object::gc_roots::shadow_stack_get(state_slot);
        let w_value = unsafe { pyre_object::w_tuple_getitem(state, 0).unwrap() };
        let w_readnl = unsafe { pyre_object::w_tuple_getitem(state, 1).unwrap() };
        let w_pos = unsafe { pyre_object::w_tuple_getitem(state, 2).unwrap() };
        let w_dict = unsafe { pyre_object::w_tuple_getitem(state, 3).unwrap() };
        pyre_object::gc_roots::pin_roots(&[w_value, w_readnl, w_pos, w_dict]);
        Self::reset_buffer_from(slot, w_value)?;
        Self::init_newline(slot, pyre_object::gc_roots::shadow_stack_get(slot + 2))?;
        let pos = crate::baseobjspace::index_int_w_preserve_negative(
            pyre_object::gc_roots::shadow_stack_get(slot + 3),
        )?;
        if pos < 0 {
            return Err(crate::PyError::value_error(
                "position value cannot be negative",
            ));
        }
        let this = Self::from_slot(slot);
        this.pos = pos;
        let w_dict = pyre_object::gc_roots::shadow_stack_get(slot + 4);
        if !unsafe { pyre_object::is_none(w_dict) } {
            let dict_type = crate::typedef::gettypeobject(&pyre_object::DICT_TYPE);
            if !unsafe { crate::baseobjspace::isinstance_w(w_dict, dict_type) } {
                return Err(crate::PyError::type_error(format!(
                    "fourth item of state should be a dict, got a {}",
                    crate::type_methods::arg_type_name(w_dict)
                )));
            }
            let own_dict = crate::baseobjspace::getdict_native(this.self_obj());
            super::call_method_result(
                own_dict,
                "update",
                &[pyre_object::gc_roots::shadow_stack_get(slot + 4)],
            )?;
        }
        Ok(())
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module___io__interp_stringio.rs"
    ));
}
