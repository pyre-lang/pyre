//! Byte-storage layer for the buffer protocol — the pyre analogue of
//! `rpython/rlib/buffer.py`'s `Buffer` hierarchy.
//!
//! Each variant tags the concrete exporter, so a byte read dispatches to that
//! exporter's own storage accessor and a `bytes`/`bytearray`/`array` *subclass*
//! is read through its own fields.  The concrete kind is decided once, at
//! construction time, by the exporter's own `buffer_w` (`w_bytes_buffer_w`,
//! `w_bytearray_buffer_w`, `w_array_buffer_w`), next to its type.  The
//! `memoryview` `BufferView` / `W_MemoryView` layers sit on top of this.

use crate::pyobject::PyObjectRef;

/// `Buffer.get_raw_address` failure (`rpython/rlib/buffer.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawAddressError {
    /// The buffer cannot give a raw address (`ValueError`).
    NoAddress,
    /// `str2charp` / `get_raw_address_of_string` OOM; MemoryError is pending.
    Memory,
}

/// Host `Buffer` lives inside the off-heap `BufferView` box, never as a
/// GC object. `rclass.py getgcflavor` / `classdesc.py ClassDesc.get_param`
/// read `_alloc_flavor_`.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _alloc_flavor_Buffer: &str = "raw";

/// `rlib/buffer.py` Buffer subclasses are immutable after construction.
/// A GC field on a raw owner is `getfield_raw_r` only when the load is
/// `_pure`.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _immutable_fields_Buffer: &str =
    "w_obj,address,size,readonly,exporter,carrier,parent,offset";

/// Flat byte storage behind a buffer-protocol exporter.
///
/// `Clone` shares the storage, not the bytes: a variant holds only the
/// exporter ref (plus window scalars for `Sub`), so a clone is another
/// window onto the same live storage — how PyPy shares one immutable
/// `Buffer` object between views.
#[derive(Clone)]
pub enum Buffer {
    /// `bytes` — read-only (`StringBuffer`).
    String { w_obj: PyObjectRef },
    /// `bytearray` — mutable (`ByteBuffer`).
    Byte { w_obj: PyObjectRef },
    /// `array.array` — its raw element bytes.
    Array { w_obj: PyObjectRef },
    /// Raw foreign memory whose owner is a Python exporter (`W_Root`).
    External {
        w_obj: PyObjectRef,
        address: usize,
        size: usize,
        readonly: bool,
        /// The owner's class when it re-reads its window or counts exports;
        /// `None` for raw memory nobody accounts for (`memoryview_at`,
        /// `LLBuffer`).
        exporter: Option<&'static BufferExporter>,
    },
    /// `pypy.module.cpyext.buffer.CPyBuffer` — the buffer kind is this
    /// variant (the class of the view upstream). `carrier` is the
    /// interpreter-level GC structure; `CPyBuffer.w_obj` on that carrier is
    /// the Python exporter kept alive.
    CPyBuffer {
        carrier: *mut crate::cpybuffer::CPyBufferCarrier,
        address: usize,
        size: usize,
        readonly: bool,
    },
    /// A `[offset, offset+size)` window over another `Buffer` (`SubBuffer`,
    /// `rpython/rlib/buffer.py`).  Sub-buffers never nest — see [`sub`].
    ///
    /// `size` is signed: a negative value (canonically `-1`) means "up to the
    /// end of the parent" (`buffer.py:398`), so it cannot be a `usize`.
    ///
    /// [`sub`]: Buffer::sub
    Sub {
        parent: Box<Buffer>,
        offset: usize,
        size: i64,
    },
}

/// The class vtable of an exporter whose type lives above this crate
/// (`W_MMap`, cffi's `MiniBuffer`): its `buffer_w` override, and the methods
/// of the `Buffer` that override returns.  `TypeDef.buffer_exporter` names it.
pub struct BufferExporter {
    /// `w_obj.buffer_w(space, flags)`.  The export it returns is already
    /// counted; [`Buffer::release_export`] is its `releasebuffer`.  Must not
    /// collect: the view holds references nothing traces yet.
    pub buffer_w:
        unsafe fn(PyObjectRef, i32) -> Result<crate::bufferview::BufferView, BufferWError>,
    /// The address and length a buffer reads on every access, as `MMapBuffer`
    /// reaches `W_MMap.mmap`; the call answers `None` once the storage is
    /// gone.  No entry is a fixed `LLBuffer` window.
    pub live_window: Option<unsafe fn(PyObjectRef) -> Option<(usize, usize)>>,
    /// `bf_releasebuffer`.  Runs while the collector is running, so it must
    /// not allocate.  No entry is an exporter that counts nothing.
    pub releasebuffer: Option<unsafe fn(PyObjectRef)>,
}

/// What [`BufferExporter::buffer_w`] refuses.  `PyError` is not nameable here;
/// `baseobjspace::native_buffer_w` raises the exception each one stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferWError {
    /// `ObjSpace.check_buf_flags`: `BufferError`.
    NotWritable,
    /// The exporter's storage is gone (`W_MMap.check_valid`): `ValueError`
    /// with the exporter's own text.
    Closed(&'static str),
}

/// The current window of an `External` buffer: the exporter's live one, or
/// the one the buffer was built with.  Storage that is gone is an empty
/// window: a view derived from a released memoryview holds no export of its
/// own, so `close` or `resize` may have unmapped what it was built over.
fn external_window(buf: &Buffer) -> (usize, usize) {
    let Buffer::External {
        w_obj,
        address,
        size,
        exporter,
        ..
    } = buf
    else {
        unreachable!("only Buffer::External has an exporter window");
    };
    match exporter.and_then(|exporter| exporter.live_window) {
        Some(live_window) => unsafe { live_window(*w_obj) }
            .unwrap_or((core::ptr::NonNull::<u8>::dangling().as_ptr() as usize, 0)),
        None => (*address, *size),
    }
}

/// `get_raw_address` of an `External` buffer.
///
/// The exporter's functions are unknown at translation time, and a residual
/// call returns one word, so the address, the length and the release are one
/// opaque call each.
#[majit_macros::dont_look_inside]
fn external_address(buf: &Buffer) -> usize {
    external_window(buf).0
}

/// `getlength` of an `External` buffer; opaque like [`external_address`].
#[majit_macros::dont_look_inside]
fn external_length(buf: &Buffer) -> usize {
    external_window(buf).1
}

/// `releasebuffer` of an `External` buffer; opaque like [`external_address`].
#[majit_macros::dont_look_inside]
fn external_release(buf: &Buffer) {
    if let Buffer::External {
        w_obj,
        exporter: Some(exporter),
        ..
    } = buf
        && let Some(releasebuffer) = exporter.releasebuffer
    {
        unsafe { releasebuffer(*w_obj) };
    }
}

/// `needs_release` of an `External` buffer; opaque like
/// [`external_address`].
#[majit_macros::dont_look_inside]
fn external_needs_release(buf: &Buffer) -> bool {
    matches!(
        buf,
        Buffer::External {
            exporter: Some(BufferExporter {
                releasebuffer: Some(_),
                ..
            }),
            ..
        }
    )
}

impl Buffer {
    /// Release the single exporter lock owned by a root memoryview.
    /// Derived/sub views do not call this; their root view owns the count.
    /// # Safety
    /// The caller must uphold every validity, runtime-type, aliasing, and lifetime
    /// invariant required by the object and pointer arguments for the entire call.
    pub unsafe fn release_export(&self) {
        unsafe {
            match self {
                Buffer::Byte { w_obj } => {
                    crate::bytearrayobject::w_bytearray_exports_decref(*w_obj)
                }
                Buffer::Array { w_obj } => crate::interp_array::w_array_exports_decref(*w_obj),
                Buffer::String { .. } => {}
                Buffer::External { .. } => external_release(self),
                // `pypy.module.cpyext.buffer.CPyBuffer.releasebuffer` runs from FQ.
                Buffer::CPyBuffer { .. } => {}
                Buffer::Sub { parent, .. } => parent.release_export(),
            }
        }
    }

    /// `BufferView.needs_release` (`pypy/interpreter/buffer.py`): whether
    /// [`Self::release_export`] has a side effect on the exporter.
    /// `BytearrayBuffer.needs_release` answers true; the array exporter here
    /// counts its exports the same way, an external one answers for its own
    /// class, and `bytes` counts nothing.  A `Sub` answers for its parent.
    pub fn needs_release(&self) -> bool {
        match self {
            Buffer::Byte { .. } | Buffer::Array { .. } => true,
            Buffer::External { .. } => external_needs_release(self),
            Buffer::CPyBuffer { .. } => false, // FQ, not `Buffer.release_export`
            Buffer::String { .. } => false,
            Buffer::Sub { parent, .. } => parent.needs_release(),
        }
    }

    /// `SubBuffer(parent, offset, size)` (`rpython/rlib/buffer.py`).  A
    /// `Sub` over a `Sub` is collapsed to a single window over the inner
    /// buffer (`buffer.py:397` — "don't nest them"): the offsets sum and the
    /// outer window clamps to the inner one, so the wrapper depth never
    /// exceeds 1.  A negative `size` means "up to the end" (`buffer.py:398`);
    /// when the inner window is itself unbounded (`inner_size < 0`) the outer
    /// `size` is carried through unchanged, otherwise it is clamped to the
    /// bytes remaining in the inner window (`buffer.py:399-403`).
    pub fn sub(parent: Buffer, offset: usize, size: i64) -> Buffer {
        match parent {
            Buffer::Sub {
                parent: inner,
                offset: inner_off,
                size: inner_size,
            } => {
                let size = if inner_size < 0 {
                    size
                } else {
                    let at_most = (inner_size - offset as i64).max(0);
                    if size < 0 || size > at_most {
                        at_most
                    } else {
                        size
                    }
                };
                Buffer::Sub {
                    parent: inner,
                    offset: inner_off + offset,
                    size,
                }
            }
            other => Buffer::Sub {
                parent: Box::new(other),
                offset,
                size,
            },
        }
    }

    /// Whether the exporter's storage is read-only (`Buffer.readonly`,
    /// `rpython/rlib/buffer.py`).  `bytes` is immutable; `bytearray` /
    /// `array` are writable; a `Sub` inherits its parent's mutability.
    #[inline]
    pub fn readonly(&self) -> bool {
        match self {
            Buffer::String { .. } => true,
            Buffer::Byte { .. } | Buffer::Array { .. } => false,
            Buffer::External { readonly, .. } | Buffer::CPyBuffer { readonly, .. } => *readonly,
            Buffer::Sub { parent, .. } => parent.readonly(),
        }
    }

    /// The root Python exporter object whose storage this buffer reads/writes;
    /// a `Sub` reports its parent's exporter (`SubBuffer` has no `.obj` of its
    /// own), and `pypy.module.cpyext.buffer.CPyBuffer` reports `CPyBuffer.w_obj`.
    #[inline]
    pub fn w_obj(&self) -> PyObjectRef {
        match self {
            Buffer::String { w_obj }
            | Buffer::Byte { w_obj }
            | Buffer::Array { w_obj }
            | Buffer::External { w_obj, .. } => *w_obj,
            Buffer::CPyBuffer { carrier, .. } => unsafe { crate::cpybuffer::w_obj(*carrier) },
            Buffer::Sub { parent, .. } => parent.w_obj(),
        }
    }

    /// The byte storage this buffer exposes (`getlength` is its `.len()`).  A
    /// `Sub` is the `[offset, offset+size)` window of its parent, clamped to
    /// the parent's live length (`SubBuffer.getlength`).
    ///
    /// A `String` slice is valid until the next collection that moves the STR.
    ///
    /// # Safety
    /// The variant's `w_obj` must point to a live object of the tagged kind.
    #[inline]
    pub unsafe fn as_bytes(&self) -> &'static [u8] {
        unsafe {
            match self {
                Buffer::String { w_obj } => crate::bytesobject::w_bytes_data(*w_obj),
                Buffer::Byte { w_obj } => crate::bytearrayobject::w_bytearray_data(*w_obj),
                Buffer::Array { w_obj } => crate::interp_array::w_array_bytes(*w_obj),
                Buffer::External { .. } => {
                    let address = external_address(self);
                    if address == 0 {
                        // `LLBuffer` over a NULL pointer: no slice may be
                        // built from a null address, even at length zero.
                        return &[];
                    }
                    core::slice::from_raw_parts(address as *const u8, external_length(self))
                }
                Buffer::CPyBuffer { address, size, .. } => {
                    core::slice::from_raw_parts(*address as *const u8, *size)
                }
                Buffer::Sub {
                    parent,
                    offset,
                    size,
                } => {
                    // `SubBuffer.getlength` (buffer.py:411): the window is the
                    // requested `size` clamped to the bytes remaining after
                    // `offset`, with a negative `size` meaning "to the end".
                    let full = parent.as_bytes();
                    let off = (*offset).min(full.len());
                    let at_most = full.len() - off;
                    let length = if *size >= 0 && (*size as usize) <= at_most {
                        *size as usize
                    } else {
                        at_most
                    };
                    &full[off..off + length]
                }
            }
        }
    }

    /// `Buffer.get_raw_address` (`rpython/rlib/buffer.py`).
    ///
    /// A `String` buffer uses `rffi.get_raw_address_of_string`. [`RawAddressError::Memory`]
    /// means MemoryError is pending. [`RawAddressError::NoAddress`] is the
    /// default `ValueError` arm. The exporter must be rooted: moving out of
    /// the nursery can collect. A `Sub` is `parent.get_raw_address() + offset`
    /// (`SubBuffer.get_raw_address`).
    ///
    /// # Safety
    /// The variant's `w_obj` must point to a live object of the tagged kind.
    pub unsafe fn get_raw_address(&self) -> Result<*mut u8, RawAddressError> {
        unsafe {
            match self {
                Buffer::String { w_obj } => {
                    let ptr = crate::bytesobject::w_bytes_raw_address(*w_obj);
                    if ptr.is_null() {
                        Err(RawAddressError::Memory)
                    } else {
                        Ok(ptr)
                    }
                }
                Buffer::Byte { w_obj } => {
                    Ok(crate::bytearrayobject::w_bytearray_data(*w_obj).as_ptr() as *mut u8)
                }
                Buffer::Array { w_obj } => {
                    Ok(crate::interp_array::w_array_bytes(*w_obj).as_ptr() as *mut u8)
                }
                Buffer::External { .. } => Ok(external_address(self) as *mut u8),
                Buffer::CPyBuffer { address, .. } => Ok(*address as *mut u8),
                Buffer::Sub { parent, offset, .. } => {
                    let base = parent.get_raw_address()?;
                    Ok(base.wrapping_add(*offset))
                }
            }
        }
    }

    /// Mutable byte storage of a writable buffer, or `None` when the
    /// exporter is read-only (`bytes`).  The variant tag already encodes the
    /// concrete exporter kind (including a subclass, tagged at construction),
    /// so dispatch needs no isinstance.  A `Sub` yields its window of the
    /// parent's storage with the same clamp as [`as_bytes`](Buffer::as_bytes).
    ///
    /// # Safety
    /// The variant's `w_obj` must point to a live object of the tagged kind.
    #[inline]
    pub unsafe fn as_bytes_mut(&self) -> Option<&'static mut [u8]> {
        unsafe {
            match self {
                Buffer::String { .. } => None,
                Buffer::Byte { w_obj } => {
                    Some(crate::bytearrayobject::w_bytearray_data_mut(*w_obj))
                }
                Buffer::Array { w_obj } => {
                    Some(crate::interp_array::w_array_vec_mut(*w_obj).as_mut_slice())
                }
                Buffer::External { readonly, .. } | Buffer::CPyBuffer { readonly, .. } => {
                    if *readonly {
                        None
                    } else {
                        let window = self.as_bytes();
                        Some(core::slice::from_raw_parts_mut(
                            window.as_ptr() as *mut u8,
                            window.len(),
                        ))
                    }
                }
                Buffer::Sub {
                    parent,
                    offset,
                    size,
                } => {
                    let full = parent.as_bytes_mut()?;
                    let off = (*offset).min(full.len());
                    let at_most = full.len() - off;
                    let length = if *size >= 0 && (*size as usize) <= at_most {
                        *size as usize
                    } else {
                        at_most
                    };
                    Some(&mut full[off..off + length])
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `w_obj` / `sub` never dereference the exporter, so a fake address is a
    // valid stand-in for the geometry-only tests below.
    fn fake(addr: usize) -> PyObjectRef {
        addr as PyObjectRef
    }

    #[test]
    fn sub_wraps_a_leaf_buffer() {
        match Buffer::sub(
            Buffer::String {
                w_obj: fake(0x1000),
            },
            2,
            5,
        ) {
            Buffer::Sub {
                parent,
                offset,
                size,
            } => {
                assert_eq!((offset, size), (2, 5));
                assert!(matches!(*parent, Buffer::String { .. }));
            }
            _ => panic!("expected Sub"),
        }
    }

    #[test]
    fn sub_over_sub_collapses_to_depth_one() {
        // `SubBuffer.__init__` (buffer.py:397): the offsets sum and the parent
        // is the inner buffer, so the wrapper never nests.
        let leaf = Buffer::Byte {
            w_obj: fake(0x2000),
        };
        let nested = Buffer::sub(Buffer::sub(leaf, 2, 5), 1, 3);
        match nested {
            Buffer::Sub {
                parent,
                offset,
                size,
            } => {
                assert_eq!((offset, size), (3, 3)); // 2+1, min(3, 5-1)
                assert!(matches!(*parent, Buffer::Byte { .. }));
                assert_eq!(parent.w_obj(), fake(0x2000));
            }
            _ => panic!("expected collapsed Sub"),
        }
    }

    #[test]
    fn sub_over_sub_clamps_size_to_inner_window() {
        let nested = Buffer::sub(
            Buffer::sub(
                Buffer::Array {
                    w_obj: fake(0x3000),
                },
                4,
                6,
            ),
            2,
            100,
        );
        match nested {
            Buffer::Sub { offset, size, .. } => assert_eq!((offset, size), (6, 4)), // 4+2, 6-2
            _ => panic!("expected Sub"),
        }
    }

    #[test]
    fn sub_to_end_sentinel_carries_through_unbounded_inner() {
        // A negative size means "up to the end" (buffer.py:398); over an
        // unbounded inner window the outer sentinel is carried through.
        let leaf = Buffer::String {
            w_obj: fake(0x5000),
        };
        match Buffer::sub(Buffer::sub(leaf, 2, -1), 3, -1) {
            Buffer::Sub { offset, size, .. } => assert_eq!((offset, size), (5, -1)), // 2+3, -1
            _ => panic!("expected Sub"),
        }
    }

    #[test]
    fn sub_to_end_resolves_over_bounded_inner() {
        // Outer "to the end" (-1) over a bounded inner window resolves to the
        // inner remainder (buffer.py:399-403).
        let leaf = Buffer::Byte {
            w_obj: fake(0x6000),
        };
        match Buffer::sub(Buffer::sub(leaf, 1, 8), 2, -1) {
            Buffer::Sub { offset, size, .. } => assert_eq!((offset, size), (3, 6)), // 1+2, 8-2
            _ => panic!("expected Sub"),
        }
    }

    /// A stand-in exporter whose window and export count live in its `w_obj`.
    #[repr(C)]
    struct FakeMapping {
        window: Option<(usize, usize)>,
        exports: usize,
    }

    unsafe fn refuse_buffer_w(
        _w_obj: PyObjectRef,
        _flags: i32,
    ) -> Result<crate::bufferview::BufferView, BufferWError> {
        Err(BufferWError::NotWritable)
    }

    unsafe fn fake_live_window(w_obj: PyObjectRef) -> Option<(usize, usize)> {
        unsafe { (*(w_obj as *const FakeMapping)).window }
    }

    unsafe fn fake_releasebuffer(w_obj: PyObjectRef) {
        unsafe { (*(w_obj as *mut FakeMapping)).exports -= 1 };
    }

    static MAPPING: BufferExporter = BufferExporter {
        buffer_w: refuse_buffer_w,
        live_window: Some(fake_live_window),
        releasebuffer: Some(fake_releasebuffer),
    };

    static FIXED: BufferExporter = BufferExporter {
        buffer_w: refuse_buffer_w,
        live_window: None,
        releasebuffer: None,
    };

    #[test]
    fn external_buffer_reads_the_exporters_live_window() {
        let mut before = *b"before";
        let after = *b"after-resize";
        let mut mapping = FakeMapping {
            window: Some((before.as_mut_ptr() as usize, before.len())),
            exports: 1,
        };
        let w_obj = &raw mut mapping as PyObjectRef;
        let external = |exporter| Buffer::External {
            w_obj,
            address: before.as_ptr() as usize,
            size: before.len(),
            readonly: false,
            exporter,
        };
        let live = external(Some(&MAPPING));
        let fixed = external(Some(&FIXED));
        let raw = external(None);
        unsafe {
            assert_eq!(live.as_bytes(), b"before");
            // `MMapBuffer.getlength` / `get_raw_address` follow the mapping.
            (*(w_obj as *mut FakeMapping)).window = Some((after.as_ptr() as usize, after.len()));
            assert_eq!(live.as_bytes(), b"after-resize");
            assert_eq!(live.get_raw_address(), Ok(after.as_ptr() as *mut u8));
            let sub = Buffer::sub(live.clone(), 6, -1);
            assert_eq!(sub.as_bytes(), b"resize");
            // `LLBuffer` keeps the window it was built with.
            assert_eq!(fixed.as_bytes(), b"before");
            assert_eq!(raw.as_bytes(), b"before");
            // Closed: an empty window, not a stale one.
            (*(w_obj as *mut FakeMapping)).window = None;
            assert!(live.as_bytes().is_empty());
            assert!(live.as_bytes_mut().unwrap().is_empty());
            assert!(sub.as_bytes().is_empty());

            assert!(live.needs_release());
            assert!(sub.needs_release());
            assert!(!fixed.needs_release());
            assert!(!raw.needs_release());
            fixed.release_export();
            raw.release_export();
            assert_eq!((*(w_obj as *const FakeMapping)).exports, 1);
            live.release_export();
            assert_eq!((*(w_obj as *const FakeMapping)).exports, 0);
        }
    }

    #[test]
    fn external_buffer_over_null_is_empty() {
        let null = Buffer::External {
            w_obj: fake(0x7000),
            address: 0,
            size: 4,
            readonly: false,
            exporter: None,
        };
        unsafe {
            assert!(null.as_bytes().is_empty());
            assert!(null.as_bytes_mut().unwrap().is_empty());
            assert_eq!(null.get_raw_address(), Ok(core::ptr::null_mut()));
        }
    }

    #[test]
    fn w_obj_recurses_through_sub_to_the_root_exporter() {
        let s = Buffer::sub(
            Buffer::Array {
                w_obj: fake(0x4000),
            },
            1,
            2,
        );
        assert_eq!(s.w_obj(), fake(0x4000));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__buffer.rs"
    ));
}
