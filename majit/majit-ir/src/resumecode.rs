//! Resume bytecode encoding/decoding.
//!
//! Direct port of rpython/jit/metainterp/resumecode.py.
//!
//! Encoding: variable-length integers with zigzag encoding.
//! - 7-bit:  0xxxxxxx
//! - 14-bit: 1xxxxxxx 0xxxxxxx
//! - 21-bit: 1xxxxxxx 1xxxxxxx 0xxxxxxx
//! - 28-bit: 1xxxxxxx 1xxxxxxx 1xxxxxxx xxxxxxxx

fn zigzag_item(value: i32) -> u32 {
    let mut item = (value as i64) * 2;
    if item < 0 {
        item = -1 - item;
    }
    assert!(item >= 0);
    item as u32
}

fn encoded_len_of(value: i32) -> usize {
    let item = zigzag_item(value);
    if item < (1 << 7) {
        1
    } else if item < (1 << 14) {
        2
    } else if item < (1 << 21) {
        3
    } else {
        assert!(item < (1 << 29), "resumecode item too large: {item}");
        4
    }
}

/// Slice-cursor form of `encode_varint`. Returns the offset after this item.
fn encode_varint_into(buf: &mut [u8], offset: usize, value: i32) -> usize {
    let item = zigzag_item(value);
    if item < (1 << 7) {
        buf[offset] = item as u8;
        offset + 1
    } else if item < (1 << 14) {
        buf[offset] = (item | 0x80) as u8;
        buf[offset + 1] = (item >> 7) as u8;
        offset + 2
    } else if item < (1 << 21) {
        // Three-byte form: `assembler.py` `fix_labels` targets were
        // `<= 0xFFFF` (zigzag `< 2**17`). pyre's three-byte `L` names
        // a pc `< 2**24`; zigzag `< 2**21` still fits here with the
        // third-byte high bit clear, so existing encodings decode.
        buf[offset] = (item | 0x80) as u8;
        buf[offset + 1] = ((item >> 7) | 0x80) as u8;
        buf[offset + 2] = (item >> 14) as u8;
        offset + 3
    } else {
        // Four-byte form: zigzag `>= 2**21` (pc `>= 2**20`). The third
        // byte's high bit continues; the fourth holds `item >> 21`.
        assert!(item < (1 << 29), "resumecode item too large: {item}");
        buf[offset] = (item | 0x80) as u8;
        buf[offset + 1] = ((item >> 7) | 0x80) as u8;
        buf[offset + 2] = ((item >> 14) | 0x80) as u8;
        buf[offset + 3] = (item >> 21) as u8;
        offset + 4
    }
}

/// resumecode.py: append_numbering(lst, item)
pub fn encode_varint(buf: &mut Vec<u8>, value: i32) {
    let mut tmp = [0u8; 4];
    let n = encode_varint_into(&mut tmp, 0, value);
    buf.extend_from_slice(&tmp[..n]);
}

/// resumecode.py: append_numbering(lst, item)
pub fn append_numbering(buf: &mut Vec<u8>, item: i32) {
    encode_varint(buf, item);
}

/// resumecode.py: numb_next_item(numb, index)
///
/// Safe wrapper around the translated `rffi` load. A truncated buffer
/// panics through slice indexing rather than reading off the end.
#[inline]
pub fn decode_varint(buf: &[u8], index: usize) -> (i32, usize) {
    let b0 = buf[index];
    let mut last = index;
    if b0 & (1 << 7) != 0 {
        last = index + 1;
        let b1 = buf[last];
        if b1 & (1 << 7) != 0 {
            last = index + 2;
            let b2 = buf[last];
            if b2 & (1 << 7) != 0 {
                last = index + 3;
            }
        }
    }
    let _ = buf[last];
    // SAFETY: `last` is in bounds, so this item's bytes are in `buf`.
    unsafe { decode_varint_at(buf.as_ptr(), buf.len(), index) }
}

/// `resumecode.py` `numb_next_item`. `_always_inline_ = True`: the
/// one- through four-byte forms are one function.
///
/// # Safety
/// `index` is the start of a complete encoded item in `ptr[..len]`
/// (`Writer.create_numbering` / `NUMBERING.code`). A truncated buffer
/// is a producer bug. Debug panics through `varint_oob`.
#[inline(always)]
unsafe fn decode_varint_at(
    ptr: *const u8,
    #[cfg_attr(not(debug_assertions), allow(unused_variables))] len: usize,
    index: usize,
) -> (i32, usize) {
    // `numb_next_item` is `numb.code[index]`.
    #[cfg(debug_assertions)]
    if index >= len {
        varint_oob(ptr, len, index);
    }
    let b0 = unsafe { *ptr.add(index) } as i64;
    if b0 & (1 << 7) == 0 {
        let value = if b0 & 1 != 0 { -1 - b0 } else { b0 };
        return ((value >> 1) as i32, index + 1);
    }
    unsafe { decode_varint_rest(ptr, len, index, b0) }
}

/// # Safety
/// Same as [`decode_varint_at`]: `index` starts a two- through four-byte
/// item that is fully inside `ptr[..len]`.
#[inline(always)]
unsafe fn decode_varint_rest(
    ptr: *const u8,
    #[cfg_attr(not(debug_assertions), allow(unused_variables))] len: usize,
    mut index: usize,
    b0: i64,
) -> (i32, usize) {
    let mut value = b0;
    index += 1;
    #[cfg(debug_assertions)]
    if index >= len {
        varint_oob(ptr, len, index);
    }
    value &= (1 << 7) - 1;
    value |= (unsafe { *ptr.add(index) } as i64) << 7;
    index += 1;
    if value & (1 << 14) != 0 {
        #[cfg(debug_assertions)]
        if index >= len {
            varint_oob(ptr, len, index);
        }
        value &= (1 << 14) - 1;
        value |= (unsafe { *ptr.add(index) } as i64) << 14;
        index += 1;
        if value & (1 << 21) != 0 {
            #[cfg(debug_assertions)]
            if index >= len {
                varint_oob(ptr, len, index);
            }
            value &= (1 << 21) - 1;
            value |= (unsafe { *ptr.add(index) } as i64) << 21;
            index += 1;
        }
    }
    if value & 1 != 0 {
        value = -1 - value;
    }
    value >>= 1;
    (value as i32, index)
}

#[cfg(debug_assertions)]
#[cold]
#[inline(never)]
fn varint_oob(ptr: *const u8, len: usize, index: usize) -> ! {
    let buf: &[u8] = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    };
    let _ = buf[index];
    unreachable!("slice index already panicked");
}

/// resumecode.py: numb_next_item(numb, index)
pub fn numb_next_item(buf: &[u8], index: usize) -> (i32, usize) {
    decode_varint(buf, index)
}

/// resumecode.py numb_next_n_items — skip `size` items without
/// returning values. Used by decoders that advance over a subsection.
pub fn numb_next_n_items(buf: &[u8], size: usize, mut index: usize) -> usize {
    for _ in 0..size {
        let (_, new_index) = decode_varint(buf, index);
        index = new_index;
    }
    index
}

/// resumecode.py create_numbering(l) — module-level helper:
/// build a single Writer from the list and return its encoded buffer.
pub fn create_numbering(items: &[i32]) -> NumberingRef {
    let mut w = Writer::new(items.len());
    for &item in items {
        w.append_int(item as i64);
    }
    w.create_numbering()
}

/// resumecode.py: unpack_numbering(numb)
pub fn unpack_all(buf: &[u8]) -> Vec<i32> {
    let mut result = Vec::new();
    let mut i = 0;
    while i < buf.len() {
        let (next, new_i) = decode_varint(buf, i);
        result.push(next);
        i = new_i;
    }
    result
}

/// resumecode.py: unpack_numbering(numb)
pub fn unpack_numbering(buf: &[u8]) -> Vec<i32> {
    unpack_all(buf)
}

/// resumecode.py: Writer
pub struct Writer {
    pub current: Vec<i32>,
}

impl Writer {
    pub fn new(size_hint: usize) -> Self {
        Writer {
            current: Vec::with_capacity(size_hint),
        }
    }

    /// resumecode.py: append_short
    pub fn append_short(&mut self, item: i32) {
        self.current.push(item);
    }

    /// resumecode.py append_int — `short = rffi.cast(rffi.SHORT, item);
    /// assert rffi.cast(lltype.Signed, short) == item`. The upstream
    /// signature is "any int" (RPython `Signed` ≈ machine word); accepting
    /// `i64` here lets the range check apply to the *original* caller value
    /// rather than a silently-truncated copy.
    #[track_caller]
    pub fn append_int(&mut self, item: i64) {
        // `resumecode.py` `append_int` casts through `rffi.SHORT`. A jitcode
        // pc is also a `fix_labels` target; pyre's three-byte `L` names
        // `0..=(2**24-1)`, so that unsigned range has to round-trip too.
        let fits_short = (item as i16) as i64 == item;
        let fits_label = (0..=((1 << 24) - 1) as i64).contains(&item);
        assert!(
            fits_short || fits_label,
            "append_int: value {item} out of i16 range and three-byte label range"
        );
        self.append_short(item as i32);
    }

    /// Byte list `Writer.create_numbering` builds before `lltype.malloc`.
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.current.len() * 4);
        for &item in &self.current {
            encode_varint(&mut buf, item);
        }
        buf
    }

    /// Encoded length of `current` under the same varint rules as
    /// `encode_bytes` / `encode_into`.
    pub fn encoded_len(&self) -> usize {
        self.current.iter().map(|&item| encoded_len_of(item)).sum()
    }

    /// Write the same bytes `encode_bytes` would produce into `buf`.
    /// `buf.len()` is `encoded_len()`.
    pub fn encode_into(&self, buf: &mut [u8]) {
        let mut off = 0;
        for &item in &self.current {
            off = encode_varint_into(buf, off, item);
        }
        debug_assert_eq!(off, buf.len());
    }

    /// resumecode.py `Writer.create_numbering`: malloc `NUMBERING` and
    /// write the encoded bytes into `numb.code`.
    pub fn create_numbering(&self) -> NumberingRef {
        NumberingRef::from_encoded_writer(self)
    }

    /// Same object as `create_numbering`. Kept so callers that shared
    /// the old handle name keep compiling.
    pub fn create_numbering_arc(&self) -> NumberingRef {
        self.create_numbering()
    }

    /// resumecode.py: patch_current_size
    pub fn patch_current_size(&mut self, index: usize) {
        self.current[index] = self.current.len() as i32;
    }

    /// resumecode.py: patch
    pub fn patch(&mut self, index: usize, item: i32) {
        self.current[index] = item;
    }
}

/// resumecode.py: Reader
///
/// `code` is `Reader.code`, the NUMBERING GCREF. `numb_next_item` indexes
/// `numb.code[index]` from that pointer. An interior byte pointer lives
/// only inside one `next_item` (`decode_varint_at` does not allocate).
/// `ResumeGuardDescr.rd_numb` holds the numbering; `bind_deadframe_root`
/// pushes this field so a collection forwards it in place
/// (`ResumeDataDirectReader.deadframe` uses the same protocol). Host
/// blocks are process memory `NumberingRef` owns until drop, and they
/// are not pushed.
pub struct Reader<'a> {
    unbound: &'a [u8],
    /// `resumecode.py` `Reader.code`.
    code: crate::GcRef,
    bound: bool,
    from_gc: bool,
    _tie: std::marker::PhantomData<&'a NumberingRef>,
    pub cur_pos: usize,
    pub items_read: usize,
}

impl<'a> Reader<'a> {
    pub fn new(code: &'a [u8]) -> Self {
        Reader {
            unbound: code,
            code: crate::GcRef(0),
            bound: false,
            from_gc: false,
            _tie: std::marker::PhantomData,
            cur_pos: 0,
            items_read: 0,
        }
    }

    /// `resumecode.py` `Reader.__init__`: `self.code = storage.rd_numb`.
    /// `numb_next_item` then indexes that GCREF. Call before
    /// `bind_deadframe_root` so the field is the one the collection
    /// rewrites.
    #[inline(always)]
    pub fn bind_numbering(&mut self, numb: &'a NumberingRef) {
        self.code = crate::GcRef(numb.payload_addr());
        self.bound = true;
        self.from_gc = !unsafe { numb.slot.as_ref().host };
    }

    #[inline(always)]
    pub fn from_numbering(numb: &'a NumberingRef) -> Self {
        let mut reader = Reader::new(&[]);
        reader.bind_numbering(numb);
        reader
    }

    /// MiniMark `NUMBERING` GCREF for `bind_deadframe_root`. Host blocks
    /// and the unbound slice are not GCREFs.
    #[inline]
    pub fn has_gc_code(&self) -> bool {
        self.from_gc && self.code.0 != 0
    }

    /// `resumecode.py` `Reader.code` payload address (length word, then
    /// `numb.code` bytes). Zero until `bind_numbering`.
    #[inline(always)]
    pub fn code_addr(&self) -> usize {
        self.code.0
    }

    /// The `Reader.code` field `push_resume_ref_root` rewrites.
    #[inline]
    pub fn gc_code_mut(&mut self) -> Option<&mut crate::GcRef> {
        if self.has_gc_code() {
            Some(&mut self.code)
        } else {
            None
        }
    }

    /// `numb.code` when bound (`numb_next_item`); otherwise the slice
    /// `Reader::new` borrowed.
    #[inline(always)]
    fn payload(&self) -> (*const u8, usize) {
        if self.bound {
            payload_parts(self.code.0)
        } else {
            (self.unbound.as_ptr(), self.unbound.len())
        }
    }

    /// `numb.code` pointer and length from a bound `Reader.code` address.
    /// `resumecode.py` `numb_next_item` indexes `numb.code` from that
    /// pointer. An empty numbering never reaches this path.
    #[inline(always)]
    pub fn bound_payload(code: usize) -> (*const u8, usize) {
        debug_assert!(code != 0);
        // SAFETY: `bind_numbering` stored a live `NUMBERING` payload;
        // the length word sits at `code`, bytes at `code + WORD`.
        let ptr = unsafe { (code as *const u8).add(numb_len_word()) };
        #[cfg(debug_assertions)]
        let len = unsafe { *(code as *const usize) };
        #[cfg(not(debug_assertions))]
        let len = 0usize;
        (ptr, len)
    }

    /// One varint consume without updating `items_read` — for counted loops
    /// (`resume.py` `_prepare_next_section`) that add the bank length once.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a valid, complete `NUMBERING.code` payload remaining
    /// readable at `*cur_pos` (holding the full encoded varint starting there)
    /// for the duration of the call, and `len` must match debug bounds when checked.
    #[inline(always)]
    pub unsafe fn take_item_pos_from(ptr: *const u8, len: usize, cur_pos: &mut usize) -> i32 {
        // SAFETY: caller guarantees `ptr` points into a live, complete
        // `NUMBERING.code` payload holding the encoded varint at `*cur_pos`
        // (`resumecode.py` `Writer.create_numbering`; `numb_next_item`).
        let (result, new_pos) = unsafe { decode_varint_at(ptr, len, *cur_pos) };
        *cur_pos = new_pos;
        result
    }

    /// One varint consume: `resumecode.py` `Reader.next_item` /
    /// `numb_next_item` after inlining, with `cur_pos` / `items_read`
    /// as ordinary locals.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a valid, complete `NUMBERING.code` payload remaining
    /// readable at `*cur_pos` (holding the full encoded varint starting there)
    /// for the duration of the call, and `len` must match debug bounds when checked.
    #[inline(always)]
    pub unsafe fn take_item_from(
        ptr: *const u8,
        len: usize,
        cur_pos: &mut usize,
        items_read: &mut usize,
    ) -> i32 {
        // SAFETY: forwarded from caller's `take_item_from` safety contract.
        let result = unsafe { Self::take_item_pos_from(ptr, len, cur_pos) };
        *items_read += 1;
        result
    }

    /// Bound `numb_next_item` with the numbering address and cursor in
    /// caller locals (`resumecode.py` `Reader.next_item`).
    #[inline(always)]
    pub fn next_item_from(code: usize, cur_pos: &mut usize, items_read: &mut usize) -> i32 {
        let (ptr, len) = Self::bound_payload(code);
        // SAFETY: `bound_payload(code)` returns the live `NUMBERING.code`
        // payload holding the remaining varint items at `*cur_pos`.
        unsafe { Self::take_item_from(ptr, len, cur_pos, items_read) }
    }

    /// resumecode.py: next_item / `numb_next_item` (always inline).
    #[inline(always)]
    pub fn next_item(&mut self) -> i32 {
        let (ptr, len) = self.payload();
        // SAFETY: `self.payload()` returns this bound reader's live
        // `NUMBERING.code` payload at `self.cur_pos`.
        unsafe { Self::take_item_from(ptr, len, &mut self.cur_pos, &mut self.items_read) }
    }

    /// `numb_next_item` after `bind_numbering` / `from_numbering`.
    /// An empty numbering never reaches this path.
    #[inline(always)]
    pub fn next_item_bound(&mut self) -> i32 {
        debug_assert!(self.bound && self.code.0 != 0);
        Self::next_item_from(self.code.0, &mut self.cur_pos, &mut self.items_read)
    }

    /// resumecode.py: peek
    #[inline]
    pub fn peek(&self) -> i32 {
        let (ptr, len) = self.payload();
        // SAFETY: `payload` is a complete `NUMBERING.code` (`numb_next_item`).
        let (result, _) = unsafe { decode_varint_at(ptr, len, self.cur_pos) };
        result
    }

    /// resumecode.py: jump — skip n items forward
    pub fn jump(&mut self, size: usize) {
        for _ in 0..size {
            let index = self.cur_pos;
            let (ptr, len) = self.payload();
            // SAFETY: `payload` is a complete `NUMBERING.code` (`numb_next_item`).
            let (_, new_pos) = unsafe { decode_varint_at(ptr, len, index) };
            self.cur_pos = new_pos;
        }
        self.items_read += size;
    }

    #[inline]
    pub fn has_more(&self) -> bool {
        let (_, len) = self.payload();
        self.cur_pos < len
    }
}

/// `NUMBERING` payload: one length word, then `code` bytes.
/// Installed by `register_trace_ops_gc_type` once a collector exists.
/// Absent in GC-less unit tests, which use the host block below.
static NUMBERING_ALLOC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `fn(usize) -> (usize, u32)` payload address and allocating MiniMark
/// id of a fresh `NUMBERING` whose `code` length is the argument. The
/// hook stores the length word; encoded bytes are written after it
/// returns (`Writer.create_numbering`). Owner 0 is host / GC-less.
pub fn set_numbering_alloc(hook: Option<fn(usize) -> (usize, u32)>) {
    let bits = hook.map(|f| f as usize).unwrap_or(0);
    NUMBERING_ALLOC.store(bits, std::sync::atomic::Ordering::Release);
}

fn call_numbering_alloc(len: usize) -> Option<(usize, u32)> {
    let bits = NUMBERING_ALLOC.load(std::sync::atomic::Ordering::Acquire);
    if bits == 0 {
        return None;
    }
    let hook: fn(usize) -> (usize, u32) = unsafe { std::mem::transmute(bits) };
    Some(hook(len))
}

use std::sync::atomic::{AtomicUsize, Ordering};

/// One address cell. Clones share it so a minor rewrites every holder
/// when any of them is walked. Two cells with the same young address
/// make the second root trace an already-forwarded object.
struct NumSlot {
    /// Payload address (length word, then bytes). Relaxed: a collection
    /// is exclusive, and cross-thread readers must not race an `UnsafeCell`.
    addr: AtomicUsize,
    host: bool,
    /// MiniMark id of the collector that allocated the payload.
    /// 0 is host / GC-less. A parallel `install_gc_box` collector must
    /// not drain a cell it did not allocate, even when the payload
    /// address falls in its nursery range (`incminimark.py`
    /// `collect_oldrefs_to_nursery`).
    owner: u32,
    /// `NumberingRef` clones plus an in-flight list walk.
    users: AtomicUsize,
    /// Index in [`LIVE_NUMBERINGS`], or `usize::MAX` when absent.
    live_index: AtomicUsize,
    /// Index in [`YOUNG_NUMBERINGS`], or `usize::MAX` when absent.
    young_index: AtomicUsize,
}

/// `NonNull` is `!Send`. The slot is shared across threads: the address
/// cell is atomic, and list edits plus the last free run under
/// [`LIVE_NUMBERINGS`] then [`YOUNG_NUMBERINGS`].
struct SlotList {
    slots: Vec<std::ptr::NonNull<NumSlot>>,
}

unsafe impl Send for SlotList {}

/// Young `NUMBERING` slots. `incminimark.py` `collect_oldrefs_to_nursery`
/// drains `old_objects_pointing_to_young` once per minor; this list is that
/// remembered set for `compile.py` `ResumeGuardDescr.rd_numb`. A minor of
/// the owning MiniMark forwards its cells and drops them from the list.
/// A parallel box requeues cells it does not own.
static YOUNG_NUMBERINGS: parking_lot::Mutex<SlotList> =
    parking_lot::Mutex::new(SlotList { slots: Vec::new() });

/// Live `NUMBERING` slots until the last [`NumberingRef`] drops.
///
/// `collect_oldrefs_to_nursery` clears the young list at the minor, and the
/// descr may not be in the holder graph yet (`ResumeGuardDescr.rd_numb` is
/// stored before the loop is published). A major in that window still has
/// to mark the payload. Holder walks mark the same object again once the
/// descr is reachable; `GCFLAG_VISITED` makes the second mark a no-op.
static LIVE_NUMBERINGS: parking_lot::Mutex<SlotList> =
    parking_lot::Mutex::new(SlotList { slots: Vec::new() });

/// One `NUMBERING` (`GcStruct` with inline `Array(UCHAR)`).
///
/// `addr` is the payload (length word, then bytes). A minor rewrites
/// that word when the young list hands the cell to the collector.
/// GC-less tests use a process block with the same layout; that arm
/// is not taken once `set_numbering_alloc` is installed.
pub struct NumberingRef {
    slot: std::ptr::NonNull<NumSlot>,
}

unsafe impl Send for NumberingRef {}
unsafe impl Sync for NumberingRef {}

fn numb_len_word() -> usize {
    std::mem::size_of::<usize>()
}

/// Length word, then bytes. `addr == 0` is an empty numbering.
#[inline(always)]
fn payload_parts(addr: usize) -> (*const u8, usize) {
    if addr != 0 {
        let len = unsafe { *(addr as *const usize) };
        let ptr = unsafe { (addr as *const u8).add(numb_len_word()) };
        return (ptr, len);
    }
    empty_payload()
}

#[cold]
#[inline(never)]
fn empty_payload() -> (*const u8, usize) {
    (std::ptr::NonNull::<u8>::dangling().as_ptr(), 0)
}

#[inline(always)]
fn slice_from_parts<'a>((ptr, len): (*const u8, usize)) -> &'a [u8] {
    if len == 0 {
        return &[];
    }
    // The caller names `'a` from the numbering or the `code` borrow that
    // owns this payload. A zero length is the empty numbering, not a
    // dangling pointer.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

fn fresh_slot(addr: usize, host: bool, owner: u32) -> *mut NumSlot {
    Box::into_raw(Box::new(NumSlot {
        addr: AtomicUsize::new(addr),
        host,
        owner,
        users: AtomicUsize::new(1),
        live_index: AtomicUsize::new(usize::MAX),
        young_index: AtomicUsize::new(usize::MAX),
    }))
}

/// Lock order is [`LIVE_NUMBERINGS`] then [`YOUNG_NUMBERINGS`].
fn register_gc_slot(slot: *mut NumSlot) {
    let nn = std::ptr::NonNull::new(slot).expect("numb slot");
    let mut live = LIVE_NUMBERINGS.lock();
    let mut young = YOUNG_NUMBERINGS.lock();
    let live_index = live.slots.len();
    unsafe { (*slot).live_index.store(live_index, Ordering::Relaxed) };
    live.slots.push(nn);
    let young_index = young.slots.len();
    unsafe { (*slot).young_index.store(young_index, Ordering::Relaxed) };
    young.slots.push(nn);
}

impl NumberingRef {
    fn from_gc_addr(addr: usize, owner: u32) -> Self {
        // `Box::new` follows the allocating hook. It is the system
        // allocator, not a collection point. The address store and the
        // two list pushes then run with no safepoint between them.
        let slot = fresh_slot(0, false, owner);
        unsafe { (*slot).addr.store(addr, Ordering::Relaxed) };
        register_gc_slot(slot);
        Self {
            slot: std::ptr::NonNull::new(slot).expect("numb slot"),
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        if let Some((addr, owner)) = call_numbering_alloc(bytes.len()) {
            let n = Self::from_gc_addr(addr, owner);
            n.as_mut_slice().copy_from_slice(bytes);
            return n;
        }
        Self::host_from_bytes(bytes)
    }

    /// Allocate `NUMBERING` to `Writer.encoded_len`, then write the
    /// varints into that payload (`Writer.create_numbering`).
    pub fn from_encoded_writer(w: &Writer) -> Self {
        let len = w.encoded_len();
        if let Some((addr, owner)) = call_numbering_alloc(len) {
            let n = Self::from_gc_addr(addr, owner);
            w.encode_into(n.as_mut_slice());
            return n;
        }
        Self::host_from_encoded_writer(w)
    }

    fn host_from_bytes(bytes: &[u8]) -> Self {
        let n = Self::host_alloc_len(bytes.len());
        n.as_mut_slice().copy_from_slice(bytes);
        n
    }

    fn host_from_encoded_writer(w: &Writer) -> Self {
        let n = Self::host_alloc_len(w.encoded_len());
        w.encode_into(n.as_mut_slice());
        n
    }

    fn host_alloc_len(len: usize) -> Self {
        let layout = host_layout(len);
        let block = unsafe { std::alloc::alloc_zeroed(layout) };
        if block.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            let body = block.add(numb_len_word());
            *(body as *mut usize) = len;
            let slot = fresh_slot(body as usize, true, 0);
            Self {
                slot: std::ptr::NonNull::new(slot).expect("numb slot"),
            }
        }
    }

    /// Bytes after the length word. The numbering is already a live
    /// root; a collection that can move it has not run since the
    /// allocation that created this payload.
    fn as_mut_slice(&self) -> &mut [u8] {
        let addr = self.payload_addr();
        let (ptr, len) = payload_parts(addr);
        if len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) }
    }

    /// Address of the `NUMBERING` payload. One relaxed load.
    /// `incminimark.py` `collect_oldrefs_to_nursery` stores the
    /// forwarded address back into this cell.
    #[inline(always)]
    pub fn payload_addr(&self) -> usize {
        unsafe { self.slot.as_ref().addr.load(Ordering::Relaxed) }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        let addr = self.payload_addr();
        slice_from_parts(payload_parts(addr))
    }

    /// Hand the payload address to a holder walk. Host blocks are not `GcRef`s.
    ///
    /// The walked cell is this slot. A minor between `create_numbering`
    /// and the descr joining the holder graph rewrites it from
    /// [`take_owned_young_numberings`].
    pub fn visit_gc(&self, visitor: &mut dyn FnMut(&mut crate::GcRef)) {
        forward_slot(self.slot, visitor);
    }

    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        a.payload_addr() == b.payload_addr() && a.payload_addr() != 0
    }

    /// `true` while this cell is on `YOUNG_NUMBERINGS`.
    /// After `take_owned_young_numberings` (`collect_oldrefs_to_nursery`)
    /// the payload is old and the old generation does not move it.
    #[inline]
    pub fn is_young(&self) -> bool {
        unsafe { self.slot.as_ref().young_index.load(Ordering::Relaxed) != usize::MAX }
    }
}

fn forward_slot(slot: std::ptr::NonNull<NumSlot>, visitor: &mut dyn FnMut(&mut crate::GcRef)) {
    let addr = unsafe { slot.as_ref().addr.load(Ordering::Relaxed) };
    if unsafe { slot.as_ref().host } || addr == 0 {
        return;
    }
    let mut gc = crate::GcRef(addr);
    visitor(&mut gc);
    unsafe { slot.as_ref().addr.store(gc.0, Ordering::Relaxed) };
}

/// `const_ptr_table::take_owned_young` for `NUMBERING`. Remove slots
/// this `owner` MiniMark `belongs` accepts from [`YOUNG_NUMBERINGS`]
/// and return a holder for each; requeue the rest with `young_index`
/// restored. Holds the young lock across the partition so a concurrent
/// MiniMark cannot take a foreign cell (`collect_oldrefs_to_nursery`
/// is per collector).
///
/// `belongs` must not allocate, trace, or collect: it runs under the lock.
/// Dropping the returned refs releases the in-flight user bump; it does
/// not put the cell back on the young list.
pub fn take_owned_young_numberings(
    owner: u32,
    belongs: &mut dyn FnMut(crate::GcRef) -> bool,
) -> Vec<NumberingRef> {
    let mut young = YOUNG_NUMBERINGS.lock();
    if young.slots.is_empty() {
        return Vec::new();
    }
    let taken = std::mem::take(&mut young.slots);
    let mut mine = Vec::new();
    for slot in taken {
        let addr = unsafe { slot.as_ref().addr.load(Ordering::Relaxed) };
        let host = unsafe { slot.as_ref().host };
        let slot_owner = unsafe { slot.as_ref().owner };
        if host || addr == 0 || slot_owner != owner || !belongs(crate::GcRef(addr)) {
            let idx = young.slots.len();
            unsafe { slot.as_ref().young_index.store(idx, Ordering::Relaxed) };
            young.slots.push(slot);
            continue;
        }
        unsafe {
            slot.as_ref().users.fetch_add(1, Ordering::Relaxed);
            slot.as_ref()
                .young_index
                .store(usize::MAX, Ordering::Relaxed);
        }
        mine.push(NumberingRef { slot });
    }
    mine
}

/// Major root for every live `NUMBERING` this `owner` MiniMark allocated,
/// including one whose descr is not yet reachable from a holder. Does not
/// clear [`YOUNG_NUMBERINGS`]. Skips a slot whose owner differs.
pub fn trace_live_numberings(owner: u32, visitor: &mut dyn FnMut(&mut crate::GcRef)) {
    let taken = {
        let live = LIVE_NUMBERINGS.lock();
        if live.slots.is_empty() {
            return;
        }
        let mut taken = Vec::new();
        for &slot in &live.slots {
            if unsafe { slot.as_ref().owner } != owner {
                continue;
            }
            unsafe { slot.as_ref().users.fetch_add(1, Ordering::Relaxed) };
            taken.push(slot);
        }
        taken
    };
    visit_bumped(&taken, visitor);
}

fn visit_bumped(slots: &[std::ptr::NonNull<NumSlot>], visitor: &mut dyn FnMut(&mut crate::GcRef)) {
    let _release = ReleaseAll(slots);
    for &slot in slots {
        forward_slot(slot, visitor);
    }
}

struct ReleaseAll<'a>(&'a [std::ptr::NonNull<NumSlot>]);

impl Drop for ReleaseAll<'_> {
    fn drop(&mut self) {
        for &slot in self.0 {
            release_user(slot);
        }
    }
}

fn host_layout(len: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(numb_len_word() * 2 + len, numb_len_word())
        .unwrap_or_else(|_| std::alloc::Layout::new::<usize>())
}

impl Clone for NumberingRef {
    fn clone(&self) -> Self {
        unsafe {
            self.slot.as_ref().users.fetch_add(1, Ordering::Relaxed);
        }
        Self { slot: self.slot }
    }
}

impl Drop for NumberingRef {
    fn drop(&mut self) {
        release_user(self.slot);
    }
}

fn release_user(slot: std::ptr::NonNull<NumSlot>) {
    let prev = unsafe { slot.as_ref().users.fetch_sub(1, Ordering::Release) };
    if prev != 1 {
        return;
    }
    std::sync::atomic::fence(Ordering::Acquire);
    if unsafe { slot.as_ref().host } {
        free_slot(slot);
        return;
    }
    {
        // A walker may have bumped `users` while this drop waited.
        let mut live = LIVE_NUMBERINGS.lock();
        let mut young = YOUNG_NUMBERINGS.lock();
        if unsafe { slot.as_ref().users.load(Ordering::Acquire) } != 0 {
            return;
        }
        detach(&mut live.slots, slot, true);
        detach(&mut young.slots, slot, false);
    }
    free_slot(slot);
}

fn detach(
    list: &mut Vec<std::ptr::NonNull<NumSlot>>,
    slot: std::ptr::NonNull<NumSlot>,
    live: bool,
) {
    let index_ptr = unsafe {
        if live {
            &(*slot.as_ptr()).live_index
        } else {
            &(*slot.as_ptr()).young_index
        }
    };
    let index = index_ptr.load(Ordering::Relaxed);
    if index == usize::MAX {
        // Absent from this list: nothing to unlink.
        return;
    }
    let pos = if index < list.len() && list[index] == slot {
        Some(index)
    } else {
        list.iter().position(|entry| *entry == slot)
    };
    index_ptr.store(usize::MAX, Ordering::Relaxed);
    let Some(pos) = pos else {
        return;
    };
    let last = list.len() - 1;
    list.swap_remove(pos);
    if pos != last {
        let moved = list[pos];
        let moved_index = unsafe {
            if live {
                &(*moved.as_ptr()).live_index
            } else {
                &(*moved.as_ptr()).young_index
            }
        };
        moved_index.store(pos, Ordering::Relaxed);
    }
}

fn free_slot(slot: std::ptr::NonNull<NumSlot>) {
    unsafe {
        if slot.as_ref().host {
            let addr = slot.as_ref().addr.load(Ordering::Relaxed);
            if addr != 0 {
                let len = *(addr as *const usize);
                let block = (addr as *mut u8).sub(numb_len_word());
                std::alloc::dealloc(block, host_layout(len));
            }
        }
        drop(Box::from_raw(slot.as_ptr()));
    }
}

impl std::fmt::Debug for NumberingRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumberingRef")
            .field("len", &self.as_slice().len())
            .field("host", &unsafe { (*self.slot.as_ptr()).host })
            .finish()
    }
}

impl PartialEq for NumberingRef {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for NumberingRef {}

impl AsRef<[u8]> for NumberingRef {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for NumberingRef {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(case: &str, values: &[i32]) {
        let mut buf = Vec::new();
        for &v in values {
            encode_varint(&mut buf, v);
        }
        let mut index = 0;
        for &expected in values {
            let (got, next) = decode_varint(&buf, index);
            assert_eq!(got, expected, "case {case} decode {expected}");
            index = next;
        }
        assert_eq!(index, buf.len(), "case {case}");
    }

    #[test]
    fn decode_varint_roundtrips_item_widths() {
        // one byte: zigzag `item < 2**7` (0, ±1, ±63). Then two-, three-,
        // and four-byte items (four-byte starts at zigzag `2**21`, pc `2**20`).
        let cases: &[(&str, &[i32])] = &[
            ("one_byte", &[0, 1, -1, 63, -63]),
            (
                "two_and_three_byte",
                &[
                    64,
                    -64,
                    127,
                    -128,
                    8191,
                    -8192,
                    16383,
                    -16384,
                    32768,
                    40479,
                    65535,
                    65536,
                    (1 << 20) - 1,
                ],
            ),
            (
                "four_byte",
                &[1 << 20, (1 << 21) - 1, 1 << 21, (1 << 24) - 1],
            ),
        ];
        for (name, values) in cases {
            roundtrip(name, values);
        }
    }

    #[test]
    fn encode_into_matches_encode_bytes_at_varint_boundaries() {
        // One-byte zigzag `item < 2**7`, two-byte `< 2**14`, then the
        // three-byte label range `append_int` accepts. Zigzag `>= 2**29`
        // (`i32::MIN` / `i32::MAX`) is outside `encode_varint`.
        let values: &[i32] = &[
            0,
            63,
            64,
            -64,
            -65,
            8191,
            8192,
            -8192,
            -8193,
            (1 << 20) - 1,
            1 << 20,
            (1 << 24) - 1,
        ];
        let mut w = Writer::new(values.len());
        for &v in values {
            w.append_short(v);
        }
        let encoded = w.encode_bytes();
        assert_eq!(w.encoded_len(), encoded.len());
        let mut into = vec![0u8; w.encoded_len()];
        w.encode_into(&mut into);
        assert_eq!(into, encoded);
        assert_eq!(w.create_numbering().as_slice(), encoded.as_slice());
    }

    #[test]
    fn numbering_ref_shares_identity() {
        let mut w = Writer::new(8);
        for i in 0..20 {
            w.append_int(i);
        }
        let a = w.create_numbering();
        let b = a.clone();
        assert!(NumberingRef::ptr_eq(&a, &b));
        assert_eq!(a.as_slice(), b.as_slice());
        assert_eq!(a.as_slice(), w.encode_bytes().as_slice());
    }

    #[test]
    fn numbering_ref_large_payload_round_trips() {
        let bytes = vec![0x5a; 200];
        let a = NumberingRef::from_bytes(&bytes);
        assert_eq!(a.as_slice(), bytes.as_slice());
        let b = a.clone();
        assert!(NumberingRef::ptr_eq(&a, &b));
    }

    #[test]
    fn reader_reads_each_item_from_the_numbering() {
        // `resumecode.py` `numb_next_item` loads `numb.code[index]` per item.
        let numb = create_numbering(&[1, -2, 3, 64]);
        let mut reader = Reader::from_numbering(&numb);
        assert_eq!(reader.next_item(), 1);
        assert_eq!(reader.peek(), -2);
        assert_eq!(reader.next_item(), -2);
        assert_eq!(reader.next_item(), 3);
        reader.jump(1);
        assert!(!reader.has_more());
        assert_eq!(reader.items_read, 4);
    }

    #[test]
    fn reader_indexes_numbering_like_numb_next_item() {
        // `resumecode.py` `Reader.next_item` is `numb_next_item(self.code, self.cur_pos)`.
        let numb = create_numbering(&[1, -2, 3, 64, -128, 255]);
        let mut reader = Reader::from_numbering(&numb);
        let buf = numb.as_slice();
        let mut index = 0;
        while reader.has_more() {
            let (expected, next) = numb_next_item(buf, index);
            assert_eq!(reader.next_item_bound(), expected);
            index = next;
        }
        assert_eq!(index, buf.len());
    }
}
