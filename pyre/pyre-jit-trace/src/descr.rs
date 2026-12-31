//! Field descriptors for JIT IR operations.
//!
//! GetfieldGcI, GetfieldGcR, and SetfieldGc require a `DescrRef`
//! carrying field offset, size, and type information. This module
//! provides a concrete `PyreFieldDescr` implementing majit's
//! `FieldDescr` trait for pyre's `#[repr(C)]` object layout.

use parking_lot::Mutex;
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use majit_ir::{Descr, DescrRef, FieldDescr, JitCodeDescr, SizeDescr, SwitchDescr, Type};

// TODO: tag bits in the high nibble of the descr
// index discriminate Field/Array/Size descrs. RPython stores all descrs
// in `setup_descrs`'s flat `all_descrs` list (descr.py) and
// recovers the type via `isinstance` on the descr object. Pyre cannot
// downcast `Arc<dyn Descr>` to a specific concrete trait via type id,
// so the index itself encodes the discriminant.
//
// Nothing decodes the tag any more. It once was load-bearing for a
// synthetic `FieldIndexDescr` that reconstructed
// `offset`/`field_size`/`field_type`/`signed` out of the packed bits,
// but that descriptor and its helpers are gone (`majit-ir`'s `descr`
// module records the removal): `VirtualizableFieldState.fields` is keyed
// by `FieldDescr::index_in_parent()` now, matching
// `info.AbstractStructPtrInfo._fields[fielddescr.get_index()]`
// (`info.py`). What the tags still buy is disjoint index ranges,
// so two descr kinds cannot collide on one `HeapCache` key — a flat
// counter would have to preserve that much and nothing else.
/// `symbolic.py WORD` — the target pointer width. Every `Type::Ref`
/// field is one pointer, so its descr width derives from the target
/// instead of spelling a 64-bit literal.
const WORD: usize = core::mem::size_of::<usize>();

const FIELD_DESCR_TAG: u32 = 0x1000_0000;
const ARRAY_DESCR_TAG: u32 = 0x2000_0000;
const SIZE_DESCR_TAG: u32 = 0x3000_0000;
const _: () = assert!(FIELD_DESCR_TAG == 0x1000_0000);
const _: () = assert!(ARRAY_DESCR_TAG == 0x2000_0000);
const HEADERLESS_SIZE_OWNER_MARKER: &str = "__majit_headerless_size__";

// Reserved, hand-assigned indices for mutable-cell payload fields. The
// runtime `HeapCache` keys entries by `descr.index()`; `stable_field_index`
// derives that key from `(offset, field_size, field_type, signed)` alone, so
// two distinct structs sharing a field layout collapse onto one `CacheEntry`.
// `IntMutableCell.intvalue` (offset 16 / 8 / Int) lands on the exact slot of
// `W_IntObject.intval` (signed) or `W_ListObject.length` (unsigned) — no
// `signed` value avoids both. The read-only LOAD fold tolerated the collision,
// but the store fold's `SetfieldGc` plus the const-cell `last_const_box`
// heuristic thrash the shared `CacheEntry` against colliding list/int reads.
// A reserved index above the FIELD/ARRAY/SIZE tag ranges gives the cell
// payload a private `CacheEntry`; no code inspects the tag bits of `index()`.
const CELL_DESCR_TAG: u32 = 0x4000_0000;
const INT_MUTABLE_CELL_VALUE_INDEX: u32 = CELL_DESCR_TAG;

// FIELD intern spans 0x1000_0000..=0x1FFF_FFFF (`next_field_heapcache_index`),
// ARRAY 0x2xxx_xxxx, SIZE 0x3xxx_xxxx, CELL 0x4000_0000. Map-node, CellFamily,
// AuditHolder, W_Property, StaticMethod/ClassMethod, and ExecutionContext `?`
// fields live in descr groups with a parent SizeDescr; their reserved tags
// are gone.

// `PyObject.w_class` sits at the same first-Ref coordinate as every other
// `W_*` header field, so `stable_field_index` names a layout, not an owner.
// `quasi_immut_descr` casts from the index alone. Reserved in a tag of its
// own, disjoint from EC / PROPERTY / WRAPPER / MAPDICT / `object.typeptr`.
const OBJECT_W_CLASS_DESCR_TAG: u32 = 0x5500_0000;
const OBJECT_W_CLASS_INDEX: u32 = OBJECT_W_CLASS_DESCR_TAG;

// The generated native user layouts append mapdict fields at different base
// sizes. HeapCache keys by descriptor index; give each translated STRUCT field
// the distinct identity provided by descr.py's per-STRUCT cache.
const NATIVE_MAPDICT_DESCR_TAG: u32 = 0x6100_0000;

fn type_bits(tp: Type) -> u32 {
    match tp {
        Type::Int => 0,
        Type::Ref => 1,
        Type::Float => 2,
        Type::Void => 3,
    }
}

/// Concrete field descriptor for pyre object fields.
/// RPython FieldDescr: describes a field in a GC/raw struct.
/// Runtime mint goes through `get_field_descr` (`SimpleFieldDescr`); this
/// type remains for the `is_class_word` special case.
#[derive(Debug)]
pub struct PyreFieldDescr {
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
    /// RPython: is_immutable_field(). Immutable fields survive cache invalidation.
    immutable: bool,
    /// RPython: _is_quasi_immutable(). Fields that rarely change but CAN change.
    /// When read during tracing, emits QUASIIMMUT_FIELD + GUARD_NOT_INVALIDATED.
    /// If mutated at runtime, invalidates all compiled loops watching this field.
    quasi_immutable: bool,
    /// RPython descr.py:227 — field name for heaptracker.py:66 filtering.
    name: &'static str,
    /// Whether this field is the owning struct's class word — the declared
    /// answer behind `FieldDescr::is_w_class()`.  Stated per construction
    /// site rather than recovered from `name`, so a consumer never has to
    /// know how this host spells its header.
    is_class_word: bool,
    /// HeapCache identity interned at `get_field_descr` for this
    /// `(STRUCT, fieldname)`. Not a layout hash.
    heapcache_index: u32,
    index_in_parent: usize,
    parent_descr: Option<DescrRef>,
    /// `effectinfo.py compute_bitstrings` ei_index. `u32::MAX` until
    /// the codewriter publishes its `field_index` (`effectinfo.py`)
    /// onto this descr.
    ei_index: AtomicU32,
}

/// Structural key for `ARRAY_DESCR_REGISTRY`. Combination of all fields
/// that PyPy treats as part of `ArrayDescr` identity (`descr.py + lendescr`). Two array descrs sharing this tuple share the same
/// `descr_id`.
///
/// `array_type_id` carries the codewriter lltype-identity proxy
/// (`majit-translate/src/codewriter/call.rs::DescrIndexRegistry::array_index`
/// key) so the runtime registry's identity domain matches PyPy's
/// `gccache._cache_array[ARRAY_OR_STRUCT]` (`descr.py`) keyed
/// on the actual lltype object: two BhDescr::Array entries that
/// disagree only on the Rust type spelling
/// (e.g. `"Vec<Foo>"` vs `"Vec<Bar>"` with both at `type_id == 0`)
/// land on distinct registry slots, preventing the second
/// `set_ei_index` from clobbering the first.
///
/// `None` for legacy descrs minted by pyre-jit-trace internal
/// factories with no source-level array_type_id context; two `None`
/// entries still collide on the remaining structural tuple just as
/// the pre-bridge baseline did.
///
/// `load_is_acquire` is a property of the ARRAY (`Atomic*` vs plain
/// item type), not a registry key. Producers that disagree on the bit
/// must disagree on `array_type_id`; a cache-hit mismatch is a
/// producer bug.
///
/// `cache_key` is `array_cache_key` (`descr.py get_array_descr`
/// `_cache_array[ARRAY]`): packed `BhDescr::Array.type_id` wins when
/// nonzero, else the dump spelling. Two packed ids that share one
/// spelling are two ARRAYs and must not share a descr.
#[derive(Hash, Eq, PartialEq, Clone)]
struct ArrayDescrKey {
    base_size: usize,
    item_size: usize,
    type_id: u32,
    item_type_bits: u32,
    signed: bool,
    len_offset: Option<usize>,
    array_type_id: Option<String>,
    is_gc_managed: bool,
    cache_key: u64,
}

static NEXT_ARRAY_DESCR_ID: AtomicU32 = AtomicU32::new(0);

/// Maximum sequential ARRAY descr id. Bits 0-27 of the index are
/// available below `ARRAY_DESCR_TAG`; bit 28 is reserved by
/// `FIELD_DESCR_TAG`.
const ARRAY_DESCR_ID_MAX: u32 = 1 << 28;

static ARRAY_DESCR_REGISTRY: LazyLock<Mutex<indexmap::IndexMap<ArrayDescrKey, DescrRef>>> =
    LazyLock::new(|| Mutex::new(indexmap::IndexMap::new()));

fn alloc_array_descr_id() -> u32 {
    let id = NEXT_ARRAY_DESCR_ID.fetch_add(1, Ordering::Relaxed);
    assert!(
        id < ARRAY_DESCR_ID_MAX,
        "array descr registry exhausted (>2^28 instances) — index() bit 28 belongs to FIELD_DESCR_TAG"
    );
    id
}

/// `descr.py get_type_flag(ARRAY.OF)` — element classification
/// for the runtime array mint.  Preserves the predicates the dropped
/// `PyreArrayDescr` reported: `is_item_signed` (Signed vs Unsigned for
/// ints), `is_array_of_pointers` (Pointer), `is_array_of_floats`
/// (Float).  Non-struct only — struct arrays are minted as
/// `SimpleArrayDescr(FLAG_STRUCT)` in `make_descr_from_bh`.
fn runtime_array_flag(item_type: Type, signed: bool) -> majit_ir::descr::ArrayFlag {
    use majit_ir::descr::ArrayFlag;
    match item_type {
        Type::Ref => ArrayFlag::Pointer,
        Type::Float => ArrayFlag::Float,
        Type::Int if signed => ArrayFlag::Signed,
        Type::Int => ArrayFlag::Unsigned,
        Type::Void => ArrayFlag::Void,
    }
}

/// `descr.py get_field_descr(gccache, STRUCT, fieldname)` — one Arc
/// per `(STRUCT, fieldname)`. The cache is the owner; do not wrap
/// callers in a process-global OnceLock.
pub(crate) fn gc_cached_field_descr(
    struct_name: &str,
    field_name: &str,
    display_name: &str,
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
    is_immutable: bool,
    is_quasi_immutable: bool,
    index: u32,
) -> DescrRef {
    debug_assert!(
        !struct_name.is_empty(),
        "get_field_descr STRUCT name must not be empty"
    );
    let (struct_key, _) = majit_ir::descr::struct_key_from_owner_or_name(struct_name, display_name);
    majit_ir::descr::gc_cache().lock().get_field_descr(
        struct_key,
        field_name,
        Some(display_name),
        offset,
        field_size,
        field_type,
        is_immutable,
        is_quasi_immutable,
        runtime_array_flag(field_type, signed),
        index,
        false,
        None,
        false,
        false,
    ) as DescrRef
}

fn unique_anon_struct_name() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!(
        "__anon_field_struct_{}",
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn unique_anon_array_key() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    majit_ir::descr::path_hash(&format!("__anon_array_{n}"))
}

fn get_or_create_array_descr(
    base_size: usize,
    item_size: usize,
    type_id: u32,
    item_type: Type,
    signed: bool,
    len_offset: Option<usize>,
    is_gc_managed: bool,
) -> DescrRef {
    get_or_create_array_descr_with_full_id(
        base_size,
        item_size,
        type_id,
        item_type,
        signed,
        len_offset,
        None,
        false,
        is_gc_managed,
        0,
    )
}

fn get_or_create_array_descr_with_full_id(
    base_size: usize,
    item_size: usize,
    type_id: u32,
    item_type: Type,
    signed: bool,
    len_offset: Option<usize>,
    array_type_id: Option<String>,
    load_is_acquire: bool,
    is_gc_managed: bool,
    packed_cache_key: u64,
) -> DescrRef {
    // Packed `BhDescr::Array.type_id` is `cpu.arraydescrof`'s cache
    // key (`descr.py get_array_descr` `_cache_array[ARRAY]`). Dump
    // spelling is not that ARRAY and is not a second gccache slot.
    // Consult `_cache_array` whenever the derived key is non-zero —
    // dispatch may have interned under `array_type_id` with
    // `packed_cache_key == 0`.
    let cache_key =
        majit_ir::descr::array_cache_key(packed_cache_key, array_type_id.as_deref(), type_id);
    let key = ArrayDescrKey {
        base_size,
        item_size,
        type_id,
        item_type_bits: type_bits(item_type),
        signed,
        len_offset,
        array_type_id,
        is_gc_managed,
        cache_key,
    };
    let mut cache = ARRAY_DESCR_REGISTRY.lock();
    if let Some(existing) = cache.get(&key) {
        debug_assert_eq!(
            load_is_acquire,
            existing
                .as_array_descr()
                .is_some_and(|ad| ad.load_is_acquire()),
            "get_or_create_array_descr_with_full_id cache-hit: requested acquire must match the cached ARRAY"
        );
        if cache_key != 0 {
            majit_ir::descr_registry::register_keyed_array(
                majit_ir::descr::LLType::Array(cache_key),
                existing.clone(),
            );
        }
        return existing.clone();
    }
    if cache_key != 0 {
        let gc_key = majit_ir::descr::LLType::Array(cache_key);
        if let Some(existing) = majit_ir::descr::gc_cache()
            .lock()
            ._cache_array
            .get(&gc_key)
            .cloned()
        {
            debug_assert_eq!(
                load_is_acquire,
                existing
                    .as_array_descr()
                    .is_some_and(|ad| ad.load_is_acquire()),
                "get_or_create_array_descr_with_full_id cache-hit: requested acquire must match the cached ARRAY"
            );
            if !majit_ir::descr::array_tid_is_unresolved(type_id)
                && type_id != 0
                && let Some(ad) = existing.as_array_descr()
                && (majit_ir::descr::array_tid_is_unresolved(ad.type_id()) || ad.type_id() == 0)
            {
                ad.set_type_id(type_id);
            }
            cache.insert(key.clone(), existing.clone());
            return existing;
        }
    }
    let descr_id = alloc_array_descr_id();
    // `array_type_id` Some → `LLType::Array(array_identity_hash(atid))`
    // cache slot (analyzer ↔ runtime convergence path).
    // `array_type_id` None but `type_id != 0` → no codewriter
    // lltype-identity carrier but a stable GC-tid is available
    // (`make_array_descr_with_type` path).  Widening that tid to
    // u64 preserves per-tid identity in `BhDescr::Array.type_id`,
    // matching the behaviour producer sites in `eval.rs` /
    // `assembler.rs` / `jitcode.rs` relied on before the
    // `cache_key()` migration — without this fallback, every
    // `PY_OBJECT_ARRAY_GC_TYPE_ID`-class runtime descr collapsed
    // onto slot 0 at the `BhDescr` boundary.
    // `array_type_id` None and `type_id == 0` → no identity carrier
    // at all (legacy `make_array_descr` no-identity path); stay 0.
    // Packed `BhDescr::Array.type_id` is the producer `cache_key`
    // (`cpu.arraydescrof` / `descr.py get_array_descr`). Dump spelling
    // is not a second `_cache_array` key.
    // `descr.py` ArrayDescr — a single flag-bearing descriptor.
    // The runtime mint produces the same `SimpleArrayDescr` the
    // analyzer / `make_descr_from_bh` path mints, stamping the
    // content-addressed `ARRAY_DESCR_TAG | descr_id` index so `index()`
    // keeps the value the retired `PyreArrayDescr::index()` returned
    // (`ARRAY_DESCR_REGISTRY` still returns one Arc per structural key,
    // preserving `Arc::as_ptr` identity).
    let index = ARRAY_DESCR_TAG | (descr_id & 0x0FFF_FFFF);
    let mut array_descr = majit_ir::descr::SimpleArrayDescr::with_flag(
        index,
        base_size,
        item_size,
        type_id,
        item_type,
        runtime_array_flag(item_type, signed),
    );
    array_descr.lendescr = len_offset.map(|off| {
        let key = if cache_key == 0 {
            unique_anon_array_key()
        } else {
            cache_key
        };
        array_lendescr_at_offset_for(key, off)
    });
    array_descr.set_cache_key(cache_key);
    array_descr = array_descr.with_load_is_acquire(load_is_acquire);
    // `cpu.arraydescrof(rffi.CArray(TYPE))`: no GC header, so
    // `ArrayPtrInfo::make_guards` must not emit `GUARD_GC_TYPE` at
    // `ptr - GcHeader::SIZE`.  The jitcode intern path is
    // `Assembler::add_raw_int_array_descr_signed` (`is_gc_managed: false`).
    // A producer that shipped `is_gc_managed: false` keeps it as well.
    array_descr.set_is_gc_managed(key.is_gc_managed);
    let arc: DescrRef = Arc::new(array_descr);
    cache.insert(key.clone(), arc.clone());
    // Publish the freshly-minted SimpleArrayDescr into
    // `gc_cache._cache_array` keyed on `LLType::Array(path_hash(atid))`
    // so later analyzer-side `gc_cache.get_array_descr` cache-hit
    // returns this exact Arc.  Without an `array_type_id` (legacy
    // `make_array_descr` callers), only the local
    // `ARRAY_DESCR_REGISTRY` carries the descr — gc_cache cannot
    // identify it. Acquire is a property of that ARRAY, not a
    // second `_cache_array` slot.
    if cache_key != 0 {
        majit_ir::descr_registry::register_keyed_array(
            majit_ir::descr::LLType::Array(cache_key),
            arc.clone(),
        );
    }
    arc
}

/// `cpu.arraydescrof(rffi.CArray(TYPE))` for a raw C array of `item_size`
/// bytes per element — the descr shape `ffisupport.py _get_ffi2descr_dict`
/// hands back for one libffi argument slot.
///
/// A `CArray` has no header and no length field, so `base_size` is zero and
/// the index a `GETARRAYITEM_RAW` carries scales straight by `item_size`.
/// The identity string is the one the codewriter stamps on the raw
/// load/store descrs of the same width, so a store recorded through the
/// codewriter and a read recorded here land on one cache slot and the
/// virtual raw buffer sees a single descr per width.
pub fn raw_carray_descr(item_type: Type, item_size: usize, is_item_signed: bool) -> DescrRef {
    get_or_create_array_descr_with_full_id(
        0,
        item_size,
        0,
        item_type,
        is_item_signed,
        None,
        Some(majit_ir::descr::raw_carray_array_type_id(
            item_type,
            item_size,
            is_item_signed,
        )),
        false,
        false,
        0,
    )
}

/// `cpu.arraydescrof(rffi.CArray(Atomic*))` for a raw C array whose item
/// is an `Atomic*` word.
///
/// `descr.py get_array_descr` keys `_cache_array` on the ARRAY;
/// `raw_carray_atomic_array_type_id` is that ARRAY, so this never shares
/// a slot with [`raw_carray_descr`]. Acquire is a property of the ARRAY
/// (`intern_bh_array_descr` spells the atomic identity when
/// `load_is_acquire`).
pub fn raw_carray_atomic_descr(
    item_type: Type,
    item_size: usize,
    is_item_signed: bool,
) -> DescrRef {
    get_or_create_array_descr_with_full_id(
        0,
        item_size,
        0,
        item_type,
        is_item_signed,
        None,
        Some(majit_ir::descr::raw_carray_atomic_array_type_id(
            item_type,
            item_size,
            is_item_signed,
        )),
        true,
        false,
        0,
    )
}

impl Descr for PyreFieldDescr {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn index(&self) -> u32 {
        if self.is_class_word {
            // `w_class?` — reserved so `quasi_immut_descr` can tell this
            // header field from every other first-Ref at the same offset.
            OBJECT_W_CLASS_INDEX
        } else {
            self.heapcache_index
        }
    }

    fn get_ei_index(&self) -> u32 {
        self.ei_index.load(Ordering::Relaxed)
    }

    fn set_ei_index(&self, ei_index: u32) {
        self.ei_index.store(ei_index, Ordering::Relaxed);
    }

    fn as_field_descr(&self) -> Option<&dyn FieldDescr> {
        Some(self)
    }

    /// `descr.py get_field_descr`: `is_pure = _immutable_field(name) != False`.
    /// A `?` rank is an `IR_QUASIIMMUTABLE` instance, so this is true for
    /// both fully immutable and quasi-immutable fields.
    fn is_always_pure(&self) -> bool {
        self.immutable || self.quasi_immutable
    }

    fn is_quasi_immutable(&self) -> bool {
        self.quasi_immutable
    }
}

impl FieldDescr for PyreFieldDescr {
    fn is_w_class(&self) -> bool {
        self.is_class_word
    }
    fn offset(&self) -> usize {
        self.offset
    }
    fn field_size(&self) -> usize {
        self.field_size
    }
    fn field_type(&self) -> Type {
        self.field_type
    }
    fn is_field_signed(&self) -> bool {
        self.signed
    }
    fn field_name(&self) -> &str {
        self.name
    }
    fn index_in_parent(&self) -> usize {
        self.index_in_parent
    }
    fn get_parent_descr(&self) -> Option<&DescrRef> {
        self.parent_descr.as_ref()
    }
}

/// Create a field descriptor for an object field.
pub fn make_field_descr(
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
) -> DescrRef {
    let struct_name = unique_anon_struct_name();
    let display = format!("{struct_name}.field");
    gc_cached_field_descr(
        &struct_name,
        "field",
        &display,
        offset,
        field_size,
        field_type,
        signed,
        false,
        false,
        u32::MAX,
    )
}

/// Create a field descr with an explicit parent SizeDescr.
///
/// RPython parity: `fielddescr.get_parent_descr()` returns the owning
/// struct's SizeDescr, enabling `info.py init_fields(parent_descr,
/// index)`. Without parent_descr, `descr_index()` falls back to
/// `index_in_parent` (a small sequential index), causing OOM in
/// `ensure_field_descr_slot`. The HeapCache id is interned at mint.
///
/// The `index_in_parent` is computed by scanning the parent SizeDescr's
/// `all_fielddescrs` for a matching offset.
pub fn make_field_descr_with_parent(parent: DescrRef, offset: usize) -> DescrRef {
    majit_ir::descr::field_descr_from_parent_by_offset(&parent, offset)
}

pub fn make_field_descr_full(
    _index: u32,
    offset: usize,
    field_size: usize,
    field_type: Type,
    immutable: bool,
) -> DescrRef {
    let struct_name = unique_anon_struct_name();
    let display = format!("{struct_name}.field");
    gc_cached_field_descr(
        &struct_name,
        "field",
        &display,
        offset,
        field_size,
        field_type,
        false,
        immutable,
        false,
        u32::MAX,
    )
}

/// Create a field descriptor for an immutable field (RPython is_immutable_field).
/// Cache entries for immutable fields survive call invalidation.
pub fn make_immutable_field_descr(
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
) -> DescrRef {
    let struct_name = unique_anon_struct_name();
    let display = format!("{struct_name}.field");
    gc_cached_field_descr(
        &struct_name,
        "field",
        &display,
        offset,
        field_size,
        field_type,
        signed,
        true,
        false,
        u32::MAX,
    )
}

/// Create a field descriptor for a quasi-immutable field.
/// When read during tracing, emits QUASIIMMUT_FIELD + GUARD_NOT_INVALIDATED.
pub fn make_quasi_immutable_field_descr(
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
) -> DescrRef {
    let struct_name = unique_anon_struct_name();
    let display = format!("{struct_name}.field");
    gc_cached_field_descr(
        &struct_name,
        "field",
        &display,
        offset,
        field_size,
        field_type,
        signed,
        true,
        true,
        u32::MAX,
    )
}

/// Concrete size descriptor for fixed-size object allocations.
#[derive(Debug)]
pub struct PyreSizeDescr {
    obj_size: usize,
    type_id: u32,
    /// Slot key for `_cache_size[LLType::Struct(cache_key)]` — the STRUCT
    /// structural identity built by `path_hash` (the same publish slot).
    /// `type_id` is the dense u32 GC tid for `gc.alloc_gc_typed`, and
    /// `cache_key` corresponds 1:1 to the lltype-object identity of
    /// `descr.py` `get_size_descr` `cache[STRUCT]`. `SizeDescr.cache_key()` returns
    /// this value so the reverse reader `bh_size_spec_from_descr` round-trips
    /// to the same publish slot as `LLType::Struct(cache_key)`. init 0 is the
    /// one-shot fixture fallback (no structural identity).
    cache_key: u64,
    /// descr.get_vtable() parity: ob_type pointer for NewWithVtable.
    /// optimize_new_with_vtable reads this to set VirtualInfo.known_class.
    vtable: usize,
    /// descr.py `self.all_fielddescrs = all_fielddescrs`.
    all_fielddescrs: Vec<Arc<dyn FieldDescr>>,
    /// descr.py `self.gc_fielddescrs = gc_fielddescrs` — precomputed
    /// subset of `all_fielddescrs` via `is_pointer_field()`
    /// (heaptracker.py + :70 filter).
    gc_fielddescrs: Vec<Arc<dyn FieldDescr>>,
}

struct PyreObjectDescrGroup {
    size_descr: Arc<majit_ir::descr::SimpleSizeDescr>,
    /// This group's own fields, in the order its static table declared them.
    ///
    /// Static accessors index by their table position, so they must read this
    /// list. `descr.py get_field_descr` still makes each Arc shared by
    /// `(STRUCT, fieldname)`, while each SizeDescr keeps its own frozen
    /// positional field list.
    field_descrs: Vec<Arc<majit_ir::descr::SimpleFieldDescr>>,
}

trait FieldDescrGroup {
    fn field_descrs(&self) -> &[Arc<majit_ir::descr::SimpleFieldDescr>];
}

impl FieldDescrGroup for PyreObjectDescrGroup {
    fn field_descrs(&self) -> &[Arc<majit_ir::descr::SimpleFieldDescr>] {
        &self.field_descrs
    }
}

impl FieldDescrGroup for majit_ir::descr::SimpleDescrGroup {
    fn field_descrs(&self) -> &[Arc<majit_ir::descr::SimpleFieldDescr>] {
        &self.field_descrs
    }
}

impl<T: FieldDescrGroup> FieldDescrGroup for LazyLock<T> {
    fn field_descrs(&self) -> &[Arc<majit_ir::descr::SimpleFieldDescr>] {
        (**self).field_descrs()
    }
}

/// GC type id for the `rclass.OBJECT` root (`W_Root`, `baseobjspace.py`).
/// The vtable is `W_ROOT_TYPE`: never an app-level type, never stamped
/// into `ob_type`. Every interp class chains its parent to this id so
/// `assign_inheritance_ids` (normalizecalls.py) emits a
/// `subclassrange_{min,max}` covering every descendant.
/// `GUARD_SUBCLASS(obj, &W_ROOT_TYPE)` succeeds for any rclass instance
/// via `int_between(root.min, obj_typeid.min, root.max)`
/// (`rclass.py` `ll_issubclass`). `INSTANCE_TYPE` (`W_ObjectObject`) is
/// a child of this root, at `W_OBJECT_OBJECT_GC_TYPE_ID`.
pub const OBJECT_GC_TYPE_ID: u32 = 0;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `rclass.OBJECT`.
pub static OBJECT_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(OBJECT_GC_TYPE_ID);
// `W_INT_GC_TYPE_ID` / `W_FLOAT_GC_TYPE_ID` live in `pyre-object`
// alongside the `W_IntObject` / `W_FloatObject` structs they describe,
// so `pyre-object`'s host-side allocators can reach them without a
// back-channel. Re-exported here for existing call sites.
pub use pyre_object::floatobject::W_FLOAT_GC_TYPE_ID;
pub use pyre_object::intobject::W_INT_GC_TYPE_ID;
/// GC type id for JitFrame (jitframe.py:49 register_custom_trace_hook).
pub const JITFRAME_GC_TYPE_ID: u32 = 3;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for JITFRAME.
/// The struct lives in `majit_backend`, which cannot depend on `pyre_object`.
pub static JITFRAME_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(JITFRAME_GC_TYPE_ID);
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for the
/// fail-descr MiniMark cell (`assembler.py get_gcref_from_faildescr`).
/// The struct lives in `majit_backend`, which cannot depend on `pyre_object`.
pub static FAIL_DESCR_CELL_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for the
/// `CompiledLoopToken` MiniMark cell (`model.py CompiledLoopToken`).
/// The struct lives in `majit_backend`, which cannot depend on `pyre_object`.
pub static CLT_CELL_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for
/// `gcreftracer.py` `GCREFTRACER`.
/// The struct lives in `majit_gc`, which cannot depend on `pyre_object`.
pub static GCREF_TRACER_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// GC type id for JitVirtualRef (virtualref.py — JIT_VIRTUAL_REF).
pub const VREF_GC_TYPE_ID: u32 = 4;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for JIT_VIRTUAL_REF.
/// The struct lives in `majit_metainterp`, which cannot depend on `pyre_object`.
pub static VREF_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(VREF_GC_TYPE_ID);
/// GC type id for W_BoolObject. `bool` inherits from `int` per
/// `objectobject.py W_BoolObject.typedef`, so this chains to
/// `W_INT_GC_TYPE_ID` as its parent via `TypeInfo::object_subclass`
/// (heaptracker.py setup_cache_gcstruct2vtable — one typeid per
/// distinct STRUCT, not per root layout).
pub const W_BOOL_GC_TYPE_ID: u32 = 5;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_BoolObject`.
pub static W_BOOL_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(W_BOOL_GC_TYPE_ID);
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `rbigint`.
/// The payload lives in `majit_rlib`, which cannot depend on `pyre_object`.
pub static BIGINT_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `rbigint` `tuple2`.
/// The payload lives in `majit_rlib`, which cannot depend on `pyre_object`.
pub static BIGINT_PAIR_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `GcArray(Signed)`.
/// `TypedItemsBlock` lives in `majit_rlib`, which cannot depend on `pyre_object`.
pub static GC_INT_ARRAY_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `GcArray(Float)`.
/// `TypedItemsBlock` lives in `majit_rlib`, which cannot depend on `pyre_object`.
pub static GC_FLOAT_ARRAY_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `virtualizable.py` `_DUMMY`.
/// The header lives in `majit_metainterp`, which cannot depend on `pyre_object`.
pub static TRACING_RESCALL_DUMMY_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `compile.py` `AllVirtuals`.
/// The struct lives in `majit_metainterp`, which cannot depend on `pyre_object`.
pub static ALL_VIRTUALS_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();
/// GC type id for W_IntRangeIterator. Inherits from `object`
/// (`RANGE_ITER_TYPE` in functional.rs).
pub const RANGE_ITER_GC_TYPE_ID: u32 = 6;
/// GC type ids for the two `step == 1` iterator shapes.  They are separate
/// layouts behind one `range_iterator` Python type, so each needs its own id
/// for `GuardClass` to tell them apart and reach `stop` at a fixed offset.
pub use pyre_object::functional::{
    W_RANGE_ITER_ONE_ARG_GC_TYPE_ID, W_RANGE_ITER_STEP_ONE_GC_TYPE_ID,
};
// `W_LIST_GC_TYPE_ID` / `W_TUPLE_GC_TYPE_ID` live in `pyre-object`
// alongside their structs (matching W_INT/W_FLOAT pattern); re-exported
// here for existing call sites.
pub use pyre_object::listobject::W_LIST_GC_TYPE_ID;
/// GC type id for the variable-length backing block of `PyObjectArray`
/// (the list/tuple items storage). Shape matches `rlist.py:84,116`
/// `GcArray(OBJECTPTR)` — a `T_IS_VARSIZE` block with a single-slot
/// `capacity` header (= upstream's GcArray length header,
/// rlist.py:251 `len(l.items)`) followed by inline `PyObjectRef`
/// items. Registered from `pyre_object::ITEMS_BLOCK_TOKEN` with
/// `items_have_gc_ptrs=true` so the GC walks each item slot as a
/// Ref (`gctypelayout.py T_IS_VARSIZE / T_IS_GCARRAY_OF_GCPTR`);
/// live list length is stored on the enclosing `W_ListObject` wrapper
/// (`PyObjectArray.len`) to match rlist.py `("length", Signed)`.
///
// Array GC type ids live in `pyre-object` alongside the backing storage
// structs/constants they describe (matching W_INT/W_FLOAT/W_LIST/W_TUPLE
// pattern). Re-exported here for existing call sites.
// The two `GcArray` tids are accessors, not constants: pyre declares them from
// its own `gc.register_type` results at GC build time (`pyre-jit/src/eval.rs`).
pub use pyre_object::object_array::{
    PY_OBJECT_ARRAY_GC_TYPE_ID, gc_float_array_gc_type_id, gc_int_array_gc_type_id,
};
pub use pyre_object::tupleobject::W_TUPLE_GC_TYPE_ID;
// GC type ids for `W_SpecialisedTupleObject_{ii,ff,oo}` live in
// `pyre-object` alongside the structs they describe; re-exported here
// for existing call sites. See
// `pyre_object::specialisedtupleobject::SPECIALISED_TUPLE_*_GC_TYPE_ID`.
pub use pyre_object::specialisedtupleobject::{
    SPECIALISED_TUPLE_FF_GC_TYPE_ID, SPECIALISED_TUPLE_II_GC_TYPE_ID,
    SPECIALISED_TUPLE_OO_GC_TYPE_ID,
};
// `BUILTIN_CODE_GC_TYPE_ID` lives in `pyre-interpreter::gateway`
// alongside the `BuiltinCode` struct it describes. `FUNCTION_GC_TYPE_ID`
// lives in `pyre-interpreter::function` for the same reason and covers
// `Function`, `BuiltinFunction`, and `FunctionWithFixedCode` (the
// latter two are Rust type aliases of `Function`). Re-exported here
// for the JIT registration site (`pyre-jit/src/eval.rs`).
pub use pyre_interpreter::function::FUNCTION_GC_TYPE_ID;
pub use pyre_interpreter::gateway::BUILTIN_CODE_GC_TYPE_ID;
// `W_CELL_GC_TYPE_ID` lives in `pyre-object::nestedscope` alongside the
// `Cell` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::nestedscope::W_CELL_GC_TYPE_ID;
// `W_METHOD_GC_TYPE_ID` lives in `pyre-object::function` alongside
// the `Method` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::function::W_METHOD_GC_TYPE_ID;
// `W_SLICE_GC_TYPE_ID` lives in `pyre-object::sliceobject` alongside
// the `W_SliceObject` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::sliceobject::W_SLICE_GC_TYPE_ID;
// `W_SUPER_GC_TYPE_ID` lives in `pyre-object::descriptor` alongside
// the `W_Super` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::descriptor::W_SUPER_GC_TYPE_ID;
// `W_PROPERTY_GC_TYPE_ID` lives in `pyre-object::descriptor`, while
// `W_STATICMETHOD_GC_TYPE_ID` / `W_CLASSMETHOD_GC_TYPE_ID` live in
// `pyre-object::function` alongside their structs. Re-exported for the JIT
// registration site.
pub use pyre_object::descriptor::W_PROPERTY_GC_TYPE_ID;
pub use pyre_object::function::{W_CLASSMETHOD_GC_TYPE_ID, W_STATICMETHOD_GC_TYPE_ID};
// `W_UNION_GC_TYPE_ID` lives in `pyre-object::_pypy_generic_alias` alongside
// the `UnionType` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::_pypy_generic_alias::W_UNION_GC_TYPE_ID;
// `W_SEQ_ITER_GC_TYPE_ID` lives in `pyre-object::iterobject`
// alongside the `W_SeqIterObject` struct it describes. Re-exported for
// the JIT registration site.
pub use pyre_object::iterobject::W_SEQ_ITER_GC_TYPE_ID;
// `W_COUNT_GC_TYPE_ID` / `W_REPEAT_GC_TYPE_ID` live in
// `pyre-object::interp_itertools` alongside the `W_Count` /
// `W_Repeat` structs they describe. Re-exported for the JIT
// registration site.
pub use pyre_object::interp_itertools::{W_COUNT_GC_TYPE_ID, W_REPEAT_GC_TYPE_ID};
// `W_MEMBER_GC_TYPE_ID` lives in `pyre-object::typedef`
// alongside the `W_MemberDescr` struct it describes. Re-exported for
// the JIT registration site.
pub use pyre_object::typedef::W_MEMBER_GC_TYPE_ID;
// `W_BYTES_GC_TYPE_ID` lives in `pyre-object::bytesobject` alongside
// the `W_BytesObject` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::bytesobject::W_BYTES_GC_TYPE_ID;
// `W_BYTEARRAY_GC_TYPE_ID` lives in `pyre-object::bytearrayobject`
// alongside the `W_BytearrayObject` struct it describes. Re-exported
// for the JIT registration site.
pub use pyre_object::bytearrayobject::W_BYTEARRAY_GC_TYPE_ID;
// `W_DICT_GC_TYPE_ID` lives in `pyre-object::dictmultiobject` alongside
// the `W_DictObject` struct it describes. Re-exported for the JIT
// registration site.
pub use pyre_object::dictmultiobject::W_DICT_GC_TYPE_ID;
// `W_MODULE_DICT_GC_TYPE_ID` lives in `pyre-object::dictmultiobject`
// alongside the `W_ModuleDictObject` struct it describes (the PyPy
// `dictmultiobject.py W_ModuleDictObject` port).  Re-exported
// for the JIT registration site.
pub use pyre_object::dictmultiobject::W_MODULE_DICT_GC_TYPE_ID;
// `W_SET_GC_TYPE_ID` lives in `pyre-object::setobject` alongside the
// `W_SetObject` struct it describes (covers both `set` and
// `frozenset` PyTypes — same Rust struct). Re-exported for the JIT
// registration site.
pub use pyre_object::setobject::W_SET_GC_TYPE_ID;
// `W_BASE_EXCEPTION_GC_TYPE_ID` lives in `pyre-object::interp_exceptions`
// alongside the `W_BaseException` struct it describes. Re-exported
// for the JIT registration site.
pub use pyre_object::interp_exceptions::W_BASE_EXCEPTION_GC_TYPE_ID;
// `W_GENERATOR_GC_TYPE_ID` lives in `pyre-object::generator`
// alongside the `GeneratorIterator` struct it describes. Re-exported
// for the JIT registration site.
pub use pyre_object::generator::W_GENERATOR_GC_TYPE_ID;
// `W_TYPE_GC_TYPE_ID` lives in `pyre-object::typeobject` alongside
// the `W_TypeObject` struct it describes. Re-exported for the JIT
// registration site. (`TYPE_TYPE` is in `all_foreign_pytypes()` but
// the foreign-pytype loop's `sizeof(PyObject)` approximation would
// drastically under-count the W_TypeObject payload.)
pub use pyre_object::typeobject::W_TYPE_GC_TYPE_ID;
// `W_UNICODE_GC_TYPE_ID` / `W_LONG_GC_TYPE_ID` / `W_MODULE_GC_TYPE_ID`
// live alongside their structs in
// `pyre-object::{unicodeobject, longobject, module}`. Re-exported
// for the JIT registration site. `W_ObjectObject` is
// `W_OBJECT_OBJECT_GC_TYPE_ID`, a child of the rclass root, with
// vtable `INSTANCE_TYPE`.
pub use pyre_object::longobject::W_LONG_GC_TYPE_ID;
pub use pyre_object::module::W_MODULE_GC_TYPE_ID;
// `W_DICT_PROXY_GC_TYPE_ID` lives in `pyre-object::dictproxyobject`
// alongside the `W_DictProxyObject` struct it describes.  Re-exported
// for the JIT registration site so the typeid stays in the
// pyre-jit-trace exports table next to its sibling Module/PyFrame
// entries.
pub use pyre_object::dictproxyobject::W_DICT_PROXY_GC_TYPE_ID;
pub use pyre_object::unicodeobject::W_UNICODE_GC_TYPE_ID;
// `PYFRAME_GC_TYPE_ID` lives in `pyre-interpreter::pyframe` alongside
// the `PyFrame` struct it describes. Re-exported for the JIT
// registration site (`pyre-jit/src/eval.rs`).
// Registered ahead of any future
// `NewWithVtable(PyFrame)` in trace IR.
pub use pyre_interpreter::pyframe::PYFRAME_GC_TYPE_ID;
// Appended tail registrations for PyFrame-owned auxiliary objects. These live
// with their Rust layouts in pyre-interpreter and are re-exported here beside
// PYFRAME_GC_TYPE_ID for the runtime registration census.
pub use pyre_interpreter::pyframe::FRAME_DEBUG_DATA_GC_TYPE_ID;
// Stamped at the absolute tail of `build_gc`; the cell is not a compile-time
// const. `pypy/interpreter/executioncontext.py` `ExecutionContext`.
pub use pyre_interpreter::executioncontext::EXECUTION_CONTEXT_GC_TYPE_ID;

fn field_descr_from_group(group: &dyn FieldDescrGroup, index: usize) -> DescrRef {
    group
        .field_descrs()
        .get(index)
        .expect("field descriptor index out of bounds")
        .clone() as DescrRef
}

/// `descr.py get_field_descr(gccache, STRUCT, fieldname)` — the payload
/// vector is keyed by the bare `fieldname` half of `cache[STRUCT][fieldname]`.
/// Positional `field_descr_from_group` still exists for tables whose
/// `index_in_parent` *is* the contract; name lookup is what keeps an
/// accessor on the same field when a neighbouring spec is inserted or
/// dropped (`heaptracker.py all_fielddescrs` prepended `PyObject.w_class`
/// and dropped the trailing duplicate, which shifted every later index).
fn field_descr_from_group_named(group: &dyn FieldDescrGroup, field_key: &str) -> DescrRef {
    group
        .field_descrs()
        .iter()
        .find(|d| d.field_key() == field_key)
        .unwrap_or_else(|| panic!("field descriptor {field_key:?} missing from group"))
        .clone() as DescrRef
}

/// Build a SizeDescr group for a runtime PyObject layout and publish
/// it into `gc_cache._cache_size`. `descr.py get_size_descr` has one
/// `cache[STRUCT]` entry: the crate-stripped def-path is the STRUCT
/// key when supplied; the simple name is published only when it *is*
/// that key (`def_path` empty or equal to `simple_name`).
fn build_object_descr_group_with_def_path(
    obj_size: usize,
    type_id: u32,
    vtable: usize,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
    def_path: &str,
) -> PyreObjectDescrGroup {
    build_object_descr_group_with_extra_gc_edges(
        obj_size,
        type_id,
        vtable,
        fields,
        simple_name,
        def_path,
        &[],
        &[],
        "",
        false,
    )
}

/// `build_object_descr_group_with_def_path` for a struct the JIT never
/// allocates and whose pointer may not carry a `GcHeader`.  `headerless` is
/// what keeps `StructPtrInfo::make_guards` from certifying a runtime type id
/// off `ref - GcHeader::SIZE`; the `NEW` rewrite shape the flag also selects is
/// out of reach with no `NEW` to rewrite.
fn build_headerless_object_descr_group_with_def_path(
    obj_size: usize,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
    def_path: &str,
) -> PyreObjectDescrGroup {
    build_object_descr_group_with_extra_gc_edges(
        obj_size,
        0,
        0,
        fields,
        simple_name,
        def_path,
        &[],
        &[],
        "",
        true,
    )
}

/// `descr.py` `get_field_descr` display name: `STRUCT._name + '.' + fieldname`.
/// A key that already carries that prefix is the fieldname, so it is stored
/// as-is. The prefix test does not allocate a temporary string.
fn field_display_name(simple_name: &str, field_key: &str) -> String {
    let already_qualified = !simple_name.is_empty()
        && field_key.len() > simple_name.len()
        && field_key.as_bytes()[simple_name.len()] == b'.'
        && field_key.starts_with(simple_name);
    if simple_name.is_empty() || already_qualified {
        field_key.to_string()
    } else {
        let mut name = String::with_capacity(simple_name.len() + 1 + field_key.len());
        name.push_str(simple_name);
        name.push('.');
        name.push_str(field_key);
        name
    }
}

/// Same display name as [`field_display_name`]. A key that already carries
/// `STRUCT._name + '.' + fieldname` is borrowed; a missing prefix is owned
/// on the descr (`descr.py` `get_field_descr` stores that string).
fn borrowed_field_display_name(simple_name: &str, field_key: &'static str) -> Cow<'static, str> {
    let already_qualified = !simple_name.is_empty()
        && field_key.len() > simple_name.len()
        && field_key.as_bytes()[simple_name.len()] == b'.'
        && field_key.starts_with(simple_name);
    if simple_name.is_empty() || already_qualified {
        Cow::Borrowed(field_key)
    } else {
        let mut name = String::with_capacity(simple_name.len() + 1 + field_key.len());
        name.push_str(simple_name);
        name.push('.');
        name.push_str(field_key);
        Cow::Owned(name)
    }
}

#[cfg(test)]
mod field_display_name_tests {
    use super::field_display_name;

    #[test]
    fn a_qualified_key_is_the_published_name() {
        let _test_gil = crate::TestGilGuard::acquire();
        {
            // a_qualified_key_is_not_prefixed_again
            assert_eq!(
                field_display_name("PyFrame", "PyFrame.flags"),
                "PyFrame.flags"
            );
            assert_eq!(field_display_name("PyFrame", "flags"), "PyFrame.flags");
            assert_eq!(field_display_name("", "flags"), "flags");
            assert_eq!(
                field_display_name("Py", "PyFrame.flags"),
                "Py.PyFrame.flags"
            );
        }
        {
            // a_qualified_static_key_is_the_published_name
            let key: &'static str = "QualStaticOwner.slot";
            let group = super::build_object_descr_group_with_def_path(
                24,
                0x5155_A701,
                0x1000,
                &[(key, 16, 8, majit_ir::value::Type::Int, true, false, false)],
                "QualStaticOwner",
                "pyre_jit_trace::descr::QualStaticOwner",
            );
            let field = &group.field_descrs[0];
            assert!(std::ptr::eq(
                majit_ir::descr::FieldDescr::field_name(field.as_ref()),
                key
            ));
            assert_eq!(majit_ir::descr::FieldDescr::field_key(field.as_ref()), key);
        }
    }
}

fn build_object_descr_group_with_field_indices(
    obj_size: usize,
    type_id: u32,
    vtable: usize,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
    def_path: &str,
    field_indices: &[u32],
) -> PyreObjectDescrGroup {
    build_object_descr_group_with_extra_gc_edges(
        obj_size,
        type_id,
        vtable,
        fields,
        simple_name,
        def_path,
        &[],
        field_indices,
        "",
        false,
    )
}

/// `build_object_descr_group_with_def_path` plus GC edges that the
/// positional `fields` census does not name. Headered groups prepend the
/// inherited `PyObject.w_class` leaf (`heaptracker.py all_fielddescrs`
/// recursion, keyed `(PyObject, w_class)`) at `all_fielddescrs[0]`.
/// `extra_gc_edges` (`vable_token`) join that same Arc in `gc_fielddescrs`
/// so `rewrite.py clear_gc_fields` still zeroes the slot; they stay
/// gc-only. `field_descr_from_group` indexes the payload vector, which
/// does not include the nested leaf.
fn build_object_descr_group_with_extra_gc_edges(
    obj_size: usize,
    type_id: u32,
    vtable: usize,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
    def_path: &str,
    extra_gc_edges: &[Arc<dyn FieldDescr>],
    field_indices: &[u32],
    cache_key_name: &str,
    headerless: bool,
) -> PyreObjectDescrGroup {
    build_object_descr_group_inlining_parent(
        obj_size,
        type_id,
        vtable,
        fields,
        simple_name,
        def_path,
        extra_gc_edges,
        field_indices,
        cache_key_name,
        headerless,
        &[],
    )
}

/// Number of leading shipped rows that are the inherited `PyObject`
/// header leaf. `heaptracker.py all_fielddescrs` lists that leaf as
/// `get_field_descr(gccache, PARENT, name)`, the parent STRUCT's own
/// FieldDescr, so the group lists `shared_pyobject_w_class_descr_in`
/// in its place. `None` when a headered record does not open with it.
fn shipped_header_rows(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    headerless: bool,
) -> Option<usize> {
    if headerless {
        return Some(0);
    }
    let row = spec.all_fielddescrs.first()?;
    (row.offset == pyre_object::pyobject::W_CLASS_OFFSET
        && row.field_type == Type::Ref
        && row.field_size == WORD
        && row.index_in_parent == 0)
        .then_some(1)
}

/// Rows of `spec` for the declared `payload`, in declared order, when
/// every declared field names a key-0 shipped row of the same geometry
/// and purity. A parent-owned row (`declaring_struct_key != 0`) is the
/// parent STRUCT's FieldDescr (`descr.py get_field_descr`) and is never
/// matched by offset or name. `None` keeps the declaration as the
/// STRUCT's producer.
fn shipped_rows_for_declaration(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    obj_size: usize,
    payload: &[(&'static str, usize, usize, Type, bool, bool, bool)],
) -> Option<Vec<usize>> {
    if spec.size != obj_size {
        return None;
    }
    let mut rows = Vec::with_capacity(payload.len());
    for &(field_key, offset, field_size, field_type, signed, immutable, quasi) in payload {
        let j = spec.all_fielddescrs.iter().position(|row| {
            row.declaring_struct_key == 0
                && (packed_field_intern_key(row) == field_key || row.field_key() == field_key)
        })?;
        if rows.contains(&j) {
            return None;
        }
        let row = &spec.all_fielddescrs[j];
        if row.offset != offset
            || row.field_size != field_size
            || row.field_type != field_type
            || row.field_flag != runtime_array_flag(field_type, signed)
            || row.is_immutable != immutable
            || row.is_quasi_immutable != quasi
        {
            return None;
        }
        rows.push(j);
    }
    Some(rows)
}

fn field_owner_cache_key(fd: &majit_ir::descr::SimpleFieldDescr) -> u64 {
    fd.get_parent_descr()
        .and_then(|parent| parent.as_size_descr())
        .map(|size| size.cache_key())
        .unwrap_or(0)
}

/// Packed parent-owned slots in walker order (`heaptracker.py
/// all_fielddescrs`). A non-first nested STRUCT can sit between
/// first-chain leaves, so this is not a prefix of the record.
fn packed_parent_row_indices(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    header_rows: usize,
) -> Vec<usize> {
    spec.all_fielddescrs
        .iter()
        .enumerate()
        .filter(|(j, row)| *j >= header_rows && row.declaring_struct_key != 0)
        .map(|(j, _)| j)
        .collect()
}

fn intern_packed_parent_arcs(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    parent_idxs: &[usize],
) -> Vec<Arc<majit_ir::descr::SimpleFieldDescr>> {
    let mut gc = majit_ir::descr::gc_cache().lock();
    parent_idxs
        .iter()
        .map(|&j| intern_packed_row_declaring(&mut gc, spec, &spec.all_fielddescrs[j]))
        .collect()
}

fn intern_packed_listed_after_header(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    header_rows: usize,
) -> Vec<Arc<majit_ir::descr::SimpleFieldDescr>> {
    let mut gc = majit_ir::descr::gc_cache().lock();
    spec.all_fielddescrs[header_rows..]
        .iter()
        .map(|row| intern_packed_row_declaring(&mut gc, spec, row))
        .collect()
}

/// Explicit `inlined_parent` versus packed parent-owned Arcs, in packed
/// record order: Arc identity, cache key, field key, geometry, purity.
fn inlined_parent_agrees_with_packed(
    explicit: &[Arc<majit_ir::descr::SimpleFieldDescr>],
    packed_arcs: &[Arc<majit_ir::descr::SimpleFieldDescr>],
) -> bool {
    if explicit.len() != packed_arcs.len() {
        return false;
    }
    explicit.iter().zip(packed_arcs).all(|(exp, packed)| {
        std::sync::Arc::ptr_eq(exp, packed)
            && field_owner_cache_key(exp) == field_owner_cache_key(packed)
            && exp.field_key() == packed.field_key()
            && exp.offset() == packed.offset()
            && exp.field_size() == packed.field_size()
            && exp.field_type() == packed.field_type()
            && exp.field_flag() == packed.field_flag()
            && exp.is_immutable() == packed.is_immutable()
            && exp.is_quasi_immutable() == packed.is_quasi_immutable()
    })
}

/// `make_simple_descr_group_keyed_with_headerless` whose list is the
/// shipped STRUCT record when it agrees with `declared`.
fn make_declared_simple_group(
    index: u32,
    size: usize,
    type_id: u32,
    cache_key: u64,
    vtable: usize,
    is_gc_managed: bool,
    headerless: bool,
    is_immutable: bool,
    declared: &[majit_ir::descr::SimpleFieldDescrSpec],
    extra_gc_fielddescrs: &[Arc<dyn FieldDescr>],
) -> majit_ir::descr::SimpleDescrGroup {
    make_declared_simple_group_if(
        |spec| spec.is_gc_managed == is_gc_managed && spec.headerless == headerless,
        index,
        size,
        type_id,
        cache_key,
        vtable,
        is_gc_managed,
        headerless,
        is_immutable,
        declared,
        extra_gc_fielddescrs,
    )
}

/// [`make_declared_simple_group`] with the storage half of the agreement
/// spelled by the caller; the size and every declared row must agree always.
fn make_declared_simple_group_if(
    storage_agrees: impl FnOnce(&majit_jitcode::jitcode::BhSizeSpec) -> bool,
    index: u32,
    size: usize,
    type_id: u32,
    cache_key: u64,
    vtable: usize,
    is_gc_managed: bool,
    headerless: bool,
    is_immutable: bool,
    declared: &[majit_ir::descr::SimpleFieldDescrSpec],
    extra_gc_fielddescrs: &[Arc<dyn FieldDescr>],
) -> majit_ir::descr::SimpleDescrGroup {
    let agreed = majit_ir::descr::struct_layout_absent(cache_key)
        .then(|| crate::jitcode_runtime::packed_parent_layout_for(cache_key))
        .flatten()
        .and_then(|spec| {
            if spec.size != size || !storage_agrees(&spec) {
                return None;
            }
            let mut rows = Vec::with_capacity(declared.len());
            for decl in declared {
                let j = spec.all_fielddescrs.iter().position(|row| {
                    packed_field_intern_key(row) == decl.field_key
                        || row.field_key() == decl.field_key
                })?;
                if rows.contains(&j) {
                    return None;
                }
                let row = &spec.all_fielddescrs[j];
                if row.offset != decl.offset
                    || row.field_size != decl.field_size
                    || row.field_type != decl.field_type
                    || row.field_flag != decl.flag
                    || row.is_immutable != decl.is_immutable
                    || row.is_quasi_immutable != decl.is_quasi_immutable
                {
                    return None;
                }
                rows.push(j);
            }
            Some((spec, rows))
        });
    if let Some((spec, rows)) = agreed {
        // `get_size_descr_listed` prepends an extra `w_class` edge and
        // numbers the specs after it. The packed list already opens with
        // that leaf (`heaptracker.py all_fielddescrs`), so drop it the
        // way `build_object_descr_group_inlining_parent` uses `header_rows`.
        let drop_header = !headerless && extra_gc_fielddescrs.iter().any(|fd| fd.is_w_class());
        let header_rows = if drop_header {
            shipped_header_rows(&spec, headerless)
        } else {
            Some(0)
        };
        if let Some(header_rows) = header_rows
            && rows.iter().all(|&j| j >= header_rows)
        {
            let parent_idxs = packed_parent_row_indices(&spec, header_rows);
            if !parent_idxs.is_empty()
                && declared
                    .iter()
                    .all(|d| !d.virtualizable && !d.load_is_acquire && !d.store_is_release)
            {
                // Packed arm of `build_object_descr_group_inlining_parent`:
                // `heaptracker.py all_fielddescrs` returns the parent's
                // FieldDescr objects for an inlined STRUCT.
                let listed = intern_packed_listed_after_header(&spec, header_rows);
                let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
                    index,
                    size,
                    type_id,
                    cache_key,
                    vtable,
                    is_gc_managed,
                    headerless,
                    is_immutable,
                    &[],
                    extra_gc_fielddescrs,
                    &listed,
                );
                let own: Vec<Arc<majit_ir::descr::SimpleFieldDescr>> = spec.all_fielddescrs
                    [header_rows..]
                    .iter()
                    .zip(listed.iter())
                    .filter(|(row, _)| row.declaring_struct_key == 0)
                    .map(|(_, fd)| fd.clone())
                    .collect();
                bind_own_fields_to_size(&group.size_descr, &own);
                for (d, &j) in rows.iter().enumerate() {
                    if spec.all_fielddescrs[j].declaring_struct_key != 0 {
                        continue;
                    }
                    let fd = &listed[j - header_rows];
                    fd.set_index(declared[d].index);
                    fd.declare_class_word(declared[d].is_class_word.unwrap_or(false));
                }
                return majit_ir::descr::SimpleDescrGroup {
                    size_descr: group.size_descr,
                    field_descrs: rows
                        .iter()
                        .map(|&j| listed[j - header_rows].clone())
                        .collect(),
                };
            }
            let mut specs: Vec<majit_ir::descr::SimpleFieldDescrSpec> = spec
                .all_fielddescrs
                .iter()
                .map(simple_field_spec_from_bh)
                .collect();
            for (d, &j) in rows.iter().enumerate() {
                specs[j].index = declared[d].index;
                specs[j].is_class_word = declared[d].is_class_word;
                specs[j].virtualizable = declared[d].virtualizable;
                specs[j].load_is_acquire = declared[d].load_is_acquire;
                specs[j].store_is_release = declared[d].store_is_release;
            }
            if header_rows > 0 {
                specs.drain(..header_rows);
                for (i, spec) in specs.iter_mut().enumerate() {
                    spec.index_in_parent = i;
                }
            }
            let rows: Vec<usize> = rows.iter().map(|&j| j - header_rows).collect();
            let group = majit_ir::descr::make_simple_descr_group_keyed_with_headerless(
                index,
                size,
                type_id,
                cache_key,
                vtable,
                is_gc_managed,
                headerless,
                is_immutable,
                &specs,
                extra_gc_fielddescrs,
            );
            return majit_ir::descr::SimpleDescrGroup {
                size_descr: group.size_descr,
                field_descrs: rows
                    .iter()
                    .map(|&j| group.field_descrs[j].clone())
                    .collect(),
            };
        }
    }
    majit_ir::descr::make_simple_descr_group_keyed_with_headerless(
        index,
        size,
        type_id,
        cache_key,
        vtable,
        is_gc_managed,
        headerless,
        is_immutable,
        declared,
        extra_gc_fielddescrs,
    )
}

/// [`build_object_descr_group_with_extra_gc_edges`] for a struct whose first
/// field is another object struct (`base: W_BaseException`).
///
/// `heaptracker.py all_fielddescrs` recurses into the inlined STRUCT with
/// `get_field_descr(gccache, INNER, name)`: an inherited field is the parent
/// STRUCT's FieldDescr object at the parent's index. `inlined_parent` holds
/// those rows; `fields` names only what this struct adds.
fn build_object_descr_group_inlining_parent(
    obj_size: usize,
    type_id: u32,
    vtable: usize,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
    def_path: &str,
    extra_gc_edges: &[Arc<dyn FieldDescr>],
    field_indices: &[u32],
    cache_key_name: &str,
    headerless: bool,
    inlined_parent: &[Arc<majit_ir::descr::SimpleFieldDescr>],
) -> PyreObjectDescrGroup {
    // `cache_key_name` names the `gc_cache._cache_size` STRUCT identity for a
    // group that publishes under neither name registry.  Zero is the
    // no-STRUCT-identity sentinel, not a key: a group keyed there collapses
    // onto whichever no-name group is inserted first, and `resolve_gc_tid`
    // then hands that group's `type_id` to every header write whose descr
    // carries no key — stamping one STRUCT's tid on another STRUCT's block.
    let spelling = if !cache_key_name.is_empty() {
        cache_key_name
    } else if !def_path.is_empty() {
        def_path
    } else {
        simple_name
    };
    let (_, cache_key) = majit_ir::descr::struct_key_from_owner_or_name(spelling, "");
    let payload: Vec<_> = fields
        .iter()
        .copied()
        .filter(|&(_, offset, ..)| headerless || offset != pyre_object::pyobject::W_CLASS_OFFSET)
        .collect();
    if majit_ir::descr::struct_layout_absent(cache_key)
        && let Some(spec) = crate::jitcode_runtime::packed_parent_layout_for(cache_key)
        && let Some(rows) = shipped_rows_for_declaration(&spec, obj_size, &payload)
        && let Some(header_rows) = shipped_header_rows(&spec, headerless)
        && rows.iter().all(|&j| j >= header_rows)
    {
        // Three-part comparison in packed walker order (`heaptracker.py
        // all_fielddescrs`): leading class word, parent-owned rows
        // (`declaring_struct_key != 0`), key-0 own rows. Parent-owned
        // leaves interleave with non-first nested STRUCTs, so they are
        // not a prefix. Explicit `inlined_parent` is the fallback when
        // no packed record exists and, when both exist, the assertion
        // oracle (Arc identity, cache key, field key, geometry, purity,
        // order). A mismatch declines this arm rather than loosening.
        let parent_idxs = packed_parent_row_indices(&spec, header_rows);
        let packed_parent = intern_packed_parent_arcs(&spec, &parent_idxs);
        if inlined_parent.is_empty()
            || inlined_parent_agrees_with_packed(inlined_parent, &packed_parent)
        {
            let listed = intern_packed_listed_after_header(&spec, header_rows);
            let mut gc_edges: Vec<Arc<dyn FieldDescr>> = Vec::new();
            if header_rows != 0 {
                gc_edges.push(inherited_w_class_gc_edge());
            }
            gc_edges.extend(extra_gc_edges.iter().cloned());
            // Owned-spec arm passes `false`; stage-0 census did not print
            // `BhSizeSpec.is_immutable`, and no flipped STRUCT was named as
            // an immutable SizeDescr. Pass `false` as today.
            let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
                SIZE_DESCR_TAG | (obj_size as u32 & 0x0FFF_FFFF),
                obj_size,
                type_id,
                cache_key,
                vtable,
                true,
                headerless,
                false,
                &[],
                &gc_edges,
                &listed,
            );
            let own: Vec<Arc<majit_ir::descr::SimpleFieldDescr>> = spec.all_fielddescrs
                [header_rows..]
                .iter()
                .zip(listed.iter())
                .filter(|(row, _)| row.declaring_struct_key == 0)
                .map(|(_, fd)| fd.clone())
                .collect();
            bind_own_fields_to_size(&group.size_descr, &own);
            for (d, &j) in rows.iter().enumerate() {
                let fd = &listed[j - header_rows];
                fd.set_index(field_indices.get(d).copied().unwrap_or(u32::MAX));
                fd.declare_class_word(false);
            }
            let field_descrs = rows
                .iter()
                .map(|&j| listed[j - header_rows].clone())
                .collect();
            let size_descr = group.size_descr;
            if !simple_name.is_empty() && (def_path.is_empty() || def_path == simple_name) {
                let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(simple_name));
                majit_ir::descr_registry::register_keyed_size(
                    key,
                    size_descr.clone() as majit_ir::DescrRef,
                );
            }
            if !def_path.is_empty() && def_path != simple_name {
                let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(def_path));
                majit_ir::descr_registry::register_keyed_size(
                    key,
                    size_descr.clone() as majit_ir::DescrRef,
                );
            }
            return PyreObjectDescrGroup {
                size_descr,
                field_descrs,
            };
        }
    }
    // descr.py `get_field_descr` fills `cache[STRUCT][fieldname]` when the
    // name is requested. An absent STRUCT publishes the static field key
    // directly; the owned-spec path below is the second publication.
    if majit_ir::descr::struct_layout_absent(cache_key) {
        // Same drop as the owned-spec path below: the inherited header
        // leaf is prepended from `(PyObject, w_class)`, not minted under
        // this STRUCT (`heaptracker.all_fielddescrs`).
        let borrowed: Vec<majit_ir::descr::BorrowedField> = payload
            .iter()
            .enumerate()
            .map(
                |(
                    index_in_parent,
                    &(
                        field_key,
                        offset,
                        field_size,
                        field_type,
                        signed,
                        immutable,
                        quasi_immutable,
                    ),
                )| {
                    majit_ir::descr::BorrowedField {
                        index: field_indices
                            .get(index_in_parent)
                            .copied()
                            .unwrap_or(u32::MAX),
                        name: borrowed_field_display_name(simple_name, field_key),
                        field_key,
                        offset,
                        field_size,
                        field_type,
                        flag: runtime_array_flag(field_type, signed),
                        is_immutable: immutable,
                        is_quasi_immutable: quasi_immutable,
                        index_in_parent,
                        is_class_word: Some(offset == pyre_object::pyobject::W_CLASS_OFFSET),
                        load_is_acquire: false,
                        store_is_release: false,
                    }
                },
            )
            .collect();
        let mut gc_edges: Vec<Arc<dyn majit_ir::descr::FieldDescr>> = Vec::new();
        if !headerless {
            gc_edges.push(inherited_w_class_gc_edge());
        }
        gc_edges.extend(extra_gc_edges.iter().cloned());
        let group = majit_ir::descr::publish_borrowed_struct_layout_with_inlined_parent(
            SIZE_DESCR_TAG | (obj_size as u32 & 0x0FFF_FFFF),
            obj_size,
            type_id,
            cache_key,
            vtable,
            true,
            headerless,
            &gc_edges,
            borrowed,
            inlined_parent,
        );
        let field_descrs = group.field_descrs;
        let size_descr = group.size_descr;
        if !simple_name.is_empty() && (def_path.is_empty() || def_path == simple_name) {
            let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(simple_name));
            majit_ir::descr_registry::register_keyed_size(
                key,
                size_descr.clone() as majit_ir::DescrRef,
            );
        }
        if !def_path.is_empty() && def_path != simple_name {
            let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(def_path));
            majit_ir::descr_registry::register_keyed_size(
                key,
                size_descr.clone() as majit_ir::DescrRef,
            );
        }
        return PyreObjectDescrGroup {
            size_descr,
            field_descrs,
        };
    }
    // The inherited header leaf is prepended from `(PyObject, w_class)`,
    // not minted under this STRUCT. Drop a spec that names those bytes so
    // the outer list contains one descr object for the nested field.
    let specs: Vec<majit_ir::descr::SimpleFieldDescrSpec> = payload
        .iter()
        .enumerate()
        .map(
            |(
                index_in_parent,
                &(field_key, offset, field_size, field_type, signed, immutable, quasi_immutable),
            )| majit_ir::descr::SimpleFieldDescrSpec {
                index: field_indices
                    .get(index_in_parent)
                    .copied()
                    .unwrap_or(u32::MAX),
                field_key: field_key.to_string(),
                // `descr.py` `get_field_descr` stores one FieldDescr per
                // `(STRUCT, fieldname)`. The display name is
                // `STRUCT._name + '.' + fieldname`. A key that already
                // begins with that prefix is the fieldname (`PyFrame.flags`
                // versus `PyFrame.PyFrame.flags`).
                name: field_display_name(simple_name, field_key),
                offset,
                field_size,
                field_type,
                is_immutable: immutable,
                is_quasi_immutable: quasi_immutable,
                flag: runtime_array_flag(field_type, signed),
                virtualizable: false,
                // pyre's layout invariant, not a name rule: the inherited
                // `PyObject` header sits at `W_CLASS_OFFSET` in every object
                // group. A name rule cannot express this — `Method` has a
                // *payload* field called `w_class` (the class the bound
                // function was found on) whose qualified name
                // `"Method.w_class"` matches the header spelling exactly, and
                // it sits ahead of the real header in the field list.
                is_class_word: Some(offset == pyre_object::pyobject::W_CLASS_OFFSET),
                index_in_parent,
                load_is_acquire: false,
                store_is_release: false,
            },
        )
        .collect();
    debug_assert!(
        specs
            .iter()
            .all(|s| s.field_type != Type::Ref || s.field_size == WORD),
        "a Ref field is one pointer; size it WORD, not a literal"
    );
    let mut gc_edges: Vec<Arc<dyn FieldDescr>> = Vec::new();
    if !headerless {
        gc_edges.push(inherited_w_class_gc_edge());
    }
    gc_edges.extend(extra_gc_edges.iter().cloned());
    let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
        SIZE_DESCR_TAG | (obj_size as u32 & 0x0FFF_FFFF),
        obj_size,
        type_id,
        cache_key,
        vtable,
        true,
        headerless,
        false,
        &specs,
        &gc_edges,
        inlined_parent,
    );
    let field_descrs = group.field_descrs;
    let size_descr = group.size_descr;
    // The class word is the positional prefix. Any other extra edge stays
    // a gc-only pointer.
    // `descr.py get_size_descr` has one `cache[STRUCT]` entry. Publish
    // under the simple name only when that name *is* the STRUCT key
    // (no def-path, or the two spell the same); otherwise the
    // crate-stripped def-path is the key and the leaf name is not a
    // second SizeDescr.
    if !simple_name.is_empty() && (def_path.is_empty() || def_path == simple_name) {
        let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(simple_name));
        majit_ir::descr_registry::register_keyed_size(
            key,
            size_descr.clone() as majit_ir::DescrRef,
        );
    }
    if !def_path.is_empty() && def_path != simple_name {
        let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(def_path));
        majit_ir::descr_registry::register_keyed_size(
            key,
            size_descr.clone() as majit_ir::DescrRef,
        );
    }
    PyreObjectDescrGroup {
        size_descr,
        field_descrs,
    }
}

/// Build + publish a SizeDescr group for a **bare** low-level `GcStruct` — a
/// headered, movable GC object that is NOT a `PyObject` (no `ob_header` /
/// `w_class`), unlike [`build_object_descr_group_with_def_path`]. Used by
/// `New{owner}` for synthetic rtyper structs such as the rbuilder
/// `StringBuilder`. No `W_CLASS` GC edge is added and no field is flagged the
/// class word; `is_gc_managed = true` + `headerless = false` keep it forwardable
/// under a tid the caller assigned. Any `Type::Ref` field enters `gc_fielddescrs`
/// (via `with_all_fielddescrs`' `is_pointer_field` filter) as a traced edge; a
/// pure-scalar struct therefore yields an empty `gc_fielddescrs` (a GC leaf).
/// Published under `LLType::Struct(path_hash(simple_name))` so the analyzer's
/// `New{simple_name}` resolves it.
fn build_bare_gcstruct_descr_group(
    obj_size: usize,
    type_id: u32,
    fields: &[(&'static str, usize, usize, Type, bool, bool, bool)],
    simple_name: &str,
) -> PyreObjectDescrGroup {
    let (_, cache_key) = majit_ir::descr::struct_key_from_owner_or_name(simple_name, "");
    let specs: Vec<majit_ir::descr::SimpleFieldDescrSpec> = fields
        .iter()
        .enumerate()
        .map(
            |(
                index_in_parent,
                &(field_key, offset, field_size, field_type, signed, immutable, quasi_immutable),
            )| majit_ir::descr::SimpleFieldDescrSpec {
                index: u32::MAX,
                field_key: field_key.to_string(),
                name: field_display_name(simple_name, field_key),
                offset,
                field_size,
                field_type,
                is_immutable: immutable,
                is_quasi_immutable: quasi_immutable,
                flag: runtime_array_flag(field_type, signed),
                virtualizable: false,
                // A bare GcStruct has no class word.
                is_class_word: Some(false),
                index_in_parent,
                load_is_acquire: false,
                store_is_release: false,
            },
        )
        .collect();
    debug_assert!(
        specs
            .iter()
            .all(|s| s.field_type != Type::Ref || s.field_size == WORD),
        "a Ref field is one pointer; size it WORD, not a literal"
    );
    let group = majit_ir::descr::make_simple_descr_group_keyed_with_headerless(
        SIZE_DESCR_TAG | (obj_size as u32 & 0x0FFF_FFFF),
        obj_size,
        type_id,
        cache_key,
        0,     // vtable: a bare GcStruct is not an object
        true,  // is_gc_managed: headered + forwardable
        false, // headerless: carries a GcHeader tid word
        false,
        &specs,
        // No edge beyond the positional fields: `with_all_fielddescrs` already
        // puts every `Type::Ref` spec (e.g. `extra_pieces`) into gc_fielddescrs.
        &[],
    );
    let field_descrs = group.field_descrs;
    let size_descr = group.size_descr;
    if !simple_name.is_empty() {
        let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(simple_name));
        majit_ir::descr_registry::register_keyed_size(
            key,
            size_descr.clone() as majit_ir::DescrRef,
        );
    }
    PyreObjectDescrGroup {
        size_descr,
        field_descrs,
    }
}

/// Upstream `rpython/rtyper/lltypesystem/rbuilder.py` STRINGBUILDER:
///   `GcStruct("stringbuilder", ("current_buf", STRPTR), ("current_pos", Signed),
///     ("current_end", Signed), ("total_size", Signed), ("extra_pieces", STRINGPIECEPTR))`
/// A bare GcStruct (not a PyObject). Both `current_buf: Ptr(STR)` and
/// `extra_pieces: Ptr(STRINGPIECE)` are ordinary traced references, matching the
/// upstream lltype fields. The `Ref` flags put both into `gc_fielddescrs`; the
/// runtime tid carries the same offsets. The
/// body size and field offsets are the `pyre_object::rbuilder` constants that
/// `pyre-jit::eval` pins to `StringBuilderBox` with `offset_of!` const asserts.
static STRINGBUILDER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::rbuilder as rb;
    build_bare_gcstruct_descr_group(
        rb::STRINGBUILDER_SIZE,
        rb::stringbuilder_gc_type_id(),
        &[
            (
                "current_buf",
                rb::STRINGBUILDER_CURRENT_BUF_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "current_pos",
                rb::STRINGBUILDER_CURRENT_POS_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "current_end",
                rb::STRINGBUILDER_CURRENT_END_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "total_size",
                rb::STRINGBUILDER_TOTAL_SIZE_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "extra_pieces",
                rb::STRINGBUILDER_EXTRA_PIECES_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "stringbuilder",
    )
});

/// Force + return the `StringBuilder` bare-GcStruct size descriptor, keyed at
/// `path_hash("stringbuilder")` so `New{"stringbuilder"}` resolves it. Forced by
/// `pyre-jit::eval build_gc` right after the box tid is published, so it lands in
/// gc_cache RESOLVED before the unresolved-struct walker.
pub fn stringbuilder_size_descr() -> DescrRef {
    STRINGBUILDER_DESCR_GROUP.size_descr.clone()
}

/// Upstream `rpython/rtyper/lltypesystem/rbuilder.py` STRINGPIECE:
///   `GcStruct("stringpiece", ("buf", STRPTR), ("prev_piece", Ptr(STRINGPIECE)))`
/// A bare GcStruct chain node the builder's grow path allocates
/// (`malloc(STRINGPIECE)` = `New{"stringpiece"}`) when `current_buf` fills.
/// `buf: Ptr(STR)` and `prev_piece: Ptr(STRINGPIECE)` are both traced references
/// (`gc_fielddescrs = [0, 8]`, mirrored by the runtime tid). 16-byte body.
static STRINGPIECE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::rbuilder as rb;
    build_bare_gcstruct_descr_group(
        rb::STRINGPIECE_SIZE,
        rb::stringpiece_gc_type_id(),
        &[
            (
                "buf",
                rb::STRINGPIECE_BUF_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "prev_piece",
                rb::STRINGPIECE_PREV_PIECE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "stringpiece",
    )
});

/// Force + return the `StringPiece` bare-GcStruct size descriptor, keyed at
/// `path_hash("stringpiece")` so `New{"stringpiece"}` (the grow path's
/// `malloc(STRINGPIECE)`) resolves it. Forced by `pyre-jit::eval build_gc` right
/// after the node tid is published, before the unresolved-struct walker.
pub fn stringpiece_size_descr() -> DescrRef {
    STRINGPIECE_DESCR_GROUP.size_descr.clone()
}

/// `rlist.py` `ListRepr` LIST header: the two lists of
/// `KwargsDictStrategy`. Exception `args_w` is a fixed `GcArray`.
static RLIST_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::rlist;
    build_bare_gcstruct_descr_group(
        rlist::RLIST_SIZE,
        rlist::RLIST_GC_TYPE_ID_CELL.get(),
        &[
            (
                "length",
                rlist::RLIST_LENGTH_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "items",
                rlist::RLIST_ITEMS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "rlist::RList",
    )
});

pub fn rlist_size_descr() -> DescrRef {
    RLIST_DESCR_GROUP.size_descr.clone()
}

pub fn rlist_length_descr() -> DescrRef {
    field_descr_from_group(&RLIST_DESCR_GROUP, 0)
}

pub fn rlist_items_descr() -> DescrRef {
    field_descr_from_group(&RLIST_DESCR_GROUP, 1)
}

static W_INT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_IntObject>(),
        W_INT_GC_TYPE_ID,
        &INT_TYPE as *const _ as usize,
        &[("intval", INT_INTVAL_OFFSET, 8, Type::Int, true, true, false)],
        "W_IntObject",
        "intobject::W_IntObject",
    )
});

static W_FLOAT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_FloatObject>(),
        W_FLOAT_GC_TYPE_ID,
        &FLOAT_TYPE as *const _ as usize,
        &[(
            "floatval",
            FLOAT_FLOATVAL_OFFSET,
            8,
            Type::Float,
            false,
            true,
            false,
        )],
        "W_FloatObject",
        "floatobject::W_FloatObject",
    )
});

static W_COMPLEX_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_ComplexObject>(),
        W_COMPLEX_GC_TYPE_ID,
        &COMPLEX_TYPE as *const _ as usize,
        &[
            (
                "real",
                COMPLEX_REAL_OFFSET,
                8,
                Type::Float,
                false,
                true,
                false,
            ),
            (
                "imag",
                COMPLEX_IMAG_OFFSET,
                8,
                Type::Float,
                false,
                true,
                false,
            ),
        ],
        "W_ComplexObject",
        "complexobject::W_ComplexObject",
    )
});

static W_LONG_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::longobject::W_LongObject>(),
        pyre_object::longobject::W_LONG_GC_TYPE_ID,
        &pyre_object::pyobject::LONG_TYPE as *const _ as usize,
        &[(
            "value",
            pyre_object::longobject::LONG_VALUE_OFFSET,
            WORD,
            // The `value` slot is a gc-pointer to the BigInt payload, so it
            // enters `gc_fielddescrs` (the boxing SetfieldGc emits the write
            // barrier). Immutable: a long's payload is set once at creation.
            Type::Ref,
            false,
            true,
            false,
        )],
        "W_LongObject",
        "longobject::W_LongObject",
    )
});

static W_BOOL_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::boolobject::W_BoolObject>(),
        W_BOOL_GC_TYPE_ID,
        &pyre_object::pyobject::BOOL_TYPE as *const _ as usize,
        &[(
            "intval",
            BOOL_INTVAL_OFFSET,
            8,
            Type::Int,
            true,
            true,
            false,
        )],
        "W_BoolObject",
        "boolobject::W_BoolObject",
    )
});

// RPython `descr.py get_field_descr` returns a FieldDescr owned by
// the cached parent SizeDescr.  Keep the Unicode fields in the same
// object-descriptor group as every other runtime PyObject layout: in
// particular, `str_len_descr()` must not mint a detached FieldDescr whose
// weak `parent_descr` immediately upgrades to `None`.  The optimizer's
// `protect_speculative_field` asks that parent for the expected type before a
// pure length read, exactly as `llmodel.py:protect_speculative_field` does.
static W_UNICODE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        pyre_object::unicodeobject::W_UNICODE_OBJECT_SIZE,
        W_UNICODE_GC_TYPE_ID,
        &pyre_object::pyobject::STR_TYPE as *const _ as usize,
        &[
            (
                "value",
                pyre_object::unicodeobject::UNICODE_VALUE_OFFSET,
                std::mem::size_of::<*mut pyre_object::unicodeobject::UnicodeValueStorage>(),
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "byte_len",
                pyre_object::unicodeobject::UNICODE_BYTE_LEN_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                true,
                false,
            ),
            (
                "len",
                pyre_object::unicodeobject::UNICODE_LEN_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                true,
                false,
            ),
            (
                "index_storage",
                pyre_object::unicodeobject::UNICODE_INDEX_STORAGE_OFFSET,
                std::mem::size_of::<*mut pyre_object::rutf8::Utf8IndexStorage>(),
                // `_index_storage` is `rutf8.null_storage()` / a
                // `UTF8_INDEX_STORAGE` GcArray pointer (`unicodeobject.py`
                // `_get_index_storage`, `rutf8.py`). `get_type_flag` of a
                // GC Ptr is FLAG_POINTER; `getkind` is `'ref'`;
                // `rewrite_op_getfield` emits `getfield_gc_r`. The slot
                // holds `gc_alloc_storage_box` storage, not an inlined
                // `rust_vec_lltype` header.
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "hash",
                std::mem::offset_of!(pyre_object::unicodeobject::W_UnicodeObject, hash),
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_UnicodeObject",
        "unicodeobject::W_UnicodeObject",
    )
});

/// `W_BytesObject`, laid out the same way as [`W_UNICODE_DESCR_GROUP`]: a
/// pointer to the heap byte buffer plus a precomputed length.  `data` is
/// `_value` (`bytesobject.py W_BytesObject._immutable_fields_`). `len` is
/// `len(_value)` (`strlen(self._value)`), written only at construction, so
/// it is an immutable derived value of that listed field.
///
/// The group exists so `bytes_len_descr()` mints its FieldDescr with a live
/// `parent_descr`, which `protect_speculative_field` asks for the expected
/// type before a pure length read.
static W_BYTES_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        pyre_object::bytesobject::W_BYTES_OBJECT_SIZE,
        W_BYTES_GC_TYPE_ID,
        &pyre_object::bytesobject::BYTES_TYPE as *const _ as usize,
        &[
            (
                "data",
                pyre_object::bytesobject::BYTES_DATA_OFFSET,
                std::mem::size_of::<*const pyre_object::bytesobject::BytesBlock>(),
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "len",
                pyre_object::bytesobject::BYTES_LEN_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                true,
                false,
            ),
            (
                "ctypes_keepalive_refs",
                pyre_object::bytesobject::BYTES_CTYPES_KEEPALIVE_REFS_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_BytesObject",
        "bytesobject::W_BytesObject",
    )
});

/// `W_BytearrayObject`, the mutable sibling of [`W_BYTES_DESCR_GROUP`].
///
/// `length` is the field `bytearrayobject.py`'s `_len` reaches through
/// `self._data`, where the storage is an RPython list and the read is
/// `rlist.py`'s `("length", Signed)`.  Unlike the bytes `len` it is
/// MUTABLE: append / insert / remove / pop / clear all move it, so a length
/// read must not hoist out of a loop that can mutate the receiver.  Same
/// reason `W_ListObject.length` is mutable.
static W_BYTEARRAY_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        pyre_object::bytearrayobject::W_BYTEARRAY_OBJECT_SIZE,
        W_BYTEARRAY_GC_TYPE_ID,
        &pyre_object::bytearrayobject::BYTEARRAY_TYPE as *const _ as usize,
        &[
            (
                "data",
                pyre_object::bytearrayobject::BYTEARRAY_DATA_OFFSET,
                std::mem::size_of::<*mut Vec<u8>>(),
                // `bytearrayobject.rs w_bytearray_alloc` allocates `data` via
                // `gc_alloc_storage_box` and pins it on the shadow stack, and
                // `lltype.rs` (`tyref_rust_vec_item_is_u8`) models it as `[u8]`
                // (`getfield_gc_r`, `FLAG_POINTER`), matching `W_UnicodeObject.index_storage`.
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "length",
                pyre_object::bytearrayobject::BYTEARRAY_LENGTH_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "alloc",
                pyre_object::bytearrayobject::BYTEARRAY_ALLOC_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "logical_offset",
                pyre_object::bytearrayobject::BYTEARRAY_LOGICAL_OFFSET_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "exports",
                pyre_object::bytearrayobject::BYTEARRAY_EXPORTS_OFFSET,
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_BytearrayObject",
        "bytearrayobject::W_BytearrayObject",
    )
});

/// `W_SetObject`, the body `set` and `frozenset` share.
///
/// `setobject.py W_BaseSetObject.length` is `self.strategy.length(self)`; pyre
/// keeps the count in a field of the body instead, so the answer is one read
/// once the receiver's class is pinned.  `len` is declared MUTABLE even though
/// a published `frozenset` never moves it: the field is the same slot on both
/// types and every mutator that moves the count -- `w_set_add`,
/// `w_set_discard`, `w_set_clear`, `w_set_popitem` and the bulk updates --
/// stores through `set_len_relaxed`, so a read must not hoist out of a loop
/// that can mutate the receiver.  The slot is an `AtomicUsize` written
/// `Relaxed`; the descr declares it `Type::Int` at `offset_of!`, the same
/// declaration `W_ListObject.length` and `W_BytearrayObject.length` carry
/// over their own atomic slots.
///
/// One STRUCT gets one def-path-keyed group (see [`DECLARED_GROUPS`]), so the
/// vtable here is `SET_TYPE` and a `frozenset` receiver reads its length
/// through the same field descr.  The parent vtable is consulted in exactly
/// one place — `protect_speculative_field`, off `optimizeopt`'s
/// `GETFIELD_GC_PURE_*` branch — and a mutable field never reaches it, which
/// is the same declaration `set` requires on its own.  Registering a second
/// group under this def path would not give `frozenset` its own vtable
/// anyway: `register_keyed_size` arbitrates by field count with both vtables
/// non-zero, so an equal-length twin loses the slot, and `_cache_field`
/// re-parenting would cross-wire the two.
static W_SET_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        pyre_object::setobject::W_SET_OBJECT_SIZE,
        W_SET_GC_TYPE_ID,
        &pyre_object::setobject::SET_TYPE as *const _ as usize,
        &[
            (
                "sstorage",
                std::mem::offset_of!(pyre_object::setobject::W_SetObject, sstorage),
                std::mem::size_of::<*mut u8>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            // `W_BaseSetObject.strategy`. Keyed by the field name and typed as
            // the analyzer types `&'static SetStrategyRef` (an instance), so the
            // residual calls whose EffectInfo writes it resolve their member.
            (
                "strategy",
                std::mem::offset_of!(pyre_object::setobject::W_SetObject, strategy),
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "len",
                std::mem::offset_of!(pyre_object::setobject::W_SetObject, len),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "hash",
                std::mem::offset_of!(pyre_object::setobject::W_SetObject, hash),
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "lifeline",
                std::mem::offset_of!(pyre_object::setobject::W_SetObject, lifeline),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_SetObject",
        "setobject::W_SetObject",
    )
});

static RANGE_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::functional::W_IntRangeIterator>(),
        RANGE_ITER_GC_TYPE_ID,
        &pyre_object::functional::RANGE_ITER_TYPE as *const _ as usize,
        &[
            (
                "current",
                RANGE_ITER_CURRENT_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "remaining",
                RANGE_ITER_REMAINING_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "step",
                RANGE_ITER_STEP_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_IntRangeIterator",
        "functional::W_IntRangeIterator",
    )
});

/// `functional.py W_IntRangeStepOneIterator` — `_immutable_fields_ =
/// ['stop']`, and `start` never moves either, so both carry the immutable
/// column and a compiled loop keeps the bound in a register.
static RANGE_ITER_STEP_ONE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::functional::W_IntRangeStepOneIterator>(),
        W_RANGE_ITER_STEP_ONE_GC_TYPE_ID,
        &pyre_object::functional::RANGE_ITER_STEP_ONE_TYPE as *const _ as usize,
        &[
            (
                "current",
                RANGE_ITER_STEP_ONE_CURRENT_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "stop",
                RANGE_ITER_STEP_ONE_STOP_OFFSET,
                8,
                Type::Int,
                true,
                true,
                false,
            ),
            (
                "start",
                RANGE_ITER_STEP_ONE_START_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_IntRangeStepOneIterator",
        "functional::W_IntRangeStepOneIterator",
    )
});

/// `functional.py W_IntRangeOneArgIterator` — the `range(stop)` shape.
static CALLABLE_ITERATOR_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::operation::_CallableIterator>(),
        <pyre_object::operation::_CallableIterator as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::operation::CALLABLE_ITERATOR_TYPE as *const _ as usize,
        &[
            (
                "callable",
                std::mem::offset_of!(pyre_object::operation::_CallableIterator, callable),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "sentinel",
                std::mem::offset_of!(pyre_object::operation::_CallableIterator, sentinel),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "_CallableIterator",
        "operation::_CallableIterator",
    )
});

static RANGE_ITER_ONE_ARG_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::functional::W_IntRangeOneArgIterator>(),
        W_RANGE_ITER_ONE_ARG_GC_TYPE_ID,
        &pyre_object::functional::RANGE_ITER_ONE_ARG_TYPE as *const _ as usize,
        &[
            (
                "current",
                RANGE_ITER_ONE_ARG_CURRENT_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "stop",
                RANGE_ITER_ONE_ARG_STOP_OFFSET,
                8,
                Type::Int,
                true,
                true,
                false,
            ),
        ],
        "W_IntRangeOneArgIterator",
        "functional::W_IntRangeOneArgIterator",
    )
});

static SEQ_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::iterobject::W_SeqIterObject>(),
        W_SEQ_ITER_GC_TYPE_ID,
        &pyre_object::iterobject::SEQ_ITER_TYPE as *const _ as usize,
        &[
            (
                "seq",
                pyre_object::iterobject::SEQ_ITER_SEQ_OFFSET,
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "index",
                pyre_object::iterobject::SEQ_ITER_INDEX_OFFSET,
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "length",
                pyre_object::iterobject::SEQ_ITER_LENGTH_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "empty_kind",
                pyre_object::iterobject::SEQ_ITER_EMPTY_KIND_OFFSET,
                1,
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_SeqIterObject",
        "iterobject::W_SeqIterObject",
    )
});

/// PyPy `iterobject.py W_TupleIterObject` fields.
static TUPLE_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::iterobject::W_TupleIterObject>(),
        <pyre_object::iterobject::W_TupleIterObject as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::iterobject::TUPLE_ITER_TYPE as *const _ as usize,
        &[
            (
                "seq",
                std::mem::offset_of!(pyre_object::iterobject::W_TupleIterObject, seq),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "index",
                std::mem::offset_of!(pyre_object::iterobject::W_TupleIterObject, index),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_TupleIterObject",
        "iterobject::W_TupleIterObject",
    )
});

/// PyPy `iterobject.py W_FastUnicodeIterObject` fields.
static FAST_UNICODE_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::iterobject::W_FastUnicodeIterObject>(),
        <pyre_object::iterobject::W_FastUnicodeIterObject as pyre_object::lltype::GcType>::type_id(
        ),
        &pyre_object::iterobject::STR_ITER_TYPE as *const _ as usize,
        &[
            (
                "seq",
                std::mem::offset_of!(pyre_object::iterobject::W_FastUnicodeIterObject, seq),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "index",
                std::mem::offset_of!(pyre_object::iterobject::W_FastUnicodeIterObject, index),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "byteindex",
                std::mem::offset_of!(pyre_object::iterobject::W_FastUnicodeIterObject, byteindex),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_FastUnicodeIterObject",
        "iterobject::W_FastUnicodeIterObject",
    )
});

/// PyPy `iterobject.py W_StringIterObject` fields.
static STRING_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_interpreter::objspace::std::iterobject::W_StringIterObject>(),
        <pyre_interpreter::objspace::std::iterobject::W_StringIterObject as pyre_object::lltype::GcType>::type_id(
        ),
        &pyre_interpreter::objspace::std::iterobject::BYTES_ITER_TYPE as *const _ as usize,
        &[
            (
                "seq",
                std::mem::offset_of!(
                    pyre_interpreter::objspace::std::iterobject::W_StringIterObject,
                    seq
                ),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "index",
                std::mem::offset_of!(
                    pyre_interpreter::objspace::std::iterobject::W_StringIterObject,
                    index
                ),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "getitem_fn",
                std::mem::offset_of!(
                    pyre_interpreter::objspace::std::iterobject::W_StringIterObject,
                    getitem_fn
                ),
                std::mem::size_of::<
                    pyre_interpreter::objspace::std::iterobject::StringIterGetitemFn,
                >(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_StringIterObject",
        "objspace::std::iterobject::W_StringIterObject",
    )
});

/// PyPy `iterobject.py W_FastListIterObject` fields.
static LIST_ITER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::iterobject::W_ListIterObject>(),
        <pyre_object::iterobject::W_ListIterObject as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::iterobject::LIST_ITER_TYPE as *const _ as usize,
        &[
            (
                "seq",
                std::mem::offset_of!(pyre_object::iterobject::W_ListIterObject, seq),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "index",
                std::mem::offset_of!(pyre_object::iterobject::W_ListIterObject, index),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_ListIterObject",
        "iterobject::W_ListIterObject",
    )
});

/// `FrameLocalsProxy.w_frame` — the live view the 3.14 proxy holds.
static FRAME_LOCALS_PROXY_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_interpreter::pyframe::frame_locals_proxy::FrameLocalsProxy>(),
        <pyre_interpreter::pyframe::frame_locals_proxy::FrameLocalsProxy as pyre_object::lltype::GcType>::type_id(),
        <pyre_interpreter::pyframe::frame_locals_proxy::FrameLocalsProxy as pyre_object::lltype::PyreClassPyTypeOf>::PYTYPE
            as *const _ as usize,
        &[(
            "w_frame",
            pyre_interpreter::pyframe::frame_locals_proxy::W_FRAME_OFFSET,
            std::mem::size_of::<pyre_object::PyObjectRef>(),
            Type::Ref,
            false,
            false,
            false,
        )],
        "FrameLocalsProxy",
        "pyframe::frame_locals_proxy::FrameLocalsProxy",
    )
});

/// PyPy `functional.py W_Zip` fields.
static W_ZIP_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::functional::W_Zip>(),
        <pyre_object::functional::W_Zip as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::functional::ZIP_TYPE as *const _ as usize,
        &[
            (
                "w_iterators",
                std::mem::offset_of!(pyre_object::functional::W_Zip, w_iterators),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "strict",
                std::mem::offset_of!(pyre_object::functional::W_Zip, strict),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                true,
                false,
            ),
            (
                "iteration_progress",
                std::mem::offset_of!(pyre_object::functional::W_Zip, iteration_progress),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_Zip",
        "functional::W_Zip",
    )
});

/// `stop` carries no accessor of its own — the GET_ITER virtualization derives
/// the cursor from `start` / `step` / `length` — but it is a pointer-shaped
/// slot, so it belongs in the census for the same reason `FUNCTION_DESCR_GROUP`
/// lists every slot: `clear_gc_fields` walks exactly this group's
/// `gc_fielddescrs` to emit a fresh object's delayed NULL stores, and a slot
/// left out would keep recycled nursery bytes that the collector then follows
/// as a child reference.  Its presence also keeps the list in byte-offset
/// order, which is what makes the positional numbering agree with the
/// analyzer's.
static RANGE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_Range>(),
        pyre_object::functional::W_RANGE_GC_TYPE_ID,
        &pyre_object::functional::RANGE_TYPE as *const _ as usize,
        &[
            (
                "start",
                RANGE_START_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "stop",
                RANGE_STOP_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "step",
                RANGE_STEP_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "length",
                RANGE_LENGTH_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "promote_step",
                RANGE_PROMOTE_STEP_OFFSET,
                1,
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_Range",
        "functional::W_Range",
    )
});

/// The `Function` fields PyPy declares quasi-immutable — `function.py`
/// `_immutable_fields_ = ['code?', 'w_func_globals?', 'closure?[*]',
/// 'defs_w?[*]', 'name?', 'qualname?', 'w_objclass?', 'w_text_signature?',
/// 'w_kw_defs?']`.
///
/// The `?` makes each field quasi-immutable and `[*]` makes the selected
/// elements immutable after the field has been promoted.  All nine are marked
/// here through the `quasi` row: `descr.py get_field_descr` `is_pure =
/// STRUCT._immutable_field(fieldname) != False` answers true for a
/// quasi-immutable field — `IR_QUASIIMMUTABLE` is falsy but not `False` —
/// which is what the `is_immutable` column carries. The row is always pure;
/// soundness comes from the paired `record_quasiimmut_field` (`jtransform.py
/// rewrite_op_getfield`) so a folded read keeps its `GUARD_NOT_INVALIDATED`.
///
/// The write half these descriptors depend on is
/// `Function::jit_force_quasi_immutable("mutate_<name>")`, called immediately
/// before every store to one of the nine; it is the native shape
/// `warmspot.py rewrite_force_quasi_immutable` leaves, and the codewriter
/// turns it back into the `jit_force_quasi_immutable` llop
/// (`jtransform.py rewrite_op_jit_force_quasi_immutable`) for traces.
/// `f.__defaults__ = ...` / `f.__code__ = ...`
/// therefore runs `QuasiImmut::invalidate()` and retires every loop that
/// folded the field, which is the termination guarantee a value guard cannot
/// give: a guard that can no longer pass is re-derived by the next trace
/// forever.  The inline-call path's `GuardValue`s stay on top; over-strictness
/// is sound, and they still carry the identity checks that path's later reads
/// assume.  A tuple's backing array has its own immutable descriptor and is
/// read with `GetarrayitemGcPureR`.
///
/// `function.py Function._immutable_fields_` is declared on `Function` as
/// `#[jit_immutable_fields]`. `jtransform.py rewrite_op_getfield` emits
/// `record_quasiimmut_field` with this group's `mutate_<name>` row
/// (`quasiimmut.py get_mutate_field_name`) before each `?` read. Walker
/// pins of the same slots pass that same mutate descr. The dispatch arm is
/// `jitcode_dispatch/mod.rs` `"record_quasiimmut_field/rdd"`.
///
/// The entries are in byte-offset order and each key is the struct's own field
/// name, which is what makes the group's numbering agree with the analyzer's.
/// `index_in_parent` is a field's slot number in the virtual
/// (`virtualize.py:210 fielddescr.get_index()`) and its `PtrInfo._fields` key
/// in the heap optimizer, so two fields sharing one number makes a read of
/// either resolve to the other's cached value and a virtual keep only the
/// later of the two stores.  Two things assign it: `descr.py` caches a
/// FieldDescr per `(STRUCT, fieldname)` and a cache hit reports the analyzer's
/// number, which counts the struct's own fields past the flattened header;
/// a miss numbers the field by its position in this list.  Keeping the list in
/// offset order — with the inherited `PyObject.w_class` last, since the
/// analyzer's count does not include it — makes both answers the same one.
/// Look fields up by offset (`function_field_descr`) so the accessors below
/// cannot drift out of that order.
///
/// The census is COMPLETE — every pointer-shaped slot of `Function` is listed,
/// not only the four the inline-call path reads.  `emit_make_function_inline`
/// allocates a `Function` with `NewWithVtable`, and the nursery is not
/// zero-filled: `rewrite.py clear_gc_fields` emits the delayed NULL
/// stores, and it walks exactly this group's `gc_fielddescrs`.  A pointer slot
/// missing from the census would keep recycled nursery bytes and the collector
/// would follow that word as a child reference.  `can_change_code` is a plain
/// byte, so it gets no NULL store and the emit writes it explicitly.
static FUNCTION_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::function as f;
    let field = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            false,
            false,
        )
    };
    // A `function.py:34-42` entry: pure by `descr.py:229`, quasi by its `?`.
    let quasi = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            true,
            true,
        )
    };
    build_object_descr_group_with_def_path(
        f::FUNCTION_OBJECT_SIZE,
        FUNCTION_GC_TYPE_ID,
        &pyre_interpreter::FUNCTION_TYPE as *const _ as usize,
        &[
            quasi("code", f::FUNCTION_CODE_OFFSET),
            // `function.py can_change_code = True`; `False` for the
            // `FunctionWithFixedCode` / `BuiltinFunction` subclasses.  A plain
            // byte, so `clear_gc_fields` leaves it alone and the value a
            // materialized function reports comes from the emit's own store.
            (
                "can_change_code",
                std::mem::offset_of!(pyre_interpreter::function::Function, can_change_code),
                1,
                Type::Int,
                false,
                false,
                false,
            ),
            // `function.py self.name = forcename or code.co_name` — the
            // rstr `STR` payload (`w_str_storage` of `co_name`). It is
            // pointer-shaped and the runtime walker visits it, so it belongs
            // in the census. A managed payload is a nursery/old-gen leaf; an
            // immortal payload carries `init_gc_object_immortal`.
            quasi("name", f::FUNCTION_NAME_OFFSET),
            // `w_name` has no `function.py:34-42` twin — upstream's `name?` is
            // the str this field wraps — so it stays a plain mutable slot.
            field("w_name", f::FUNCTION_W_NAME_OFFSET),
            quasi("closure", f::FUNCTION_CLOSURE_OFFSET),
            quasi("defs_w", f::FUNCTION_DEFS_W_OFFSET),
            quasi("w_kw_defs", f::FUNCTION_W_KW_DEFS_OFFSET),
            field("w_module", f::FUNCTION_W_MODULE_OFFSET),
            quasi("w_func_globals_obj", f::FUNCTION_W_FUNC_GLOBALS_OBJ_OFFSET),
            field("w_builtins", f::FUNCTION_W_BUILTINS_OFFSET),
            field("w_ann", f::FUNCTION_W_ANN_OFFSET),
            field("w_annotate", f::FUNCTION_W_ANNOTATE_OFFSET),
            field("w_func_dict", f::FUNCTION_W_FUNC_DICT_OFFSET),
            field("w_typeparams", f::FUNCTION_W_TYPEPARAMS_OFFSET),
            field("w_doc", f::FUNCTION_W_DOC_OFFSET),
            quasi("w_qualname", f::FUNCTION_W_QUALNAME_OFFSET),
            quasi("w_objclass", f::FUNCTION_W_OBJCLASS_OFFSET),
            quasi("w_text_signature", f::FUNCTION_W_TEXT_SIGNATURE_OFFSET),
            // `w_new_self` is absent from `FUNCTION_GC_PTR_OFFSETS` (it names a
            // static-region type that is never relocated), but it is still a
            // pointer slot an app-level `__self__` read dereferences, so it
            // needs the census entry that gets it NULLed behind the allocation.
            field("w_new_self", f::FUNCTION_W_NEW_SELF_OFFSET),
            field("w_moduleobj", f::FUNCTION_W_MODULEOBJ_OFFSET),
            // Hidden `mutate_<name>` words. `Type::Ref` puts both owner words
            // of each pair in `gc_fielddescrs`, which is what
            // `rewrite.py clear_gc_fields` walks, so a JIT-allocated function
            // gets its NULLs from the allocation clear — the same footing
            // upstream's `mutate_<field>` sits on. The collector does NOT
            // follow them: its census is the hand-maintained
            // `FUNCTION_GC_PTR_OFFSETS`, which these words are deliberately
            // absent from.
            field("mutate_code", f::FUNCTION_MUTATE_CODE_OFFSET),
            field(
                "mutate_code_lock",
                std::mem::offset_of!(f::Function, mutate_code_lock),
            ),
            field(
                "mutate_w_func_globals_obj",
                f::FUNCTION_MUTATE_W_FUNC_GLOBALS_OBJ_OFFSET,
            ),
            field(
                "mutate_w_func_globals_obj_lock",
                std::mem::offset_of!(f::Function, mutate_w_func_globals_obj_lock),
            ),
            field("mutate_closure", f::FUNCTION_MUTATE_CLOSURE_OFFSET),
            field(
                "mutate_closure_lock",
                std::mem::offset_of!(f::Function, mutate_closure_lock),
            ),
            field("mutate_defs_w", f::FUNCTION_MUTATE_DEFS_W_OFFSET),
            field(
                "mutate_defs_w_lock",
                std::mem::offset_of!(f::Function, mutate_defs_w_lock),
            ),
            field("mutate_name", f::FUNCTION_MUTATE_NAME_OFFSET),
            field(
                "mutate_name_lock",
                std::mem::offset_of!(f::Function, mutate_name_lock),
            ),
            field("mutate_w_qualname", f::FUNCTION_MUTATE_W_QUALNAME_OFFSET),
            field(
                "mutate_w_qualname_lock",
                std::mem::offset_of!(f::Function, mutate_w_qualname_lock),
            ),
            field("mutate_w_objclass", f::FUNCTION_MUTATE_W_OBJCLASS_OFFSET),
            field(
                "mutate_w_objclass_lock",
                std::mem::offset_of!(f::Function, mutate_w_objclass_lock),
            ),
            field(
                "mutate_w_text_signature",
                f::FUNCTION_MUTATE_W_TEXT_SIGNATURE_OFFSET,
            ),
            field(
                "mutate_w_text_signature_lock",
                std::mem::offset_of!(f::Function, mutate_w_text_signature_lock),
            ),
            field("mutate_w_kw_defs", f::FUNCTION_MUTATE_W_KW_DEFS_OFFSET),
            field(
                "mutate_w_kw_defs_lock",
                std::mem::offset_of!(f::Function, mutate_w_kw_defs_lock),
            ),
            // `make_weakref_descr(Function)` `_lifeline_` follows the mutate
            // fields in the struct, so it follows them here. Offset order is
            // what the analyzer's `index_in_parent` matches.
            field("lifeline", f::FUNCTION_LIFELINE_OFFSET),
            // The inline emit can escape a guard and be materialized, so the
            // inherited Python class is a proper virtual field of this group —
            // same reasoning as the `Method` / `W_ListObject` entries.  It sits
            // last, outside the offset ordering, because the analyzer counts
            // only the struct's own fields.
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "Function",
        "function::Function",
    )
});

/// Dict storage descriptors, read after a trace has pinned the live strategy.
///
/// Positional `all_fielddescrs` is the heaptracker walk (`heaptracker.py
/// all_fielddescrs`): the struct's own field names in offset order
/// (`dstorage`, `dstrategy`, `keys_version`), with the
/// inherited class word prepended by the group factory. `newdict_empty` and
/// `w_dict_new_kwargs` store those fields, and `force_box` writes a virtual
/// field back through the slot `derive_index_in_parent` finds for its name.
///
/// `dstorage` is the GC storage box (`Type::Ref`, FLAG_POINTER from
/// `runtime_array_flag`). `dstrategy` points at a `DictStrategy` holder, a
/// GC object: a prebuilt immortal holder (`space.fromcache`,
/// `GCTypeLayoutBuilder.consider_constant`) or a per-dict holder: constructors
/// write it as a `Ref` (`setfield_gc_r`) and the group field uses the same
/// FLAG_POINTER, one coherent pointer descr. `dstorage_lookup_ns` is a
/// distinct Int cache key minted outside the group by
/// `mint_w_dict_int_alias`, so the `dict.lookup` oopspec keeps its identity
/// without occupying a virtual slot.
static W_DICT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        pyre_object::dictmultiobject::W_DICT_OBJECT_SIZE,
        W_DICT_GC_TYPE_ID,
        &pyre_object::pyobject::DICT_TYPE as *const _ as usize,
        &[
            (
                "dstorage",
                std::mem::offset_of!(pyre_object::dictmultiobject::W_DictObject, dstorage),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "dstrategy",
                std::mem::offset_of!(pyre_object::dictmultiobject::W_DictObject, dstrategy),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "keys_version",
                std::mem::offset_of!(pyre_object::dictmultiobject::W_DictObject, keys_version),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_DictObject",
        "dictmultiobject::W_DictObject",
    )
});

fn mint_w_dict_int_alias(field_key: &str, display: &str, offset: usize) -> DescrRef {
    let _ = &*W_DICT_DESCR_GROUP;
    let struct_key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(
        "dictmultiobject::W_DictObject",
    ));
    let mut gc = majit_ir::descr::gc_cache().lock();
    gc.get_field_descr(
        struct_key,
        field_key,
        Some(display),
        offset,
        WORD,
        Type::Int,
        false,
        false,
        runtime_array_flag(Type::Int, false),
        u32::MAX,
        false,
        None,
        false,
        false,
    ) as DescrRef
}

/// `dict.lookup` oopspec `extradescrs[0]` (`heap.py descrs[0]`).  A
/// distinct `(STRUCT, fieldname)` slot from positional `dstorage` so the
/// oopspec's identity is not the GC-ref view the constructor writes.
static W_DICT_LOOKUP_NS_DESCR: LazyLock<DescrRef> = LazyLock::new(|| {
    mint_w_dict_int_alias(
        "dstorage_lookup_ns",
        "W_DictObject.dstorage_lookup_ns",
        std::mem::offset_of!(pyre_object::dictmultiobject::W_DictObject, dstorage),
    )
});

/// `dictmultiobject.py W_ModuleDictObject` field descrs. `descr.py get_field_descr`
/// gives every field its `index`, publishes it in `_cache_field[STRUCT][fieldname]`,
/// and attaches the parent `SizeDescr` (`get_size_descr`); `optimizer.py
/// ensure_ptr_info_arg0` reads that parent.
///
/// One group, the shape `W_DICT_DESCR_GROUP` uses
/// (`build_object_descr_group_with_def_path`). The cache_key is
/// `path_hash("dictmultiobject::W_ModuleDictObject")`, the crate-stripped
/// STRUCT spelling `DECLARED_GROUPS` and the analyzer's EffectInfo use
/// (`front/mir.rs strip_crate_prefix`, `definition_path_type_id`).
///
/// `mstrategy` is `dictmultiobject.py W_ModuleDictObject._immutable_fields_
/// = ['mstrategy?']`: `jtransform.py rewrite_op_getfield` emits
/// `record_quasiimmut_field` on this field. Both flags match
/// `ModuleDictStrategy.version` (`descr.py` `!= False`). The payload prefix
/// (`dstorage` / `mstrategy` / `keys_version`) stays
/// offset-identical to `W_DictObject`.
///
/// `mutate_mstrategy` is the hidden OBJECTPTR `rclass.py InstanceRepr._setup_repr`
/// adds (`quasiimmut.py get_mutate_field_name`). `mutate_mstrategy_lock` is the
/// second word `FUNCTION_DESCR_GROUP` declares for each `mutate_<name>`.
static W_MODULE_DICT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::dictmultiobject::W_ModuleDictObject;
    let mutate_offset = core::mem::offset_of!(W_ModuleDictObject, mutate_mstrategy);
    let mutate_lock_offset = core::mem::offset_of!(W_ModuleDictObject, mutate_mstrategy_lock);
    build_object_descr_group_with_def_path(
        pyre_object::dictmultiobject::W_MODULE_DICT_OBJECT_SIZE,
        W_MODULE_DICT_GC_TYPE_ID,
        &pyre_object::dictmultiobject::MODULE_DICT_TYPE as *const _ as usize,
        &[
            (
                "dstorage",
                std::mem::offset_of!(pyre_object::dictmultiobject::W_ModuleDictObject, dstorage),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "mstrategy",
                std::mem::offset_of!(pyre_object::dictmultiobject::W_ModuleDictObject, mstrategy),
                WORD,
                Type::Ref,
                false,
                true,
                true,
            ),
            (
                "keys_version",
                std::mem::offset_of!(
                    pyre_object::dictmultiobject::W_ModuleDictObject,
                    keys_version
                ),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "mutate_mstrategy",
                mutate_offset,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "mutate_mstrategy_lock",
                mutate_lock_offset,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_ModuleDictObject",
        "dictmultiobject::W_ModuleDictObject",
    )
});

fn module_dict_object_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*W_MODULE_DICT_DESCR_GROUP, field_key)
}

/// `dictmultiobject.py W_ModuleDictObject.mstrategy` — quasi-immutable
/// (`_immutable_fields_ = ['mstrategy?']`).
pub fn module_dict_object_mstrategy_descr() -> DescrRef {
    module_dict_object_field_descr("mstrategy")
}

/// Hidden `mutate_mstrategy` (`quasiimmut.py get_mutate_field_name` of
/// `mstrategy?`).
pub fn module_dict_object_mutate_mstrategy_descr() -> DescrRef {
    module_dict_object_field_descr("mutate_mstrategy")
}

/// `W_DictViewObject` — base class group for the `w_dict` back-pointer plus
/// the Keys/Values/Items kind tag. Never allocated; the three subclasses
/// (`W_DictViewKeysObject` / `W_DictViewValuesObject` /
/// `W_DictViewItemsObject`) have their own groups. Field rows here serve
/// every `kind` / `w_dict` read. `W_DictViewKeysObject.__init__`
/// (`dictmultiobject.py`) is a two-field store; without the subclass groups
/// `malloc_typed_managed` stays an un-lowered helper and a traced `d.keys()`
/// declines descent.
static W_DICT_VIEW_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::dictmultiobject::{
        DICT_KEYS_TYPE, DICT_VIEW_KIND_OFFSET, DICT_VIEW_W_DICT_OFFSET, W_DICT_VIEW_GC_TYPE_ID,
        W_DICT_VIEW_OBJECT_SIZE,
    };
    build_object_descr_group_with_def_path(
        W_DICT_VIEW_OBJECT_SIZE,
        W_DICT_VIEW_GC_TYPE_ID,
        &DICT_KEYS_TYPE as *const _ as usize,
        &[
            (
                "kind",
                DICT_VIEW_KIND_OFFSET,
                std::mem::size_of::<pyre_object::dictmultiobject::DictViewKind>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "w_dict",
                DICT_VIEW_W_DICT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "PyObject.w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_DictViewObject",
        "dictmultiobject::W_DictViewObject",
    )
});

fn build_dict_view_subclass_group(
    size: usize,
    type_id: u32,
    vtable: usize,
    simple_name: &'static str,
    def_path: &'static str,
) -> PyreObjectDescrGroup {
    build_object_descr_group_inlining_parent(
        size,
        type_id,
        vtable,
        &[],
        simple_name,
        def_path,
        &[],
        &[],
        "",
        false,
        &inherited_rows(&W_DICT_VIEW_DESCR_GROUP),
    )
}

static W_DICT_VIEW_KEYS_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::dictmultiobject::{
        DICT_KEYS_TYPE, W_DICT_VIEW_KEYS_GC_TYPE_ID_CELL, W_DictViewKeysObject,
    };
    build_dict_view_subclass_group(
        std::mem::size_of::<W_DictViewKeysObject>(),
        W_DICT_VIEW_KEYS_GC_TYPE_ID_CELL.get(),
        &DICT_KEYS_TYPE as *const _ as usize,
        "W_DictViewKeysObject",
        "dictmultiobject::W_DictViewKeysObject",
    )
});

static W_DICT_VIEW_VALUES_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::dictmultiobject::{
        DICT_VALUES_TYPE, W_DICT_VIEW_VALUES_GC_TYPE_ID_CELL, W_DictViewValuesObject,
    };
    build_dict_view_subclass_group(
        std::mem::size_of::<W_DictViewValuesObject>(),
        W_DICT_VIEW_VALUES_GC_TYPE_ID_CELL.get(),
        &DICT_VALUES_TYPE as *const _ as usize,
        "W_DictViewValuesObject",
        "dictmultiobject::W_DictViewValuesObject",
    )
});

static W_DICT_VIEW_ITEMS_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::dictmultiobject::{
        DICT_ITEMS_TYPE, W_DICT_VIEW_ITEMS_GC_TYPE_ID_CELL, W_DictViewItemsObject,
    };
    build_dict_view_subclass_group(
        std::mem::size_of::<W_DictViewItemsObject>(),
        W_DICT_VIEW_ITEMS_GC_TYPE_ID_CELL.get(),
        &DICT_ITEMS_TYPE as *const _ as usize,
        "W_DictViewItemsObject",
        "dictmultiobject::W_DictViewItemsObject",
    )
});

/// `Method` field layout — `w_function`, `w_self`, `w_class`, `w_module`,
/// `lifeline`. All five are Ref slots; the JIT only consumes `w_function` (for guarding
/// which method) and `w_self` (for recovering the receiver `OpRef` discarded
/// by `LOAD_METHOD`). `w_class` and `w_module` are included for layout
/// completeness so the descrs match the struct order — a field the struct
/// declares but this census omits has no `index_in_parent` to rederive, so
/// the two sides that mint its descr disagree on the number.
///
/// `w_function` and `w_self` are marked immutable per
/// `pypy/interpreter/function.py`
/// `_Method._immutable_fields_ = ['w_function', 'w_instance']`. `w_class`
/// is not listed there and stays mutable; `w_module` is written after
/// construction by `w_method_set_module` and is mutable for that reason.
static W_METHOD_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::function::{
        METHOD_LIFELINE_OFFSET, METHOD_W_CLASS_OFFSET, METHOD_W_FUNCTION_OFFSET,
        METHOD_W_MODULE_OFFSET, METHOD_W_SELF_OFFSET, W_METHOD_GC_TYPE_ID, W_METHOD_OBJECT_SIZE,
    };
    build_object_descr_group_with_def_path(
        W_METHOD_OBJECT_SIZE,
        W_METHOD_GC_TYPE_ID,
        &pyre_object::function::METHOD_TYPE as *const _ as usize,
        &[
            (
                "w_function",
                METHOD_W_FUNCTION_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_self",
                METHOD_W_SELF_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_class",
                METHOD_W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_module",
                METHOD_W_MODULE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "lifeline",
                METHOD_LIFELINE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            // The inline bound-method emit (`emit_bound_method_inline`) can
            // escape a guard and be materialized, so the inherited Python
            // class needs to be a proper virtual field of this group — same
            // reasoning as the `PyObject.w_class` entry on W_ListObject.
            // Keyed under a nested-struct spelling because this STRUCT
            // already has a payload field named `w_class`
            // (`descr.py cache[STRUCT][fieldname]`).
            (
                "PyObject.w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "Method",
        "function::Method",
    )
});

/// `pypy/interpreter/function.py:673` / `:720`
/// `_immutable_fields_ = ['w_function?']` for `StaticMethod` and `ClassMethod`.
/// `w_function` is quasi (`function.py` `?`); hidden `mutate_w_function` /
/// `mutate_w_function_lock` follow `FUNCTION_DESCR_GROUP`'s `mutate_code`.
/// `w_*_set_func` forces the invalidation.
///
/// Both censuses are COMPLETE — `w_dict` is listed even though nothing reads
/// it, because a field the struct declares but a group omits has no
/// `index_in_parent` to rederive and the two sides that mint its descr then
/// disagree on the number.  `PyObject.w_class` is absent because no emit
/// allocates either wrapper, so the analyzer's count is the whole answer.
static W_STATICMETHOD_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::function::{
        STATICMETHOD_MUTATE_W_FUNCTION_OFFSET, STATICMETHOD_W_DICT_OFFSET,
        STATICMETHOD_W_FUNCTION_OFFSET, W_STATICMETHOD_GC_TYPE_ID, W_STATICMETHOD_OBJECT_SIZE,
    };
    let field = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            false,
            false,
        )
    };
    let quasi = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            true,
            true,
        )
    };
    build_object_descr_group_with_def_path(
        W_STATICMETHOD_OBJECT_SIZE,
        W_STATICMETHOD_GC_TYPE_ID,
        &pyre_object::function::STATICMETHOD_TYPE as *const _ as usize,
        &[
            quasi("w_function", STATICMETHOD_W_FUNCTION_OFFSET),
            field("w_dict", STATICMETHOD_W_DICT_OFFSET),
            field("mutate_w_function", STATICMETHOD_MUTATE_W_FUNCTION_OFFSET),
            field(
                "mutate_w_function_lock",
                STATICMETHOD_MUTATE_W_FUNCTION_OFFSET + WORD,
            ),
        ],
        "StaticMethod",
        "function::StaticMethod",
    )
});

/// The `classmethod` twin of [`W_STATICMETHOD_DESCR_GROUP`].
static W_CLASSMETHOD_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::function::{
        CLASSMETHOD_MUTATE_W_FUNCTION_OFFSET, CLASSMETHOD_W_DICT_OFFSET,
        CLASSMETHOD_W_FUNCTION_OFFSET, W_CLASSMETHOD_GC_TYPE_ID, W_CLASSMETHOD_OBJECT_SIZE,
    };
    let field = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            false,
            false,
        )
    };
    let quasi = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<usize>(),
            Type::Ref,
            false,
            true,
            true,
        )
    };
    build_object_descr_group_with_def_path(
        W_CLASSMETHOD_OBJECT_SIZE,
        W_CLASSMETHOD_GC_TYPE_ID,
        &pyre_object::function::CLASSMETHOD_TYPE as *const _ as usize,
        &[
            quasi("w_function", CLASSMETHOD_W_FUNCTION_OFFSET),
            field("w_dict", CLASSMETHOD_W_DICT_OFFSET),
            field("mutate_w_function", CLASSMETHOD_MUTATE_W_FUNCTION_OFFSET),
            field(
                "mutate_w_function_lock",
                CLASSMETHOD_MUTATE_W_FUNCTION_OFFSET + WORD,
            ),
        ],
        "ClassMethod",
        "function::ClassMethod",
    )
});

/// `pypy/objspace/std/typeobject.py ObjectMutableCell`. The single
/// `w_value` field is read LIVE on the module-global cell fast path: a
/// frequently-rewritten global mutates the cell payload in place without
/// bumping `mstrategy.version` (`typeobject.py write_cell`), so the
/// JIT cell read must observe the current value and stays MUTABLE (not
/// immutable / quasi-immutable). Cell identity is what the `version?`
/// quasi-immutable guard protects.
static W_OBJECT_MUTABLE_CELL_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::celldict::{
        OBJECT_MUTABLE_CELL_TYPE, W_OBJECT_MUTABLE_CELL_GC_PTR_OFFSETS,
        W_OBJECT_MUTABLE_CELL_GC_TYPE_ID, W_OBJECT_MUTABLE_CELL_OBJECT_SIZE,
    };
    build_object_descr_group_with_def_path(
        W_OBJECT_MUTABLE_CELL_OBJECT_SIZE,
        W_OBJECT_MUTABLE_CELL_GC_TYPE_ID,
        &OBJECT_MUTABLE_CELL_TYPE as *const _ as usize,
        &[(
            "w_value",
            W_OBJECT_MUTABLE_CELL_GC_PTR_OFFSETS[0],
            WORD,
            Type::Ref,
            false,
            false,
            false,
        )],
        "ObjectMutableCell",
        "celldict::ObjectMutableCell",
    )
});

/// `typeobject.py ObjectMutableCell.w_value`. Mutable: `write_cell` rewrites
/// the payload in place and does not move `_version_tag`. The cell pointer is
/// the constant; this field is a live `getfield`.
pub fn object_mutable_cell_value_descr() -> DescrRef {
    field_descr_from_group(&W_OBJECT_MUTABLE_CELL_DESCR_GROUP, 0)
}

/// `typeobject.py IntMutableCell`. One SizeDescr per STRUCT
/// (`descr.py get_size_descr`); the vtable is
/// `heaptracker.py get_vtable_for_gcstruct` /
/// `setup_cache_gcstruct2vtable` so a field-parent mint is born
/// `is_object()`. `intvalue` is written in place by `write_cell`, so
/// it stays MUTABLE. Cell identity is what the `version?`
/// quasi-immutable guard protects.
///
/// `descr.index()` is the reserved [`INT_MUTABLE_CELL_VALUE_INDEX`]:
/// `stable_field_index` for `(offset 16, size 8, Int)` collides with
/// `W_IntObject.intval` / `W_ListObject.length` in the runtime
/// `HeapCache` (`CELL_DESCR_TAG`).
static W_INT_MUTABLE_CELL_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::celldict::{
        INT_MUTABLE_CELL_TYPE, IntMutableCell, W_INT_MUTABLE_CELL_GC_TYPE_ID,
        W_INT_MUTABLE_CELL_OBJECT_SIZE,
    };
    build_object_descr_group_with_field_indices(
        W_INT_MUTABLE_CELL_OBJECT_SIZE,
        W_INT_MUTABLE_CELL_GC_TYPE_ID,
        &INT_MUTABLE_CELL_TYPE as *const _ as usize,
        &[(
            "intvalue",
            std::mem::offset_of!(IntMutableCell, intvalue),
            8,
            Type::Int,
            true,
            false,
            false,
        )],
        "IntMutableCell",
        "celldict::IntMutableCell",
        &[INT_MUTABLE_CELL_VALUE_INDEX],
    )
});

/// `typeobject.py IntMutableCell.intvalue`. Mutable: `write_cell` rewrites
/// the payload in place and does not move `_version_tag`. The cell pointer is
/// the constant; this field is a live `getfield`.
pub fn int_mutable_cell_value_descr() -> DescrRef {
    field_descr_from_group(&W_INT_MUTABLE_CELL_DESCR_GROUP, 0)
}

/// `nestedscope.py Cell` field layout — `contents`, `family`.
///
/// `contents` is MUTABLE: `w_cell_set` rewrites it in place on every rebinding
/// of the closure variable, and `w_cell_delete` nulls it.
/// `CellFamily.ever_mutated` is the quasi-immutable that says whether any such
/// write has EVER happened; it says nothing about a given read, so this field
/// carries no immutability of its own.
///
/// `family` is `nestedscope.py Cell._immutable_fields_ = ['family']`, a
/// traced GC pointer to [`pyre_object::nestedscope::CellFamily`].
static W_CELL_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::nestedscope::{Cell, W_CELL_GC_TYPE_ID, W_CELL_OBJECT_SIZE};
    build_object_descr_group_with_def_path(
        W_CELL_OBJECT_SIZE,
        W_CELL_GC_TYPE_ID,
        &pyre_object::nestedscope::CELL_TYPE as *const _ as usize,
        &[
            (
                "contents",
                core::mem::offset_of!(Cell, contents),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "family",
                core::mem::offset_of!(Cell, family),
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            // The cell a frame constructor allocates is emitted inline
            // ([`crate::helpers::emit_new_cell_inline`]) and can escape a guard
            // and be materialized, so the header class `w_cell_new` stamps has
            // to be a proper virtual field of this group -- the same reason
            // `W_Super` carries one.
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "Cell",
        "nestedscope::Cell",
    )
});

/// `generator.py GeneratorIterator` / `Coroutine` / `AsyncGenerator` share
/// one Rust STRUCT (`GeneratorIterator`) with three typeptrs. One SizeDescr
/// (`descr.py get_size_descr`; `heaptracker.py` one descr per STRUCT); the
/// group names `GENERATOR_TYPE`, and `fuse_boxing_alloc` captures the
/// constructor `ob_type` into `NewWithVtable.vtable`.
/// `GeneratorOrCoroutine._immutable_fields_ = ['pycode']`.
static W_GENERATOR_ITERATOR_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::generator::{
        GeneratorIterator, W_GENERATOR_GC_TYPE_ID, W_GENERATOR_OBJECT_SIZE,
    };
    let r = |key, offset| (key, offset, WORD, Type::Ref, false, false, false);
    let b = |key, offset| {
        (
            key,
            offset,
            std::mem::size_of::<bool>(),
            Type::Int,
            false,
            false,
            false,
        )
    };
    build_object_descr_group_with_def_path(
        W_GENERATOR_OBJECT_SIZE,
        W_GENERATOR_GC_TYPE_ID,
        &pyre_object::generator::GENERATOR_TYPE as *const _ as usize,
        &[
            r(
                "frame_ptr",
                std::mem::offset_of!(GeneratorIterator, frame_ptr),
            ),
            (
                "pycode",
                std::mem::offset_of!(GeneratorIterator, pycode),
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            b("started", std::mem::offset_of!(GeneratorIterator, started)),
            b(
                "exhausted",
                std::mem::offset_of!(GeneratorIterator, exhausted),
            ),
            b("running", std::mem::offset_of!(GeneratorIterator, running)),
            r("name", std::mem::offset_of!(GeneratorIterator, name)),
            r(
                "qualname",
                std::mem::offset_of!(GeneratorIterator, qualname),
            ),
            r(
                "cr_origin",
                std::mem::offset_of!(GeneratorIterator, cr_origin),
            ),
            b(
                "warned_unawaited",
                std::mem::offset_of!(GeneratorIterator, warned_unawaited),
            ),
            r(
                "saved_exc_value",
                std::mem::offset_of!(GeneratorIterator, saved_exc_value),
            ),
            r(
                "previous_gen_or_coroutine",
                std::mem::offset_of!(GeneratorIterator, previous_gen_or_coroutine),
            ),
            b(
                "hooks_inited",
                std::mem::offset_of!(GeneratorIterator, hooks_inited),
            ),
            b(
                "ag_running",
                std::mem::offset_of!(GeneratorIterator, ag_running),
            ),
            r(
                "w_finalizer",
                std::mem::offset_of!(GeneratorIterator, w_finalizer),
            ),
            r(
                "lifeline",
                std::mem::offset_of!(GeneratorIterator, lifeline),
            ),
            (
                "PyObject.w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "GeneratorIterator",
        "generator::GeneratorIterator",
    )
});

/// `memoryobject.py W_MemoryView` fields. No `_immutable_fields_`.
/// `w_weakreflifeline` is `make_weakref_descr` `_lifeline_`. `view` is
/// `*const BufferView`, a raw host address (`bufferview_alloc` =
/// `Box::into_raw`; `history.getkind` of `Ptr` whose `TO._gckind ==
/// 'raw'` is `"int"`; `get_type_flag` FLAG_UNSIGNED).
static W_MEMORYVIEW_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::memoryview::W_MemoryView>(),
        <pyre_object::memoryview::W_MemoryView as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::memoryview::MEMORYVIEW_TYPE as *const _ as usize,
        &[
            (
                "view",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, view),
                WORD,
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "w_hash",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, w_hash),
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "released",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, released),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "exports",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, exports),
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "w_weakreflifeline",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, w_weakreflifeline),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "restricted",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, restricted),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "owns_export",
                std::mem::offset_of!(pyre_object::memoryview::W_MemoryView, owns_export),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
        ],
        "W_MemoryView",
        "memoryview::W_MemoryView",
    )
});

/// `descriptor.py W_Super` field layout — `w_starttype`, `w_objtype`,
/// `w_self`, plus the inherited header `PyObject.w_class`.
///
/// All three are plain mutable Ref slots: `descriptor.py` declares no
/// `_immutable_fields_` for the proxy, and nothing here needs one — the
/// emitted proxy ([`crate::helpers::emit_super_inline`]) is read back through
/// the same trace that wrote it, where the optimizer answers from the
/// `SetfieldGc` it already has.
///
/// The header entry is there for the same reason the `Method` group carries
/// one: the inline emit can escape a guard and be materialized, so the
/// inherited Python class has to be a proper virtual field of this group.
static W_SUPER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::descriptor::{W_SUPER_GC_TYPE_ID, W_SUPER_OBJECT_SIZE, W_Super};
    let field = |key, offset| (key, offset, WORD, Type::Ref, false, false, false);
    build_object_descr_group_with_def_path(
        W_SUPER_OBJECT_SIZE,
        W_SUPER_GC_TYPE_ID,
        &pyre_object::descriptor::SUPER_TYPE as *const _ as usize,
        &[
            field("super_type", core::mem::offset_of!(W_Super, super_type)),
            field("obj_type", core::mem::offset_of!(W_Super, obj_type)),
            field("obj", core::mem::offset_of!(W_Super, obj)),
            field("w_class", pyre_object::pyobject::W_CLASS_OFFSET),
        ],
        "W_Super",
        "descriptor::W_Super",
    )
});

static W_LIST_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    // Upstream `rpython/rtyper/lltypesystem/rlist.py:116`
    //     GcStruct("list", ("length", Signed), ("items", Ptr(ITEMARRAY)))
    // The parity-field pair is `(length, items)`. `strategy` is
    // `W_ListObject.strategy`; `items` is its erased `lstorage`.
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_ListObject>(),
        W_LIST_GC_TYPE_ID,
        &pyre_object::pyobject::LIST_TYPE as *const _ as usize,
        // Payload order is host offset order so listed `index_in_parent`
        // is the position (`heaptracker.py get_fielddescr_index_in`).
        &[
            // rlist.py `("length", Signed)`. Mutable: Object-strategy
            // push/pop/insert/remove/drain update it.
            (
                // `length` is a `usize` (8 bytes on 64-bit, 4 on wasm32). A
                // hardcoded 8 makes `GetfieldGcI` read the adjacent `items`
                // pointer into the high half on wasm32 → a garbage length →
                // out-of-bounds list access. Same fix as `str_len_descr`; the
                // `usize`/pointer fields below follow suit (the `Type::Ref`
                // fields are safe — read at pointer width regardless of size).
                "length",
                std::mem::offset_of!(W_ListObject, length),
                std::mem::size_of::<usize>(),
                Type::Int,
                false,
                false,
                false,
            ),
            // `W_ListObject.lstorage`, the erased storage of the current
            // strategy: `Ptr(GcArray(T))` with T from the strategy, or the
            // state box of Size / SimpleRange / Range. Mutable: re-pointed
            // when the storage is reallocated or the strategy switches.
            (
                "items",
                std::mem::offset_of!(W_ListObject, items),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                // `W_ListObject.strategy` is MUTABLE: `switch_to_object_strategy`
                // flips it from Integer/Float to Object when an
                // incompatible item is stored. A trace that folded
                // `strategy == Float` at trace-time into a constant would
                // then read the switched `items` block as `GcArray(Float)`
                // — the spectral_norm n=10 SIGSEGV root cause.
                //
                // Upstream PyPy handles this with a quasi-immutable flag
                // + invalidate_compiled_code hook on strategy change;
                // pyre has no such hook yet, so `strategy` stays
                // plain-mutable. TODO — strategy split itself
                // is a pyre-only adaptation vs rlist.py.
                "strategy",
                std::mem::offset_of!(W_ListObject, strategy),
                1,
                Type::Int,
                false,
                false,
                false,
            ),
            // The inline list emit can escape through an exception's args_w
            // slot and be materialized.  Track the inherited Python class in
            // the same parent group as tuple objects so its SetfieldGc is a
            // proper virtual field and materialization reproduces w_list_new.
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_ListObject",
        "listobject::W_ListObject",
    )
});

static W_TUPLE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    // `pypy/objspace/std/tupleobject.py` `W_TupleObject` stores
    // `wrappeditems: list` with `_immutable_fields_ =
    // ['wrappeditems[*]']`. After translation this becomes
    // `Ptr(GcArray(OBJECTPTR))`; `wrappeditems[*]` flows into both
    // the field descr (`immutable: true`) AND the GcArray contents
    // (read via `getfield_gc_pure_r`). Length comes from the GcArray
    // header via `arraylen_gc(items_block)` — no inline length cache.
    // Python 3.14's mutable-once `hash` cache is the intentional version
    // delta from that PyPy layout.
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_TupleObject>(),
        W_TUPLE_GC_TYPE_ID,
        &pyre_object::pyobject::TUPLE_TYPE as *const _ as usize,
        // Payload order is host offset order so listed `index_in_parent`
        // is the position (`heaptracker.py get_fielddescr_index_in`).
        &[
            (
                "hash",
                std::mem::offset_of!(W_TupleObject, hash),
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            // `Ptr(GcArray(OBJECTPTR))` — wrappeditems body. Immutable.
            (
                "wrappeditems",
                std::mem::offset_of!(W_TupleObject, wrappeditems),
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_TupleObject",
        "tupleobject::W_TupleObject",
    )
});

static SPECIALISED_TUPLE_II_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    // `specialisedtupleobject.py cls` `_immutable_fields_ = ['value0',
    // 'value1']` — both fields immutable. Inline-field shape, no array
    // indirection.
    use pyre_object::specialisedtupleobject::*;
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_SpecialisedTupleObject_ii>(),
        SPECIALISED_TUPLE_II_GC_TYPE_ID,
        &SPECIALISED_TUPLE_II_TYPE as *const _ as usize,
        &[
            (
                "value0",
                SPECIALISED_TUPLE_II_VALUE0_OFFSET,
                8,
                Type::Int,
                true,
                true,
                false,
            ),
            (
                "value1",
                SPECIALISED_TUPLE_II_VALUE1_OFFSET,
                8,
                Type::Int,
                true,
                true,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "hash",
                std::mem::offset_of!(W_SpecialisedTupleObject_ii, hash),
                8,
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_SpecialisedTupleObject_ii",
        "specialisedtupleobject::W_SpecialisedTupleObject_ii",
    )
});

static SPECIALISED_TUPLE_FF_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::specialisedtupleobject::*;
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_SpecialisedTupleObject_ff>(),
        SPECIALISED_TUPLE_FF_GC_TYPE_ID,
        &SPECIALISED_TUPLE_FF_TYPE as *const _ as usize,
        &[
            (
                "value0",
                SPECIALISED_TUPLE_FF_VALUE0_OFFSET,
                8,
                Type::Float,
                false,
                true,
                false,
            ),
            (
                "value1",
                SPECIALISED_TUPLE_FF_VALUE1_OFFSET,
                8,
                Type::Float,
                false,
                true,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "hash",
                std::mem::offset_of!(W_SpecialisedTupleObject_ff, hash),
                8,
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_SpecialisedTupleObject_ff",
        "specialisedtupleobject::W_SpecialisedTupleObject_ff",
    )
});

static SPECIALISED_TUPLE_OO_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::specialisedtupleobject::*;
    build_object_descr_group_with_def_path(
        std::mem::size_of::<W_SpecialisedTupleObject_oo>(),
        SPECIALISED_TUPLE_OO_GC_TYPE_ID,
        &SPECIALISED_TUPLE_OO_TYPE as *const _ as usize,
        &[
            (
                "value0",
                SPECIALISED_TUPLE_OO_VALUE0_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "value1",
                SPECIALISED_TUPLE_OO_VALUE1_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "hash",
                std::mem::offset_of!(W_SpecialisedTupleObject_oo, hash),
                8,
                Type::Int,
                true,
                false,
                false,
            ),
        ],
        "W_SpecialisedTupleObject_oo",
        "specialisedtupleobject::W_SpecialisedTupleObject_oo",
    )
});

/// The `[capacity][items…]` header shared by every list/tuple backing block.
///
/// Headerless, and both halves of that are load-bearing.
/// `items_block_capacity_descr()` is the capacity read for all three list
/// strategies, whose blocks carry three different runtime tids
/// (`GC_INT_ARRAY_GC_TYPE_ID`,
/// `GC_FLOAT_ARRAY_GC_TYPE_ID`, `PY_OBJECT_ARRAY_GC_TYPE_ID`), so one descr fronting
/// them can name none; and `alloc_items_block`, the `PYRE_GC_ITEMSBLOCK=0` and
/// no-hook fallback, hands back a `std::alloc` block with no `GcHeader` at all.
/// Either way the loaded pointer must never reach `GUARD_GC_TYPE`, which reads
/// at `ref - GcHeader::SIZE`.
///
/// Leaving the type id at 0 does not express that on its own: the flag
/// `StructPtrInfo::make_guards` (`optimizeopt/info.rs`) consults is
/// `headerless`, and an unstamped gc-managed descr is one a second producer for
/// this key can have a collector identity stamped onto
/// (`GcCache::register_unresolved_struct_tids`).
static ITEMS_BLOCK_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_headerless_object_descr_group_with_def_path(
        pyre_object::object_array::ITEMS_BLOCK_ITEMS_OFFSET,
        &[(
            "capacity",
            pyre_object::object_array::ITEMS_BLOCK_LEN_OFFSET,
            std::mem::size_of::<usize>(),
            Type::Int,
            false,
            true,
            false,
        )],
        "ItemsBlock",
        "object_array::ItemsBlock",
    )
});

// The RPython `tuple2` returned by `rbigint.divmod` / `int_divmod`
// (`rbigint.py` `divmod` / `int_divmod`). Not a PyObject — no vtable, and the
// trace never NEWs one: it arrives as an elidable's result and is only read.
//
// Headerless, because `alloc_rbigint_pair_nursery_collecting` ends in
// `malloc_raw` when the collector has no tid for the pair or the nursery
// cannot satisfy the request, so a loaded pointer may have no `GcHeader` for
// `GUARD_GC_TYPE` to read.
//
// Both fields are `Type::Ref`, which is what puts them in `gc_fielddescrs`, and
// both are immutable, so the two reads CSE the way upstream's pair of
// `getfield_gc_r` off one `call_pure_r` does.
static RBIGINT_PAIR_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_headerless_object_descr_group_with_def_path(
        pyre_object::longobject::BIGINT_PAIR_SIZE,
        &[
            (
                "item0",
                pyre_object::longobject::BIGINT_PAIR_ITEM0_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "item1",
                pyre_object::longobject::BIGINT_PAIR_ITEM1_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                true,
                false,
            ),
        ],
        "RBigIntPair",
        "rbigint::RBigIntPair",
    )
});

// `pyframe.py FrameDebugData` — the payload behind `self.getorcreatedebug()`.
// Not a PyObject — no vtable. A *loaded* pointer arrives as the `debugdata`
// virtualizable field and is only read through this group. A payload the
// trace allocates itself (`OpCode::New`) uses
// [`frame_debug_data_alloc_size_descr`], which shares these FieldDescrs.
//
// Headerless, because `getorcreate_debug_data` falls back to `malloc_raw`
// whenever the owning frame is not collector-owned, so a loaded pointer may
// have no `GcHeader` to read.  A headered declaration has
// `StructPtrInfo::make_guards` certify the loaded pointer against a type id
// the GcCache mints from the structural key, which names nothing in the
// collector's type table and so fails on every check.
//
// `heaptracker.py all_fielddescrs` walks every `STRUCT._names` leaf, and
// `descr.py get_field_descr` caches one FieldDescr per `(STRUCT, fieldname)`.
// A subset list lets kind-0 parent layouts (the same `path_hash` STRUCT)
// name a leaf the declared group never minted; `descr_from_set_member` then
// sees a published size without a unique field and reports Ambiguous.
// Every field is mutable (`pyframe.py FrameDebugData` has no
// `_immutable_fields_`).
static FRAME_DEBUG_DATA_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::pyframe::FrameDebugData;
    build_headerless_object_descr_group_with_def_path(
        pyre_interpreter::pyframe::FRAME_DEBUG_DATA_SIZE,
        &[
            (
                "w_globals",
                pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_GLOBALS_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_locals",
                pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_LOCALS_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_extra_locals",
                pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_EXTRA_LOCALS_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_f_trace",
                pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_F_TRACE_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            // `pyframe.py FrameDebugData.is_being_profiled`. Mutable:
            // `executioncontext.py setprofile` writes it on every live
            // frame.
            (
                "is_being_profiled",
                std::mem::offset_of!(FrameDebugData, is_being_profiled),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "is_in_line_tracing",
                std::mem::offset_of!(FrameDebugData, is_in_line_tracing),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "f_trace_lines",
                std::mem::offset_of!(FrameDebugData, f_trace_lines),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "f_trace_opcodes",
                std::mem::offset_of!(FrameDebugData, f_trace_opcodes),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "instr_prev_plus_one",
                std::mem::offset_of!(FrameDebugData, instr_prev_plus_one),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "f_lineno",
                std::mem::offset_of!(FrameDebugData, f_lineno),
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "hidden_operationerr",
                std::mem::offset_of!(FrameDebugData, hidden_operationerr),
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "FrameDebugData",
        "pyframe::FrameDebugData",
    )
});

/// Size index for a trace-allocated `FrameDebugData`. Bit 27 sits inside
/// the size mask and no struct is 128MB, so it cannot collide with a
/// size-derived `SIZE_DESCR_TAG | size` index. Field indices stay the
/// headerless group's: `set_parent_descr` is not called on the shared Arcs.
const FRAME_DEBUG_DATA_ALLOC_SIZE_INDEX: u32 = SIZE_DESCR_TAG | 0x0800_0001;

/// Headered SizeDescr used ONLY as the `OpCode::New` descr for a
/// `FrameDebugData` the trace allocates itself. The headerless group above
/// stays the descr for a *loaded* payload (`malloc_raw` may omit a
/// `GcHeader`). This descr is the allocation descr for a payload that is a
/// GC object (`pyframe.py getorcreatedebug` allocates a GC `FrameDebugData`).
/// Same FieldDescr Arcs as [`FRAME_DEBUG_DATA_DESCR_GROUP`], so `SetfieldGc` /
/// `GetfieldGc` through `frame_debug_data_*_descr()` apply to it and the
/// optimizer's virtual-struct fields line up.
///
/// Two descrs exist for one STRUCT: a loaded payload may be `malloc_raw`
/// (no `GcHeader`), while the trace-allocated one is a GC object. This
/// descr is registered under `path_hash("pyframe::FrameDebugData.gc")` so
/// `register_keyed_size` does not overwrite the headerless group's
/// `FrameDebugData` / `pyframe::FrameDebugData` slots. `bh_new` serializes
/// that `cache_key`; `resolve_gc_tid` maps it to tid 98 the way the
/// stringbuilder descr's key reaches its tid.
///
/// `descr.py get_size_descr(gccache, STRUCT, vtable)` cache-or-mint on
/// `cache[STRUCT]`. Field Arcs are `heaptracker.py all_fielddescrs` of
/// the headerless group.
pub fn frame_debug_data_alloc_size_descr() -> DescrRef {
    LazyLock::force(&FRAME_DEBUG_DATA_DESCR_GROUP);
    let mut gc = majit_ir::descr::gc_cache().lock();
    let cache_key = majit_ir::descr::path_hash("pyframe::FrameDebugData.gc");
    let key = majit_ir::descr::LLType::Struct(cache_key);
    if let Some(descr) = gc._cache_size.get(&key) {
        return descr.clone();
    }
    let fields = FRAME_DEBUG_DATA_DESCR_GROUP
        .size_descr
        .all_fielddescrs()
        .to_vec();
    let mut sd = majit_ir::descr::SimpleSizeDescr::new(
        FRAME_DEBUG_DATA_ALLOC_SIZE_INDEX,
        pyre_interpreter::pyframe::FRAME_DEBUG_DATA_SIZE,
        pyre_interpreter::pyframe::FRAME_DEBUG_DATA_GC_TYPE_ID,
    );
    sd.set_cache_key(cache_key);
    sd.set_gc_managed(true);
    sd.set_headerless(false);
    let sd = sd.with_all_fielddescrs(fields);
    let descr = Arc::new(sd) as DescrRef;
    gc.register_keyed_size(key.clone(), descr.clone());
    gc._cache_size.get(&key).cloned().unwrap_or(descr)
}

// `pypy/objspace/std/sliceobject.py` `W_SliceObject._immutable_fields_ =
// ['w_start', 'w_stop', 'w_step']` — all three Ref fields are immutable
// once `__init__` runs.  The `space.newslice(w_start, w_end, w_step)` JIT
// shape allocates the W_SliceObject inline so the optimizer can virtualize
// the three SetfieldGc writes when the slice never escapes (per
// `optimizeopt/virtualize.py optimize_NEW_WITH_VTABLE`).
static W_SLICE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::sliceobject::*;
    build_object_descr_group_with_def_path(
        W_SLICE_OBJECT_SIZE,
        W_SLICE_GC_TYPE_ID,
        &pyre_object::sliceobject::SLICE_TYPE as *const _ as usize,
        &[
            (
                "w_start",
                SLICE_START_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_stop",
                SLICE_STOP_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
            (
                "w_step",
                SLICE_STEP_OFFSET,
                WORD,
                Type::Ref,
                false,
                true,
                false,
            ),
        ],
        "W_SliceObject",
        "sliceobject::W_SliceObject",
    )
});

/// The factory prepends the nested `w_class` leaf (`heaptracker.py
/// all_fielddescrs` recurses into the inlined `PyObject` header and skips
/// only Void and `typeptr`). The payload rows follow `PyFrame` declaration
/// order, so the listed position is `index_in_parent`
/// (`heaptracker.py get_fielddescr_index_in`). The virtualizable token is
/// `llmemory.GCREF` (`VirtualizableInstanceRepr._setup_repr_llfields`), so
/// it is a `Type::Ref` row of `gc_fielddescrs` and `clear_gc_fields` zeroes
/// it.
static PYFRAME_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    let group = build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_interpreter::pyframe::PyFrame>(),
        PYFRAME_GC_TYPE_ID,
        // `NewWithVtable` writes this typeptr at `cpu.vtable_offset`
        // (`OB_TYPE_OFFSET = 0`), populating the frame's `ob_header.ob_type`
        // so a JIT-built inline callee frame carries the same `frame` type
        // tag as a `FrameBox`-constructed one.
        &pyre_interpreter::pyframe::FRAME_TYPE as *const _ as usize,
        &[
            (
                "pycode",
                crate::frame_layout::PYFRAME_PYCODE_OFFSET,
                WORD,
                Type::Ref,
                true,
                false,
                false,
            ),
            (
                "locals_cells_stack_w",
                crate::frame_layout::PYFRAME_LOCALS_CELLS_STACK_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "valuestackdepth",
                crate::frame_layout::PYFRAME_VALUESTACKDEPTH_OFFSET,
                // `usize`, not a fixed 64-bit int.  The other `Type::Int`
                // fields in this table are all `i64`, so 8 is right for
                // them; this one and `last_instr` below are the two that
                // are a machine word wide.  A literal 8 makes the store a
                // byte pair too wide on a 32-bit target, and the overrun
                // lands on `last_instr`, which sits immediately after it.
                std::mem::size_of::<usize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "last_instr",
                crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET,
                // `isize` — see the width note on `valuestackdepth` above.
                std::mem::size_of::<isize>(),
                Type::Int,
                true,
                false,
                false,
            ),
            // `pyframe.py PyFrame.escaped` and its neighbours live in one `u8`, so
            // the traced `mark_as_escaped` is a byte-wide read-or-write, not a
            // word store.  Appended after the named accessors that address
            // this group by index.
            (
                "flags",
                crate::frame_layout::PYFRAME_FLAGS_OFFSET,
                std::mem::size_of::<u8>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "failed_attr_cleanup",
                crate::frame_layout::PYFRAME_FAILED_ATTR_CLEANUP_OFFSET,
                std::mem::size_of::<u8>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "debugdata",
                crate::frame_layout::PYFRAME_DEBUGDATA_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "vable_token",
                crate::frame_layout::PYFRAME_VABLE_TOKEN_OFFSET,
                std::mem::size_of::<usize>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "f_generator_wref",
                crate::frame_layout::PYFRAME_F_GENERATOR_WREF_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_yielding_from",
                crate::frame_layout::PYFRAME_W_YIELDING_FROM_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "f_backref",
                crate::frame_layout::PYFRAME_F_BACKREF_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_builtin",
                crate::frame_layout::PYFRAME_W_BUILTIN_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "PyFrame",
        "pyframe::PyFrame",
    );
    group
});

impl Descr for PyreSizeDescr {
    fn index(&self) -> u32 {
        SIZE_DESCR_TAG | (self.obj_size as u32 & 0x0FFF_FFFF)
    }

    fn as_size_descr(&self) -> Option<&dyn SizeDescr> {
        Some(self)
    }
}

impl SizeDescr for PyreSizeDescr {
    fn size(&self) -> usize {
        self.obj_size
    }

    fn type_id(&self) -> u32 {
        self.type_id
    }

    /// Line-by-line equivalent of the `descr.py get_size_descr` cache
    /// identity: the slot key published by `register_keyed_size` (currently
    /// `path_hash_stripped_crate(module_path!(), bare_name)` —
    /// i.e. the def-path `path_hash("module::Bare")`). Returns the value
    /// computed by `__majit_type_id()` at macro publish time and stored in
    /// the instance slot. The reverse reader `bh_size_spec_from_descr` puts
    /// this value in `BhSizeSpec.type_id`, and `simple_descr_group_from_bh_size`
    /// round-trips to the publish slot as `LLType::Struct(spec.type_id)`.
    /// `type_id` (dense GC tid) and `cache_key` (structural identity) follow
    /// the split contract in the `SizeDescr::cache_key` trait doc.
    fn cache_key(&self) -> u64 {
        self.cache_key
    }

    fn vtable(&self) -> usize {
        self.vtable
    }

    fn w_class_obj(&self) -> Option<i64> {
        w_class_obj_for_vtable(self.vtable)
    }

    fn is_immutable(&self) -> bool {
        false
    }
    fn all_fielddescrs(&self) -> &[Arc<dyn FieldDescr>] {
        &self.all_fielddescrs
    }
    fn gc_fielddescrs(&self) -> &[Arc<dyn FieldDescr>] {
        &self.gc_fielddescrs
    }
    /// descr.py SizeDescr.is_object: every PyreSizeDescr that ships a
    /// vtable corresponds to a Python object (W_IntObject / W_ListObject /
    /// W_IntRangeIterator / …). `ensure_ptr_info_arg0` (optimizer.py)
    /// uses this to dispatch InstancePtrInfo vs StructPtrInfo.
    fn is_object(&self) -> bool {
        self.vtable != 0
    }
}

/// Empty-struct fallback for `BhDescr::Size` decode (`make_descr_from_bh`).
/// RPython `descr.py init_size_descr` records an empty
/// `all_fielddescrs` list when the underlying STRUCT has no GC fields, so
/// the consumer-side decoder still needs a constructor that produces a
/// `PyreSizeDescr` with an empty field-list rather than refusing to build
/// one. Producers carrying a populated field-list go through
/// `simple_descr_group_from_bh_size` instead.
pub fn make_size_descr_with_type_and_vtable(
    obj_size: usize,
    type_id: u32,
    vtable: usize,
) -> DescrRef {
    // Empty fielddescr fallback — where the `BhDescr::Size` decoder is
    // called with no structural-identity carrier. `cache_key = 0` is safe
    // on round-trip because the no-identity branch of
    // `simple_descr_group_from_bh_size` treats each call as distinct.
    Arc::new(PyreSizeDescr {
        obj_size,
        type_id,
        cache_key: 0,
        vtable,
        all_fielddescrs: Vec::new(),
        gc_fielddescrs: Vec::new(),
    })
}

/// Synthetic `len` field descriptor matching upstream
/// `descr.py FieldDescr("len", ofs, WORD, FLAG_SIGNED)`. Lives at
/// offset 0 of the `Ptr(GcArray(T))` block (FixedObjectArray /
/// pyobject_gcarray layout): items start at `base_size`, so the word
/// before items is the length header. Stored as
/// `SimpleArrayDescr.lendescr` so `gen_initialize_len`
/// (`rewrite.py:565,572`) emits the runtime length store after
/// `CallMallocNurseryVarsize`.
fn array_lendescr_at_offset(offset: usize) -> DescrRef {
    array_lendescr_at_offset_for(unique_anon_array_key(), offset)
}

fn array_lendescr_at_offset_for(array_key: u64, offset: usize) -> DescrRef {
    majit_ir::descr::gc_cache()
        .lock()
        .get_field_arraylen_descr(majit_ir::descr::LLType::Array(array_key), offset)
}

/// Lift `Option<usize>` ↔ `Option<DescrRef>` so `make_array_descr*`
/// callers express nolength/length-prefixed shapes directly. PyPy
/// `descr.py:359-362` decides this from
/// `ARRAY_INSIDE._hints.get('nolength', False)`; the explicit
/// `Option<usize>` is the structural equivalent.
fn maybe_array_lendescr_at_offset(len_offset: Option<usize>) -> Option<DescrRef> {
    len_offset.map(array_lendescr_at_offset)
}

/// Create a fresh ARRAY descriptor without identity carrier.
///
/// `len_offset`: `None` for the `nolength=True` shape (descr.py:360);
/// `Some(off)` for length-prefixed layouts (descr.py:362).
///
/// PyPy `descr.py get_array_descr(gccache, ARRAY)` keys
/// `_cache_array[ARRAY_OR_STRUCT]` on the ARRAY object identity, never
/// on its structural shape — two distinct lltype ARRAYs that share
/// `(base_size, item_size, item_type, signed, len_offset)` get
/// distinct `ArrayDescr` Arcs.  Pyre's no-identity-carrier callers
/// (this function: `array_type_id = None`, `type_id = 0`) cannot
/// participate in the keyed cache because they have no ARRAY-object
/// surrogate to hash; the orthodox behaviour is therefore "each call
/// is a distinct ARRAY" — mint fresh `SimpleArrayDescr` per call so
/// shape-coincident-but-logically-distinct ARRAYs receive distinct
/// `descr_id` slots.  Callers that need singleton semantics
/// (`int_array_descr`, `float_array_descr`, `pyobject_array_descr`,
/// …) route through [`make_array_descr_with_full_id`] with a stable
/// identity string instead — the keyed cache canonicalises by that
/// string.
pub fn make_array_descr(
    base_size: usize,
    item_size: usize,
    len_offset: Option<usize>,
    item_type: Type,
    signed: bool,
) -> DescrRef {
    let descr_id = alloc_array_descr_id();
    // No identity carrier — fresh mint per call (cache_key = 0 means "no
    // cache slot").  Single flag-bearing `SimpleArrayDescr` (descr.py ArrayDescr);
    // index carries the content-addressed `ARRAY_DESCR_TAG | descr_id`.
    let index = ARRAY_DESCR_TAG | (descr_id & 0x0FFF_FFFF);
    let mut array_descr = majit_ir::descr::SimpleArrayDescr::with_flag(
        index,
        base_size,
        item_size,
        0,
        item_type,
        runtime_array_flag(item_type, signed),
    );
    array_descr.lendescr = maybe_array_lendescr_at_offset(len_offset);
    Arc::new(array_descr)
}

pub fn make_array_descr_with_type(
    base_size: usize,
    item_size: usize,
    type_id: u32,
    len_offset: Option<usize>,
    item_type: Type,
    signed: bool,
    is_gc_managed: bool,
) -> DescrRef {
    get_or_create_array_descr(
        base_size,
        item_size,
        type_id,
        item_type,
        signed,
        len_offset,
        is_gc_managed,
    )
}

/// Bridge-only factory that threads the codewriter's `array_type_id`
/// (`majit-translate::codewriter::call::DescrIndexRegistry::array_index`
/// key) into `ArrayDescrKey` so two BhDescr::Array entries with
/// identical structural fields but different lltype spellings receive
/// distinct registry slots — matching upstream
/// `gccache._cache_array[ARRAY_OR_STRUCT]` (`descr.py get_array_descr`).
///
/// `is_gc_managed` is `ARRAY._gckind` (`cpu.arraydescrof(rffi.CArray(TYPE))`
/// is raw).
pub fn make_array_descr_with_full_id(
    base_size: usize,
    item_size: usize,
    type_id: u32,
    len_offset: Option<usize>,
    item_type: Type,
    signed: bool,
    array_type_id: Option<String>,
    load_is_acquire: bool,
    is_gc_managed: bool,
) -> DescrRef {
    get_or_create_array_descr_with_full_id(
        base_size,
        item_size,
        type_id,
        item_type,
        signed,
        len_offset,
        array_type_id,
        load_is_acquire,
        is_gc_managed,
        0,
    )
}

// Range iterator field descriptors.

use pyre_object::complexobject::{
    COMPLEX_IMAG_OFFSET, COMPLEX_REAL_OFFSET, W_COMPLEX_GC_TYPE_ID, W_ComplexObject,
};
use pyre_object::floatobject::{FLOAT_FLOATVAL_OFFSET, W_FloatObject};
use pyre_object::functional::{
    RANGE_ITER_CURRENT_OFFSET, RANGE_ITER_ONE_ARG_CURRENT_OFFSET, RANGE_ITER_ONE_ARG_STOP_OFFSET,
    RANGE_ITER_REMAINING_OFFSET, RANGE_ITER_STEP_OFFSET, RANGE_ITER_STEP_ONE_CURRENT_OFFSET,
    RANGE_ITER_STEP_ONE_START_OFFSET, RANGE_ITER_STEP_ONE_STOP_OFFSET, RANGE_LENGTH_OFFSET,
    RANGE_PROMOTE_STEP_OFFSET, RANGE_START_OFFSET, RANGE_STEP_OFFSET, RANGE_STOP_OFFSET, W_Range,
};
#[cfg(test)]
use pyre_object::interp_exceptions::W_BASE_EXCEPTION_GC_PTR_OFFSETS;
use pyre_object::interp_exceptions::{
    EXC_ARGS_W_OFFSET, EXC_EXTENDED_USER_MAP_OFFSET, EXC_EXTENDED_USER_STORAGE_OFFSET,
    EXC_KIND_COUNT, EXC_KIND_OFFSET, EXC_SUPPRESS_CONTEXT_OFFSET, EXC_USER_MAP_OFFSET,
    EXC_USER_STORAGE_OFFSET, EXC_W_ATTR_OBJ_OFFSET, EXC_W_CAUSE_OFFSET, EXC_W_CODE_OFFSET,
    EXC_W_CONTEXT_OFFSET, EXC_W_DICT_OFFSET, EXC_W_ENCODING_OFFSET, EXC_W_END_OFFSET,
    EXC_W_ERRNO_OFFSET, EXC_W_FILENAME_OFFSET, EXC_W_FILENAME2_OFFSET,
    EXC_W_GROUP_EXCEPTIONS_OFFSET, EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET, EXC_W_GROUP_MESSAGE_OFFSET,
    EXC_W_IMPORT_MSG_OFFSET, EXC_W_IMPORT_NAME_FROM_OFFSET, EXC_W_IMPORT_PATH_OFFSET,
    EXC_W_NAME_OFFSET, EXC_W_OBJECT_OFFSET, EXC_W_REASON_OFFSET, EXC_W_START_OFFSET,
    EXC_W_STRERROR_OFFSET, EXC_W_SYNTAX_END_LINENO_OFFSET, EXC_W_SYNTAX_END_OFFSET_OFFSET,
    EXC_W_SYNTAX_FILENAME_OFFSET, EXC_W_SYNTAX_LINENO_OFFSET, EXC_W_SYNTAX_METADATA_OFFSET,
    EXC_W_SYNTAX_MSG_OFFSET, EXC_W_SYNTAX_OFFSET_OFFSET, EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET,
    EXC_W_SYNTAX_TEXT_OFFSET, EXC_W_TRACEBACK_OFFSET, EXC_W_VALUE_OFFSET, EXC_W_WINERROR_OFFSET,
    EXC_WRITTEN_OFFSET, ExcKind, W_BASE_EXCEPTION_SIZE, W_BASE_EXCEPTION_USER_GC_TYPE_ID,
    W_BASE_EXCEPTION_USER_SIZE, W_EXCEPTION_EXTENDED_GC_TYPE_ID, W_EXCEPTION_EXTENDED_SIZE,
    W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID, W_EXCEPTION_EXTENDED_USER_SIZE,
    exc_kind_canonical_is_user_layout, exc_kind_uses_extended_layout, exc_realbase_kind,
    exc_realbase_pytype,
};
use pyre_object::intobject::W_IntObject;
use pyre_object::pyobject::W_CLASS_OFFSET;
use pyre_object::{BOOL_INTVAL_OFFSET, INT_INTVAL_OFFSET, W_ListObject, W_TupleObject};
// Re-import the rest without duplication
use pyre_object::{COMPLEX_TYPE, FLOAT_TYPE, INT_TYPE};

/// `descr.py get_field_descr(gccache, PyObject, 'w_class')` — one Arc,
/// cached by `(STRUCT, fieldname)`, and the leaf
/// `heaptracker.all_fielddescrs` appends when it recurses into the
/// inlined header. `heap.py` keys `cached_fields` by descr identity.
fn shared_pyobject_w_class_descr_in(
    gc: &mut majit_ir::descr::GcCache,
) -> Arc<majit_ir::descr::SimpleFieldDescr> {
    use majit_ir::descr::{ArrayFlag, FieldlessShell, LLType, path_hash};
    let size = std::mem::size_of::<pyre_object::pyobject::PyObject>();
    let key = LLType::Struct(path_hash("pyobject::PyObject"));
    let parent = gc.get_size_descr_fieldless(
        key.clone(),
        size,
        0,
        false,
        FieldlessShell::HostGroupPending,
    );
    let fd = gc.get_field_descr_declaring(
        key.clone(),
        "w_class",
        Some("PyObject.w_class"),
        pyre_object::pyobject::W_CLASS_OFFSET,
        WORD,
        Type::Ref,
        false,
        false,
        ArrayFlag::Pointer,
        OBJECT_W_CLASS_INDEX,
        false,
        Some(0),
        Some(true),
        false,
        false,
    );
    // `descr.py get_size_descr` assigns `heaptracker.all_fielddescrs(STRUCT)`
    // onto the SizeDescr it mints; `typeptr` (`ob_type`) is skipped, which
    // leaves `w_class` alone at index 0, as the leaf's `index_in_parent` says.
    if parent
        .as_size_descr()
        .is_some_and(|sd| sd.all_fielddescrs().is_empty())
    {
        let listed = majit_ir::descr::SimpleSizeDescr::new(u32::MAX, size, 0)
            .with_all_fielddescrs(vec![fd.clone() as Arc<dyn FieldDescr>]);
        gc.register_keyed_size(key, Arc::new(listed));
    }
    fd
}

fn inherited_w_class_gc_edge() -> Arc<dyn FieldDescr> {
    let mut gc = majit_ir::descr::gc_cache().lock();
    shared_pyobject_w_class_descr_in(&mut gc)
}

/// The single `w_class` field descriptor for the shared `PyObject` header.
///
/// `descr.py get_field_descr` caches on `(STRUCT, fieldname)`, so a
/// given field is one object for the whole run and every consumer compares it
/// by identity: `heap.py` keys `cached_fields` by the descriptor itself
/// (`heap.rs`'s `cached_field_pos_for_descr` matches on `descr_identity`), and
/// so do the short-preamble export and `force_from_effectinfo`.
pub fn w_class_descr() -> DescrRef {
    let mut gc = majit_ir::descr::gc_cache().lock();
    shared_pyobject_w_class_descr_in(&mut gc) as DescrRef
}

/// The canonical `w_class` (Python class object) for instances of the type
/// `vtable` names — `get_instantiate(vtable_type)`. Read live (not cached at
/// construction) since the type objects are installed after the descrs are
/// built. `None` before `init_typeobjects()` runs.
///
/// Registered as majit's [`majit_ir::descr::WClassObjFn`] so the generic
/// `SimpleSizeDescr` — which every runtime PyObject group and every
/// blackhole-dispatch size descr is built as — answers `w_class_obj` the same
/// way `PyreSizeDescr` does. Without it `OptVirtualize` cannot fold the
/// `w_class` header read off a `new_with_vtable` virtual and forces the
/// virtual instead.
pub fn w_class_obj_for_vtable(vtable: usize) -> Option<i64> {
    if vtable == 0 {
        return None;
    }
    // A `JitVirtualRef` names itself with a type tag, not a `PyType` address,
    // and has no `w_class` to answer with — reading the tag as a type would
    // dereference a constant.
    if vtable == majit_metainterp::virtualref::JIT_VIRTUAL_REF_VTABLE as usize {
        return None;
    }
    let tp = vtable as *const pyre_object::pyobject::PyType;
    let w_class = unsafe { pyre_object::pyobject::get_instantiate(&*tp) };
    if w_class.is_null() {
        None
    } else {
        Some(w_class as i64)
    }
}

/// Alias for backward compatibility — same as w_class_descr().
pub fn instance_w_type_descr() -> DescrRef {
    w_class_descr()
}

/// Field descriptor for `W_IntRangeStepOneIterator.current` (i64, signed).
pub fn range_iter_step_one_current_descr() -> DescrRef {
    field_descr_from_group(&RANGE_ITER_STEP_ONE_DESCR_GROUP, 0)
}

/// Field descriptor for `W_IntRangeStepOneIterator.stop` (i64, immutable).
pub fn range_iter_step_one_stop_descr() -> DescrRef {
    field_descr_from_group(&RANGE_ITER_STEP_ONE_DESCR_GROUP, 1)
}

/// Field descriptor for `W_IntRangeStepOneIterator.start` (i64, immutable).
pub fn range_iter_step_one_start_descr() -> DescrRef {
    field_descr_from_group(&RANGE_ITER_STEP_ONE_DESCR_GROUP, 2)
}

/// Field descriptor for `W_IntRangeOneArgIterator.current` (i64, signed).
pub fn range_iter_one_arg_current_descr() -> DescrRef {
    field_descr_from_group(&RANGE_ITER_ONE_ARG_DESCR_GROUP, 0)
}

/// Field descriptor for `W_IntRangeOneArgIterator.stop` (i64, immutable).
pub fn range_iter_one_arg_stop_descr() -> DescrRef {
    field_descr_from_group(&RANGE_ITER_ONE_ARG_DESCR_GROUP, 1)
}

/// Field descriptor for `W_SeqIterObject.seq`.
pub fn seq_iter_seq_descr() -> DescrRef {
    field_descr_from_group(&SEQ_ITER_DESCR_GROUP, 0)
}

/// Field descriptor for `W_SeqIterObject.index`.
pub fn seq_iter_index_descr() -> DescrRef {
    field_descr_from_group(&SEQ_ITER_DESCR_GROUP, 1)
}

/// `iterobject.py W_FastListIterObject.w_seq`.
pub fn list_iter_seq_descr() -> DescrRef {
    field_descr_from_group(&LIST_ITER_DESCR_GROUP, 0)
}

/// `iterobject.py W_FastListIterObject.index`.
pub fn list_iter_index_descr() -> DescrRef {
    field_descr_from_group(&LIST_ITER_DESCR_GROUP, 1)
}

/// `FrameLocalsProxy.w_frame`.
pub fn frame_locals_proxy_w_frame_descr() -> DescrRef {
    field_descr_from_group(&FRAME_LOCALS_PROXY_DESCR_GROUP, 0)
}

/// Field descriptor for `W_TupleIterObject.seq`.
pub fn tuple_iter_seq_descr() -> DescrRef {
    field_descr_from_group(&TUPLE_ITER_DESCR_GROUP, 0)
}

/// Field descriptor for `W_TupleIterObject.index`.
pub fn tuple_iter_index_descr() -> DescrRef {
    field_descr_from_group(&TUPLE_ITER_DESCR_GROUP, 1)
}

/// Field descriptor for `W_FastUnicodeIterObject.seq`.
pub fn fast_unicode_iter_seq_descr() -> DescrRef {
    field_descr_from_group(&FAST_UNICODE_ITER_DESCR_GROUP, 0)
}

/// Field descriptor for `W_FastUnicodeIterObject.index`.
pub fn fast_unicode_iter_index_descr() -> DescrRef {
    field_descr_from_group(&FAST_UNICODE_ITER_DESCR_GROUP, 1)
}

/// Field descriptor for `W_FastUnicodeIterObject.byteindex`.
pub fn fast_unicode_iter_byteindex_descr() -> DescrRef {
    field_descr_from_group(&FAST_UNICODE_ITER_DESCR_GROUP, 2)
}

/// Field descriptor for `W_StringIterObject.seq`.
pub fn string_iter_seq_descr() -> DescrRef {
    field_descr_from_group(&STRING_ITER_DESCR_GROUP, 0)
}

/// Field descriptor for `W_StringIterObject.index`.
pub fn string_iter_index_descr() -> DescrRef {
    field_descr_from_group(&STRING_ITER_DESCR_GROUP, 1)
}

/// Field descriptor for `W_StringIterObject.getitem_fn`.
pub fn string_iter_getitem_fn_descr() -> DescrRef {
    field_descr_from_group(&STRING_ITER_DESCR_GROUP, 2)
}

/// Immutable iterator-list edge of `functional.py W_Zip`.
pub fn zip_iterators_descr() -> DescrRef {
    field_descr_from_group(&W_ZIP_DESCR_GROUP, 0)
}

/// Mutable `strict` flag of `functional.py W_Zip` (`__setstate__`).
pub fn zip_strict_descr() -> DescrRef {
    field_descr_from_group(&W_ZIP_DESCR_GROUP, 1)
}

/// `_iteration_progress`, updated while one zip row is fetched.
pub fn zip_iteration_progress_descr() -> DescrRef {
    field_descr_from_group(&W_ZIP_DESCR_GROUP, 2)
}

/// Resolve one [`RANGE_DESCR_GROUP`] field by byte offset, so the accessors
/// below stay correct however the census is ordered.  They were positional
/// until `stop` joined the census and shifted every later slot.
fn range_field_descr(offset: usize) -> DescrRef {
    let parent = RANGE_DESCR_GROUP.size_descr.clone() as DescrRef;
    majit_ir::descr::field_descr_from_parent_by_offset(&parent, offset)
}

/// Field descriptor for `W_Range.start` (wrapped PyObjectRef).
pub fn range_start_descr() -> DescrRef {
    range_field_descr(RANGE_START_OFFSET)
}

/// Field descriptor for `W_Range.stop` (wrapped PyObjectRef).
pub fn range_stop_descr() -> DescrRef {
    range_field_descr(RANGE_STOP_OFFSET)
}

/// Field descriptor for `W_Range.step` (wrapped PyObjectRef).
pub fn range_step_descr() -> DescrRef {
    range_field_descr(RANGE_STEP_OFFSET)
}

/// Field descriptor for `W_Range.length` (wrapped PyObjectRef).
pub fn range_length_descr() -> DescrRef {
    range_field_descr(RANGE_LENGTH_OFFSET)
}

/// Field descriptor for `W_Range.promote_step` (one byte).
pub fn range_promote_step_descr() -> DescrRef {
    range_field_descr(RANGE_PROMOTE_STEP_OFFSET)
}

/// `Method.w_function` — the underlying function (`Function` or
/// `BuiltinFunction`) bound by `getattr(obj, name)`. Marked immutable
/// per `pypy/interpreter/function.py` `_Method._immutable_fields_`,
/// so reads survive cache invalidation across calls. Used by the
/// bound-method specialization in `call_callable_value`.
pub fn method_w_function_descr() -> DescrRef {
    field_descr_from_group(&W_METHOD_DESCR_GROUP, 0)
}

/// `function.py StaticMethod._immutable_fields_ = ['w_function?']` — the
/// callable a descriptor fold unwraps in place of invoking `__get__`.
/// The group row, so `fielddescrof(StaticMethod, "w_function")` returns the
/// same Arc (`descr.py get_field_descr`).
pub fn staticmethod_w_function_quasi_descr() -> DescrRef {
    field_descr_from_group_named(&*W_STATICMETHOD_DESCR_GROUP, "w_function")
}

/// Hidden `mutate_w_function` (`quasiimmut.py get_mutate_field_name` of pyre
/// `w_function`).
pub fn staticmethod_mutate_w_function_descr() -> DescrRef {
    field_descr_from_group_named(&*W_STATICMETHOD_DESCR_GROUP, "mutate_w_function")
}

/// The `function.py ClassMethod` twin of
/// [`staticmethod_w_function_quasi_descr`].
pub fn classmethod_w_function_quasi_descr() -> DescrRef {
    field_descr_from_group_named(&*W_CLASSMETHOD_DESCR_GROUP, "w_function")
}

/// Hidden `mutate_w_function` on `ClassMethod`.
pub fn classmethod_mutate_w_function_descr() -> DescrRef {
    field_descr_from_group_named(&*W_CLASSMETHOD_DESCR_GROUP, "mutate_w_function")
}

/// Resolve one [`FUNCTION_DESCR_GROUP`] field by byte offset, so the accessors
/// below stay correct however the census is ordered.
fn function_field_descr(offset: usize) -> DescrRef {
    let parent = FUNCTION_DESCR_GROUP.size_descr.clone() as DescrRef;
    majit_ir::descr::field_descr_from_parent_by_offset(&parent, offset)
}

/// `Function.defs_w` — the positional defaults the inline path reads.
/// `defs_w?[*]`, so the read is paired with `record_quasiimmut_field`.
pub fn function_defs_w_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_DEFS_W_OFFSET)
}

/// Live `Function.code` — the field `Function.getcode()` promotes
/// (`function.py jit.promote(self.code)`).  This is what identifies an
/// inlined body, so the inline lever guards it instead of the function object.
pub fn function_code_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_CODE_OFFSET)
}

/// Live `Function.w_func_globals_obj` — the namespace an inlined callee's
/// LOAD_GLOBAL folds against.
pub fn function_w_globals_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_FUNC_GLOBALS_OBJ_OFFSET)
}

/// Live `Function.closure` — the freevar cell list threaded into the inlined
/// callee's own frame.
pub fn function_closure_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_CLOSURE_OFFSET)
}

/// `Function.__init__` `self.name` — the rstr `STR` payload of `co_name`.
pub fn function_name_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_NAME_OFFSET)
}

/// Wrapped `Function.__name__` object stamped at construction from `co_name`.
pub fn function_w_name_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_NAME_OFFSET)
}

/// `Function.w_builtins` — the builtin mapping resolved from the globals
/// once at construction and then frozen (rebinding `globals['__builtins__']`
/// afterwards does not change it).
pub fn function_w_builtins_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_BUILTINS_OFFSET)
}

/// `function.py self.qualname = qualname or self.name` — the wrapped
/// qualified name stamped at construction from the code object.
pub fn function_w_qualname_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_QUALNAME_OFFSET)
}

/// `Function.w_ann` — the eager `__annotations__` dict.  A plain mutable slot:
/// it has no `function.py:34-42` twin, so no watcher pairs with it.
pub fn function_w_ann_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_ANN_OFFSET)
}

/// `Function.w_annotate` — the PEP 649 `__annotate__` callable the runtime
/// `__annotations__` getter evaluates lazily.  Plain and mutable, like its
/// `w_ann` sibling.
pub fn function_w_annotate_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_ANNOTATE_OFFSET)
}

/// `Function.w_kw_defs` — `w_kw_defs?`, the keyword-only defaults mapping.
pub fn function_w_kw_defs_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_KW_DEFS_OFFSET)
}

/// `Function.w_objclass` — `w_objclass?`, the owning class a descriptor-backed
/// builtin reports through `__objclass__`.
pub fn function_w_objclass_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_OBJCLASS_OFFSET)
}

/// `Function.w_text_signature` — `w_text_signature?`, the parsed `__text_signature__`.
pub fn function_w_text_signature_descr() -> DescrRef {
    function_field_descr(pyre_interpreter::function::FUNCTION_W_TEXT_SIGNATURE_OFFSET)
}

/// `quasiimmut.py get_mutate_field_name(fieldname)` = `'mutate_' + fieldname`
/// for a Function `?` field. Lookup is [`mutate_descr_for_quasi_field`]
/// (`descr.py get_field_descr(STRUCT, fieldname)`), then the Function
/// parent SizeDescr. `None` when `field` is not a Function `?` row.
pub fn function_mutate_descr_for_field(field: &DescrRef) -> Option<DescrRef> {
    mutate_descr_for_quasi_field_of_parent(
        field,
        &(FUNCTION_DESCR_GROUP.size_descr.clone() as DescrRef),
    )
}

/// `function.py can_change_code = True` — a plain byte, so a fresh
/// allocation does not zero it and an emit must write it.
pub fn function_can_change_code_descr() -> DescrRef {
    function_field_descr(std::mem::offset_of!(
        pyre_interpreter::function::Function,
        can_change_code
    ))
}

/// Inherited `PyObject.w_class` on a `Function` — the Python-level `function`
/// class the constructor's header stamps.  Kept in the Function group (not the
/// standalone `w_class_descr`) so an inline emit's store is a virtual field of
/// the same size descr and materialization reproduces the header.
pub fn function_header_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// Size descriptor for `Function` allocation via `NewWithVtable`
/// (vtable = `&FUNCTION_TYPE`).
pub fn w_function_size_descr() -> DescrRef {
    FUNCTION_DESCR_GROUP.size_descr.clone()
}

/// `W_DictObject.dstorage` — the strategy-erased storage box
/// (`dictmultiobject.py`). Read as a `Ref` only after the trace has pinned
/// the strategy through [`dict_dstrategy_descr`], because what the pointer
/// addresses is whatever the live strategy erased into it.
pub fn dict_dstorage_descr() -> DescrRef {
    field_descr_from_group(&W_DICT_DESCR_GROUP, 0)
}

/// `W_DictObject.dstrategy`, for the `GuardValue` that pins a dict to one
/// strategy singleton. The field the strategy dispatch itself reads: the
/// heapcache answers that read with the promoted instance, whose immutable
/// `typeptr` then folds.
///
/// `keys_version` is not an alternative for that guard — `MapDictStrategy`
/// never bumps it, which is why the `dict.get` fold declines a Map-backed
/// dictionary outright.
pub fn dict_dstrategy_descr() -> DescrRef {
    field_descr_from_group(&W_DICT_DESCR_GROUP, 1)
}

/// The cache-namespace half of the `dict.lookup` oopspec's `extradescrs`
/// (`heap.py descrs[0]`), naming the entry table a lookup probes.
/// Only its identity is read; the slot is never loaded.
pub fn dict_lookup_namespace_descr() -> DescrRef {
    W_DICT_LOOKUP_NS_DESCR.clone()
}

/// `extradescrs[1]` — the entry-array descr `_optimize_CALL_DICT_LOOKUP`
/// registers in `corresponding_array_descrs` so a call that writes the table
/// drops the cached lookups.  No pyre helper declares it in
/// `write_descrs_arrays` yet, so its `ei_index` stays `u32::MAX` and
/// `check_write_descr_array` never fires for it; the cache is dropped instead
/// by `clean_caches`, which every dict-mutating residual triggers.
pub fn dict_lookup_entries_array_descr() -> DescrRef {
    static DESCR: LazyLock<DescrRef> = LazyLock::new(|| {
        make_array_descr_with_full_id(
            0,
            8,
            0,
            None,
            Type::Ref,
            false,
            Some("dict.lookup.entries".to_string()),
            false,
            true,
        )
    });
    DESCR.clone()
}

/// `Method.w_self` — the receiver object. The bound-method
/// specialization extracts this via `GetfieldGcR` to recover the receiver
/// `OpRef` after `LOAD_METHOD` discarded it (`compute_load_method_bound` in
/// `eval.rs` yields `null_value` for `is_method` attrs). Immutable per
/// `_Method._immutable_fields_`.
pub fn method_w_self_descr() -> DescrRef {
    field_descr_from_group(&W_METHOD_DESCR_GROUP, 1)
}

/// `Method.w_class` — the class the bound function was found on
/// (`function.py` `Method.w_class`), distinct from the inherited
/// `PyObject.w_class` naming the Method's own type.
pub fn method_w_class_descr() -> DescrRef {
    field_descr_from_group(&W_METHOD_DESCR_GROUP, 2)
}

/// `Method.w_module` — `__module__` storage for a bound builtin method,
/// written after construction by `w_method_set_module`. The JIT does not
/// read it; the census entry exists so the struct's field order is complete.
pub fn method_w_module_descr() -> DescrRef {
    field_descr_from_group(&W_METHOD_DESCR_GROUP, 3)
}

/// Inherited `PyObject.w_class` on a `Method` — the Python-level `method`
/// class stamped by `w_method_new`'s header. Kept in the Method group (not
/// the standalone `w_class_descr`) so an inline emit's store is a virtual
/// field of the same size descr and materialization reproduces the header.
pub fn method_header_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// Size descriptor for `Method` allocation via `NewWithVtable`
/// (vtable = `&METHOD_TYPE`); `w_function` / `w_self` / `w_class` and the
/// inherited header `w_class` are `SetfieldGc`'d after.
pub fn w_method_size_descr() -> DescrRef {
    W_METHOD_DESCR_GROUP.size_descr.clone()
}

/// `nestedscope.py Cell.contents` — what `w_cell_get` reads.  The modelled
/// `fast2locals` expansion reads it once per cell slot, in place of the
/// residual `bh_call_fn(locals)` whose frame force loses the enclosing loop.
pub fn cell_contents_descr() -> DescrRef {
    field_descr_from_group(&W_CELL_DESCR_GROUP, 0)
}

/// `nestedscope.py Cell.family` — the GC [`pyre_object::nestedscope::CellFamily`]
/// every cell of one cellvar shares. Immutable per
/// `_immutable_fields_ = ['family']`. A managed reference (`Type::Ref`): the
/// recorder's `quasi_immut_descr` read of `ever_mutated?` uses
/// `quasiimmut.py get_current_qmut_instance` / `QuasiImmutDescr.__init__`
/// (`pyjitpl.py opimpl_record_quasiimmut_field`) on `box.getref_base()`, and
/// a family interned with `const_ref` lives in the trace's const-ptr table
/// (`rewrite.py remove_constptrs_in` / `gcreftracer.py`) so a moving
/// collection rewrites that slot.
pub fn cell_family_descr() -> DescrRef {
    field_descr_from_group(&W_CELL_DESCR_GROUP, 1)
}

/// Inherited `PyObject.w_class` on a `Cell` — kept in this group for the same
/// reason [`super_header_w_class_descr`] is kept in the `W_Super` one.
pub fn cell_header_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// Size descriptor for `nestedscope.py Cell` allocation via `NewWithVtable`
/// (vtable = `&CELL_TYPE`); `family` and the inherited header `w_class` are
/// `SetfieldGc`'d after, while `contents` keeps the null a virtual reads for
/// an unwritten reference field.
pub fn w_cell_size_descr() -> DescrRef {
    W_CELL_DESCR_GROUP.size_descr.clone()
}

/// `descriptor.py W_Super.w_starttype` — the class `super()` was given, whose
/// MRO position the attribute walk starts AFTER.
pub fn super_start_type_descr() -> DescrRef {
    field_descr_from_group(&W_SUPER_DESCR_GROUP, 0)
}

/// `descriptor.py W_Super.w_objtype` — `_super_check`'s answer, the type whose
/// MRO is walked.
pub fn super_obj_type_descr() -> DescrRef {
    field_descr_from_group(&W_SUPER_DESCR_GROUP, 1)
}

/// `descriptor.py W_Super.w_self` — the receiver a found descriptor binds to.
pub fn super_obj_descr() -> DescrRef {
    field_descr_from_group(&W_SUPER_DESCR_GROUP, 2)
}

/// Inherited `PyObject.w_class` on a `W_Super` — the Python-level `super`
/// class stamped by `w_super_new`'s header, kept in this group for the same
/// reason [`method_header_w_class_descr`] is kept in the `Method` one.
pub fn super_header_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// Size descriptor for `W_Super` allocation via `NewWithVtable`
/// (vtable = `&SUPER_TYPE`); the three proxy fields and the inherited header
/// `w_class` are `SetfieldGc`'d after.
pub fn w_super_size_descr() -> DescrRef {
    W_SUPER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_ListObject` allocation via NewWithVtable.
/// vtable = &LIST_TYPE; the Object-strategy fields `length` / `items` /
/// `strategy` are SetField'd after. `items` is a GC-pointer field of this
/// descr, so `rewrite.py clear_gc_fields` zeroes it behind the allocation.
pub fn w_list_size_descr() -> DescrRef {
    W_LIST_DESCR_GROUP.size_descr.clone()
}

/// `typeobject.py W_TypeObject` field descrs. `descr.py get_field_descr`
/// gives every field its `index`, publishes it in `_cache_field[STRUCT][fieldname]`,
/// and attaches the parent `SizeDescr` (`get_size_descr`); `optimizer.py
/// ensure_ptr_info_arg0` reads that parent.
///
/// One group, the shape `MODULE_DICT_STRATEGY_DESCR_GROUP` uses
/// (`make_simple_descr_group_keyed_with_headerless`). The cache_key is
/// `path_hash("typeobject::W_TypeObject")`, the crate-stripped STRUCT
/// spelling `DECLARED_GROUPS` and the analyzer's EffectInfo use
/// (`front/mir.rs strip_crate_prefix`, `definition_path_type_id`). The
/// `is_w_type_object_struct` / `descr_from_set_member` bridges still
/// recognise the leaf and `pyre_object::typeobject::W_TypeObject` hashes.
///
/// `version_tag` is `typeobject.py _immutable_fields_` `_version_tag?`
/// (pyre field `version_tag`). `w_name` is `name?` (pyre field `w_name`).
/// `mro_w` is `mro_w?[*]`. `quasiimmut.py get_mutate_field_name` prepends
/// `mutate_` to the pyre name, so the hidden rows are `mutate_version_tag`
/// / `mutate_w_name` / `mutate_mro_w` (upstream would spell
/// `mutate__version_tag` / `mutate_name` / `mutate_mro_w` from
/// `_version_tag` / `name` / `mro_w`). `mutate_*_lock` is the second word
/// `FUNCTION_DESCR_GROUP` declares for each `mutate_<name>`.
///
/// `bases`, `dict`, `lifeline`, `w_qualname`, `w_doc`, `name`, and
/// `qualname` are the other GC pointer slots `type_object_custom_trace`
/// visits. A named `Type::Ref` row puts the slot in `gc_fielddescrs`, so
/// `rewrite.py clear_gc_fields` zeros it on JIT NEW and
/// `handle_write_barrier_setfield` emits `COND_CALL_GC_WB` for a
/// `SETFIELD_GC`. `w_class` is the inherited `PyObject` header leaf
/// (`descr.py get_field_descr(gccache, PyObject, "w_class")`), prepended
/// the way `heaptracker.py all_fielddescrs` yields the parent's class
/// word. `weak_subclasses` and `terminator` are walked too, but they are
/// not MiniMark pointers (`Box` / `malloc_raw` intern_node); `extra_clear`
/// birth-zeros them without a write barrier.
///
/// `w_type_get_version_tag`'s Acquire load lowers to this row's getfield, and
/// the stored bit makes the executable read Acquire. The Relaxed sibling
/// `w_type_read_version_tag_field` folds to the same getfield.
static W_TYPE_OBJECT_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
        use pyre_object::typeobject::W_TypeObject;
        let w_name_offset = core::mem::offset_of!(W_TypeObject, w_name);
        let version_tag_offset = core::mem::offset_of!(W_TypeObject, version_tag);
        let mutate_version_tag_offset = core::mem::offset_of!(W_TypeObject, mutate_version_tag);
        let mutate_version_tag_lock_offset =
            core::mem::offset_of!(W_TypeObject, mutate_version_tag_lock);
        let mutate_w_name_offset = core::mem::offset_of!(W_TypeObject, mutate_w_name);
        let mutate_w_name_lock_offset = core::mem::offset_of!(W_TypeObject, mutate_w_name_lock);
        let mro_w_offset = core::mem::offset_of!(W_TypeObject, mro_w);
        let bases_offset = core::mem::offset_of!(W_TypeObject, bases);
        let dict_offset = core::mem::offset_of!(W_TypeObject, dict);
        let lifeline_offset = core::mem::offset_of!(W_TypeObject, lifeline);
        let w_qualname_offset = core::mem::offset_of!(W_TypeObject, w_qualname);
        let w_doc_offset = core::mem::offset_of!(W_TypeObject, w_doc);
        let name_offset = core::mem::offset_of!(W_TypeObject, name);
        let qualname_offset = core::mem::offset_of!(W_TypeObject, qualname);
        let w_class_offset = core::mem::offset_of!(W_TypeObject, ob_header.w_class);
        let mutate_mro_w_offset = core::mem::offset_of!(W_TypeObject, mutate_mro_w);
        let mutate_mro_w_lock_offset = core::mem::offset_of!(W_TypeObject, mutate_mro_w_lock);
        let field = |index,
                     field_key: &str,
                     offset,
                     field_size,
                     field_type,
                     is_immutable,
                     is_quasi_immutable,
                     flag,
                     index_in_parent,
                     load_is_acquire| {
            SimpleFieldDescrSpec {
                index,
                field_key: field_key.to_string(),
                name: format!("W_TypeObject.{field_key}"),
                offset,
                field_size,
                field_type,
                is_immutable,
                is_quasi_immutable,
                flag,
                virtualizable: false,
                index_in_parent,
                is_class_word: Some(offset == pyre_object::pyobject::W_CLASS_OFFSET),
                load_is_acquire,
                store_is_release: load_is_acquire,
            }
        };
        let specs = vec![
            field(
                u32::MAX,
                "w_name",
                w_name_offset,
                WORD,
                Type::Ref,
                true,
                true,
                ArrayFlag::Pointer,
                0,
                false,
            ),
            field(
                u32::MAX,
                "version_tag",
                version_tag_offset,
                8,
                Type::Int,
                true,
                true,
                ArrayFlag::Unsigned,
                1,
                true,
            ),
            field(
                u32::MAX,
                "mutate_version_tag",
                mutate_version_tag_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                2,
                false,
            ),
            field(
                u32::MAX,
                "mutate_version_tag_lock",
                mutate_version_tag_lock_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                3,
                false,
            ),
            field(
                u32::MAX,
                "mutate_w_name",
                mutate_w_name_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                4,
                false,
            ),
            field(
                u32::MAX,
                "mutate_w_name_lock",
                mutate_w_name_lock_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                5,
                false,
            ),
            field(
                u32::MAX,
                "mro_w",
                mro_w_offset,
                WORD,
                Type::Ref,
                true,
                true,
                ArrayFlag::Pointer,
                6,
                false,
            ),
            field(
                u32::MAX,
                "bases",
                bases_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                7,
                false,
            ),
            field(
                u32::MAX,
                "dict",
                dict_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                8,
                false,
            ),
            field(
                u32::MAX,
                "lifeline",
                lifeline_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                9,
                false,
            ),
            field(
                u32::MAX,
                "w_qualname",
                w_qualname_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                10,
                false,
            ),
            field(
                u32::MAX,
                "w_doc",
                w_doc_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                11,
                false,
            ),
            field(
                u32::MAX,
                "name",
                name_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                12,
                false,
            ),
            field(
                u32::MAX,
                "qualname",
                qualname_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                13,
                false,
            ),
            field(
                u32::MAX,
                "w_class",
                w_class_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                14,
                false,
            ),
            field(
                u32::MAX,
                "mutate_mro_w",
                mutate_mro_w_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                15,
                false,
            ),
            field(
                u32::MAX,
                "mutate_mro_w_lock",
                mutate_mro_w_lock_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                16,
                false,
            ),
        ];
        let cache_key = majit_ir::descr::path_hash("typeobject::W_TypeObject");
        let type_id = pyre_object::typeobject::W_TYPE_GC_TYPE_ID;
        let headerless = type_id == 0;
        // `heaptracker.py all_fielddescrs` prepends
        // `get_field_descr(gccache, PyObject, "w_class")`; drop a spec
        // that names those bytes so the outer list holds one descr.
        let payload: Vec<_> = specs
            .into_iter()
            .filter(|s| headerless || s.offset != pyre_object::pyobject::W_CLASS_OFFSET)
            .enumerate()
            .map(|(index_in_parent, mut spec)| {
                spec.index_in_parent = index_in_parent;
                spec
            })
            .collect();
        let extra_gc: Vec<Arc<dyn FieldDescr>> = if headerless {
            Vec::new()
        } else {
            vec![inherited_w_class_gc_edge()]
        };
        let group = make_declared_simple_group(
            u32::MAX,
            core::mem::size_of::<W_TypeObject>(),
            type_id,
            cache_key,
            &pyre_object::TYPE_TYPE as *const _ as usize,
            true,
            headerless,
            false,
            &payload,
            &extra_gc,
        );
        group.size_descr.set_extra_clear_field_offsets(vec![
            core::mem::offset_of!(W_TypeObject, weak_subclasses),
            core::mem::offset_of!(W_TypeObject, terminator),
        ]);
        group
    });

fn type_object_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, field_key)
}

/// `typeobject.py W_TypeObject._version_tag` — the method-cache version (`u64`, 8
/// bytes, unsigned) on `W_TypeObject`. The `LOAD_METHOD` fast path reads it
/// through `promote(self.version_tag())` (typeobject.py) so the
/// `_pure_lookup_where_with_method_cache` `CALL_PURE_R` folds on a green
/// version.
///
/// Quasi-immutable, per `typeobject.py W_TypeObject._immutable_fields_ =
/// ['_version_tag?']`: the read is replaced by a `QUASIIMMUT_FIELD` plus one
/// `GUARD_NOT_INVALIDATED` per trace, and `mutated()` (typeobject.py)
/// revokes the dependent loops through
/// [`pyre_object::typeobject::w_type_set_version_tag`] instead of the trace
/// re-checking a live value every iteration. A residual call cannot flush a
/// quasi-immutable field, which is the whole point — the interim live read +
/// `guard_value` had to be re-done after every un-inlined call in the body.
pub fn type_version_tag_descr() -> DescrRef {
    type_object_field_descr("version_tag")
}

/// `typeobject.py W_TypeObject.name?` — the app-level `type.__name__`
/// object, which the `Cls.__name__` fold reads instead of the opaque `getattr`
/// residual.
///
/// Quasi-immutable: `descr_set__name__` (typeobject.py) replaces the slot
/// without calling `mutated()`, so a rename moves this field and nothing
/// else.  `QUASIIMMUT_FIELD` on this descr is what revokes a baked name.
pub fn type_name_obj_descr() -> DescrRef {
    type_object_field_descr("w_name")
}

/// Hidden `mutate_version_tag` (`quasiimmut.py get_mutate_field_name` of
/// pyre `version_tag`).
pub fn type_mutate_version_tag_descr() -> DescrRef {
    type_object_field_descr("mutate_version_tag")
}

/// Hidden `mutate_w_name` (`quasiimmut.py get_mutate_field_name` of pyre
/// `w_name`).
pub fn type_mutate_w_name_descr() -> DescrRef {
    type_object_field_descr("mutate_w_name")
}

/// Hidden `mutate_mro_w` (`quasiimmut.py get_mutate_field_name` of pyre
/// `mro_w`).
pub fn type_mutate_mro_w_descr() -> DescrRef {
    type_object_field_descr("mutate_mro_w")
}

/// `quasiimmut.py get_mutate_field_name(fieldname)` = `'mutate_' + fieldname`
/// for a `W_TypeObject` `?` field. Lookup is [`mutate_descr_for_quasi_field`]
/// (`descr.py get_field_descr(STRUCT, fieldname)`), then the `W_TypeObject`
/// parent SizeDescr. `None` when `field` is not a `W_TypeObject` `?` row.
pub fn type_mutate_descr_for_field(field: &DescrRef) -> Option<DescrRef> {
    mutate_descr_for_quasi_field_of_parent(
        field,
        &(W_TYPE_OBJECT_DESCR_GROUP.size_descr.clone() as DescrRef),
    )
}

/// `quasiimmut.py get_mutate_field_name(fieldname)` = `'mutate_' + fieldname`
/// through the field's parent SizeDescr (`descr.py get_field_descr(STRUCT,
/// fieldname)`). Lookup is `(STRUCT, "mutate_" + fieldname)` on
/// `all_fielddescrs`, then `_cache_field[STRUCT][mutate_<name>]` for a packed
/// intern `fielddescrof` made when the layout flattened the hidden field to
/// `mutate_<name>.ptr` / `.lock` (`W_CType.size`). `None` when the descr is
/// not quasi, has no parent, or the STRUCT has no `mutate_<field>` row.
pub fn mutate_descr_for_quasi_field(field: &DescrRef) -> Option<DescrRef> {
    let fd = field.as_field_descr()?;
    if !field.is_quasi_immutable() {
        return None;
    }
    let key = fd.field_key();
    if key.is_empty() || key.starts_with("mutate_") {
        return None;
    }
    let parent = fd.get_parent_descr()?;
    let sd = parent.as_size_descr()?;
    let mutate_key = format!("mutate_{key}");
    if let Some(child) = sd
        .all_fielddescrs()
        .iter()
        .find(|child| child.field_key() == mutate_key)
    {
        return Some(child.clone() as DescrRef);
    }
    let cache_key = sd.cache_key();
    if cache_key != 0 {
        let gc = majit_ir::descr::gc_cache().lock();
        if let Some(cached) = gc
            ._cache_field
            .get(&majit_ir::descr::LLType::Struct(cache_key))
            .and_then(|fields| fields.get(&mutate_key))
        {
            return Some(cached.clone() as DescrRef);
        }
    }
    let mutate_ptr_key = format!("{mutate_key}.ptr");
    sd.all_fielddescrs()
        .iter()
        .find(|child| child.field_key() == mutate_ptr_key)
        .map(|child| child.clone() as DescrRef)
}

fn mutate_descr_for_quasi_field_of_parent(field: &DescrRef, parent: &DescrRef) -> Option<DescrRef> {
    let mutate = mutate_descr_for_quasi_field(field)?;
    let field_parent = field.as_field_descr()?.get_parent_descr()?;
    std::sync::Arc::ptr_eq(field_parent, parent).then_some(mutate)
}

/// `celldict.py ModuleDictStrategy` field descrs. `descr.py get_field_descr`
/// gives every field its `index`, publishes it in `_cache_field[STRUCT][fieldname]`,
/// and attaches the parent `SizeDescr` (`get_size_descr`); `optimizer.py
/// ensure_ptr_info_arg0` reads that parent.
///
/// One group, the shape `GIL_READY_DESCR_GROUP` uses
/// (`make_simple_descr_group_keyed_with_headerless`). The cache_key is
/// `path_hash("celldict::ModuleDictStrategy")`, the crate-stripped STRUCT
/// spelling `DECLARED_GROUPS` and the analyzer's EffectInfo use
/// (`front/mir.rs strip_crate_prefix`, `definition_path_type_id`). The
/// `is_module_dict_strategy_struct` / `descr_from_set_member` bridges still
/// recognise the leaf and `pyre_object::celldict::ModuleDictStrategy` hashes.
///
/// `version` is `celldict.py _immutable_fields_ = ["version?"]`: the
/// `LOAD_GLOBAL` / `STORE_GLOBAL` cell folds bake the stored cell under a
/// `QUASIIMMUT_FIELD` on this field. `_setitem_str_cell_known` (`celldict.py`)
/// calls `mutated()` before every write that replaces the stored pointer.
/// Both flags are true: a declared rank is always pure (`descr.py` `!= False`).
/// Its HeapCache `index` is the interned `(STRUCT, fieldname)` identity.
///
/// `caches` is `celldict.py ModuleDictStrategy.caches`. `descr.py
/// get_field_descr` is one descr per STRUCT field; `get_type_flag` of a
/// nested Struct is `FLAG_STRUCT`. The JIT never loads this storage.
///
/// `mutate_version` is the hidden OBJECTPTR `rclass.py InstanceRepr._setup_repr`
/// adds (`quasiimmut.py get_mutate_field_name`). `mutate_version_lock` is the
/// second word `FUNCTION_DESCR_GROUP` declares for each `mutate_<name>`.
///
/// The instance starts with `rclass.OBJECT`, so `get_size_descr` carries the
/// class table `heaptracker.get_vtable_for_gcstruct` answers.
static MODULE_DICT_STRATEGY_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
        use pyre_object::celldict::ModuleDictStrategy;
        let version_offset = core::mem::offset_of!(ModuleDictStrategy, version);
        let caches_offset = core::mem::offset_of!(ModuleDictStrategy, caches);
        let caches_size = core::mem::size_of::<
            parking_lot::Mutex<Option<pyre_object::celldict::GlobalCacheRegistry>>,
        >();
        let mutate_offset = core::mem::offset_of!(ModuleDictStrategy, mutate_version);
        let mutate_lock_offset = core::mem::offset_of!(ModuleDictStrategy, mutate_version_lock);
        let field = |index,
                     field_key: &str,
                     offset,
                     field_size,
                     field_type,
                     is_immutable,
                     is_quasi_immutable,
                     flag,
                     index_in_parent| {
            SimpleFieldDescrSpec {
                index,
                field_key: field_key.to_string(),
                name: format!("ModuleDictStrategy.{field_key}"),
                offset,
                field_size,
                field_type,
                is_immutable,
                is_quasi_immutable,
                flag,
                virtualizable: false,
                index_in_parent,
                is_class_word: Some(false),
                load_is_acquire: false,
                store_is_release: false,
            }
        };
        let specs = vec![
            field(
                u32::MAX,
                "version",
                version_offset,
                8,
                Type::Ref,
                true,
                true,
                ArrayFlag::Pointer,
                0,
            ),
            field(
                u32::MAX,
                "caches",
                caches_offset,
                caches_size,
                Type::Int,
                false,
                false,
                ArrayFlag::Struct,
                1,
            ),
            field(
                u32::MAX,
                "mutate_version",
                mutate_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                2,
            ),
            field(
                u32::MAX,
                "mutate_version_lock",
                mutate_lock_offset,
                WORD,
                Type::Ref,
                false,
                false,
                ArrayFlag::Pointer,
                3,
            ),
        ];
        let cache_key = majit_ir::descr::path_hash("celldict::ModuleDictStrategy");
        let type_id = pyre_object::celldict::module_dict_strategy_gc_type_id();
        // `build_gc`'s `register_dict_strategy_class` registers the instance as
        // an `rclass.OBJECT` subclass with this tid and class table, tracing
        // `version`. `headerless` is false once the tid is published; a
        // still-zero tid cannot name the header.
        let headerless = type_id == 0;
        make_declared_simple_group(
            u32::MAX,
            core::mem::size_of::<ModuleDictStrategy>(),
            type_id,
            cache_key,
            &pyre_object::celldict::module_dict_class::VTABLE as *const _ as usize,
            true,
            headerless,
            false,
            &specs,
            &[],
        )
    });

/// `DictStrategy`, the abstract base of the strategy classes.
///
/// It derives from `rclass.OBJECT`, so `heaptracker.has_gcstruct_a_vtable`
/// holds and its SizeDescr carries its own class table, although no instance
/// has that class word. `heaptracker.all_fielddescrs` skips
/// `typeptr`, which leaves the listed fields empty; the word keeps its own
/// `get_field_descr` row. It points at a raw struct, so `get_type_flag` is
/// `FLAG_UNSIGNED`, and the `immutable` hint of `OBJECT` makes it pure.
static DICT_STRATEGY_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use pyre_object::dictstrategy::{
            DICT_STRATEGY_CLASS, DICT_STRATEGY_GC_TYPE_ID_CELL, DictStrategy,
        };
        let type_id = published_class_tid(&DICT_STRATEGY_GC_TYPE_ID_CELL);
        let typeptr = majit_ir::descr::SimpleFieldDescrSpec {
            index: u32::MAX,
            field_key: "typeptr".to_string(),
            name: "DictStrategy.typeptr".to_string(),
            offset: core::mem::offset_of!(DictStrategy, typeptr),
            field_size: WORD,
            field_type: Type::Int,
            is_immutable: true,
            is_quasi_immutable: false,
            flag: majit_ir::descr::ArrayFlag::Unsigned,
            virtualizable: false,
            index_in_parent: 0,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        };
        make_declared_simple_group(
            u32::MAX,
            core::mem::size_of::<DictStrategy>(),
            type_id,
            majit_ir::descr::path_hash("dictstrategy::DictStrategy"),
            &DICT_STRATEGY_CLASS as *const _ as usize,
            true,
            type_id == 0,
            true,
            &[typeptr],
            &[],
        )
    });

pub fn module_dict_version_descr() -> DescrRef {
    MODULE_DICT_STRATEGY_DESCR_GROUP.field_descrs[0].clone() as DescrRef
}

fn module_dict_strategy_field_descr(field_key: &str) -> DescrRef {
    MODULE_DICT_STRATEGY_DESCR_GROUP
        .field_descrs
        .iter()
        .find(|descr| descr.field_key() == field_key)
        .unwrap_or_else(|| panic!("ModuleDictStrategy.{field_key}"))
        .clone() as DescrRef
}

pub fn module_dict_mutate_version_descr() -> DescrRef {
    module_dict_strategy_field_descr("mutate_version")
}

/// True when `descr` is [`module_dict_version_descr`]: same Arc, or the
/// ModuleDictStrategy parent SizeDescr plus field key `version`
/// (`descr.py get_field_descr(STRUCT, fieldname)`).
pub fn is_module_dict_version_field(descr: &DescrRef) -> bool {
    if std::sync::Arc::ptr_eq(descr, &module_dict_version_descr()) {
        return true;
    }
    let Some(fd) = descr.as_field_descr() else {
        return false;
    };
    if fd.field_key() != "version" {
        return false;
    }
    let Some(parent) = fd.get_parent_descr() else {
        return false;
    };
    let module_parent = MODULE_DICT_STRATEGY_DESCR_GROUP.size_descr.clone() as DescrRef;
    std::sync::Arc::ptr_eq(parent, &module_parent)
}

/// SizeDescr group for one mapdict `?` field plus its hidden
/// `mutate_<name>` / `mutate_<name>_lock` words (`descr.py get_field_descr`,
/// `quasiimmut.py get_mutate_field_name`). The cache_key is the
/// crate-stripped STRUCT spelling `canonical_struct_name` yields for
/// `pyre_object::mapdict::<Struct>` (`mapdict::Terminator` and siblings).
/// `Terminator` / `PlainAttribute` / `UnboxedPlainAttribute` are
/// `rclass.OBJECT` instances (`mapdict.py`); `CachedAttributeHolder` /
/// `CellFamily` are GC objects (`mapdict.py` / `nestedscope.py`); walker
/// pins intern the object start.
///
/// The header is named once `build_gc` has published the type id. A map
/// node is read through the descrs of every struct it inlines, and
/// `info.py AbstractStructPtrInfo._fields` keys all of them by
/// `get_index()`, which `heaptracker.py get_fielddescr_index_in` counts
/// from the start of the object.
fn make_mapdict_quasi_descr_group(
    struct_name: &str,
    cache_path: &str,
    size: usize,
    watched_key: &str,
    watched_offset: usize,
    watched_size: usize,
    mutate_struct_offset: usize,
    type_id_cell: &'static pyre_object::lltype::TypeIdCell,
    vtable: usize,
) -> majit_ir::descr::SimpleDescrGroup {
    let specs = mapdict_quasi_watched_specs(
        struct_name,
        watched_key,
        watched_offset,
        watched_size,
        mutate_struct_offset,
    );
    let type_id = published_class_tid(type_id_cell);
    make_declared_simple_group_if(
        |_| true,
        u32::MAX,
        size,
        type_id,
        majit_ir::descr::path_hash(cache_path),
        vtable,
        true,
        type_id == 0,
        false,
        &specs,
        &[],
    )
}

fn mapdict_quasi_watched_specs(
    struct_name: &str,
    watched_key: &str,
    watched_offset: usize,
    watched_size: usize,
    mutate_struct_offset: usize,
) -> Vec<majit_ir::descr::SimpleFieldDescrSpec> {
    use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
    let mutate_key = format!("mutate_{watched_key}");
    let mutate_lock_key = format!("mutate_{watched_key}_lock");
    let mutate_offset = mutate_struct_offset;
    let mutate_lock_offset = mutate_struct_offset + WORD;
    let field = |field_key: String,
                 offset,
                 field_size,
                 field_type,
                 is_quasi_immutable,
                 flag,
                 index_in_parent| {
        SimpleFieldDescrSpec {
            index: u32::MAX,
            name: format!("{struct_name}.{field_key}"),
            field_key,
            offset,
            field_size,
            field_type,
            // declared `?` rank: descr.py get_field_descr `!= False`
            is_immutable: is_quasi_immutable,
            is_quasi_immutable,
            flag,
            virtualizable: false,
            index_in_parent,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    };
    vec![
        field(
            watched_key.to_string(),
            watched_offset,
            watched_size,
            Type::Int,
            true,
            ArrayFlag::Unsigned,
            0,
        ),
        field(
            mutate_key,
            mutate_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            1,
        ),
        field(
            mutate_lock_key,
            mutate_lock_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            2,
        ),
    ]
}

/// `mapdict.py AbstractAttribute._immutable_fields_ = ['terminator']`.
/// Never allocated on its own. A node read through it has a class inside
/// its subclass bounds. `heaptracker.py all_fielddescrs` skips `typeptr`,
/// and `jtransform.py handle_getfield_typeptr` turns a read of it into
/// `guard_class`, so this group has no FieldDescr of it.
static ABSTRACT_ATTRIBUTE_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
        use pyre_object::mapdict::{
            ABSTRACT_ATTRIBUTE_CLASS, ABSTRACT_ATTRIBUTE_GC_TYPE_ID, AbstractAttribute,
        };
        let specs = [SimpleFieldDescrSpec {
            index: u32::MAX,
            field_key: "terminator".to_string(),
            name: "AbstractAttribute.terminator".to_string(),
            offset: core::mem::offset_of!(AbstractAttribute, terminator),
            field_size: WORD,
            field_type: Type::Ref,
            is_immutable: true,
            is_quasi_immutable: false,
            flag: ArrayFlag::Pointer,
            virtualizable: false,
            index_in_parent: 0,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }];
        let type_id = published_class_tid(&ABSTRACT_ATTRIBUTE_GC_TYPE_ID);
        make_declared_simple_group_if(
            |_| true,
            u32::MAX,
            core::mem::size_of::<AbstractAttribute>(),
            type_id,
            majit_ir::descr::path_hash("mapdict::AbstractAttribute"),
            &ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize,
            true,
            type_id == 0,
            false,
            &specs,
            &[],
        )
    });

/// `mapdict.py Terminator._immutable_fields_ = ['w_cls', 'allow_unboxing?']`.
/// Walker `QUASIIMMUT_FIELD` arg0 is the Terminator object start; offsets
/// are `offset_of!` from that start (`GcStruct._first_struct`). A node read
/// through it has a class inside its subclass bounds.
static TERMINATOR_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use pyre_object::mapdict::{TERMINATOR_CLASS, TERMINATOR_GC_TYPE_ID, Terminator};
    // The parent STRUCT owns the inherited FieldDescrs.
    LazyLock::force(&ABSTRACT_ATTRIBUTE_DESCR_GROUP);
    make_mapdict_quasi_descr_group(
        "Terminator",
        "mapdict::Terminator",
        core::mem::size_of::<Terminator>(),
        "allow_unboxing",
        core::mem::offset_of!(Terminator, allow_unboxing),
        core::mem::size_of::<std::cell::Cell<bool>>(),
        core::mem::offset_of!(Terminator, mutate_allow_unboxing),
        &TERMINATOR_GC_TYPE_ID,
        &TERMINATOR_CLASS as *const _ as usize,
    )
});

fn terminator_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*TERMINATOR_DESCR_GROUP, field_key)
}

pub fn terminator_allow_unboxing_descr() -> DescrRef {
    terminator_field_descr("allow_unboxing")
}

pub fn terminator_mutate_allow_unboxing_descr() -> DescrRef {
    terminator_field_descr("mutate_allow_unboxing")
}

/// `mapdict.py PlainAttribute._immutable_fields_` `ever_mutated?`.
/// Walker arg0 is the PlainAttribute object start; offsets are
/// `offset_of!` from that start (`GcStruct._first_struct`).
static PLAIN_ATTRIBUTE_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use pyre_object::mapdict::{
            PLAIN_ATTRIBUTE_CLASS, PLAIN_ATTRIBUTE_GC_TYPE_ID, PlainAttribute,
        };
        // The parent STRUCT owns the inherited FieldDescrs.
        LazyLock::force(&ABSTRACT_ATTRIBUTE_DESCR_GROUP);
        make_mapdict_quasi_descr_group(
            "PlainAttribute",
            "mapdict::PlainAttribute",
            core::mem::size_of::<PlainAttribute>(),
            "ever_mutated",
            core::mem::offset_of!(PlainAttribute, ever_mutated),
            core::mem::size_of::<std::cell::Cell<bool>>(),
            core::mem::offset_of!(PlainAttribute, mutate_ever_mutated),
            &PLAIN_ATTRIBUTE_GC_TYPE_ID,
            &PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
        )
    });

fn plain_attribute_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*PLAIN_ATTRIBUTE_DESCR_GROUP, field_key)
}

pub fn plain_attribute_ever_mutated_descr() -> DescrRef {
    plain_attribute_field_descr("ever_mutated")
}

pub fn plain_attribute_mutate_ever_mutated_descr() -> DescrRef {
    plain_attribute_field_descr("mutate_ever_mutated")
}

/// `mapdict.py UnboxedPlainAttribute` inherits `PlainAttribute.ever_mutated?`.
/// Walker arg0 is the UnboxedPlainAttribute object start; the mutate words
/// sit on the inlined `PlainAttribute` prefix (`GcStruct._first_struct`).
static UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use pyre_object::mapdict::{
            PlainAttribute, UNBOXED_PLAIN_ATTRIBUTE_CLASS, UNBOXED_PLAIN_ATTRIBUTE_GC_TYPE_ID,
            UnboxedPlainAttribute,
        };
        // The parent STRUCT owns the inherited FieldDescrs.
        LazyLock::force(&PLAIN_ATTRIBUTE_DESCR_GROUP);
        make_mapdict_quasi_descr_group(
            "UnboxedPlainAttribute",
            "mapdict::UnboxedPlainAttribute",
            core::mem::size_of::<UnboxedPlainAttribute>(),
            "ever_mutated",
            core::mem::offset_of!(UnboxedPlainAttribute, base)
                + core::mem::offset_of!(PlainAttribute, ever_mutated),
            core::mem::size_of::<std::cell::Cell<bool>>(),
            core::mem::offset_of!(UnboxedPlainAttribute, base)
                + core::mem::offset_of!(PlainAttribute, mutate_ever_mutated),
            &UNBOXED_PLAIN_ATTRIBUTE_GC_TYPE_ID,
            &UNBOXED_PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
        )
    });

fn unboxed_plain_attribute_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP, field_key)
}

pub fn unboxed_plain_attribute_ever_mutated_descr() -> DescrRef {
    unboxed_plain_attribute_field_descr("ever_mutated")
}

pub fn unboxed_plain_attribute_mutate_ever_mutated_descr() -> DescrRef {
    unboxed_plain_attribute_field_descr("mutate_ever_mutated")
}

/// `nestedscope.py CellFamily._immutable_fields_ = ['ever_mutated?']`.
/// Walker arg0 is a GC `*const CellFamily`. Cache key
/// `nestedscope::CellFamily` is the crate-stripped def_path
/// `canonical_struct_name` yields. No struct inlines it, so the type id
/// identifies it exactly.
static CELL_FAMILY_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use pyre_object::nestedscope::{CELL_FAMILY_GC_TYPE_ID, CellFamily};
    make_mapdict_quasi_descr_group(
        "CellFamily",
        "nestedscope::CellFamily",
        core::mem::size_of::<CellFamily>(),
        "ever_mutated",
        core::mem::offset_of!(CellFamily, ever_mutated),
        core::mem::size_of::<std::cell::Cell<bool>>(),
        core::mem::offset_of!(CellFamily, mutate_ever_mutated),
        &CELL_FAMILY_GC_TYPE_ID,
        0,
    )
});

fn cell_family_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*CELL_FAMILY_DESCR_GROUP, field_key)
}

pub fn cell_family_ever_mutated_descr() -> DescrRef {
    cell_family_field_descr("ever_mutated")
}

pub fn cell_family_mutate_ever_mutated_descr() -> DescrRef {
    cell_family_field_descr("mutate_ever_mutated")
}

// `field_sanity_load` / `bh_getfield_gc_i` only handle power-of-two widths;
// `typ` is a class pointer, so its size must be exactly the word size.
const _: () = assert!(
    core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::UnboxType>>()
        == core::mem::size_of::<usize>()
);

/// `mapdict.py CachedAttributeHolder._immutable_fields_ = ['attr?', 'typ?']`.
/// `attr` is a GC `PlainAttribute` (`descr.py get_field_descr` FLAG_POINTER).
/// `typ` is a `*const PyType`, banked Ref like `PyObject.ob_type`
/// ([`pyobject_ob_type_stable_descr`]).
/// Walker arg0 is the holder pointer itself. No struct inlines it, so the
/// type id identifies it exactly.
static HOLDER_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
    use pyre_object::mapdict::CachedAttributeHolder;
    let attr_offset = core::mem::offset_of!(CachedAttributeHolder, attr);
    let typ_offset = core::mem::offset_of!(CachedAttributeHolder, typ);
    let mutate_attr_offset = core::mem::offset_of!(CachedAttributeHolder, mutate_attr);
    let mutate_attr_lock_offset = core::mem::offset_of!(CachedAttributeHolder, mutate_attr_lock);
    let mutate_typ_offset = core::mem::offset_of!(CachedAttributeHolder, mutate_typ);
    let mutate_typ_lock_offset = core::mem::offset_of!(CachedAttributeHolder, mutate_typ_lock);
    let typ_size = core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::UnboxType>>();
    let field = |field_key: &str,
                 offset,
                 field_size,
                 field_type,
                 is_quasi_immutable,
                 flag,
                 index_in_parent| {
        SimpleFieldDescrSpec {
            index: u32::MAX,
            field_key: field_key.to_string(),
            name: format!("CachedAttributeHolder.{field_key}"),
            offset,
            field_size,
            field_type,
            // declared `?` rank: descr.py get_field_descr `!= False`
            is_immutable: is_quasi_immutable,
            is_quasi_immutable,
            flag,
            virtualizable: false,
            index_in_parent,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    };
    let specs = vec![
        field(
            "order",
            core::mem::offset_of!(CachedAttributeHolder, order),
            core::mem::size_of::<usize>(),
            Type::Int,
            false,
            ArrayFlag::Unsigned,
            0,
        ),
        field(
            "attr",
            attr_offset,
            core::mem::size_of::<usize>(),
            Type::Ref,
            true,
            ArrayFlag::Pointer,
            1,
        ),
        field(
            "mutate_attr",
            mutate_attr_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            2,
        ),
        field(
            "mutate_attr_lock",
            mutate_attr_lock_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            3,
        ),
        field(
            "typ",
            typ_offset,
            typ_size,
            Type::Ref,
            true,
            ArrayFlag::Pointer,
            4,
        ),
        field(
            "mutate_typ",
            mutate_typ_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            5,
        ),
        field(
            "mutate_typ_lock",
            mutate_typ_lock_offset,
            WORD,
            Type::Ref,
            false,
            ArrayFlag::Pointer,
            6,
        ),
    ];
    let type_id = published_class_tid(&pyre_object::mapdict::CACHED_ATTRIBUTE_HOLDER_GC_TYPE_ID);
    make_declared_simple_group(
        u32::MAX,
        core::mem::size_of::<CachedAttributeHolder>(),
        type_id,
        majit_ir::descr::path_hash("mapdict::CachedAttributeHolder"),
        0,
        true,
        type_id == 0,
        false,
        &specs,
        &[],
    )
});

fn holder_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*HOLDER_DESCR_GROUP, field_key)
}

pub fn holder_attr_descr() -> DescrRef {
    holder_field_descr("attr")
}

pub fn holder_mutate_attr_descr() -> DescrRef {
    holder_field_descr("mutate_attr")
}

pub fn holder_typ_descr() -> DescrRef {
    holder_field_descr("typ")
}

pub fn holder_mutate_typ_descr() -> DescrRef {
    holder_field_descr("mutate_typ")
}

/// `vm.py AuditHolder._immutable_fields_ = ['hooks_w?[:]']` — whether any
/// audit hook is installed.
///
/// The declaration is on the hook list itself; the field watched here is the
/// byte `AuditHolder` projects it onto, because a `Box<[W_Root]>` has no
/// target-stable null spelling.  That projection carries the whole datum a
/// reader needs: `vm.py` tests only `hooks_w is None`, and the no-hook
/// fold (`try_walker_specialize_sys_getframe`) pins that read. Once a hook
/// exists the same fold residuals `trigger_audit_events` instead.
///
/// Cache key `module::sys::vm::AuditHolder` is the crate-stripped def_path
/// `canonical_struct_name` yields for `pyre_interpreter::module::sys::vm::AuditHolder`.
/// The watcher is named `mutate_hooks_armed` (`quasiimmut.py get_mutate_field_name`
/// of the pyre field the JIT reads); it carries upstream `hooks_w?[:]`
/// through the `hooks_armed` projection.
static AUDIT_HOLDER_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> =
    LazyLock::new(|| {
        use pyre_interpreter::module::sys::vm::AuditHolder;
        let specs = mapdict_quasi_watched_specs(
            "AuditHolder",
            "hooks_armed",
            core::mem::offset_of!(AuditHolder, hooks_armed),
            core::mem::size_of::<std::cell::Cell<bool>>(),
            core::mem::offset_of!(AuditHolder, mutate_hooks_armed),
        );
        make_declared_simple_group_if(
            |_| true,
            u32::MAX,
            core::mem::size_of::<AuditHolder>(),
            0,
            majit_ir::descr::path_hash("module::sys::vm::AuditHolder"),
            0,
            false,
            true,
            false,
            &specs,
            &[],
        )
    });

fn audit_holder_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*AUDIT_HOLDER_DESCR_GROUP, field_key)
}

pub fn audit_holder_hooks_descr() -> DescrRef {
    audit_holder_field_descr("hooks_armed")
}

pub fn audit_holder_mutate_hooks_armed_descr() -> DescrRef {
    audit_holder_field_descr("mutate_hooks_armed")
}

/// `descriptor.py W_Property._immutable_fields_ = ["w_fget?", "w_fset?",
/// "w_fdel?"]`. Cache key `descriptor::W_Property`. This is the GC object
/// group (vtable `PROPERTY`), not [`W_PROPERTY_USER_DESCR_GROUP`].
///
/// The LOAD_ATTR property fold inlines `fget(obj)` against a descriptor the
/// receiver's class + `_version_tag?` already pin, which makes the descriptor
/// object constant but says nothing about its accessor slots: `__init__` on an
/// installed property replaces them in place and bumps no type's version.  The
/// `?` is what covers the slot, and it costs a `QUASIIMMUT_FIELD` marker plus
/// one `GUARD_NOT_INVALIDATED` per trace rather than a load and a `GUARD_VALUE`
/// per iteration — see [`walker_pin_type_version_tag`](crate::jitcode_dispatch)
/// for why the difference is load-bearing across a residual call.
///
/// A marker only: the fold never loads through the baked descriptor pointer,
/// which is what keeps it clear of the baked-`ConstPtr` hazard that made the
/// inline-call path skip its `Function.code` reads for a constant callable.
/// `quasiimmut.py get_mutate_field_name` prepends `mutate_` to the pyre
/// names `fget` / `fset` / `fdel` (upstream `w_fget` / `w_fset` / `w_fdel`).
static W_PROPERTY_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
    use pyre_object::descriptor::W_Property;
    let fget_offset = core::mem::offset_of!(W_Property, fget);
    let fset_offset = core::mem::offset_of!(W_Property, fset);
    let fdel_offset = core::mem::offset_of!(W_Property, fdel);
    let mutate_fget_offset = core::mem::offset_of!(W_Property, mutate_fget);
    let mutate_fget_lock_offset = core::mem::offset_of!(W_Property, mutate_fget_lock);
    let mutate_fset_offset = core::mem::offset_of!(W_Property, mutate_fset);
    let mutate_fset_lock_offset = core::mem::offset_of!(W_Property, mutate_fset_lock);
    let mutate_fdel_offset = core::mem::offset_of!(W_Property, mutate_fdel);
    let mutate_fdel_lock_offset = core::mem::offset_of!(W_Property, mutate_fdel_lock);
    let field = |index,
                 field_key: &str,
                 offset,
                 field_size,
                 field_type,
                 is_immutable,
                 is_quasi_immutable,
                 flag,
                 index_in_parent| {
        SimpleFieldDescrSpec {
            index,
            field_key: field_key.to_string(),
            name: format!("W_Property.{field_key}"),
            offset,
            field_size,
            field_type,
            is_immutable,
            is_quasi_immutable,
            flag,
            virtualizable: false,
            index_in_parent,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    };
    let specs = vec![
        field(
            u32::MAX,
            "fget",
            fget_offset,
            WORD,
            Type::Ref,
            true,
            true,
            ArrayFlag::Pointer,
            0,
        ),
        field(
            u32::MAX,
            "fset",
            fset_offset,
            WORD,
            Type::Ref,
            true,
            true,
            ArrayFlag::Pointer,
            1,
        ),
        field(
            u32::MAX,
            "fdel",
            fdel_offset,
            WORD,
            Type::Ref,
            true,
            true,
            ArrayFlag::Pointer,
            2,
        ),
        field(
            u32::MAX,
            "mutate_fget",
            mutate_fget_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            3,
        ),
        field(
            u32::MAX,
            "mutate_fget_lock",
            mutate_fget_lock_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            4,
        ),
        field(
            u32::MAX,
            "mutate_fset",
            mutate_fset_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            5,
        ),
        field(
            u32::MAX,
            "mutate_fset_lock",
            mutate_fset_lock_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            6,
        ),
        field(
            u32::MAX,
            "mutate_fdel",
            mutate_fdel_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            7,
        ),
        field(
            u32::MAX,
            "mutate_fdel_lock",
            mutate_fdel_lock_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            8,
        ),
    ];
    let cache_key = majit_ir::descr::path_hash("descriptor::W_Property");
    let type_id = pyre_object::descriptor::W_PROPERTY_GC_TYPE_ID;
    let headerless = type_id == 0;
    make_declared_simple_group(
        u32::MAX,
        core::mem::size_of::<W_Property>(),
        type_id,
        cache_key,
        &pyre_object::descriptor::PROPERTY_TYPE as *const _ as usize,
        true,
        headerless,
        false,
        &specs,
        &[],
    )
});

fn property_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*W_PROPERTY_DESCR_GROUP, field_key)
}

pub fn property_fget_descr() -> DescrRef {
    property_field_descr("fget")
}

pub fn property_fset_descr() -> DescrRef {
    property_field_descr("fset")
}

pub fn property_fdel_descr() -> DescrRef {
    property_field_descr("fdel")
}

pub fn property_mutate_fget_descr() -> DescrRef {
    property_field_descr("mutate_fget")
}

pub fn property_mutate_fset_descr() -> DescrRef {
    property_field_descr("mutate_fset")
}

pub fn property_mutate_fdel_descr() -> DescrRef {
    property_field_descr("mutate_fdel")
}

/// `W_ObjectObject` SizeDescr group (`objectobject.rs`) — the instance
/// layout `[ob_type | w_class | map | storage]`.  Built with a parent SizeDescr
/// (unlike a bare [`make_field_descr`]) so a `getfield_gc` on `map` / `storage`
/// resolves `FieldDescr.get_parent_descr()` in the optimizer's
/// `ensure_ptr_info_arg0` (`optimizer.py`); the LOAD_ATTR fold reads these
/// fields inline, so they must carry the owning struct's SizeDescr.
///
/// `map` is a GCREF (`MapdictStorageMixin.map`); `clear_gc_fields` zeros
/// it. `storage` is a `Ref` block pointer (enters `gc_fielddescrs` so a
/// `setfield_gc` emits the write barrier).
///
/// The inherited header `w_class` is a member of the group — not just the
/// standalone `w_class_descr` — because the instantiation emit
/// (`try_walker_inline_type_call`) builds instances with `NewWithVtable`, and
/// the class a `getfield_gc(w_class)` off such a virtual must answer with is
/// the *stored* one.  Exact `object()` stamps `INSTANCE_TYPE`. Every other
/// carrier stamps `INSTANCE_USER_TYPE` (`typedef.py`
/// `_getusercls(W_ObjectObject)`), whose Python class still varies per
/// instance, so the vtable-derived fallback (`w_class_obj`, which resolves
/// `get_instantiate` to `object` or to null on the user vtable) is wrong
/// here; only a field the virtual actually tracks gives `OptVirtualize` the
/// right answer, and materialization then reproduces the header. The user
/// size descr below shares these field Arcs, so both vtables use one index
/// space.
static W_OBJECT_OBJECT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    let group = build_object_descr_group_with_def_path(
        pyre_object::W_OBJECT_OBJECT_SIZE,
        pyre_object::objectobject::W_OBJECT_OBJECT_GC_TYPE_ID,
        &pyre_object::pyobject::INSTANCE_TYPE as *const _ as usize,
        &[
            (
                "map",
                core::mem::offset_of!(pyre_object::W_ObjectObject, map),
                // `map` is a GCREF (`MapdictStorageMixin.map`). Width is one
                // machine word — 4 bytes on wasm32, 8 on 64-bit.
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "storage",
                core::mem::offset_of!(pyre_object::W_ObjectObject, storage),
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_class",
                pyre_object::pyobject::W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_ObjectObject",
        "objectobject::W_ObjectObject",
    );
    group
});

/// `mapdict.py Object(W_Root)`: the fake carrier `make_instance_dict`
/// allocates. `import_from_mixin(MapdictStorageMixin)` gives this STRUCT
/// its own `map` and `storage` (`get_field_descr(gccache, STRUCT, fieldname)`).
static MAPDICT_OBJECT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::mapdict::Object>(),
        pyre_object::mapdict::MAPDICT_OBJECT_GC_TYPE_ID_CELL.get(),
        &pyre_object::mapdict::MAPDICT_OBJECT_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::mapdict::Object, map),
        std::mem::offset_of!(pyre_object::mapdict::Object, storage),
        "Object",
        "mapdict::Object",
        NATIVE_MAPDICT_DESCR_TAG | 0x1020,
    )
});

/// Size index for `W_ObjectObjectUserDictWeakrefable`. Bit 27 sits inside
/// the size mask and no struct is 128MB, so it cannot collide with a
/// size-derived `SIZE_DESCR_TAG | size` index. Field indices stay the
/// base group's: `set_parent_descr` is not called on the shared Arcs.
const W_OBJECT_OBJECT_USER_SIZE_INDEX: u32 = SIZE_DESCR_TAG | 0x0800_0000;

/// One `heaptracker.py all_fielddescrs` leaf: name, offset, size, type,
/// signed, immutable, quasi-immutable.
type ObjectFieldSpec = (&'static str, usize, usize, Type, bool, bool, bool);

fn build_native_user_mapdict_group(
    size: usize,
    type_id: u32,
    vtable: usize,
    map_offset: usize,
    storage_offset: usize,
    simple_name: &'static str,
    def_path: &'static str,
    tag: u32,
) -> PyreObjectDescrGroup {
    build_native_user_mapdict_group_with_parent(
        size,
        type_id,
        vtable,
        map_offset,
        storage_offset,
        simple_name,
        def_path,
        tag,
        &[],
    )
}

/// [`build_native_user_mapdict_group`] whose inlined realbase has listed
/// payload besides `w_class`. `parent_fields` is that payload in
/// declaration order (`heaptracker.py all_fielddescrs` /
/// `get_fielddescr_index_in`); map and storage follow it so they mint
/// at the listed positions after the inherited class word.
fn build_native_user_mapdict_group_with_parent(
    size: usize,
    type_id: u32,
    vtable: usize,
    map_offset: usize,
    storage_offset: usize,
    simple_name: &'static str,
    def_path: &'static str,
    tag: u32,
    parent_fields: &[ObjectFieldSpec],
) -> PyreObjectDescrGroup {
    let mut fields: Vec<ObjectFieldSpec> = parent_fields.to_vec();
    fields.push(("map", map_offset, WORD, Type::Ref, false, false, false));
    fields.push((
        "storage",
        storage_offset,
        WORD,
        Type::Ref,
        false,
        false,
        false,
    ));
    let group = build_object_descr_group_with_field_indices(
        size,
        type_id,
        vtable,
        &fields,
        simple_name,
        def_path,
        &[],
    );
    // `mapdict_map_descr` / `mapdict_storage_descr` index payload slots
    // 0 and 1. Parent leaves stay on the SizeDescr listed walk.
    let map = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "map")
        .expect("native user mapdict group lists map")
        .clone();
    let storage = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "storage")
        .expect("native user mapdict group lists storage")
        .clone();
    // The annotator can publish the shared `(STRUCT, fieldname)` shells before
    // this runtime group is forced. `get_field_descr` correctly reuses those
    // objects (descr.py), but their placeholder index is `u32::MAX`.
    // Stamp the two shared descriptors after the cache lookup so HeapCache
    // cannot alias map and storage through that placeholder.
    map.set_index(tag);
    storage.set_index(tag | 1);
    PyreObjectDescrGroup {
        size_descr: group.size_descr,
        field_descrs: vec![map, storage],
    }
}

/// Listed `heaptracker.py all_fielddescrs` payload without the inherited
/// class-word leaf. Parent-owned rows keep the parent STRUCT's FieldDescr
/// (`descr.py get_field_descr`); this helper does not mint.
fn listed_payload_rows(
    size: &majit_ir::descr::SimpleSizeDescr,
) -> Vec<Arc<majit_ir::descr::SimpleFieldDescr>> {
    size.all_fielddescrs()
        .iter()
        .filter(|fd| !fd.is_w_class() && !fd.is_typeptr())
        .map(|fd| {
            majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleFieldDescr>(
                fd.clone() as DescrRef
            )
            .unwrap_or_else(|_| panic!("listed payload row is a SimpleFieldDescr"))
        })
        .collect()
}

/// The parent STRUCT's `heaptracker.all_fielddescrs` list without its
/// class word: what an inlining child's list starts with.
///
/// Each row is the `Arc` `descr.py get_field_descr` interned at
/// `GcCache._cache_field[LLType::Struct(cache_key)][field_key]`. This
/// helper does not mint.
fn inherited_rows(parent: &PyreObjectDescrGroup) -> Vec<Arc<majit_ir::descr::SimpleFieldDescr>> {
    let cache_key = parent.size_descr.cache_key();
    let cached = {
        let gc = majit_ir::descr::gc_cache().lock();
        gc._cache_field
            .get(&majit_ir::descr::LLType::Struct(cache_key))
            .cloned()
    };
    parent
        .size_descr
        .all_fielddescrs()
        .iter()
        .filter(|fd| !fd.is_w_class() && !fd.is_typeptr())
        .map(|fd| {
            let field_key = fd.field_key();
            cached
                .as_ref()
                .and_then(|fields| fields.get(field_key))
                .cloned()
                .unwrap_or_else(|| {
                    panic!("inherited_rows missing {field_key} under STRUCT {cache_key:#x}")
                })
        })
        .collect()
}

/// [`build_native_user_mapdict_group`] whose realbase is another published
/// object group. `inlined_parent` is that group's payload FieldDescr
/// objects, in `all_fielddescrs` order after the inherited class word
/// (`heaptracker.py` recurses with `get_field_descr(gccache, INNER, name)`
/// so a derived layout keeps the parent's descrs at the parent's
/// `get_fielddescr_index_in` slots). Map and storage then mint after that
/// walk; an empty parent left them at slot 1, which is also
/// `W_ListObject.length` / `W_UnicodeObject.value` on the inlined payload,
/// and `OptHeap::field_slot_index` keyed both GETFIELDs onto one PtrInfo
/// slot.
fn build_native_user_mapdict_group_inlining(
    size: usize,
    type_id: u32,
    vtable: usize,
    map_offset: usize,
    storage_offset: usize,
    simple_name: &'static str,
    def_path: &'static str,
    tag: u32,
    inlined_parent: &[Arc<majit_ir::descr::SimpleFieldDescr>],
) -> PyreObjectDescrGroup {
    debug_assert!(
        inlined_parent
            .iter()
            .all(|fd| { fd.offset() != map_offset && fd.offset() != storage_offset })
    );
    let fields: [ObjectFieldSpec; 2] = [
        ("map", map_offset, WORD, Type::Ref, false, false, false),
        (
            "storage",
            storage_offset,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
    ];
    let group = build_object_descr_group_inlining_parent(
        size,
        type_id,
        vtable,
        &fields,
        simple_name,
        def_path,
        &[],
        &[],
        "",
        false,
        inlined_parent,
    );
    let map = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "map")
        .expect("native user mapdict group lists map")
        .clone();
    let storage = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "storage")
        .expect("native user mapdict group lists storage")
        .clone();
    map.set_index(tag);
    storage.set_index(tag | 1);
    PyreObjectDescrGroup {
        size_descr: group.size_descr,
        field_descrs: vec![map, storage],
    }
}

static W_INT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    // `W_IntObjectUser` embeds `W_IntObject` ahead of the mapdict tail.
    // `heaptracker.py all_fielddescrs` reuses the parent STRUCT's FieldDescr
    // for `intval` (`descr.py get_field_descr` — one object per
    // `(STRUCT, fieldname)`). Fields 0 and 1 stay map and storage;
    // `mapdict_map_descr` / `mapdict_storage_descr` index those slots.
    let tag = NATIVE_MAPDICT_DESCR_TAG;
    let group = build_native_user_mapdict_group_inlining(
        pyre_object::intobject::W_INT_USER_OBJECT_SIZE,
        pyre_object::intobject::W_INT_USER_GC_TYPE_ID,
        &pyre_object::pyobject::INT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::intobject::W_IntObjectUser, map),
        std::mem::offset_of!(pyre_object::intobject::W_IntObjectUser, storage),
        "W_IntObjectUser",
        "intobject::W_IntObjectUser",
        tag,
        &inherited_rows(&W_INT_DESCR_GROUP),
    );
    // `field_descr_from_group_named(&*W_INT_DESCR_GROUP, "intval")` as the
    // interned Arc: the row is the base STRUCT's descr and keeps the
    // base's HeapCache number (`descr.py get_field_descr`).
    let intval = W_INT_DESCR_GROUP
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "intval")
        .expect("W_IntObject lists intval")
        .clone();
    debug_assert!(std::sync::Arc::ptr_eq(
        &(intval.clone() as DescrRef),
        &field_descr_from_group_named(&*W_INT_DESCR_GROUP, "intval"),
    ));
    let map = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "map")
        .expect("W_IntObjectUser lists map")
        .clone();
    let storage = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "storage")
        .expect("W_IntObjectUser lists storage")
        .clone();
    PyreObjectDescrGroup {
        size_descr: group.size_descr,
        field_descrs: vec![map, storage, intval],
    }
});

static W_UNICODE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::unicodeobject::W_UNICODE_USER_OBJECT_SIZE,
        pyre_object::unicodeobject::W_UNICODE_USER_GC_TYPE_ID,
        &pyre_object::pyobject::STR_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::unicodeobject::W_UnicodeObjectUser, map),
        std::mem::offset_of!(pyre_object::unicodeobject::W_UnicodeObjectUser, storage),
        "W_UnicodeObjectUser",
        "unicodeobject::W_UnicodeObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x10,
        &inherited_rows(&W_UNICODE_DESCR_GROUP),
    )
});

static W_TUPLE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::tupleobject::W_TUPLE_USER_OBJECT_SIZE,
        pyre_object::tupleobject::W_TUPLE_USER_GC_TYPE_ID,
        &pyre_object::pyobject::TUPLE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::tupleobject::W_TupleObjectUser, map),
        std::mem::offset_of!(pyre_object::tupleobject::W_TupleObjectUser, storage),
        "W_TupleObjectUser",
        "tupleobject::W_TupleObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x20,
        &inherited_rows(&W_TUPLE_DESCR_GROUP),
    )
});

static W_FLOAT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    // `W_FloatObjectUser` embeds `W_FloatObject` ahead of the mapdict tail.
    // `heaptracker.py all_fielddescrs` reuses the parent STRUCT's FieldDescr
    // for `floatval` (`descr.py get_field_descr` — one object per
    // `(STRUCT, fieldname)`). Fields 0 and 1 stay map and storage;
    // `mapdict_map_descr` / `mapdict_storage_descr` index those slots.
    let tag = NATIVE_MAPDICT_DESCR_TAG | 0x30;
    let group = build_native_user_mapdict_group_inlining(
        pyre_object::floatobject::W_FLOAT_USER_OBJECT_SIZE,
        pyre_object::floatobject::W_FLOAT_USER_GC_TYPE_ID,
        &pyre_object::pyobject::FLOAT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::floatobject::W_FloatObjectUser, map),
        std::mem::offset_of!(pyre_object::floatobject::W_FloatObjectUser, storage),
        "W_FloatObjectUser",
        "floatobject::W_FloatObjectUser",
        tag,
        &inherited_rows(&W_FLOAT_DESCR_GROUP),
    );
    // `field_descr_from_group_named(&*W_FLOAT_DESCR_GROUP, "floatval")` as
    // the interned Arc: the row is the base STRUCT's descr and keeps the
    // base's HeapCache number (`descr.py get_field_descr`).
    let floatval = W_FLOAT_DESCR_GROUP
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "floatval")
        .expect("W_FloatObject lists floatval")
        .clone();
    debug_assert!(std::sync::Arc::ptr_eq(
        &(floatval.clone() as DescrRef),
        &field_descr_from_group_named(&*W_FLOAT_DESCR_GROUP, "floatval"),
    ));
    let map = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "map")
        .expect("W_FloatObjectUser lists map")
        .clone();
    let storage = group
        .field_descrs
        .iter()
        .find(|d| d.field_key() == "storage")
        .expect("W_FloatObjectUser lists storage")
        .clone();
    PyreObjectDescrGroup {
        size_descr: group.size_descr,
        field_descrs: vec![map, storage, floatval],
    }
});

static W_COMPLEX_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::complexobject::W_COMPLEX_USER_OBJECT_SIZE,
        pyre_object::complexobject::W_COMPLEX_USER_GC_TYPE_ID,
        &pyre_object::pyobject::COMPLEX_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::complexobject::W_ComplexObjectUser, map),
        std::mem::offset_of!(pyre_object::complexobject::W_ComplexObjectUser, storage),
        "W_ComplexObjectUser",
        "complexobject::W_ComplexObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x40,
        &inherited_rows(&W_COMPLEX_DESCR_GROUP),
    )
});

static W_BYTES_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::bytesobject::W_BYTES_USER_OBJECT_SIZE,
        pyre_object::bytesobject::W_BYTES_USER_GC_TYPE_ID,
        &pyre_object::bytesobject::BYTES_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::bytesobject::W_BytesObjectUser, map),
        std::mem::offset_of!(pyre_object::bytesobject::W_BytesObjectUser, storage),
        "W_BytesObjectUser",
        "bytesobject::W_BytesObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x50,
        &inherited_rows(&W_BYTES_DESCR_GROUP),
    )
});

static W_BYTEARRAY_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::bytearrayobject::W_BYTEARRAY_USER_OBJECT_SIZE,
        pyre_object::bytearrayobject::W_BYTEARRAY_USER_GC_TYPE_ID,
        &pyre_object::bytearrayobject::BYTEARRAY_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::bytearrayobject::W_BytearrayObjectUser, map),
        std::mem::offset_of!(pyre_object::bytearrayobject::W_BytearrayObjectUser, storage),
        "W_BytearrayObjectUser",
        "bytearrayobject::W_BytearrayObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x60,
        &inherited_rows(&W_BYTEARRAY_DESCR_GROUP),
    )
});

static W_LIST_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::listobject::W_LIST_USER_OBJECT_SIZE,
        pyre_object::listobject::W_LIST_USER_GC_TYPE_ID,
        &pyre_object::pyobject::LIST_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::listobject::W_ListObjectUser, map),
        std::mem::offset_of!(pyre_object::listobject::W_ListObjectUser, storage),
        "W_ListObjectUser",
        "listobject::W_ListObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x70,
        &inherited_rows(&W_LIST_DESCR_GROUP),
    )
});

/// `W_SetObjectUser` (`typedef.py` `_getusercls`). `set` and `frozenset`
/// share this layout and this tid. The vtable is `SET_USER_TYPE`; a
/// `frozenset` subclass reads `map`/`storage` through the same field descrs,
/// the same sharing [`W_SET_DESCR_GROUP`] gives the base payloads.
static W_SET_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::setobject::W_SET_USER_OBJECT_SIZE,
        pyre_object::setobject::W_SET_USER_GC_TYPE_ID,
        &pyre_object::setobject::SET_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::setobject::W_SetObjectUser, map),
        std::mem::offset_of!(pyre_object::setobject::W_SetObjectUser, storage),
        "W_SetObjectUser",
        "setobject::W_SetObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x80,
        &inherited_rows(&W_SET_DESCR_GROUP),
    )
});

/// `W_ArrayUser` (`typedef.py` `_getusercls`).
static W_ARRAY_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        pyre_object::interp_array::W_ARRAY_USER_OBJECT_SIZE,
        pyre_object::interp_array::W_ARRAY_USER_GC_TYPE_ID,
        &pyre_object::interp_array::ARRAY_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_array::W_ArrayUser, map),
        std::mem::offset_of!(pyre_object::interp_array::W_ArrayUser, storage),
        "W_ArrayUser",
        "interp_array::W_ArrayUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x90,
    )
});

/// `W_WeakrefUser` (`typedef.py` `_getusercls`).
static W_WEAKREF_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        pyre_object::weakref::W_WEAKREF_USER_OBJECT_SIZE,
        pyre_object::weakref::W_WEAKREF_USER_GC_TYPE_ID,
        &pyre_object::weakref::WEAKREF_LAYOUT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::weakref::W_WeakrefUser, map),
        std::mem::offset_of!(pyre_object::weakref::W_WeakrefUser, storage),
        "W_WeakrefUser",
        "weakref::W_WeakrefUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xA0,
    )
});

static W_ENUMERATE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::functional::W_EnumerateUser>(),
        pyre_object::functional::W_ENUMERATE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::functional::ENUMERATE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::functional::W_EnumerateUser, map),
        std::mem::offset_of!(pyre_object::functional::W_EnumerateUser, storage),
        "W_EnumerateUser",
        "functional::W_EnumerateUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xB0,
    )
});

static W_MAP_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::functional::W_MapUser>(),
        pyre_object::functional::W_MAP_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::functional::MAP_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::functional::W_MapUser, map),
        std::mem::offset_of!(pyre_object::functional::W_MapUser, storage),
        "W_MapUser",
        "functional::W_MapUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xC0,
    )
});

static W_FILTER_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::functional::W_FilterUser>(),
        pyre_object::functional::W_FILTER_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::functional::FILTER_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::functional::W_FilterUser, map),
        std::mem::offset_of!(pyre_object::functional::W_FilterUser, storage),
        "W_FilterUser",
        "functional::W_FilterUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xD0,
    )
});

static W_ZIP_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::functional::W_ZipUser>(),
        pyre_object::functional::W_ZIP_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::functional::ZIP_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::functional::W_ZipUser, map),
        std::mem::offset_of!(pyre_object::functional::W_ZipUser, storage),
        "W_ZipUser",
        "functional::W_ZipUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xE0,
    )
});

static W_REVERSED_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::functional::W_ReversedIteratorUser>(),
        pyre_object::functional::W_REVERSED_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::functional::REVERSED_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::functional::W_ReversedIteratorUser, map),
        std::mem::offset_of!(pyre_object::functional::W_ReversedIteratorUser, storage),
        "W_ReversedIteratorUser",
        "functional::W_ReversedIteratorUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF0,
    )
});

static W_SUPER_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::descriptor::W_SuperUser>(),
        pyre_object::descriptor::W_SUPER_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::descriptor::SUPER_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::descriptor::W_SuperUser, map),
        std::mem::offset_of!(pyre_object::descriptor::W_SuperUser, storage),
        "W_SuperUser",
        "descriptor::W_SuperUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x100,
    )
});

static W_PROPERTY_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        std::mem::size_of::<pyre_object::descriptor::W_PropertyUser>(),
        pyre_object::descriptor::W_PROPERTY_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::descriptor::PROPERTY_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::descriptor::W_PropertyUser, map),
        std::mem::offset_of!(pyre_object::descriptor::W_PropertyUser, storage),
        "W_PropertyUser",
        "descriptor::W_PropertyUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x110,
        &listed_payload_rows(&W_PROPERTY_DESCR_GROUP.size_descr),
    )
});

static W_COUNT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_CountUser>(),
        pyre_object::interp_itertools::W_COUNT_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::COUNT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_CountUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_CountUser, storage),
        "W_CountUser",
        "interp_itertools::W_CountUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x120,
    )
});

static W_REPEAT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_RepeatUser>(),
        pyre_object::interp_itertools::W_REPEAT_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::REPEAT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_RepeatUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_RepeatUser, storage),
        "W_RepeatUser",
        "interp_itertools::W_RepeatUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x130,
    )
});

static W_TAKEWHILE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_TakeWhileUser>(),
        pyre_object::interp_itertools::W_TAKEWHILE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::TAKEWHILE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_TakeWhileUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_TakeWhileUser, storage),
        "W_TakeWhileUser",
        "interp_itertools::W_TakeWhileUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x140,
    )
});

static W_DROPWHILE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_DropWhileUser>(),
        pyre_object::interp_itertools::W_DROPWHILE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::DROPWHILE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_DropWhileUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_DropWhileUser, storage),
        "W_DropWhileUser",
        "interp_itertools::W_DropWhileUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x150,
    )
});

static W_FILTERFALSE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_FilterFalseUser>(),
        pyre_object::interp_itertools::W_FILTERFALSE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::FILTERFALSE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_FilterFalseUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_FilterFalseUser, storage),
        "W_FilterFalseUser",
        "interp_itertools::W_FilterFalseUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x160,
    )
});

static W_ISLICE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_ISliceUser>(),
        pyre_object::interp_itertools::W_ISLICE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::ISLICE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_ISliceUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_ISliceUser, storage),
        "W_ISliceUser",
        "interp_itertools::W_ISliceUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x170,
    )
});

static W_BATCHED_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_BatchedUser>(),
        pyre_object::interp_itertools::W_BATCHED_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::BATCHED_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_BatchedUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_BatchedUser, storage),
        "W_BatchedUser",
        "interp_itertools::W_BatchedUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x180,
    )
});

static W_PRODUCT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_ProductUser>(),
        pyre_object::interp_itertools::W_PRODUCT_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::PRODUCT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_ProductUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_ProductUser, storage),
        "W_ProductUser",
        "interp_itertools::W_ProductUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x190,
    )
});

static W_COMBINATIONS_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_CombinationsUser>(),
        pyre_object::interp_itertools::W_COMBINATIONS_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::COMBINATIONS_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_CombinationsUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_CombinationsUser, storage),
        "W_CombinationsUser",
        "interp_itertools::W_CombinationsUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1A0,
    )
});

static W_COMBINATIONS_WITH_REPLACEMENT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> =
    LazyLock::new(|| {
        build_native_user_mapdict_group(
            std::mem::size_of::<pyre_object::interp_itertools::W_CombinationsWithReplacementUser>(),
            pyre_object::interp_itertools::W_COMBINATIONS_WITH_REPLACEMENT_USER_GC_TYPE_ID_CELL
                .get(),
            &pyre_object::interp_itertools::COMBINATIONS_WITH_REPLACEMENT_USER_TYPE as *const _
                as usize,
            std::mem::offset_of!(
                pyre_object::interp_itertools::W_CombinationsWithReplacementUser,
                map
            ),
            std::mem::offset_of!(
                pyre_object::interp_itertools::W_CombinationsWithReplacementUser,
                storage
            ),
            "W_CombinationsWithReplacementUser",
            "interp_itertools::W_CombinationsWithReplacementUser",
            NATIVE_MAPDICT_DESCR_TAG | 0x1B0,
        )
    });

static W_PERMUTATIONS_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_PermutationsUser>(),
        pyre_object::interp_itertools::W_PERMUTATIONS_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::PERMUTATIONS_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_PermutationsUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_PermutationsUser, storage),
        "W_PermutationsUser",
        "interp_itertools::W_PermutationsUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1C0,
    )
});

/// `interp_itertools.py W_GroupByIterator` fields. No `_immutable_fields_`.
static W_GROUPBY_ITERATOR_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::interp_itertools::W_GroupByIterator>(),
        <pyre_object::interp_itertools::W_GroupByIterator as pyre_object::lltype::GcType>::type_id(
        ),
        &pyre_object::interp_itertools::GROUPBY_ITERATOR_TYPE as *const _ as usize,
        &[
            (
                "groupby",
                std::mem::offset_of!(pyre_object::interp_itertools::W_GroupByIterator, groupby),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_tgtkey",
                std::mem::offset_of!(pyre_object::interp_itertools::W_GroupByIterator, w_tgtkey),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_GroupByIterator",
        "interp_itertools::W_GroupByIterator",
    )
});

/// `interp_itertools.py W_TeeChainedListNode` fields. No `_immutable_fields_`.
/// `lifeline` is `make_weakref_descr` `_lifeline_`.
static W_TEE_DATAOBJECT_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::interp_itertools::W_TeeChainedListNode>(),
        <pyre_object::interp_itertools::W_TeeChainedListNode as pyre_object::lltype::GcType>::type_id(
        ),
        &pyre_object::interp_itertools::TEE_DATAOBJECT_TYPE as *const _ as usize,
        &[
            (
                "w_next",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeChainedListNode, w_next),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_obj",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeChainedListNode, w_obj),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "running",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeChainedListNode, running),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "lifeline",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeChainedListNode, lifeline),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_TeeChainedListNode",
        "interp_itertools::W_TeeChainedListNode",
    )
});

/// `interp_itertools.py W_TeeIterable` fields. No `_immutable_fields_`.
/// `lifeline` is `make_weakref_descr` `_lifeline_`.
static W_TEE_ITERABLE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_object_descr_group_with_def_path(
        std::mem::size_of::<pyre_object::interp_itertools::W_TeeIterable>(),
        <pyre_object::interp_itertools::W_TeeIterable as pyre_object::lltype::GcType>::type_id(),
        &pyre_object::interp_itertools::TEE_ITERABLE_TYPE as *const _ as usize,
        &[
            (
                "w_iterator",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeIterable, w_iterator),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_chained_list",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeIterable, w_chained_list),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "lifeline",
                std::mem::offset_of!(pyre_object::interp_itertools::W_TeeIterable, lifeline),
                std::mem::size_of::<pyre_object::PyObjectRef>(),
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "W_TeeIterable",
        "interp_itertools::W_TeeIterable",
    )
});

static W_GROUPBY_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_GroupByUser>(),
        pyre_object::interp_itertools::W_GROUPBY_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::GROUPBY_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_GroupByUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_GroupByUser, storage),
        "W_GroupByUser",
        "interp_itertools::W_GroupByUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1D0,
    )
});

static W_COMPRESS_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_CompressUser>(),
        pyre_object::interp_itertools::W_COMPRESS_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::COMPRESS_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_CompressUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_CompressUser, storage),
        "W_CompressUser",
        "interp_itertools::W_CompressUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1E0,
    )
});

static W_STARMAP_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_StarMapUser>(),
        pyre_object::interp_itertools::W_STARMAP_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::STARMAP_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_StarMapUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_StarMapUser, storage),
        "W_StarMapUser",
        "interp_itertools::W_StarMapUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1F0,
    )
});

static W_ACCUMULATE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_AccumulateUser>(),
        pyre_object::interp_itertools::W_ACCUMULATE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::ACCUMULATE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_AccumulateUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_AccumulateUser, storage),
        "W_AccumulateUser",
        "interp_itertools::W_AccumulateUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x200,
    )
});

static W_ZIP_LONGEST_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_ZipLongestUser>(),
        pyre_object::interp_itertools::W_ZIP_LONGEST_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::ZIP_LONGEST_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_ZipLongestUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_ZipLongestUser, storage),
        "W_ZipLongestUser",
        "interp_itertools::W_ZipLongestUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x210,
    )
});

static W_PAIRWISE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_PairwiseUser>(),
        pyre_object::interp_itertools::W_PAIRWISE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::PAIRWISE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_PairwiseUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_PairwiseUser, storage),
        "W_PairwiseUser",
        "interp_itertools::W_PairwiseUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x220,
    )
});

static W_CYCLE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_CycleUser>(),
        pyre_object::interp_itertools::W_CYCLE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::CYCLE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_CycleUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_CycleUser, storage),
        "W_CycleUser",
        "interp_itertools::W_CycleUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x230,
    )
});

static W_CHAIN_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_object::interp_itertools::W_ChainUser>(),
        pyre_object::interp_itertools::W_CHAIN_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::interp_itertools::CHAIN_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::interp_itertools::W_ChainUser, map),
        std::mem::offset_of!(pyre_object::interp_itertools::W_ChainUser, storage),
        "W_ChainUser",
        "interp_itertools::W_ChainUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x240,
    )
});

static W_BUFFERABLE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::W_BufferableUser>(),
        pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::W_BUFFERABLE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::BUFFERABLE_USER_TYPE
            as *const _ as usize,
        std::mem::offset_of!(
            pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::W_BufferableUser,
            map
        ),
        std::mem::offset_of!(
            pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::W_BufferableUser,
            storage
        ),
        "W_BufferableUser",
        "module::__pypy__::interp_buffer::bufferable_impl::W_BufferableUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x250,
    )
});

static W_IDENTITY_DICT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::__pypy__::interp_identitydict::W_IdentityDictUser>(),
        pyre_interpreter::module::__pypy__::interp_identitydict::W_IDENTITYDICT_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::__pypy__::interp_identitydict::IDENTITYDICT_USER_TYPE
            as *const _ as usize,
        std::mem::offset_of!(
            pyre_interpreter::module::__pypy__::interp_identitydict::W_IdentityDictUser,
            map
        ),
        std::mem::offset_of!(
            pyre_interpreter::module::__pypy__::interp_identitydict::W_IdentityDictUser,
            storage
        ),
        "W_IdentityDictUser",
        "module::__pypy__::interp_identitydict::W_IdentityDictUser",
        NATIVE_MAPDICT_DESCR_TAG | 0x1010,
    )
});

static W_DEQUE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_collections::W_DequeUser>(),
        pyre_interpreter::module::_collections::W_DEQUE_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_collections::DEQUE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_collections::W_DequeUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_collections::W_DequeUser, storage),
        "W_DequeUser",
        "module::_collections::W_DequeUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF00,
    )
});

static W_STRUCT_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::r#struct::W_StructUser>(),
        pyre_interpreter::module::r#struct::W_STRUCT_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::r#struct::STRUCT_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::r#struct::W_StructUser, map),
        std::mem::offset_of!(pyre_interpreter::module::r#struct::W_StructUser, storage),
        "W_StructUser",
        "module::struct::W_StructUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF10,
    )
});

static W_GENERIC_ALIAS_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    let cache_key = majit_ir::descr::path_hash("_pypy_generic_alias::GenericAliasUser");
    let spec = crate::jitcode_runtime::packed_parent_layout_for(cache_key)
        .expect("GenericAliasUser packed record");
    let header_rows = shipped_header_rows(&spec, false).expect("GenericAliasUser packed header");
    let parent_idxs = packed_parent_row_indices(&spec, header_rows);
    let inlined_parent = intern_packed_parent_arcs(&spec, &parent_idxs);
    build_native_user_mapdict_group_inlining(
        std::mem::size_of::<pyre_object::_pypy_generic_alias::GenericAliasUser>(),
        pyre_object::_pypy_generic_alias::W_GENERIC_ALIAS_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::_pypy_generic_alias::GENERIC_ALIAS_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::_pypy_generic_alias::GenericAliasUser, map),
        std::mem::offset_of!(pyre_object::_pypy_generic_alias::GenericAliasUser, storage),
        "GenericAliasUser",
        "_pypy_generic_alias::GenericAliasUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF20,
        &inlined_parent,
    )
});

static W_LONG_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        pyre_object::longobject::W_LONG_USER_OBJECT_SIZE,
        pyre_object::longobject::W_LONG_USER_GC_TYPE_ID,
        &pyre_object::pyobject::LONG_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::longobject::W_LongObjectUser, map),
        std::mem::offset_of!(pyre_object::longobject::W_LongObjectUser, storage),
        "W_LongObjectUser",
        "longobject::W_LongObjectUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF30,
        &inherited_rows(&W_LONG_DESCR_GROUP),
    )
});

static W_STATICMETHOD_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        std::mem::size_of::<pyre_object::function::StaticMethodUser>(),
        pyre_object::function::W_STATICMETHOD_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::function::STATICMETHOD_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::function::StaticMethodUser, map),
        std::mem::offset_of!(pyre_object::function::StaticMethodUser, storage),
        "StaticMethodUser",
        "function::StaticMethodUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF40,
        &inherited_rows(&W_STATICMETHOD_DESCR_GROUP),
    )
});

static W_CLASSMETHOD_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group_inlining(
        std::mem::size_of::<pyre_object::function::ClassMethodUser>(),
        pyre_object::function::W_CLASSMETHOD_USER_GC_TYPE_ID_CELL.get(),
        &pyre_object::function::CLASSMETHOD_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::function::ClassMethodUser, map),
        std::mem::offset_of!(pyre_object::function::ClassMethodUser, storage),
        "ClassMethodUser",
        "function::ClassMethodUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF50,
        &inherited_rows(&W_CLASSMETHOD_DESCR_GROUP),
    )
});

/// `module.py Module` field descrs. `w_dict` is
/// `Module._immutable_fields_ = ["w_dict", "w_userclass?"]` (pyre has no
/// `w_userclass` analog): `descr.py get_field_descr` `is_pure =
/// STRUCT._immutable_field(fieldname) != False` stamps `is_immutable`,
/// not quasi, matching `PyObject.ob_type` / tuple `wrappeditems`.
static W_MODULE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_object::module::Module;
    let word_ref = |key, offset, immutable| (key, offset, WORD, Type::Ref, false, immutable, false);
    build_object_descr_group_with_def_path(
        pyre_object::module::W_MODULE_OBJECT_SIZE,
        W_MODULE_GC_TYPE_ID,
        &pyre_object::pyobject::MODULE_TYPE as *const _ as usize,
        &[
            word_ref("w_name", std::mem::offset_of!(Module, w_name), false),
            word_ref("w_dict", std::mem::offset_of!(Module, w_dict), true),
            word_ref(
                "w_initialdict",
                std::mem::offset_of!(Module, w_initialdict),
                false,
            ),
            (
                "startup_called",
                std::mem::offset_of!(Module, startup_called),
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                false,
                false,
            ),
            word_ref("lifeline", std::mem::offset_of!(Module, lifeline), false),
        ],
        "Module",
        "module::Module",
    )
});

fn module_field_descr(field_key: &str) -> DescrRef {
    field_descr_from_group_named(&*W_MODULE_DESCR_GROUP, field_key)
}

/// `module.py Module.w_dict` — `_immutable_fields_ = ["w_dict"]`.
pub fn module_w_dict_descr() -> DescrRef {
    module_field_descr("w_dict")
}

static W_MODULE_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        pyre_object::module::W_MODULE_USER_OBJECT_SIZE,
        pyre_object::module::W_MODULE_USER_GC_TYPE_ID,
        &pyre_object::pyobject::MODULE_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_object::module::ModuleUser, map),
        std::mem::offset_of!(pyre_object::module::ModuleUser, storage),
        "ModuleUser",
        "module::ModuleUser",
        NATIVE_MAPDICT_DESCR_TAG | 0xF60,
    )
});

/// Crate-stripped `PyreClassDescriptor.struct_path`.
///
/// Charon drops the crate boundary (`front/mir.rs` `strip_crate_prefix`);
/// `descr.py get_size_descr` keys `cache[STRUCT]` on that path.
fn crate_stripped_class_struct_path(
    descr: &'static pyre_object::lltype::PyreClassDescriptor,
) -> &'static str {
    match descr.struct_path.split_once("::") {
        Some((_, rest)) => rest,
        None => descr.struct_path,
    }
}

static W_LOCAL_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::thread::W_LocalUser>(),
        pyre_interpreter::module::thread::W_LOCAL_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::thread::LOCAL_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::thread::W_LocalUser, map),
        std::mem::offset_of!(pyre_interpreter::module::thread::W_LocalUser, storage),
        "W_LocalUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::thread::W_LOCAL_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xF70,
    )
});

static W_BYTESIO_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_BytesIOUser>(),
        pyre_interpreter::module::_io::W_BYTESIO_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::BYTESIO_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BytesIOUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BytesIOUser, storage),
        "W_BytesIOUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_BYTESIO_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xF80,
    )
});

static W_STRINGIO_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_StringIOUser>(),
        pyre_interpreter::module::_io::W_STRINGIO_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::STRINGIO_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_StringIOUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_StringIOUser, storage),
        "W_StringIOUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_STRINGIO_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xF90,
    )
});

static W_BUFFEREDREADER_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_BufferedReaderUser>(),
        pyre_interpreter::module::_io::W_BUFFEREDREADER_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::BUFFEREDREADER_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedReaderUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedReaderUser, storage),
        "W_BufferedReaderUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_BUFFEREDREADER_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFA0,
    )
});

static W_BUFFEREDWRITER_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_BufferedWriterUser>(),
        pyre_interpreter::module::_io::W_BUFFEREDWRITER_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::BUFFEREDWRITER_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedWriterUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedWriterUser, storage),
        "W_BufferedWriterUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_BUFFEREDWRITER_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFB0,
    )
});

static W_BUFFEREDRWPAIR_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_BufferedRWPairUser>(),
        pyre_interpreter::module::_io::W_BUFFEREDRWPAIR_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::BUFFEREDRWPAIR_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedRWPairUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedRWPairUser, storage),
        "W_BufferedRWPairUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_BUFFEREDRWPAIR_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFC0,
    )
});

static W_BUFFEREDRANDOM_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_BufferedRandomUser>(),
        pyre_interpreter::module::_io::W_BUFFEREDRANDOM_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::BUFFEREDRANDOM_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedRandomUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_BufferedRandomUser, storage),
        "W_BufferedRandomUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_BUFFEREDRANDOM_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFD0,
    )
});

static W_FILEIO_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_FileIOUser>(),
        pyre_interpreter::module::_io::W_FILEIO_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::FILEIO_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_FileIOUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_FileIOUser, storage),
        "W_FileIOUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_FILEIO_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0x1000,
    )
});

static W_TEXTIOWRAPPER_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_TextIOWrapperUser>(),
        pyre_interpreter::module::_io::W_TEXTIOWRAPPER_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::TEXTIOWRAPPER_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_TextIOWrapperUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_TextIOWrapperUser, storage),
        "W_TextIOWrapperUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_TEXTIOWRAPPER_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFE0,
    )
});

unsafe fn winconsoleio_user_mapdict_descr(
    obj: pyre_object::PyObjectRef,
    field: usize,
) -> Option<DescrRef> {
    #[cfg(all(windows, not(feature = "sandbox")))]
    {
        if unsafe {
            pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::WINCONSOLEIO_USER_TYPE)
        } {
            return Some(field_descr_from_group(
                &W_WINCONSOLEIO_USER_DESCR_GROUP,
                field,
            ));
        }
    }
    let _ = (obj, field);
    None
}

#[cfg(all(windows, not(feature = "sandbox")))]
static W_WINCONSOLEIO_USER_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    build_native_user_mapdict_group(
        std::mem::size_of::<pyre_interpreter::module::_io::W_WinConsoleIOUser>(),
        pyre_interpreter::module::_io::W_WINCONSOLEIO_USER_GC_TYPE_ID_CELL.get(),
        &pyre_interpreter::module::_io::WINCONSOLEIO_USER_TYPE as *const _ as usize,
        std::mem::offset_of!(pyre_interpreter::module::_io::W_WinConsoleIOUser, map),
        std::mem::offset_of!(pyre_interpreter::module::_io::W_WinConsoleIOUser, storage),
        "W_WinConsoleIOUser",
        crate_stripped_class_struct_path(
            &pyre_interpreter::module::_io::W_WINCONSOLEIO_USER_PYRE_CLASS_DESCRIPTOR,
        ),
        NATIVE_MAPDICT_DESCR_TAG | 0xFF0,
    )
});

struct ModuleUserLayoutGroup {
    /// `ob_type` of a `typedef.py` `_getusercls` instance.
    pytype: usize,
    /// Crate-stripped `struct_path`, the `DECLARED_GROUPS` def-path spelling.
    #[cfg(test)]
    def_path: &'static str,
    group: PyreObjectDescrGroup,
}

/// `MapdictStorageMixin` groups for module user layouts (`typedef.py`
/// `_getusercls`).
///
/// Built from `for_each_class_descriptor`, keeping `mapdict_user_layout`
/// descriptors whose `struct_path` starts with `pyre_module`. Sorted by
/// `struct_path`: `linkme` order differs between the build-script process
/// and the runtime binary, and the field index has to agree across that
/// boundary. With no such descriptors linked the vector is empty.
static MODULE_USER_LAYOUT_DESCR_GROUPS: LazyLock<Vec<ModuleUserLayoutGroup>> =
    LazyLock::new(|| {
        const PREFIX: &str = "pyre_module::";
        let mut descrs: Vec<&'static pyre_object::lltype::PyreClassDescriptor> = Vec::new();
        pyre_object::lltype::for_each_class_descriptor(|descr| {
            if descr.mapdict_user_layout && descr.struct_path.starts_with(PREFIX) {
                descrs.push(descr);
            }
        });
        descrs.sort_by(|left, right| left.struct_path.cmp(right.struct_path));
        descrs
            .into_iter()
            .enumerate()
            .map(|(index, descr)| {
                let map_off = unsafe { (*descr.pytype_ptr).mapdict_offset };
                assert!(map_off != 0, "{}", descr.struct_path);
                let def_path = &descr.struct_path[PREFIX.len()..];
                let simple_name = match def_path.rsplit_once("::") {
                    Some((_, name)) => name,
                    None => def_path,
                };
                let tag = NATIVE_MAPDICT_DESCR_TAG | (0x260 + 0x10 * (index as u32));
                let group = build_native_user_mapdict_group(
                    descr.object_size,
                    descr.gc_type_id.get(),
                    descr.pytype_ptr as usize,
                    map_off,
                    map_off + WORD,
                    simple_name,
                    def_path,
                    tag,
                );
                ModuleUserLayoutGroup {
                    pytype: descr.pytype_ptr as usize,
                    #[cfg(test)]
                    def_path,
                    group,
                }
            })
            .collect()
    });

/// Map or storage descr for a module user layout. Exact instances carry the
/// base typeptr and return `None`. `field` is 0 for `map` and 1 for `storage`.
///
/// # Safety
/// `obj` must be a live object.
unsafe fn module_user_layout_mapdict_descr(
    obj: pyre_object::PyObjectRef,
    field: usize,
) -> Option<DescrRef> {
    let ob_type = unsafe { (*obj).ob_type } as usize;
    for entry in MODULE_USER_LAYOUT_DESCR_GROUPS.iter() {
        if entry.pytype == ob_type {
            return Some(field_descr_from_group(&entry.group, field));
        }
    }
    None
}

/// `W_ObjectObject.map` (`objectobject.rs`) — the instance shape word,
/// `self.map` of PyPy's `MapdictStorageMixin` (`mapdict.py`). A GCREF so
/// the LOAD_ATTR fast path can `getfield_gc_r` then `guard_value` it to a
/// `ConstPtr` (`jit.promote(self.map)`, mapdict.py), after which the
/// resolved `storageindex` is a green constant. `clear_gc_fields` zeros
/// the field at malloc.
pub fn object_map_descr() -> DescrRef {
    field_descr_from_group(&W_OBJECT_OBJECT_DESCR_GROUP, 0)
}

/// `W_ObjectObject.storage` (`objectobject.rs`) — `self.storage` of
/// `MapdictStorageMixin` (`mapdict.py`), a `Ptr(GcArray(OBJECTPTR))` block
/// of attribute values. Read as a `Ref` (the block pointer) so the LOAD_ATTR
/// fast path can then `getarrayitem_gc_r` the value at the green-constant
/// `storageindex` (`mapdict.py` `_mapdict_read_storage`), mirroring
/// `list_items_descr` → `pyobject_gcarray_descr`. Mutable: STORE_ATTR grows /
/// replaces the block.
pub fn object_storage_descr() -> DescrRef {
    field_descr_from_group(&W_OBJECT_OBJECT_DESCR_GROUP, 1)
}

/// Map field for a receiver already proven to carry a translated mapdict
/// layout.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn mapdict_map_descr(obj: pyre_object::PyObjectRef) -> DescrRef {
    if unsafe { pyre_object::is_int(obj) } {
        field_descr_from_group(&W_INT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_float(obj) } {
        field_descr_from_group(&W_FLOAT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::bytesobject::is_bytes(obj) } {
        field_descr_from_group(&W_BYTES_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::bytearrayobject::is_bytearray(obj) } {
        field_descr_from_group(&W_BYTEARRAY_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_list(obj) } {
        field_descr_from_group(&W_LIST_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_set_or_frozenset(obj) } {
        field_descr_from_group(&W_SET_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_array::is_array(obj) } {
        field_descr_from_group(&W_ARRAY_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::weakref::is_typed_weakref(obj) } {
        field_descr_from_group(&W_WEAKREF_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_complex(obj) } {
        field_descr_from_group(&W_COMPLEX_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_str(obj) } {
        field_descr_from_group(&W_UNICODE_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::is_tuple(obj)
            && !pyre_object::specialisedtupleobject::is_specialised_tuple(obj)
    } {
        field_descr_from_group(&W_TUPLE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::functional::is_enumerate(obj) } {
        field_descr_from_group(&W_ENUMERATE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::functional::is_map(obj) } {
        field_descr_from_group(&W_MAP_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::functional::is_filter(obj) } {
        field_descr_from_group(&W_FILTER_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::functional::is_zip(obj) } {
        field_descr_from_group(&W_ZIP_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::functional::is_reversed(obj) } {
        field_descr_from_group(&W_REVERSED_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::descriptor::is_super(obj) } {
        field_descr_from_group(&W_SUPER_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::descriptor::is_property(obj) } {
        field_descr_from_group(&W_PROPERTY_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_count(obj) } {
        field_descr_from_group(&W_COUNT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_repeat(obj) } {
        field_descr_from_group(&W_REPEAT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_takewhile(obj) } {
        field_descr_from_group(&W_TAKEWHILE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_dropwhile(obj) } {
        field_descr_from_group(&W_DROPWHILE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_filterfalse(obj) } {
        field_descr_from_group(&W_FILTERFALSE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_islice(obj) } {
        field_descr_from_group(&W_ISLICE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_batched(obj) } {
        field_descr_from_group(&W_BATCHED_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_product(obj) } {
        field_descr_from_group(&W_PRODUCT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_combinations(obj) } {
        field_descr_from_group(&W_COMBINATIONS_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_combinations_with_replacement(obj) } {
        field_descr_from_group(&W_COMBINATIONS_WITH_REPLACEMENT_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_permutations(obj) } {
        field_descr_from_group(&W_PERMUTATIONS_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_groupby(obj) } {
        field_descr_from_group(&W_GROUPBY_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_compress(obj) } {
        field_descr_from_group(&W_COMPRESS_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_starmap(obj) } {
        field_descr_from_group(&W_STARMAP_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_accumulate(obj) } {
        field_descr_from_group(&W_ACCUMULATE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_zip_longest(obj) } {
        field_descr_from_group(&W_ZIP_LONGEST_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_pairwise(obj) } {
        field_descr_from_group(&W_PAIRWISE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_cycle(obj) } {
        field_descr_from_group(&W_CYCLE_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::interp_itertools::is_chain(obj) } {
        field_descr_from_group(&W_CHAIN_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::BUFFERABLE_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFERABLE_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::__pypy__::interp_identitydict::IDENTITYDICT_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_IDENTITY_DICT_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_collections::DEQUE_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_DEQUE_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::r#struct::STRUCT_USER_TYPE)
    } {
        field_descr_from_group(&W_STRUCT_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::_pypy_generic_alias::GENERIC_ALIAS_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_GENERIC_ALIAS_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::is_long(obj) } {
        field_descr_from_group(&W_LONG_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_object::function::STATICMETHOD_USER_TYPE)
    } {
        field_descr_from_group(&W_STATICMETHOD_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_object::function::CLASSMETHOD_USER_TYPE)
    } {
        field_descr_from_group(&W_CLASSMETHOD_USER_DESCR_GROUP, 0)
    } else if unsafe { pyre_object::py_type_check(obj, &pyre_object::pyobject::MODULE_USER_TYPE) } {
        field_descr_from_group(&W_MODULE_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::thread::LOCAL_USER_TYPE)
    } {
        field_descr_from_group(&W_LOCAL_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::BYTESIO_USER_TYPE)
    } {
        field_descr_from_group(&W_BYTESIO_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::STRINGIO_USER_TYPE)
    } {
        field_descr_from_group(&W_STRINGIO_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDREADER_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDREADER_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDWRITER_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDWRITER_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDRWPAIR_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDRWPAIR_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDRANDOM_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDRANDOM_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::TEXTIOWRAPPER_USER_TYPE)
    } {
        field_descr_from_group(&W_TEXTIOWRAPPER_USER_DESCR_GROUP, 0)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::FILEIO_USER_TYPE)
    } {
        field_descr_from_group(&W_FILEIO_USER_DESCR_GROUP, 0)
    } else if let Some(descr) = unsafe { winconsoleio_user_mapdict_descr(obj, 0) } {
        descr
    } else if let Some(descr) = unsafe { module_user_layout_mapdict_descr(obj, 0) } {
        descr
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::interp_exceptions::BASE_EXCEPTION_USER_TYPE,
        )
    } {
        exception_user_mapdict_descr(false, EXC_USER_MAP_OFFSET)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE,
        )
    } {
        exception_user_mapdict_descr(true, EXC_EXTENDED_USER_MAP_OFFSET)
    } else if unsafe { pyre_object::py_type_check(obj, &pyre_object::mapdict::MAPDICT_OBJECT_TYPE) }
    {
        field_descr_from_group(&MAPDICT_OBJECT_DESCR_GROUP, 0)
    } else {
        object_map_descr()
    }
}

/// Storage-field sibling of [`mapdict_map_descr`].
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn mapdict_storage_descr(obj: pyre_object::PyObjectRef) -> DescrRef {
    if unsafe { pyre_object::is_int(obj) } {
        field_descr_from_group(&W_INT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_float(obj) } {
        field_descr_from_group(&W_FLOAT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::bytesobject::is_bytes(obj) } {
        field_descr_from_group(&W_BYTES_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::bytearrayobject::is_bytearray(obj) } {
        field_descr_from_group(&W_BYTEARRAY_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_list(obj) } {
        field_descr_from_group(&W_LIST_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_set_or_frozenset(obj) } {
        field_descr_from_group(&W_SET_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_array::is_array(obj) } {
        field_descr_from_group(&W_ARRAY_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::weakref::is_typed_weakref(obj) } {
        field_descr_from_group(&W_WEAKREF_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_complex(obj) } {
        field_descr_from_group(&W_COMPLEX_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_str(obj) } {
        field_descr_from_group(&W_UNICODE_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::is_tuple(obj)
            && !pyre_object::specialisedtupleobject::is_specialised_tuple(obj)
    } {
        field_descr_from_group(&W_TUPLE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::functional::is_enumerate(obj) } {
        field_descr_from_group(&W_ENUMERATE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::functional::is_map(obj) } {
        field_descr_from_group(&W_MAP_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::functional::is_filter(obj) } {
        field_descr_from_group(&W_FILTER_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::functional::is_zip(obj) } {
        field_descr_from_group(&W_ZIP_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::functional::is_reversed(obj) } {
        field_descr_from_group(&W_REVERSED_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::descriptor::is_super(obj) } {
        field_descr_from_group(&W_SUPER_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::descriptor::is_property(obj) } {
        field_descr_from_group(&W_PROPERTY_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_count(obj) } {
        field_descr_from_group(&W_COUNT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_repeat(obj) } {
        field_descr_from_group(&W_REPEAT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_takewhile(obj) } {
        field_descr_from_group(&W_TAKEWHILE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_dropwhile(obj) } {
        field_descr_from_group(&W_DROPWHILE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_filterfalse(obj) } {
        field_descr_from_group(&W_FILTERFALSE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_islice(obj) } {
        field_descr_from_group(&W_ISLICE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_batched(obj) } {
        field_descr_from_group(&W_BATCHED_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_product(obj) } {
        field_descr_from_group(&W_PRODUCT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_combinations(obj) } {
        field_descr_from_group(&W_COMBINATIONS_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_combinations_with_replacement(obj) } {
        field_descr_from_group(&W_COMBINATIONS_WITH_REPLACEMENT_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_permutations(obj) } {
        field_descr_from_group(&W_PERMUTATIONS_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_groupby(obj) } {
        field_descr_from_group(&W_GROUPBY_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_compress(obj) } {
        field_descr_from_group(&W_COMPRESS_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_starmap(obj) } {
        field_descr_from_group(&W_STARMAP_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_accumulate(obj) } {
        field_descr_from_group(&W_ACCUMULATE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_zip_longest(obj) } {
        field_descr_from_group(&W_ZIP_LONGEST_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_pairwise(obj) } {
        field_descr_from_group(&W_PAIRWISE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_cycle(obj) } {
        field_descr_from_group(&W_CYCLE_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::interp_itertools::is_chain(obj) } {
        field_descr_from_group(&W_CHAIN_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::__pypy__::interp_buffer::bufferable_impl::BUFFERABLE_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFERABLE_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::__pypy__::interp_identitydict::IDENTITYDICT_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_IDENTITY_DICT_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_collections::DEQUE_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_DEQUE_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::r#struct::STRUCT_USER_TYPE)
    } {
        field_descr_from_group(&W_STRUCT_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::_pypy_generic_alias::GENERIC_ALIAS_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_GENERIC_ALIAS_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::is_long(obj) } {
        field_descr_from_group(&W_LONG_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_object::function::STATICMETHOD_USER_TYPE)
    } {
        field_descr_from_group(&W_STATICMETHOD_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_object::function::CLASSMETHOD_USER_TYPE)
    } {
        field_descr_from_group(&W_CLASSMETHOD_USER_DESCR_GROUP, 1)
    } else if unsafe { pyre_object::py_type_check(obj, &pyre_object::pyobject::MODULE_USER_TYPE) } {
        field_descr_from_group(&W_MODULE_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::thread::LOCAL_USER_TYPE)
    } {
        field_descr_from_group(&W_LOCAL_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::BYTESIO_USER_TYPE)
    } {
        field_descr_from_group(&W_BYTESIO_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::STRINGIO_USER_TYPE)
    } {
        field_descr_from_group(&W_STRINGIO_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDREADER_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDREADER_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDWRITER_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDWRITER_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDRWPAIR_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDRWPAIR_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_interpreter::module::_io::BUFFEREDRANDOM_USER_TYPE,
        )
    } {
        field_descr_from_group(&W_BUFFEREDRANDOM_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::TEXTIOWRAPPER_USER_TYPE)
    } {
        field_descr_from_group(&W_TEXTIOWRAPPER_USER_DESCR_GROUP, 1)
    } else if unsafe {
        pyre_object::py_type_check(obj, &pyre_interpreter::module::_io::FILEIO_USER_TYPE)
    } {
        field_descr_from_group(&W_FILEIO_USER_DESCR_GROUP, 1)
    } else if let Some(descr) = unsafe { winconsoleio_user_mapdict_descr(obj, 1) } {
        descr
    } else if let Some(descr) = unsafe { module_user_layout_mapdict_descr(obj, 1) } {
        descr
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::interp_exceptions::BASE_EXCEPTION_USER_TYPE,
        )
    } {
        exception_user_mapdict_descr(false, EXC_USER_STORAGE_OFFSET)
    } else if unsafe {
        pyre_object::py_type_check(
            obj,
            &pyre_object::interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE,
        )
    } {
        exception_user_mapdict_descr(true, EXC_EXTENDED_USER_STORAGE_OFFSET)
    } else if unsafe { pyre_object::py_type_check(obj, &pyre_object::mapdict::MAPDICT_OBJECT_TYPE) }
    {
        field_descr_from_group(&MAPDICT_OBJECT_DESCR_GROUP, 1)
    } else {
        object_storage_descr()
    }
}

/// The instance's own `PyObject.w_class` — the Python class `w_instance_new`
/// stamps into the header. Kept in the instance group (not the standalone
/// `w_class_descr`) so the instantiation emit's store is a virtual field of
/// the same size descr; see [`W_OBJECT_OBJECT_DESCR_GROUP`].
pub fn object_header_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// Size descriptor for an exact `object()` allocation via `NewWithVtable`
/// (vtable = `&INSTANCE_TYPE`); the header `w_class` and `map` are
/// `SetfieldGc`'d after, and `storage` stays at the allocator's zero (the
/// `_mapdict_init_empty` `storage = None` state).
pub fn w_object_object_size_descr() -> DescrRef {
    W_OBJECT_OBJECT_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for every other `W_ObjectObject` carrier
/// (`typedef.py` `_getusercls(W_ObjectObject)`). Field descrs are the
/// exact-object group's Arcs. `NewWithVtable` uses `INSTANCE_USER_TYPE`
/// and `W_OBJECT_OBJECT_USER_GC_TYPE_ID`, keyed
/// `objectobject::W_ObjectObjectUser`. `descr.py get_size_descr(gccache,
/// STRUCT, vtable)` cache-or-mint on `cache[STRUCT]`.
pub fn w_object_object_user_size_descr() -> DescrRef {
    LazyLock::force(&W_OBJECT_OBJECT_DESCR_GROUP);
    let mut gc = majit_ir::descr::gc_cache().lock();
    let cache_key = majit_ir::descr::path_hash("objectobject::W_ObjectObjectUser");
    let key = majit_ir::descr::LLType::Struct(cache_key);
    if let Some(descr) = gc._cache_size.get(&key) {
        return descr.clone();
    }
    let fields = W_OBJECT_OBJECT_DESCR_GROUP
        .size_descr
        .all_fielddescrs()
        .to_vec();
    let mut sd = majit_ir::descr::SimpleSizeDescr::with_vtable(
        W_OBJECT_OBJECT_USER_SIZE_INDEX,
        pyre_object::objectobject::W_OBJECT_OBJECT_USER_SIZE,
        pyre_object::objectobject::W_OBJECT_OBJECT_USER_GC_TYPE_ID,
        &pyre_object::pyobject::INSTANCE_USER_TYPE as *const _ as usize,
    );
    sd.set_cache_key(cache_key);
    let descr = Arc::new(sd.with_all_fielddescrs(fields)) as DescrRef;
    gc.register_keyed_size(key.clone(), descr.clone());
    gc._cache_size.get(&key).cloned().unwrap_or(descr)
}

/// `rlist.py` `l.length` — live length of the array in `items`, for every
/// strategy that stores one. Empty, Size and the range strategies keep 0.
pub fn list_length_descr() -> DescrRef {
    field_descr_from_group_named(&W_LIST_DESCR_GROUP, "length")
}

/// `rlist.py` `l.items` — pointer to the GcArray body of the current
/// strategy. Callers combine it with that strategy's array descr:
/// `pyobject_gcarray_descr` for Object / Bytes / Ascii, `int_gcarray_descr`
/// for Integer / IntOrFloat, `float_gcarray_descr` for Float. The capacity is
/// `ArraylenGc` against the same array descr.
pub fn list_items_descr() -> DescrRef {
    field_descr_from_group_named(&W_LIST_DESCR_GROUP, "items")
}

pub fn list_strategy_descr() -> DescrRef {
    field_descr_from_group_named(&W_LIST_DESCR_GROUP, "strategy")
}

pub fn list_w_class_descr() -> DescrRef {
    w_class_descr()
}

/// `Ptr(GcArray(OBJECTPTR))` — `wrappeditems` body per
/// `tupleobject.py` `_immutable_fields_ = ['wrappeditems[*]']`.
/// Immutable. Length comes from `arraylen_gc(items_block,
/// pyobject_gcarray_descr)` against the GcArray header — no
/// `tuple_length_descr` exists per upstream tupleobject.py:376-390
/// (`W_TupleObject` carries no separate length field).
pub fn tuple_wrappeditems_descr() -> DescrRef {
    field_descr_from_group_named(&W_TUPLE_DESCR_GROUP, "wrappeditems")
}

pub fn tuple_w_class_descr() -> DescrRef {
    w_class_descr()
}

pub fn tuple_hash_descr() -> DescrRef {
    field_descr_from_group_named(&W_TUPLE_DESCR_GROUP, "hash")
}

/// `W_SpecialisedTupleObject_ii.value0` — inline `i64` per
/// `specialisedtupleobject.py cls`. Immutable.
pub fn specialised_tuple_ii_value0_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_II_DESCR_GROUP, 0)
}

/// `W_SpecialisedTupleObject_ii.value1` — inline `i64`. Immutable.
pub fn specialised_tuple_ii_value1_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_II_DESCR_GROUP, 1)
}

pub fn specialised_tuple_ii_w_class_descr() -> DescrRef {
    w_class_descr()
}

pub fn specialised_tuple_ii_hash_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_II_DESCR_GROUP, 2)
}

/// `W_SpecialisedTupleObject_ff.value0` — inline `f64`. Immutable.
pub fn specialised_tuple_ff_value0_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_FF_DESCR_GROUP, 0)
}

/// `W_SpecialisedTupleObject_ff.value1` — inline `f64`. Immutable.
pub fn specialised_tuple_ff_value1_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_FF_DESCR_GROUP, 1)
}

pub fn specialised_tuple_ff_w_class_descr() -> DescrRef {
    w_class_descr()
}

pub fn specialised_tuple_ff_hash_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_FF_DESCR_GROUP, 2)
}

/// `W_SpecialisedTupleObject_oo.value0` — inline `PyObjectRef`. Immutable.
pub fn specialised_tuple_oo_value0_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_OO_DESCR_GROUP, 0)
}

/// `W_SpecialisedTupleObject_oo.value1` — inline `PyObjectRef`. Immutable.
pub fn specialised_tuple_oo_value1_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_OO_DESCR_GROUP, 1)
}

pub fn specialised_tuple_oo_w_class_descr() -> DescrRef {
    w_class_descr()
}

pub fn specialised_tuple_oo_hash_descr() -> DescrRef {
    field_descr_from_group(&SPECIALISED_TUPLE_OO_DESCR_GROUP, 2)
}

/// `ItemsBlock.capacity` — the GcArray length header at offset 0 of
/// an `ItemsBlock`, matching `rlist.py:84/251` `len(l.items)`
/// (allocated capacity, not live length). Immutable: once a block is
/// allocated the capacity is fixed; resize allocates a fresh block.
/// Callers combine `list_items_descr()` / `tuple_wrappeditems_descr()`
/// → `ItemsBlock*` with this descr to read the block's allocated size.
/// The group parent lets sub-walk reads pass the optimizer's
/// `ensure_ptr_info_arg0` parent lookup.
pub fn items_block_capacity_descr() -> DescrRef {
    field_descr_from_group(&ITEMS_BLOCK_DESCR_GROUP, 0)
}

pub fn int_intval_descr() -> DescrRef {
    field_descr_from_group(&W_INT_DESCR_GROUP, 0)
}

/// `W_IntObjectUser.intval`. Same FieldDescr object as [`int_intval_descr`]
/// (`heaptracker.py all_fielddescrs` / `descr.py get_field_descr`). A virtual
/// from [`w_int_user_size_descr`] stores through this group's field 2.
pub fn int_user_intval_descr() -> DescrRef {
    field_descr_from_group(&W_INT_USER_DESCR_GROUP, 2)
}

/// `W_IntObjectUser.map` — field 0 of [`W_INT_USER_DESCR_GROUP`].
pub fn int_user_map_descr() -> DescrRef {
    field_descr_from_group(&W_INT_USER_DESCR_GROUP, 0)
}

/// `W_IntObjectUser.storage` — field 1 of [`W_INT_USER_DESCR_GROUP`].
pub fn int_user_storage_descr() -> DescrRef {
    field_descr_from_group(&W_INT_USER_DESCR_GROUP, 1)
}

pub fn bool_intval_descr() -> DescrRef {
    field_descr_from_group(&W_BOOL_DESCR_GROUP, 0)
}

/// Look-inside `is_true` reads `PyObject.ob_type` / `w_class` through the
/// translator's `stable_field_index` descrs, not [`w_class_descr`]'s
/// reserved tag. `descr.py get_field_descr` caches by `(STRUCT, fieldname)`.
pub fn pyobject_ob_type_stable_descr() -> DescrRef {
    gc_cached_field_descr(
        "pyobject::PyObject",
        "ob_type",
        "PyObject.ob_type",
        pyre_object::pyobject::OB_TYPE_OFFSET,
        WORD,
        Type::Ref,
        false,
        false,
        false,
        u32::MAX,
    )
}

pub fn pyobject_w_class_stable_descr() -> DescrRef {
    gc_cached_field_descr(
        "pyobject::PyObject",
        "w_class",
        "PyObject.w_class",
        pyre_object::pyobject::W_CLASS_OFFSET,
        WORD,
        Type::Ref,
        false,
        false,
        false,
        u32::MAX,
    )
}

pub fn float_floatval_descr() -> DescrRef {
    field_descr_from_group(&W_FLOAT_DESCR_GROUP, 0)
}

/// `W_FloatObjectUser.floatval`. Same FieldDescr object as
/// [`float_floatval_descr`] (`heaptracker.py all_fielddescrs` /
/// `descr.py get_field_descr`). A virtual from [`w_float_user_size_descr`]
/// stores through this group's field 2.
pub fn float_user_floatval_descr() -> DescrRef {
    field_descr_from_group(&W_FLOAT_USER_DESCR_GROUP, 2)
}

/// `W_FloatObjectUser.map` — field 0 of [`W_FLOAT_USER_DESCR_GROUP`].
pub fn float_user_map_descr() -> DescrRef {
    field_descr_from_group(&W_FLOAT_USER_DESCR_GROUP, 0)
}

/// `W_FloatObjectUser.storage` — field 1 of [`W_FLOAT_USER_DESCR_GROUP`].
pub fn float_user_storage_descr() -> DescrRef {
    field_descr_from_group(&W_FLOAT_USER_DESCR_GROUP, 1)
}

pub fn complex_real_descr() -> DescrRef {
    field_descr_from_group(&W_COMPLEX_DESCR_GROUP, 0)
}

pub fn complex_imag_descr() -> DescrRef {
    field_descr_from_group(&W_COMPLEX_DESCR_GROUP, 1)
}

/// FieldDescr for `W_LongObject.value` (the `*mut BigInt` gc-pointer), for the
/// inline-NEW boxing of a `jit_w_long_*_raw` result.
pub fn long_value_descr() -> DescrRef {
    field_descr_from_group(&W_LONG_DESCR_GROUP, 0)
}

/// Address a `FrameDebugData` field by its byte offset rather than by its
/// position in the group's list: a field added at the head re-points every
/// later index, and the reader that keeps a stale one then guards a
/// neighbouring slot instead of its own.
fn frame_debug_data_field_descr_at(offset: usize) -> DescrRef {
    frame_debug_data_field_descr_at_opt(offset)
        .expect("FrameDebugData descr group has no field at requested offset")
}

/// `descr.py get_field_descr(gccache, FrameDebugData, fieldname)` for a
/// packed field that already knows the slot offset. Missing offset falls
/// through to the generic parent mint.
fn frame_debug_data_field_descr_at_opt(offset: usize) -> Option<DescrRef> {
    let index = FRAME_DEBUG_DATA_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == offset)?;
    Some(field_descr_from_group(
        &*FRAME_DEBUG_DATA_DESCR_GROUP,
        index,
    ))
}

/// `FrameDebugData.w_locals` — the mapping `getorcreatedebug().w_locals`
/// reads at the head of `fast2locals` (pyframe.py).
pub fn frame_debug_data_w_locals_descr() -> DescrRef {
    frame_debug_data_field_descr_at(pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_LOCALS_OFFSET)
}

/// Rare per-frame globals override installed when one PyCode is executed in
/// a namespace other than its first-seen globals.
pub fn frame_debug_data_w_globals_descr() -> DescrRef {
    frame_debug_data_field_descr_at(pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_GLOBALS_OFFSET)
}

/// `FrameDebugData.w_extra_locals` — the dict `framelocalsproxy_setitem`
/// allocates for a key that names no writable fast local.  `fast2locals` never
/// touches it, but `frame_locals_proxy_snapshot` copies it into every mapping
/// `locals()` / `vars()` / `dir()` hand back, so a fold that rebuilds that
/// mapping from fastlocals alone has to see it.
pub fn frame_debug_data_w_extra_locals_descr() -> DescrRef {
    frame_debug_data_field_descr_at(
        pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_EXTRA_LOCALS_OFFSET,
    )
}

/// `FrameDebugData.w_f_trace` — the frame's own trace function, the slot
/// `pyframe.py get_w_f_trace` reads and `dispatch_bytecode`'s jitted arm tests
/// (`_d.w_f_trace is not None`).  The codewriter lowers that test as
/// `getfield_gc_r` after `getfield_vable_r` of `debugdata`.
pub fn frame_debug_data_w_f_trace_descr() -> DescrRef {
    frame_debug_data_field_descr_at(pyre_interpreter::pyframe::FRAME_DEBUG_DATA_W_F_TRACE_OFFSET)
}

/// `FrameDebugData.is_being_profiled` — the Int
/// `pyframe.py PyFrame.get_is_being_profiled` returns when `debugdata`
/// is non-null. Portal `jit_merge_point` promotes this green
/// (`jtransform.py promote_greens`).
pub fn frame_debug_data_is_being_profiled_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        is_being_profiled
    ))
}

/// `FrameDebugData.is_in_line_tracing` — the Int
/// `FrameDebugData::init` stores as false on a fresh payload.
pub fn frame_debug_data_is_in_line_tracing_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        is_in_line_tracing
    ))
}

/// `FrameDebugData.f_trace_lines` — the Int
/// `FrameDebugData::init` stores as true on a fresh payload.
pub fn frame_debug_data_f_trace_lines_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        f_trace_lines
    ))
}

/// `FrameDebugData.f_trace_opcodes` — the Int
/// `FrameDebugData::init` stores as false on a fresh payload.
pub fn frame_debug_data_f_trace_opcodes_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        f_trace_opcodes
    ))
}

/// `FrameDebugData.instr_prev_plus_one` — the Signed
/// `FrameDebugData::init` stores as 0 on a fresh payload.
pub fn frame_debug_data_instr_prev_plus_one_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        instr_prev_plus_one
    ))
}

/// `FrameDebugData.f_lineno` — the Signed
/// `getorcreate_debug_data(-1)` stores as the init lineno of a new frame.
pub fn frame_debug_data_f_lineno_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        f_lineno
    ))
}

/// `FrameDebugData.hidden_operationerr` — the Ref
/// `FrameDebugData::init` stores as PY_NULL on a fresh payload.
pub fn frame_debug_data_hidden_operationerr_descr() -> DescrRef {
    frame_debug_data_field_descr_at(std::mem::offset_of!(
        pyre_interpreter::pyframe::FrameDebugData,
        hidden_operationerr
    ))
}

/// `len(bytes)` returns the byte count.  `bytesobject.py` reads it as
/// `len(self._value)` on the RPython string; pyre precomputes it into
/// `W_BytesObject.len` (`len(_value)`), so the same answer is one
/// immutable field read.
pub fn bytes_len_descr() -> DescrRef {
    field_descr_from_group(&W_BYTES_DESCR_GROUP, 1)
}

/// `W_BytearrayObject.length` — the count `bytearrayobject.py:_len` answers
/// with. Mutable; see [`W_BYTEARRAY_DESCR_GROUP`].
pub fn bytearray_length_descr() -> DescrRef {
    field_descr_from_group(&W_BYTEARRAY_DESCR_GROUP, 1)
}

/// `W_SetObject.len` — the count `setobject.py`'s `length` answers with,
/// reached there through the strategy. Mutable; see [`W_SET_DESCR_GROUP`].
pub fn set_len_descr() -> DescrRef {
    // `sstorage`, `strategy`, then `len`.
    field_descr_from_group(&W_SET_DESCR_GROUP, 2)
}

pub fn str_len_descr() -> DescrRef {
    // Python len(str) returns codepoint count.
    // unicodeobject.py W_UnicodeObject._len() → _length field.
    // `W_UnicodeObject.len` is a `usize`: 8 bytes on 64-bit, 4 on wasm32 — a
    // hardcoded 8 reads the adjacent field into the high half on a 32-bit
    // target (blackhole resume of `len(str)`).
    field_descr_from_group(&W_UNICODE_DESCR_GROUP, 2)
}

/// `W_UnicodeObject.value` — `_utf8`, the rstr `STR` payload
/// `descr_add` concatenates.
pub fn unicode_utf8_descr() -> DescrRef {
    field_descr_from_group(&W_UNICODE_DESCR_GROUP, 0)
}

/// `W_UnicodeObject.byte_len` — cached `len(_utf8)`, the rstr `STR` length.
pub fn unicode_byte_len_descr() -> DescrRef {
    field_descr_from_group(&W_UNICODE_DESCR_GROUP, 1)
}

/// `W_UnicodeObject.index_storage` — `_index_storage`, `rutf8.null_storage()`
/// until the first non-ASCII index.
pub fn unicode_index_storage_descr() -> DescrRef {
    field_descr_from_group(&W_UNICODE_DESCR_GROUP, 4)
}

// Object header and allocation descriptors.

/// `PyCode` — `pycode.py class PyCode(eval.Code)`, a GC object with a type
/// pointer. The keyed object group is `cache[STRUCT]` for `"pycode::PyCode"`,
/// so translator-minted field descrs and the hand descrs share one
/// `is_object()` parent. Without it `GcCache::get_size_descr` mints a
/// plain-struct parent whose synthetic tid fails `protect_speculative_field`'s
/// non-object typeid equality.
///
/// The collector's `TypeInfo` table remains solely owned by
/// `eval::initialize_gc`; this group only carries that tid on the SizeDescr.
static PYCODE_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::pycode::PyCode;
    // `is_immutable` follows `pycode.py PyCode._immutable_fields_` per field
    // plus `code_ptr` (`jit_immutable_fields`). `co_names_w[*]` is the interned
    // name table and `co_varnames[*]`, `co_freevars[*]`, `co_cellvars[*]` the
    // unwrapped variable names; the field
    // descrs are immutable and the `[*]` item-pure flag lives on
    // `jit_immutable_fields`. `co_name` / `co_qualname` are listed
    // upstream but these slots are realized lazily, so they stay mutable.
    // `w_filename` is realized in `PyCode.__init__` and listed immutable.
    // `w_globals?` is filled on first execution and then promoted.
    let word_int = |key, offset, immutable| (key, offset, WORD, Type::Int, false, immutable, false);
    let word_ref =
        |key, offset, immutable, quasi| (key, offset, WORD, Type::Ref, false, immutable, quasi);
    let int_field = |key, offset, size, signed, immutable| {
        (key, offset, size, Type::Int, signed, immutable, false)
    };
    build_object_descr_group_with_def_path(
        std::mem::size_of::<PyCode>(),
        pyre_interpreter::pycode::W_CODE_GC_TYPE_ID,
        &pyre_interpreter::pycode::CODE_TYPE as *const _ as usize,
        &[
            // Positional order is `PyCode` declaration order with the two
            // `ob_header` words dropped, matching `heaptracker.py
            // all_fielddescrs` / `get_fielddescr_index_in`. The class word is
            // appended last so every real field keeps the index that walk
            // numbers; the walk never numbers a header word.
            //
            // `code_ptr` is `*const CodeObject`, a raw host address
            // (`history.getkind` of `Ptr` whose `TO._gckind == 'raw'` is
            // `"int"`; `get_type_flag` FLAG_UNSIGNED).
            word_int("code_ptr", std::mem::offset_of!(PyCode, code_ptr), true),
            int_field(
                "co_firstlineno_raw",
                std::mem::offset_of!(PyCode, co_firstlineno_raw),
                std::mem::size_of::<i32>(),
                true,
                true,
            ),
            word_int(
                "filename_bytes",
                std::mem::offset_of!(PyCode, filename_bytes),
                false,
            ),
            word_int(
                "co_code_bytes",
                std::mem::offset_of!(PyCode, co_code_bytes),
                true,
            ),
            int_field(
                "filename_inherits_to_nested",
                std::mem::offset_of!(PyCode, filename_inherits_to_nested),
                std::mem::size_of::<bool>(),
                false,
                false,
            ),
            word_ref(
                "w_globals",
                std::mem::offset_of!(PyCode, w_globals),
                true,
                true,
            ),
            word_ref(
                "w_weakreflifeline",
                std::mem::offset_of!(PyCode, w_weakreflifeline),
                false,
                false,
            ),
            int_field(
                "hidden_applevel",
                std::mem::offset_of!(PyCode, hidden_applevel),
                std::mem::size_of::<bool>(),
                false,
                false,
            ),
            int_field(
                "fast_natural_arity",
                std::mem::offset_of!(PyCode, fast_natural_arity),
                std::mem::size_of::<u16>(),
                false,
                false,
            ),
            int_field(
                "npure_cellvars",
                std::mem::offset_of!(PyCode, npure_cellvars),
                std::mem::size_of::<u32>(),
                false,
                false,
            ),
            // `pycode.py PyCode._immutable_fields_`: `co_nlocals`,
            // `co_stacksize`, `co_flags`. `co_nfreevars` is the length of
            // `_immutable_fields_ co_freevars[*]`.
            int_field(
                "co_nlocals",
                std::mem::offset_of!(PyCode, co_nlocals),
                std::mem::size_of::<u32>(),
                false,
                true,
            ),
            int_field(
                "co_stacksize",
                std::mem::offset_of!(PyCode, co_stacksize),
                std::mem::size_of::<u32>(),
                false,
                true,
            ),
            int_field(
                "co_nfreevars",
                std::mem::offset_of!(PyCode, co_nfreevars),
                std::mem::size_of::<u32>(),
                false,
                true,
            ),
            int_field(
                "co_flags",
                std::mem::offset_of!(PyCode, co_flags),
                std::mem::size_of::<u32>(),
                false,
                true,
            ),
            word_ref(
                "cell_families",
                std::mem::offset_of!(PyCode, cell_families),
                true,
                false,
            ),
            word_int(
                "globals_caches",
                std::mem::offset_of!(PyCode, globals_caches),
                false,
            ),
            word_int(
                "mapdict_caches",
                std::mem::offset_of!(PyCode, mapdict_caches),
                false,
            ),
            word_ref(
                "co_consts_w",
                std::mem::offset_of!(PyCode, co_consts_w),
                true,
                false,
            ),
            word_ref(
                "co_names_w",
                std::mem::offset_of!(PyCode, co_names_w),
                true,
                false,
            ),
            word_ref(
                "co_varnames",
                std::mem::offset_of!(PyCode, co_varnames),
                true,
                false,
            ),
            word_ref(
                "co_freevars",
                std::mem::offset_of!(PyCode, co_freevars),
                true,
                false,
            ),
            word_ref(
                "co_cellvars",
                std::mem::offset_of!(PyCode, co_cellvars),
                true,
                false,
            ),
            word_ref(
                "w_qualname",
                std::mem::offset_of!(PyCode, w_qualname),
                false,
                false,
            ),
            word_ref("w_name", std::mem::offset_of!(PyCode, w_name), false, false),
            word_ref(
                "w_filename",
                std::mem::offset_of!(PyCode, w_filename),
                true,
                false,
            ),
            // The translator's `get_type_flag` banks an inline `[T; N]` as
            // one field of T's flag and N times its size, and the EffectInfo
            // write set of `_offset2lineno` names this field, so the runtime
            // descr is that same single field. Listing `item0`..`item3`
            // (`FixedSizeArray`'s fields) needs the codewriter to lower a
            // variable `memo[i]` per item first.
            int_field(
                "addr2line_memo",
                std::mem::offset_of!(PyCode, addr2line_memo),
                std::mem::size_of::<
                    [std::sync::atomic::AtomicI64; pyre_interpreter::pycode::ADDR2LINE_MEMO_WAYS],
                >(),
                true,
                false,
            ),
            word_int(
                "loop_header_info",
                std::mem::offset_of!(PyCode, loop_header_info),
                false,
            ),
            // Hidden `mutate_w_globals` (`rclass.py InstanceRepr._setup_repr` /
            // `quasiimmut.py get_mutate_field_name` of `pycode.py` `"w_globals?"`).
            // `Type::Ref` + `mutate_<name>_lock` match `FUNCTION_DESCR_GROUP`.
            word_ref(
                "mutate_w_globals",
                std::mem::offset_of!(PyCode, mutate_w_globals),
                false,
                false,
            ),
            word_ref(
                "mutate_w_globals_lock",
                std::mem::offset_of!(PyCode, mutate_w_globals_lock),
                false,
                false,
            ),
            int_field(
                "jit_shape",
                std::mem::offset_of!(PyCode, jit_shape),
                std::mem::size_of::<std::sync::atomic::AtomicU8>(),
                false,
                false,
            ),
            // `pycode.py` `PyCode.__init__` stores `_signature = make_signature(self)`.
            // Raw host box, freed by `pycode_destructor`. Not immutable:
            // `optimize_GETFIELD_GC_I` would fold it to a ConstInt and drop
            // the `PyCode` out of `gcrefs_output_list` while the baked
            // pointer remained. `code_ptr` stays pure because that body is
            // not freed.
            word_int(
                "_signature",
                std::mem::offset_of!(PyCode, _signature),
                false,
            ),
            (
                "w_class",
                W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "PyCode",
        "pycode::PyCode",
    )
});

fn pycode_field_descr_at(offset: usize) -> DescrRef {
    let index = PYCODE_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == offset)
        .expect("PyCode descr group has no field at requested offset");
    field_descr_from_group(&PYCODE_DESCR_GROUP, index)
}

pub fn pycode_size_descr() -> DescrRef {
    PYCODE_DESCR_GROUP.size_descr.clone()
}

pub fn pycode_code_ptr_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_PTR_OFFSET)
}

pub fn pycode_w_globals_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_W_GLOBALS_OFFSET)
}

pub fn pycode_mutate_w_globals_descr() -> DescrRef {
    field_descr_from_group_named(&*PYCODE_DESCR_GROUP, "mutate_w_globals")
}

/// `PyCode.w_name` — the realized `co_name` string.  `w_code_name_obj` builds
/// it on first demand and retains it, so the slot IS the getter's value once
/// it is non-null; a null slot declines to the residual, which realizes it.
pub fn pycode_w_name_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_W_NAME_OFFSET)
}

/// `PyCode.w_filename` — `pycode.py PyCode.__init__` stores
/// `space.newfilename(filename)` before the code object is published
/// (`_immutable_fields_` lists `w_filename`). `importing.py update_code_filenames`
/// is the later writer. `w_code_filename_obj` reads the slot.
pub fn pycode_w_filename_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_W_FILENAME_OFFSET)
}

/// `PyCode.co_firstlineno_raw` — a signed 32-bit slot, because 3.14's
/// `CodeType` constructor accepts zero and negative first lines that
/// `CodeObject.first_line_number` cannot hold.
pub fn pycode_co_firstlineno_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_CO_FIRSTLINENO_RAW_OFFSET)
}

/// `PyCode.hidden_applevel` — the frame-hidden flag read by
/// `PyFrame.hide()`.
pub fn pycode_hidden_applevel_descr() -> DescrRef {
    pycode_field_descr_at(pyre_interpreter::pycode::CODE_HIDDEN_APPLEVEL_OFFSET)
}

/// Size descriptor for W_IntObject allocation via NewWithVtable.
/// vtable = &INT_TYPE (ob_type for virtual materialization).
pub fn w_int_size_descr() -> DescrRef {
    W_INT_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_IntObjectUser` allocation via NewWithVtable.
/// vtable = `&INT_USER_TYPE`.
pub fn w_int_user_size_descr() -> DescrRef {
    W_INT_USER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_UnicodeObject` allocation via NewWithVtable.
/// vtable = &STR_TYPE (`unicodeobject.py W_UnicodeObject.__init__`).
pub fn w_unicode_size_descr() -> DescrRef {
    W_UNICODE_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for W_BoolObject allocation via NewWithVtable.
/// vtable = &BOOL_TYPE; type_id = 0 (bool reuses the OBJECT root id).
pub fn w_bool_size_descr() -> DescrRef {
    W_BOOL_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for W_IntRangeIterator allocation via NewWithVtable.
/// vtable = &RANGE_ITER_TYPE; type_id = 0.
pub fn w_range_iter_size_descr() -> DescrRef {
    RANGE_ITER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_IntRangeStepOneIterator` allocation via
/// NewWithVtable.  vtable = &RANGE_ITER_STEP_ONE_TYPE.
pub fn w_range_iter_step_one_size_descr() -> DescrRef {
    RANGE_ITER_STEP_ONE_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_IntRangeOneArgIterator` allocation via
/// NewWithVtable.  vtable = &RANGE_ITER_ONE_ARG_TYPE.
pub fn w_range_iter_one_arg_size_descr() -> DescrRef {
    RANGE_ITER_ONE_ARG_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for W_Range allocation via NewWithVtable.
/// vtable = &RANGE_TYPE.
pub fn w_range_size_descr() -> DescrRef {
    RANGE_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for W_FloatObject allocation via NewWithVtable.
/// vtable = &FLOAT_TYPE (ob_type for virtual materialization).
pub fn w_float_size_descr() -> DescrRef {
    W_FLOAT_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_FloatObjectUser` allocation via NewWithVtable.
/// vtable = `&FLOAT_USER_TYPE`.
pub fn w_float_user_size_descr() -> DescrRef {
    W_FLOAT_USER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_ComplexObject` allocation via NewWithVtable.
/// vtable = &COMPLEX_TYPE (ob_type for virtual materialization).
pub fn w_complex_size_descr() -> DescrRef {
    W_COMPLEX_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for W_LongObject allocation via NewWithVtable (the inline
/// boxing of a bigint result). vtable = &LONG_TYPE (ob_type).
pub fn w_long_size_descr() -> DescrRef {
    W_LONG_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for canonical `W_TupleObject`.
pub fn w_tuple_size_descr() -> DescrRef {
    W_TUPLE_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `iterobject.py W_TupleIterObject`.
pub fn tuple_iter_size_descr() -> DescrRef {
    TUPLE_ITER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `iterobject.py W_FastUnicodeIterObject`.
pub fn fast_unicode_iter_size_descr() -> DescrRef {
    FAST_UNICODE_ITER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `iterobject.py W_StringIterObject`.
pub fn string_iter_size_descr() -> DescrRef {
    STRING_ITER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `iterobject.py W_FastListIterObject`.
pub fn list_iter_size_descr() -> DescrRef {
    LIST_ITER_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `functional.py W_Zip`.
pub fn w_zip_size_descr() -> DescrRef {
    W_ZIP_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `interp_itertools.py W_GroupByIterator`.
pub fn w_groupby_iterator_size_descr() -> DescrRef {
    W_GROUPBY_ITERATOR_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `interp_itertools.py W_TeeChainedListNode`.
pub fn w_tee_dataobject_size_descr() -> DescrRef {
    W_TEE_DATAOBJECT_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `interp_itertools.py W_TeeIterable`.
pub fn w_tee_iterable_size_descr() -> DescrRef {
    W_TEE_ITERABLE_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_SpecialisedTupleObject_ii`.
pub fn specialised_tuple_ii_size_descr() -> DescrRef {
    SPECIALISED_TUPLE_II_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_SpecialisedTupleObject_ff`.
pub fn specialised_tuple_ff_size_descr() -> DescrRef {
    SPECIALISED_TUPLE_FF_DESCR_GROUP.size_descr.clone()
}

/// Size descriptor for `W_SpecialisedTupleObject_oo`.
pub fn specialised_tuple_oo_size_descr() -> DescrRef {
    SPECIALISED_TUPLE_OO_DESCR_GROUP.size_descr.clone()
}

/// Crate-stripped STRUCT name for slim `W_BaseException`.
///
/// `path_hash_stripped_crate` / `module_path_from_source_file` drop
/// the crate segment, so look-inside Getfield of `.kind` and emit
/// Setfield share `interp_exceptions::W_BaseException`. A
/// crate-prefixed spelling is a second hash, not a second type.
/// Extra-field kinds keep the distinct [`W_ExceptionExtended`] SizeDescr
/// identity so `_cache_size` cannot first-write-wins the slim layout
/// onto an OSError.
fn translator_w_base_exception_struct_name() -> &'static str {
    "interp_exceptions::W_BaseException"
}

/// SizeDescr + field descrs for exception allocation via NewWithVtable.
/// `user` selects the realbase struct or its `_getusercls` layout. Exact
/// realbases keep `exc_realbase_pytype` (the slim base is `EXCEPTION_TYPE`);
/// every other class shares the user PyType. Constructor-written fields
/// share offsets across both layouts. `w_context` is written by the walked
/// `error.rs chain_context`; remaining pointer slots stay zeroed by GC
/// pointer clearing (PY_NULL), matching `w_exception_new_empty`.
///
/// Positional order is declaration order with the two `ob_header` words
/// dropped, matching `heaptracker.py all_fielddescrs` /
/// `get_fielddescr_index_in`.  The inherited `PyObject.w_class` leaf is
/// prepended by the group factory; a trailing duplicate is filtered.
fn build_w_exception_group(kind: ExcKind, user: bool) -> PyreObjectDescrGroup {
    const SLIM_FIELDS: &[(&str, usize, usize, Type, bool, bool, bool)] = &[
        ("kind", EXC_KIND_OFFSET, 1, Type::Int, false, false, false),
        (
            "args_w",
            EXC_ARGS_W_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
        (
            "w_cause",
            EXC_W_CAUSE_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
        (
            "w_context",
            EXC_W_CONTEXT_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
        (
            "w_traceback",
            EXC_W_TRACEBACK_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
        (
            "suppress_context",
            EXC_SUPPRESS_CONTEXT_OFFSET,
            1,
            Type::Int,
            false,
            false,
            false,
        ),
        (
            "w_dict",
            EXC_W_DICT_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
        (
            "w_class",
            W_CLASS_OFFSET,
            WORD,
            Type::Ref,
            false,
            false,
            false,
        ),
    ];
    if !exc_kind_uses_extended_layout(kind) {
        return finish_exception_descr_group(kind, user, SLIM_FIELDS.to_vec());
    }
    finish_exception_descr_group(
        kind,
        user,
        vec![
            // Positional order is `W_BaseException` declaration order with the
            // two `ob_header` words dropped, matching `heaptracker.py
            // all_fielddescrs` / `get_fielddescr_index_in`.  The class word is
            // appended last so every real field keeps the index that walk
            // numbers; the walk never numbers a header word.
            // `kind` is a `u8` tag (1 byte, unsigned).
            ("kind", EXC_KIND_OFFSET, 1, Type::Int, false, false, false),
            (
                "args_w",
                EXC_ARGS_W_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_cause",
                EXC_W_CAUSE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            // `w_context` (`__context__`): a GC pointer slot.  Written by
            // the walked `error.rs chain_context`, so the optimizer can track
            // it on the virtual exception.
            (
                "w_context",
                EXC_W_CONTEXT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_traceback",
                EXC_W_TRACEBACK_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            // This plain byte is not included in gc_fielddescrs, so a nursery
            // allocation must initialize it explicitly.
            (
                "suppress_context",
                EXC_SUPPRESS_CONTEXT_OFFSET,
                1,
                Type::Int,
                false,
                false,
                false,
            ),
            (
                "w_object",
                EXC_W_OBJECT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_start",
                EXC_W_START_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_end",
                EXC_W_END_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_reason",
                EXC_W_REASON_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_encoding",
                EXC_W_ENCODING_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_errno",
                EXC_W_ERRNO_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_winerror",
                EXC_W_WINERROR_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_strerror",
                EXC_W_STRERROR_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_filename",
                EXC_W_FILENAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_filename2",
                EXC_W_FILENAME2_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "written",
                EXC_WRITTEN_OFFSET,
                std::mem::size_of::<i64>(),
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "w_code",
                EXC_W_CODE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_value",
                EXC_W_VALUE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_exc_name",
                EXC_W_NAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_attr_obj",
                EXC_W_ATTR_OBJ_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_import_path",
                EXC_W_IMPORT_PATH_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_import_name_from",
                EXC_W_IMPORT_NAME_FROM_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_import_msg",
                EXC_W_IMPORT_MSG_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_msg",
                EXC_W_SYNTAX_MSG_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_filename",
                EXC_W_SYNTAX_FILENAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_lineno",
                EXC_W_SYNTAX_LINENO_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_offset",
                EXC_W_SYNTAX_OFFSET_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_text",
                EXC_W_SYNTAX_TEXT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_end_lineno",
                EXC_W_SYNTAX_END_LINENO_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_end_offset",
                EXC_W_SYNTAX_END_OFFSET_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_print_file_and_line",
                EXC_W_SYNTAX_PRINT_FILE_AND_LINE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_syntax_metadata",
                EXC_W_SYNTAX_METADATA_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_group_message",
                EXC_W_GROUP_MESSAGE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_group_exceptions",
                EXC_W_GROUP_EXCEPTIONS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_group_exceptions_repr",
                EXC_W_GROUP_EXCEPTIONS_REPR_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_dict",
                EXC_W_DICT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "w_class",
                W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
    )
}

/// Size, tid, vtable and STRUCT key for one exception layout.
///
/// `cache_key_name` is the full struct path so [`DECLARED_GROUPS`] hashes
/// the same identity `NewWithVtable` allocates. User layouts append `map`
/// and `storage` after the slim payload. The inherited header leaf is
/// prepended by the group factory.
fn finish_exception_descr_group(
    kind: ExcKind,
    user: bool,
    mut fields: Vec<(&'static str, usize, usize, Type, bool, bool, bool)>,
) -> PyreObjectDescrGroup {
    let extended = exc_kind_uses_extended_layout(kind);
    if user {
        let class = fields
            .pop()
            .expect("exception descr group ends with w_class");
        if extended {
            fields.push((
                "map",
                EXC_EXTENDED_USER_MAP_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ));
            fields.push((
                "storage",
                EXC_EXTENDED_USER_STORAGE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ));
        } else {
            fields.push((
                "map",
                EXC_USER_MAP_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ));
            fields.push((
                "storage",
                EXC_USER_STORAGE_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ));
        }
        fields.push(class);
    }
    let realbase = extended_realbase_struct_names(kind);
    let shares_parent_struct = realbase.0 == "W_ExceptionExtended";
    let (size, tid, vtable, simple_name, def_path) = match (extended, user) {
        (false, false) => (
            W_BASE_EXCEPTION_SIZE,
            W_BASE_EXCEPTION_GC_TYPE_ID,
            &pyre_object::interp_exceptions::EXCEPTION_TYPE as *const _ as usize,
            "W_BaseException",
            "interp_exceptions::W_BaseException",
        ),
        (false, true) => (
            W_BASE_EXCEPTION_USER_SIZE,
            W_BASE_EXCEPTION_USER_GC_TYPE_ID,
            &pyre_object::interp_exceptions::BASE_EXCEPTION_USER_TYPE as *const _ as usize,
            "W_BaseExceptionUser",
            "interp_exceptions::W_BaseExceptionUser",
        ),
        (true, false) => (
            W_EXCEPTION_EXTENDED_SIZE,
            W_EXCEPTION_EXTENDED_GC_TYPE_ID,
            exc_realbase_pytype(kind) as *const _ as usize,
            realbase.0,
            realbase.1,
        ),
        (true, true) => (
            W_EXCEPTION_EXTENDED_USER_SIZE,
            W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID,
            &pyre_object::interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE as *const _ as usize,
            "W_ExceptionExtendedUser",
            "interp_exceptions::W_ExceptionExtendedUser",
        ),
    };
    // `heaptracker.py all_fielddescrs` recurses into the inlined first STRUCT
    // with `get_field_descr(gccache, INNER, name)`, so a derived layout holds
    // the parent's FieldDescr objects for what it inherits, at the parent's
    // indices (`get_fielddescr_index_in`). `OptHeap` keys its field cache on
    // that object: a second descr for `args_w` lets a store through one miss
    // the read through the other.
    let inlined_parent: Vec<Arc<majit_ir::descr::SimpleFieldDescr>> = match (extended, user) {
        (false, false) => Vec::new(),
        // `W_BaseExceptionUser.base` / `W_ExceptionExtended.base`.
        (false, true) => {
            with_w_exception_group_for(ExcKind::BaseException, false, exception_payload_rows)
        }
        (true, false) if shares_parent_struct => {
            with_w_exception_group_for(ExcKind::BaseException, false, exception_payload_rows)
        }
        // `W_StopIteration.base` and its siblings / `W_ExceptionExtendedUser.base`.
        (true, _) => with_w_exception_group_for(ExcKind::OSError, false, exception_payload_rows),
    };
    fields.retain(|&(_, offset, ..)| inlined_parent.iter().all(|fd| fd.offset() != offset));
    let group = build_object_descr_group_inlining_parent(
        size,
        tid,
        vtable,
        &fields,
        simple_name,
        def_path,
        &[],
        &[],
        if !extended && !user {
            translator_w_base_exception_struct_name()
        } else {
            def_path
        },
        false,
        &inlined_parent,
    );
    group
}

/// `(name, path)` of the STRUCT the extra-field realbase of `kind` allocates.
/// `descr.py get_size_descr` caches on the STRUCT, so each realbase has its
/// own and therefore its own vtable.
fn extended_realbase_struct_names(kind: ExcKind) -> (&'static str, &'static str) {
    macro_rules! names {
        ($name:literal) => {
            ($name, concat!("interp_exceptions::", $name))
        };
    }
    match exc_realbase_kind(kind) {
        ExcKind::StopIteration => names!("W_StopIteration"),
        ExcKind::AttributeError => names!("W_AttributeError"),
        ExcKind::SyntaxError => names!("W_SyntaxError"),
        ExcKind::SystemExit => names!("W_SystemExit"),
        ExcKind::UnicodeEncodeError => names!("W_UnicodeEncodeError"),
        ExcKind::UnicodeDecodeError => names!("W_UnicodeDecodeError"),
        ExcKind::UnicodeTranslateError => names!("W_UnicodeTranslateError"),
        ExcKind::ImportError => names!("W_ImportError"),
        ExcKind::NameError => names!("W_NameError"),
        _ => names!("W_ExceptionExtended"),
    }
}

/// A group's listed payload without the inherited class-word leaf: what a
/// struct embedding it as its first field inherits.
///
/// `field_descrs` is the declaration's accessor selection; the packed
/// listed walk is the oracle (`heaptracker.py all_fielddescrs`).
fn exception_payload_rows(
    group: &PyreObjectDescrGroup,
) -> Vec<Arc<majit_ir::descr::SimpleFieldDescr>> {
    listed_payload_rows(&group.size_descr)
}

static W_BASE_EXCEPTION_DESCR_CACHE: LazyLock<Vec<std::sync::OnceLock<PyreObjectDescrGroup>>> =
    LazyLock::new(|| {
        (0..EXC_KIND_COUNT)
            .map(|_| std::sync::OnceLock::new())
            .collect()
    });

/// `_getusercls` groups, indexed by the same `ExcKind` as the base cache.
/// Two `Vec`s, not a side table: base versus user is one bit.
static W_EXCEPTION_USER_DESCR_CACHE: LazyLock<Vec<std::sync::OnceLock<PyreObjectDescrGroup>>> =
    LazyLock::new(|| {
        (0..EXC_KIND_COUNT)
            .map(|_| std::sync::OnceLock::new())
            .collect()
    });

fn with_w_exception_group_for<R>(
    kind: ExcKind,
    user: bool,
    f: impl FnOnce(&PyreObjectDescrGroup) -> R,
) -> R {
    let idx = kind as u8 as usize;
    let cache = if user {
        &W_EXCEPTION_USER_DESCR_CACHE
    } else {
        &W_BASE_EXCEPTION_DESCR_CACHE
    };
    // One build per slot.  A derived layout asks for its parent's group from
    // inside its own build; that is another slot, so the nested request does
    // not wait on this one.
    f(cache[idx].get_or_init(|| build_w_exception_group(kind, user)))
}

/// Map or storage field of a `_getusercls` exception, looked up by offset on
/// the user SizeDescr (`ValueError` for the slim layout, `FileNotFoundError`
/// for the extended one). Both share one struct identity per layout.
fn exception_user_mapdict_descr(extended: bool, offset: usize) -> DescrRef {
    let kind = if extended {
        ExcKind::FileNotFoundError
    } else {
        ExcKind::ValueError
    };
    with_w_exception_group_for(kind, true, |group| w_exception_field_at(group, offset))
}

fn w_exception_field_at(group: &PyreObjectDescrGroup, offset: usize) -> DescrRef {
    if let Some(field) = group.field_descrs.iter().position(|d| d.offset() == offset) {
        return field_descr_from_group(group, field);
    }
    if let Some(fd) = group
        .size_descr
        .all_fielddescrs()
        .iter()
        .find(|d| d.offset() == offset)
    {
        return fd.clone() as DescrRef;
    }
    panic!("exception descr group has no field at offset {offset}")
}

/// Locate a field of the per-kind exception group by offset.  See
/// [`w_exception_dict_descr`] for why offset lookup is the right idiom.
fn w_exception_field_descr_by_offset_for(kind: ExcKind, user: bool, offset: usize) -> DescrRef {
    with_w_exception_group_for(kind, user, |group| w_exception_field_at(group, offset))
}

fn w_exception_field_descr_by_offset(kind: ExcKind, offset: usize) -> DescrRef {
    w_exception_field_descr_by_offset_for(kind, exc_kind_canonical_is_user_layout(kind), offset)
}

/// Field descrs for the exception construction emit: `(size, kind,
/// w_class, args_w)`.  Built and cached per `ExcKind` on first use.
pub fn w_exception_descrs_for(
    kind: ExcKind,
    user: bool,
) -> (DescrRef, DescrRef, DescrRef, DescrRef) {
    with_w_exception_group_for(kind, user, |group| {
        (
            group.size_descr.clone() as DescrRef,
            w_exception_field_at(group, EXC_KIND_OFFSET),
            w_exception_field_at(group, W_CLASS_OFFSET),
            w_exception_field_at(group, EXC_ARGS_W_OFFSET),
        )
    })
}

pub fn w_exception_descrs(kind: ExcKind) -> (DescrRef, DescrRef, DescrRef, DescrRef) {
    w_exception_descrs_for(kind, exc_kind_canonical_is_user_layout(kind))
}

/// Field descr for `W_BaseException.w_dict` (the lazily allocated instance
/// dictionary).  The LOAD_METHOD method-cache fold reads it to pin the
/// receiver at "carries no instance dictionary", which is what makes the
/// folded descriptor safe: a later `e.<name> = ...` allocates the dictionary
/// and side-exits.
///
/// Located by offset rather than by a hand-counted position.  The field
/// list is edited by hand, and naming the wrong index does not fail to
/// compile: it silently reads a neighbouring slot that stays null for an
/// ordinary subclass, which turns the shadowing guard below into a no-op
/// and lets compiled code keep calling a method an instance attribute has
/// already shadowed.
pub fn w_exception_dict_descr_for(kind: ExcKind, user: bool) -> DescrRef {
    w_exception_field_descr_by_offset_for(kind, user, EXC_W_DICT_OFFSET)
}

pub fn w_exception_dict_descr(kind: ExcKind) -> DescrRef {
    w_exception_dict_descr_for(kind, exc_kind_canonical_is_user_layout(kind))
}

/// Field descr for the plain `W_BaseException.suppress_context` byte.
pub fn w_exception_suppress_context_descr_for(kind: ExcKind, user: bool) -> DescrRef {
    w_exception_field_descr_by_offset_for(kind, user, EXC_SUPPRESS_CONTEXT_OFFSET)
}

pub fn w_exception_suppress_context_descr(kind: ExcKind) -> DescrRef {
    w_exception_suppress_context_descr_for(kind, exc_kind_canonical_is_user_layout(kind))
}

/// Field descriptor for `W_BaseException.w_traceback`, sharing the
/// per-kind exception allocation descriptor with the other exception slots.
pub fn w_exception_traceback_descr_for(kind: ExcKind, user: bool) -> DescrRef {
    w_exception_field_descr_by_offset_for(kind, user, EXC_W_TRACEBACK_OFFSET)
}

pub fn w_exception_traceback_descr(kind: ExcKind) -> DescrRef {
    w_exception_traceback_descr_for(kind, exc_kind_canonical_is_user_layout(kind))
}

static PYTRACEBACK_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::pytraceback::{
        PYTRACEBACK_FRAME_OFFSET, PYTRACEBACK_GC_TYPE_ID, PYTRACEBACK_LASTI_OFFSET,
        PYTRACEBACK_LINENO_OFFSET, PYTRACEBACK_OBJECT_SIZE, PYTRACEBACK_TYPE,
        PYTRACEBACK_W_NEXT_OFFSET,
    };

    build_object_descr_group_with_extra_gc_edges(
        PYTRACEBACK_OBJECT_SIZE,
        PYTRACEBACK_GC_TYPE_ID,
        &PYTRACEBACK_TYPE as *const _ as usize,
        &[
            // Positional order is `PyTraceback` declaration order with the
            // two `ob_header` words dropped, matching `heaptracker.py
            // all_fielddescrs` / `get_fielddescr_index_in`.  The class word is
            // appended last so every real field keeps the index that walk
            // numbers; the walk never numbers a header word.
            (
                "frame",
                PYTRACEBACK_FRAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "lasti",
                PYTRACEBACK_LASTI_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "w_next",
                PYTRACEBACK_W_NEXT_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
            (
                "lineno",
                PYTRACEBACK_LINENO_OFFSET,
                8,
                Type::Int,
                true,
                false,
                false,
            ),
            (
                "w_class",
                W_CLASS_OFFSET,
                WORD,
                Type::Ref,
                false,
                false,
                false,
            ),
        ],
        "PyTraceback",
        "pytraceback::PyTraceback",
        &[],
        &[],
        // `_cache_size` STRUCT identity has to be its own: sharing the
        // no-identity key hands `PYTRACEBACK_GC_TYPE_ID` to every keyless
        // struct header write.
        "PyTraceback",
        false,
    )
});

pub fn pytraceback_size_descr() -> DescrRef {
    PYTRACEBACK_DESCR_GROUP.size_descr.clone()
}

/// Field descriptor for `PyTraceback.frame`, the node's own frame slot read by
/// `typedef.py interp_attrproperty_w('frame')`.
pub fn pytraceback_frame_descr() -> DescrRef {
    let index = PYTRACEBACK_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == pyre_interpreter::pytraceback::PYTRACEBACK_FRAME_OFFSET)
        .expect("PyTraceback descr group has no frame field");
    field_descr_from_group(&PYTRACEBACK_DESCR_GROUP, index)
}

/// Field descriptor for `PyTraceback.w_next`, the chain link `descr_get_next`
/// reads.  Located by offset rather than by a hand-counted position, so a
/// later edit to the field list above cannot silently repoint this at a
/// neighbouring slot.
pub fn pytraceback_w_next_descr() -> DescrRef {
    let index = PYTRACEBACK_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == pyre_interpreter::pytraceback::PYTRACEBACK_W_NEXT_OFFSET)
        .expect("PyTraceback descr group has no w_next field");
    field_descr_from_group(&PYTRACEBACK_DESCR_GROUP, index)
}

/// Field descriptor for `PyTraceback.lineno`, the line `descr_get_tb_lineno`
/// reports.  Located by offset for the same reason as
/// [`pytraceback_w_next_descr`].
pub fn pytraceback_lineno_descr() -> DescrRef {
    let index = PYTRACEBACK_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == pyre_interpreter::pytraceback::PYTRACEBACK_LINENO_OFFSET)
        .expect("PyTraceback descr group has no lineno field");
    field_descr_from_group(&PYTRACEBACK_DESCR_GROUP, index)
}

/// Cached field descriptor for a raw reference slot selected by the
/// exception attribute fold.  The field is located by its `W_BaseException`
/// offset, so a slot added to `build_w_exception_group` cannot silently
/// renumber the ones after it; no parallel descriptor is constructed.
pub fn w_exception_attr_slot_descr(
    kind: ExcKind,
    slot: pyre_interpreter::baseobjspace::ExceptionAttrSlot,
) -> DescrRef {
    use pyre_interpreter::baseobjspace::ExceptionAttrSlot as Slot;
    let offset = match slot {
        Slot::Args => EXC_ARGS_W_OFFSET,
        Slot::Context => EXC_W_CONTEXT_OFFSET,
        Slot::Cause => EXC_W_CAUSE_OFFSET,
        Slot::Errno => EXC_W_ERRNO_OFFSET,
        Slot::Strerror => EXC_W_STRERROR_OFFSET,
        Slot::Filename => EXC_W_FILENAME_OFFSET,
        Slot::Filename2 => EXC_W_FILENAME2_OFFSET,
        Slot::Code => EXC_W_CODE_OFFSET,
        Slot::Traceback => EXC_W_TRACEBACK_OFFSET,
        Slot::UnicodeObject => EXC_W_OBJECT_OFFSET,
        Slot::UnicodeStart => EXC_W_START_OFFSET,
        Slot::UnicodeEnd => EXC_W_END_OFFSET,
        Slot::UnicodeReason => EXC_W_REASON_OFFSET,
        Slot::UnicodeEncoding => EXC_W_ENCODING_OFFSET,
        Slot::Name => EXC_W_NAME_OFFSET,
        Slot::AttrObj => EXC_W_ATTR_OBJ_OFFSET,
    };
    w_exception_field_descr_by_offset(kind, offset)
}

pub fn w_exception_attr_slot_descr_for(
    kind: ExcKind,
    slot: pyre_interpreter::baseobjspace::ExceptionAttrSlot,
    user: bool,
) -> DescrRef {
    use pyre_interpreter::baseobjspace::ExceptionAttrSlot as Slot;
    let offset = match slot {
        Slot::Args => EXC_ARGS_W_OFFSET,
        Slot::Context => EXC_W_CONTEXT_OFFSET,
        Slot::Cause => EXC_W_CAUSE_OFFSET,
        Slot::Errno => EXC_W_ERRNO_OFFSET,
        Slot::Strerror => EXC_W_STRERROR_OFFSET,
        Slot::Filename => EXC_W_FILENAME_OFFSET,
        Slot::Filename2 => EXC_W_FILENAME2_OFFSET,
        Slot::Code => EXC_W_CODE_OFFSET,
        Slot::Traceback => EXC_W_TRACEBACK_OFFSET,
        Slot::UnicodeObject => EXC_W_OBJECT_OFFSET,
        Slot::UnicodeStart => EXC_W_START_OFFSET,
        Slot::UnicodeEnd => EXC_W_END_OFFSET,
        Slot::UnicodeReason => EXC_W_REASON_OFFSET,
        Slot::UnicodeEncoding => EXC_W_ENCODING_OFFSET,
        Slot::Name => EXC_W_NAME_OFFSET,
        Slot::AttrObj => EXC_W_ATTR_OBJ_OFFSET,
    };
    w_exception_field_descr_by_offset_for(kind, user, offset)
}

/// Cached field descriptor for a flattened `W_BaseException` slot selected
/// by byte offset.  Returns `None` when the per-kind group does not carry the
/// requested offset.
pub fn w_exception_slot_descr_for(kind: ExcKind, offset: usize, user: bool) -> Option<DescrRef> {
    with_w_exception_group_for(kind, user, |group| {
        group
            .field_descrs
            .iter()
            .position(|d| d.offset() == offset)
            .map(|field| field_descr_from_group(group, field))
    })
}

pub fn w_exception_slot_descr(kind: ExcKind, offset: usize) -> Option<DescrRef> {
    w_exception_slot_descr_for(kind, offset, exc_kind_canonical_is_user_layout(kind))
}

/// Field descr for `ExecutionContext::sys_exc_value`, used by the JIT
/// lowering of PUSH_EXC_INFO / POP_EXCEPT to GETFIELD_GC_R / SETFIELD_GC.
///
/// `field_type = Ref` and `flag = FLAG_POINTER` (`descr.py get_type_flag`
/// for a GC `Ptr`) so a traced GETFIELD yields a Ref box that the gcmap
/// keeps live across a collecting call.  The parent SizeDescr is
/// `is_gc_managed = true`, so `rewrite.rs handle_write_barrier_setfield`
/// emits `COND_CALL_GC_WB`: the EC is a translated GC instance
/// (`executioncontext.py ExecutionContext`) allocated old-gen, and a young
/// store into it must join the remembered set.  A single cached Arc gives
/// the PUSH and POP ops the same `descr_identity`, so the heap optimizer
/// dead-store-eliminates a balanced save/restore (and the stored
/// exception, if it never otherwise escapes, stays virtual and DCEs).
pub fn ec_sys_exc_value_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_SYS_EXC_VALUE_OFFSET)
}

/// Field descr for `ExecutionContext::current_gen_or_coroutine`, the slot
/// `executioncontext.py sys_exc_info` reads after a null `sys_exc_operror`.
/// Same group as [`ec_sys_exc_value_descr`] so a POP_EXCEPT restore of the
/// exception slot and this generator-head pin share one struct identity.
pub fn ec_current_gen_or_coroutine_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_CURRENT_GEN_OR_COROUTINE_OFFSET)
}

/// Field descr for `ExecutionContext::topframeref`, used by the JIT lowering
/// of `executioncontext.py enter` / `:96-97 leave` at an inlined call:
/// `frame.f_backref = self.topframeref` reads it and
/// `self.topframeref = jit.virtual_ref(frame)` writes it back.
///
/// Same group as [`ec_sys_exc_value_descr`] — one struct, one identity, so the
/// heap optimizer can forward an `enter` store to the matching `leave` read
/// and dead-store-eliminate a balanced pair whose frame never escaped.
pub fn ec_topframeref_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_TOPFRAMEREF_OFFSET)
}

/// Field descr for `ExecutionContext::w_tracefunc`, the slot
/// `executioncontext.py gettrace` reads (`jit.promote(self.w_tracefunc)`).
///
/// Marked `w_tracefunc?` so the pin is a `QUASIIMMUT_FIELD` marker
/// plus `GUARD_NOT_INVALIDATED`; `settrace` invalidates the watchers.
/// An inlined callee and `CALL_ASSEMBLER` walk `call_trace` at entry
/// (`walker_inline_execute_frame_call_trace`); generator resume pins it
/// through `walker_call_trace_hook_reads` (that door does not enter again).
/// Same group as the two accessors above, so the read shares their
/// struct identity.
pub fn ec_w_tracefunc_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_W_TRACEFUNC_OFFSET)
}

/// Hidden `mutate_w_tracefunc` (`quasiimmut.py get_mutate_field_name` of pyre
/// `w_tracefunc`).
pub fn ec_mutate_w_tracefunc_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_MUTATE_W_TRACEFUNC_OFFSET)
}

/// `ExecutionContext.is_tracing`, the counter `bytecode_only_trace`
/// tests before `run_trace_func`.  Standalone so it does not restamp
/// `EC_DESCR_GROUP` `index_in_parent` ranks.
pub fn ec_is_tracing_descr() -> DescrRef {
    make_field_descr(
        std::mem::offset_of!(pyre_interpreter::ExecutionContext, is_tracing),
        std::mem::size_of::<i32>(),
        Type::Int,
        true,
    )
}

/// Field descr for `ExecutionContext::profilefunc`, the slot
/// `executioncontext.py` lists as `profilefunc?` next to `w_tracefunc?`.
///
/// The compiled loop pins the empty function-pointer with `GetfieldGcI` +
/// `IntIsZero` + `GuardTrue`, the same shape PyPy's opt log shows for
/// `inst_profilefunc`.  `setllprofile` invalidates the watchers.
pub fn ec_profilefunc_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_PROFILEFUNC_OFFSET)
}

/// Hidden `mutate_profilefunc` (`quasiimmut.py get_mutate_field_name` of pyre
/// `profilefunc`).
pub fn ec_mutate_profilefunc_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_MUTATE_PROFILEFUNC_OFFSET)
}

/// Resolve one `EC_DESCR_GROUP` field by byte offset.  The group stamps
/// `index_in_parent` as the field's rank by offset, so the positional order of
/// `field_descrs` follows the offsets rather than the declaration order; look
/// the field up by offset so the two accessors above cannot swap.
fn ec_field_descr(offset: usize) -> DescrRef {
    let parent = EC_DESCR_GROUP.size_descr.clone() as DescrRef;
    majit_ir::descr::field_descr_from_parent_by_offset(&parent, offset)
}

/// Field descr for `ExecutionContext::py_recursion_depth`, the slot the
/// activation seam charges and gives back around a minted callee activation.
/// `pyframe.py` (`execute_frame.insert_stack_check_here`) puts the matching
/// test at the same place in the plain evaluator.
pub fn ec_py_recursion_depth_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_PY_RECURSION_DEPTH_OFFSET)
}

/// Field descr for `ExecutionContext::accounted_activation`, read and restored
/// by the same seam so a frame that reaches a portal door after the charge
/// does not pay a second unit.  A `Type::Ref` pointer field
/// (`descr.py` `FieldDescr.is_pointer_field`) so `rewrite.py`
/// `handle_write_barrier_setfield` emits `COND_CALL_GC_WB` and the
/// collector forwards the claim the way it forwards `topframeref`.
pub fn ec_accounted_activation_descr() -> DescrRef {
    ec_field_descr(pyre_interpreter::EC_ACCOUNTED_ACTIVATION_OFFSET)
}

/// The `ExecutionContext` field group.  `vtable 0` →
/// `SimpleSizeDescr::is_object() == false`, so the optimizer builds a
/// StructPtrInfo for a non-rclass GC struct.  The object slots are Ref-typed
/// and Pointer-flagged (`descr.py get_type_flag` for a GC `Ptr`) so a traced
/// GETFIELD yields a Ref box.  `handle_write_barrier_setfield` emits
/// `COND_CALL_GC_WB` because the parent SizeDescr is `is_gc_managed = true`
/// (`executioncontext.py ExecutionContext` is a translated GC instance).
///
/// `py_recursion_depth` is Int-typed.  `accounted_activation` is a
/// Ref-typed GC pointer field like `topframeref` so the collector
/// forwards it (`descr.py` `FieldDescr.is_pointer_field`; `rewrite.py`
/// `handle_write_barrier_setfield`).
///
/// The collector tid is [`pyre_interpreter::EXECUTION_CONTEXT_GC_TYPE_ID`].
/// `GUARD_GC_TYPE` reads the header word `malloc_typed_stable` prepends. An
/// unpublished cell stores the truncated `cache_key` sentinel
/// (`struct_tid_is_unresolved`); 0 would fail the gc-managed non-headerless
/// census. If this group is already forced when `build_gc` publishes the
/// tid, that store restamps this same SizeDescr so
/// `register_unresolved_struct_tids` mints nothing for it.
static EC_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
    let field = |index: u32, field_key: &str, offset: usize| SimpleFieldDescrSpec {
        index,
        // `descr.py get_field_descr` keys its cache on the bare fieldname;
        // `name` is the qualified display form.
        field_key: field_key.to_string(),
        name: format!("ExecutionContext.{field_key}"),
        offset,
        field_size: std::mem::size_of::<pyre_object::PyObjectRef>(),
        field_type: Type::Ref,
        is_immutable: false,
        is_quasi_immutable: false,
        // descr.py get_type_flag: a GC `Ptr` field is `FLAG_POINTER`.
        flag: ArrayFlag::Pointer,
        virtualizable: false,
        // `ExecutionContext` is not a `PyObject` layout; it carries no class
        // word. Its offsets are `EC_*` and share no origin with
        // `W_CLASS_OFFSET`, so matching on offset here would be a coincidence,
        // not an invariant.
        is_class_word: Some(false),
        // Stamped below, once the specs are in offset order.
        index_in_parent: 0,
        load_is_acquire: false,
        store_is_release: false,
    };
    // The activation counters.  `field_size` is derived from the field's own
    // type rather than spelled, so the 32-bit target reads the same four bytes
    // the struct actually stores there.
    let int_field = |index: u32, field_key: &str, offset: usize| SimpleFieldDescrSpec {
        index,
        field_key: field_key.to_string(),
        name: format!("ExecutionContext.{field_key}"),
        offset,
        field_size: std::mem::size_of::<usize>(),
        field_type: Type::Int,
        is_immutable: false,
        is_quasi_immutable: false,
        flag: ArrayFlag::Unsigned,
        virtualizable: false,
        is_class_word: Some(false),
        index_in_parent: 0,
        load_is_acquire: false,
        store_is_release: false,
    };
    let mutate_field = |field_key: &str, offset: usize| SimpleFieldDescrSpec {
        index: u32::MAX,
        field_key: field_key.to_string(),
        name: format!("ExecutionContext.{field_key}"),
        offset,
        field_size: WORD,
        field_type: Type::Ref,
        is_immutable: false,
        is_quasi_immutable: false,
        flag: ArrayFlag::Pointer,
        virtualizable: false,
        is_class_word: Some(false),
        index_in_parent: 0,
        load_is_acquire: false,
        store_is_release: false,
    };
    let mut w_tracefunc = field(
        u32::MAX,
        "w_tracefunc",
        pyre_interpreter::EC_W_TRACEFUNC_OFFSET,
    );
    // `executioncontext.py _immutable_fields_ = ['w_tracefunc?']`:
    // `get_field_descr` treats a `?` entry as pure (`!= False`) and quasi.
    w_tracefunc.is_immutable = true;
    w_tracefunc.is_quasi_immutable = true;
    let mut profilefunc = int_field(
        u32::MAX,
        "profilefunc",
        pyre_interpreter::EC_PROFILEFUNC_OFFSET,
    );
    // `executioncontext.py _immutable_fields_ = ['profilefunc?']`.
    profilefunc.is_immutable = true;
    profilefunc.is_quasi_immutable = true;
    let mutate_w_tracefunc_offset = pyre_interpreter::EC_MUTATE_W_TRACEFUNC_OFFSET;
    let mutate_w_tracefunc_lock_offset = pyre_interpreter::EC_MUTATE_W_TRACEFUNC_OFFSET + WORD;
    let mutate_profilefunc_offset = pyre_interpreter::EC_MUTATE_PROFILEFUNC_OFFSET;
    let mutate_profilefunc_lock_offset = pyre_interpreter::EC_MUTATE_PROFILEFUNC_OFFSET + WORD;
    let mut specs = vec![
        field(
            u32::MAX,
            "sys_exc_value",
            pyre_interpreter::EC_SYS_EXC_VALUE_OFFSET,
        ),
        field(
            u32::MAX,
            "topframeref",
            pyre_interpreter::EC_TOPFRAMEREF_OFFSET,
        ),
        w_tracefunc,
        int_field(
            u32::MAX,
            "py_recursion_depth",
            pyre_interpreter::EC_PY_RECURSION_DEPTH_OFFSET,
        ),
        field(
            u32::MAX,
            "accounted_activation",
            pyre_interpreter::EC_ACCOUNTED_ACTIVATION_OFFSET,
        ),
        profilefunc,
        field(
            u32::MAX,
            "current_gen_or_coroutine",
            pyre_interpreter::EC_CURRENT_GEN_OR_COROUTINE_OFFSET,
        ),
        mutate_field("mutate_w_tracefunc", mutate_w_tracefunc_offset),
        mutate_field("mutate_w_tracefunc_lock", mutate_w_tracefunc_lock_offset),
        mutate_field("mutate_profilefunc", mutate_profilefunc_offset),
        mutate_field("mutate_profilefunc_lock", mutate_profilefunc_lock_offset),
    ];
    // `index_in_parent` is the field's rank by byte offset
    // (`jitcode/assembler.rs`'s `field_specs_from_layout`), and once a parent
    // SizeDescr is bound it is also the `PtrInfo._fields` slot key the heap
    // optimizer reads
    // (`optimizeopt/heap.rs` `field_slot_index`), so the two fields must not
    // share a rank — a shared rank makes a read of one field resolve to the
    // cached value of the other.  `ExecutionContext` is `repr(Rust)`, so rank by
    // the actual offsets instead of the declaration order; sorting the specs
    // first keeps the rank, the spec order and the `all_fielddescrs` positional
    // order one numbering, as `.enumerate()` gives
    // `build_object_descr_group_with_def_path`.
    specs.sort_by_key(|spec| spec.offset);
    for (index_in_parent, spec) in specs.iter_mut().enumerate() {
        spec.index_in_parent = index_in_parent;
    }
    // `descr.py get_field_descr` caches `(STRUCT, fieldname)`. Never intern
    // under STRUCT key 0 — that sentinel collapses every no-name group onto
    // the first insert.
    let cache_key = majit_ir::descr::path_hash("executioncontext::ExecutionContext");
    let published = pyre_interpreter::EXECUTION_CONTEXT_GC_TYPE_ID.get();
    let type_id = if published == pyre_object::lltype::TypeIdCell::UNASSIGNED {
        cache_key as u32
    } else {
        published
    };
    make_declared_simple_group(
        u32::MAX,
        pyre_interpreter::EC_SIZE,
        type_id,
        cache_key,
        0,
        // is_gc_managed: headered GC object.
        true,
        // headerless: `malloc_typed_stable` prepends a `GcHeader`.
        false,
        false,
        &specs,
        &[],
    )
});

/// Force + return the `ExecutionContext` size descriptor.
///
/// `build_gc` publishes [`pyre_interpreter::EXECUTION_CONTEXT_GC_TYPE_ID`]
/// first and restamps this SizeDescr if it was already forced with the
/// unpublished sentinel. A later force (this function,
/// `force_declared_object_groups`) reads the published cell.
pub fn execution_context_size_descr() -> DescrRef {
    EC_DESCR_GROUP.size_descr.clone()
}

/// `EC_DESCR_GROUP` when already forced. Does not force.
fn ec_descr_group_if_initialized() -> Option<&'static majit_ir::descr::SimpleDescrGroup> {
    LazyLock::get(&EC_DESCR_GROUP)
}

/// Stamp `sd` with `published_tid` when it still carries the truncated
/// cache-key sentinel (`struct_tid_is_unresolved`).
fn restamp_size_descr_if_unresolved(sd: &majit_ir::descr::SimpleSizeDescr, published_tid: u32) {
    if majit_ir::descr::struct_tid_is_unresolved(sd.cache_key(), sd.type_id()) {
        sd.set_type_id(published_tid);
    }
}

/// If `EC_DESCR_GROUP` is already initialised and still carries the
/// truncated cache-key sentinel, stamp `published_tid` onto that same
/// SizeDescr. Does not force the group: a later force reads the published
/// collector cell, and `register_unresolved_struct_tids` then sees a
/// collector tid and mints nothing for it.
pub fn restamp_execution_context_size_descr_if_unresolved(published_tid: u32) {
    let Some(group) = ec_descr_group_if_initialized() else {
        return;
    };
    restamp_size_descr_if_unresolved(&group.size_descr, published_tid);
}

/// `gil.py` `GILThreadLocals.gil_ready` (`_immutable_fields_ = ['gil_ready?']`).
///
/// One process-wide `i64` at offset 0 of a non-GC `static mut`, plus the
/// hidden `mutate_gil_ready` / `mutate_gil_ready_lock` words
/// (`rclass.py InstanceRepr._setup_repr` / `quasiimmut.py
/// get_mutate_field_name`). Both `is_immutable` and `is_quasi_immutable`
/// are set: the row is always pure (`descr.py` `!= False`). Soundness
/// comes from the paired `record_quasiimmut_field` (`jtransform.py
/// rewrite_op_getfield`); jitcode `gil_ready_word` records the marker
/// before the getfield. There is no walker GETFIELD of this descr.
/// `is_gc_managed` is false so the read does not emit `GUARD_GC_TYPE`
/// against the bytes before the static. HeapCache `index` is the interned
/// `(STRUCT, fieldname)` identity.
///
/// `gil_disabled` is a second word of the same shape in the same static; the
/// object locks (`pyre_object::objlock`) read it.
static GIL_READY_DESCR_GROUP: LazyLock<majit_ir::descr::SimpleDescrGroup> = LazyLock::new(|| {
    use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
    use pyre_object::gil_ready::GilReadyState;
    let mutate_offset = std::mem::offset_of!(GilReadyState, mutate_gil_ready);
    let mutate_lock_offset = std::mem::offset_of!(GilReadyState, mutate_gil_ready_lock);
    let field = |field_key: &str,
                 offset,
                 field_size,
                 field_type,
                 is_immutable,
                 is_quasi_immutable,
                 flag,
                 index_in_parent| {
        SimpleFieldDescrSpec {
            index: u32::MAX,
            field_key: field_key.to_string(),
            name: format!("GilReadyState.{field_key}"),
            offset,
            field_size,
            field_type,
            is_immutable,
            is_quasi_immutable,
            flag,
            virtualizable: false,
            index_in_parent,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    };
    let specs = [
        field(
            "gil_ready",
            std::mem::offset_of!(GilReadyState, gil_ready),
            8,
            Type::Int,
            true,
            true,
            ArrayFlag::Signed,
            0,
        ),
        field(
            "mutate_gil_ready",
            mutate_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            1,
        ),
        field(
            "mutate_gil_ready_lock",
            mutate_lock_offset,
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            2,
        ),
        field(
            "gil_disabled",
            std::mem::offset_of!(GilReadyState, gil_disabled),
            8,
            Type::Int,
            true,
            true,
            ArrayFlag::Signed,
            3,
        ),
        field(
            "mutate_gil_disabled",
            std::mem::offset_of!(GilReadyState, mutate_gil_disabled),
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            4,
        ),
        field(
            "mutate_gil_disabled_lock",
            std::mem::offset_of!(GilReadyState, mutate_gil_disabled_lock),
            WORD,
            Type::Ref,
            false,
            false,
            ArrayFlag::Pointer,
            5,
        ),
    ];
    // `descr.py get_field_descr` caches `(STRUCT, fieldname)`. The opcode
    // EffectInfo member names this STRUCT by `path_hash("gil_ready::GilReadyState")`.
    // A cache_key of 0 never occupies that slot, so `stamp_effect_info_descr`
    // cannot find the quasi field `gil.py` `GILThreadLocals.gil_ready` already is.
    let cache_key = majit_ir::descr::path_hash("gil_ready::GilReadyState");
    make_declared_simple_group(
        u32::MAX,
        std::mem::size_of::<GilReadyState>(),
        0,
        cache_key,
        0,
        false,
        true,
        false,
        &specs,
        &[],
    )
});

pub fn gil_ready_descr() -> DescrRef {
    field_descr_from_group_named(&*GIL_READY_DESCR_GROUP, "gil_ready")
}

pub fn gil_ready_mutate_descr() -> DescrRef {
    field_descr_from_group_named(&*GIL_READY_DESCR_GROUP, "mutate_gil_ready")
}

pub fn gil_disabled_descr() -> DescrRef {
    field_descr_from_group_named(&*GIL_READY_DESCR_GROUP, "gil_disabled")
}

pub fn gil_disabled_mutate_descr() -> DescrRef {
    field_descr_from_group_named(&*GIL_READY_DESCR_GROUP, "mutate_gil_disabled")
}

/// The quasi-immutable words of `GilReadyState`: `gil_ready?` and
/// `gil_disabled?`.
fn gil_state_quasi_descr(field_name: &str) -> Option<DescrRef> {
    match field_name {
        "gil_ready" => Some(gil_ready_descr()),
        "gil_disabled" => Some(gil_disabled_descr()),
        _ => None,
    }
}

/// Size descriptor for W_SliceObject allocation via NewWithVtable.
/// vtable = &SLICE_TYPE (ob_type for virtual materialization).
/// Mirrors `pypy/objspace/std/objspace.py` `space.newslice` →
/// `W_SliceObject(w_start, w_end, w_step)` allocation shape.
pub fn w_slice_size_descr() -> DescrRef {
    W_SLICE_DESCR_GROUP.size_descr.clone()
}

/// `W_SliceObject.w_start` — `Ptr(W_Root)` per
/// `sliceobject.py:13` `_immutable_fields_ = ['w_start', ...]`. Immutable.
pub fn slice_w_start_descr() -> DescrRef {
    field_descr_from_group(&W_SLICE_DESCR_GROUP, 0)
}

/// `W_SliceObject.w_stop` — `Ptr(W_Root)`. Immutable.
pub fn slice_w_stop_descr() -> DescrRef {
    field_descr_from_group(&W_SLICE_DESCR_GROUP, 1)
}

/// `W_SliceObject.w_step` — `Ptr(W_Root)`. Immutable.
pub fn slice_w_step_descr() -> DescrRef {
    field_descr_from_group(&W_SLICE_DESCR_GROUP, 2)
}

/// Cached SizeDescr for the host PyFrame virtualizable.
///
/// RPython's `GcCache.get_size_descr()` returns a stable descriptor
/// object for a given struct. Pyre keeps the PyFrame descriptors in the
/// `PYFRAME_DESCR_GROUP` singleton, so callers that need the parent
/// SizeDescr for `VirtualizableInfo::finalize_arc` must reuse that
/// cached Arc instead of allocating a fresh ephemeral `SizeDescr`.
pub fn pyframe_size_descr() -> DescrRef {
    PYFRAME_DESCR_GROUP.size_descr.clone()
}

pub fn pyframe_locals_cells_stack_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "locals_cells_stack_w")
}

pub fn pyframe_stack_depth_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "valuestackdepth")
}

pub fn pyframe_next_instr_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "last_instr")
}

pub fn pyframe_code_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "pycode")
}

/// rewrite.py `handle_call_assembler` scalar field read for the
/// `debugdata` slot of the virtualizable expansion (Phase D-1 prereq).
pub fn pyframe_debugdata_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "debugdata")
}

pub fn pyframe_f_generator_wref_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "f_generator_wref")
}

pub fn pyframe_w_yielding_from_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "w_yielding_from")
}

pub fn pyframe_f_backref_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "f_backref")
}

/// `pyframe.py PyFrame.get_builtin` — the per-frame builtin module selected
/// when the frame is created.  IMPORT_NAME traces this ordinary field read
/// before looking up `__import__` in the module dict.
pub fn pyframe_w_builtin_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "w_builtin")
}

/// `PyFrame.flags` — the byte carrying `FLAG_ESCAPED` (`pyframe.py escaped`).
/// `executioncontext.py leave` and the traceback-construction escape emit
/// read-or-write it.  Located by offset, so appending another field cannot
/// repoint it.
pub fn pyframe_flags_descr() -> DescrRef {
    let index = PYFRAME_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == crate::frame_layout::PYFRAME_FLAGS_OFFSET)
        .expect("PyFrame descr group has no flags field");
    field_descr_from_group(&PYFRAME_DESCR_GROUP, index)
}

/// `PyFrame.failed_attr_cleanup` — the byte carrying the failed-attribute
/// finalizer state.  Its "run the deferred cleanup at the next opcode" value is
/// `u8::MAX`, so a `NewWithVtable` that leaves the slot holding recycled
/// nursery bytes can read as an armed request.  Located by offset, like
/// [`pyframe_flags_descr`], so appending another field cannot repoint it.
pub fn pyframe_failed_attr_cleanup_descr() -> DescrRef {
    let index = PYFRAME_DESCR_GROUP
        .field_descrs
        .iter()
        .position(|d| d.offset() == crate::frame_layout::PYFRAME_FAILED_ATTR_CLEANUP_OFFSET)
        .expect("PyFrame descr group has no failed_attr_cleanup field");
    field_descr_from_group(&PYFRAME_DESCR_GROUP, index)
}

/// `PyFrame.vable_token` — the virtualizable token, a GCREF row of this
/// group (`VirtualizableInstanceRepr._setup_repr_llfields`).
/// `cpu.fielddescrof(VTYPE, 'vable_token')` is keyed by fieldname.
pub fn pyframe_vable_token_descr() -> DescrRef {
    field_descr_from_group_named(&PYFRAME_DESCR_GROUP, "vable_token")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A JIT-built inline callee frame is a `NewWithVtable` over recycled
    /// nursery bytes: `Nursery::reset` leaves them as they were
    /// (`malloc_zero_filled = False`) and the GC rewriter's `clear_gc_fields`
    /// initialises only the GC-reference slots.  Every non-`Type::Ref` field of
    /// `PyFrame` therefore owes the emitter an explicit store, and one added to
    /// the group without it is born holding whatever the previous tenant of
    /// those bytes left.  `failed_attr_cleanup` was that field: the value it
    /// reads as "run the deferred cleanup before the next opcode" is `u8::MAX`,
    /// so a recycled `0xff` made every dispatch on the frame run a full
    /// non-moving old-gen collection.
    #[test]
    fn inline_frame_emitters_store_every_scalar_pyframe_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        fn setfield_offsets(
            emit: impl FnOnce(&mut majit_metainterp::TraceCtx) -> Option<majit_ir::OpRef>,
        ) -> std::collections::BTreeSet<usize> {
            let mut ctx = majit_metainterp::TraceCtx::for_test(0);
            emit(&mut ctx).expect("the emitter declines only on a namespace mismatch");
            ctx.into_recorder()
                .ops()
                .iter()
                .filter(|op| op.opcode == majit_ir::OpCode::SetfieldGc)
                .filter_map(|op| {
                    let descr = op.descr.borrow();
                    descr.as_ref()?.as_field_descr().map(FieldDescr::offset)
                })
                .collect()
        }

        let scalars: Vec<(&str, usize)> = PYFRAME_DESCR_GROUP
            .field_descrs
            .iter()
            .filter(|d| d.field_type() != Type::Ref)
            .map(|d| (d.field_name(), d.offset()))
            .collect();
        // `valuestackdepth`, `last_instr`, `flags`, `failed_attr_cleanup`: a
        // census that found fewer is reading the wrong group.
        assert!(scalars.len() >= 4, "scalar field census is vacuous");

        let with_params = setfield_offsets(|ctx| {
            let pycode = ctx.const_ref(0);
            let w_globals = ctx.const_ref(0);
            crate::helpers::emit_new_pyframe_inline_with_params(
                ctx,
                &[],
                &[],
                &[],
                0,
                1,
                0,
                pycode,
                w_globals,
            )
        });
        let self_recursive = setfield_offsets(|ctx| {
            let arg_box = ctx.const_ref(0);
            let pycode = ctx.const_ref(0);
            let w_globals = ctx.const_ref(0);
            crate::helpers::emit_new_pyframe_inline_self_recursive(
                ctx, arg_box, 1, 0, pycode, w_globals,
            )
        });

        for (emitter, stored) in [
            ("emit_new_pyframe_inline_with_params", &with_params),
            ("emit_new_pyframe_inline_self_recursive", &self_recursive),
        ] {
            for (name, offset) in &scalars {
                assert!(
                    stored.contains(offset),
                    "{emitter} stores no {name} (offset {offset}), so the field is \
                     born holding recycled nursery bytes",
                );
            }
        }
    }

    /// The cell the inline frame builder allocates per pure cellvar stores
    /// `family` (`nestedscope.py Cell._immutable_fields_ = ['family']`) and
    /// the inherited header `w_class`. `contents` is left unwritten: the
    /// constructor this mirrors passes `PY_NULL`, and a virtual reads an
    /// unwritten reference field as null. `family` is a `Type::Ref` to the
    /// GC `CellFamily`; `clear_gc_fields` would zero it if the emit omitted
    /// the store, so the constructor value must be written.
    #[test]
    fn inline_cell_emitter_stores_every_scalar_cell_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = majit_metainterp::TraceCtx::for_test(0);
        let family = ctx.const_ref(0);
        let header_w_class = ctx.const_ref(0);
        crate::helpers::emit_new_cell_inline(&mut ctx, family, header_w_class);
        let stored: std::collections::BTreeSet<usize> = ctx
            .into_recorder()
            .ops()
            .iter()
            .filter(|op| op.opcode == majit_ir::OpCode::SetfieldGc)
            .filter_map(|op| {
                let descr = op.descr.borrow();
                descr.as_ref()?.as_field_descr().map(FieldDescr::offset)
            })
            .collect();
        let family_off = core::mem::offset_of!(pyre_object::nestedscope::Cell, family);
        let w_class_off = pyre_object::pyobject::W_CLASS_OFFSET;
        assert!(
            stored.contains(&family_off),
            "emit_new_cell_inline stores no family (offset {family_off})"
        );
        assert!(
            stored.contains(&w_class_off),
            "emit_new_cell_inline stores no w_class (offset {w_class_off})"
        );
    }

    /// Every group that stays out of both name registries still needs a
    /// `gc_cache._cache_size` STRUCT identity.  Sharing the no-identity key
    /// makes whichever group lands there the header tid for every keyless
    /// struct the blackhole and resume paths allocate, so a 24-byte block gets
    /// stamped `W_BASE_EXCEPTION_GC_TYPE_ID` and the collector then reads 36
    /// GC offsets across its neighbours.
    #[test]
    fn name_registry_less_groups_still_carry_a_cache_size_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (exception, ..) = w_exception_descrs(ExcKind::BaseException);
        let exception = exception.as_size_descr().expect("exception SizeDescr");
        assert_ne!(exception.cache_key(), 0);
        assert_eq!(
            majit_ir::descr::gc_cache()
                .lock()
                .resolve_struct_tid(exception.cache_key()),
            Some(W_BASE_EXCEPTION_GC_TYPE_ID)
        );
        let (value_error, ..) = w_exception_descrs(ExcKind::ValueError);
        let value_error = value_error
            .as_size_descr()
            .expect("ValueError user SizeDescr");
        assert_ne!(value_error.cache_key(), exception.cache_key());
        assert_eq!(
            majit_ir::descr::gc_cache()
                .lock()
                .resolve_struct_tid(value_error.cache_key()),
            Some(W_BASE_EXCEPTION_USER_GC_TYPE_ID)
        );

        let traceback = pytraceback_size_descr();
        let traceback = traceback.as_size_descr().expect("PyTraceback SizeDescr");
        assert_ne!(traceback.cache_key(), 0);
        assert_ne!(traceback.cache_key(), exception.cache_key());

        // And neither of them may be reachable through the sentinel: that is
        // the slot a serialized `BhDescr` with no key lands on.
        let sentinel = majit_ir::descr::gc_cache().lock().resolve_struct_tid(0);
        assert_ne!(sentinel, Some(W_BASE_EXCEPTION_GC_TYPE_ID));
        assert_ne!(
            sentinel,
            Some(pyre_interpreter::pytraceback::PYTRACEBACK_GC_TYPE_ID)
        );
    }

    /// A gc-managed declaration that leaves `type_id` at 0 does not thereby opt
    /// out of `GUARD_GC_TYPE`. `StructPtrInfo::make_guards`
    /// (`optimizeopt/info.rs`) emits one for any gc-managed, non-headerless
    /// descr, and it takes the id from whatever the `GcCache` slot for the key
    /// holds by then — a second producer's collector identity, which the
    /// runtime header can never match. `headerless` is the flag that declines
    /// the guard, so a struct that cannot name its runtime tid has to say so.
    #[test]
    fn a_gc_managed_group_that_names_no_type_id_declares_itself_headerless() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (_, force) in DECLARED_GROUPS {
            force();
        }
        std::sync::LazyLock::force(&MODULE_USER_LAYOUT_DESCR_GROUPS);
        let gc = majit_ir::descr::gc_cache().lock();
        // `descr.py get_size_descr` keys `cache[STRUCT]`. A raw STRUCT is
        // interned under `path_hash_for_gc_kind(path, false)`; inspect that
        // slot when it is occupied rather than the bare path hash.
        let is_unstamped = |def_path: &str| {
            let raw_key = majit_ir::descr::path_hash_for_gc_kind(def_path, false);
            let gc_key = majit_ir::descr::path_hash_for_gc_kind(def_path, true);
            gc._cache_size
                .get(&majit_ir::descr::LLType::Struct(raw_key))
                .or_else(|| gc._cache_size.get(&majit_ir::descr::LLType::Struct(gc_key)))
                .and_then(|descr| descr.as_size_descr())
                .is_some_and(|sd| sd.is_gc_managed() && !sd.headerless() && sd.type_id() == 0)
        };
        let mut unstamped: Vec<&str> = DECLARED_GROUPS
            .iter()
            .filter(|(def_path, _)| is_unstamped(def_path))
            .map(|(def_path, _)| *def_path)
            .collect();
        for entry in MODULE_USER_LAYOUT_DESCR_GROUPS.iter() {
            if is_unstamped(entry.def_path) {
                unstamped.push(entry.def_path);
            }
        }
        assert!(
            unstamped.is_empty(),
            "gc-managed groups with no type id and no headerless declaration: {unstamped:?}",
        );
    }

    /// `W_CType` is a pyre-module `#[pyre_class]` with no `DECLARED_GROUPS`
    /// row. Publishing the class census must make a `vtable=0` mint of
    /// its parent SizeDescr `is_object()`, so a speculative `kind` read
    /// takes `descr.py is_valid_class_for` instead of comparing the
    /// analyzer tid to the collector tid.
    #[cfg(feature = "pyre-module")]
    #[test]
    fn pyre_class_vtable_publish_makes_w_ctype_parent_an_object() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        let mut found = None;
        pyre_object::lltype::for_each_class_descriptor(|descr| {
            if descr
                .struct_path
                .ends_with("::_cffi_backend::ctypeobj::W_CType")
                || descr.struct_path.ends_with("::ctypeobj::W_CType")
            {
                found = Some(descr);
            }
        });
        let descr = found.expect("W_CType pyre_class descriptor");
        let stripped = match descr.struct_path.split_once("::") {
            Some((_, rest)) => rest,
            None => descr.struct_path,
        };
        assert_eq!(stripped, "module::_cffi_backend::ctypeobj::W_CType");
        let key = majit_ir::descr::path_hash(stripped);
        let mut gc = majit_ir::descr::gc_cache().lock();
        assert_eq!(
            gc._cache_gcstruct2vtable.get(&key).map(|(vt, _)| *vt),
            Some(descr.pytype_ptr as usize),
        );
        let parent = gc.get_size_descr_fieldless(
            majit_ir::descr::LLType::Struct(key),
            descr.object_size,
            0,
            false,
            majit_ir::descr::FieldlessShell::HostGroupPending,
        );
        let sd = parent.as_size_descr().expect("SizeDescr");
        assert!(
            sd.is_object(),
            "W_CType parent must carry the pytype vtable"
        );
        assert_eq!(sd.vtable(), descr.pytype_ptr as usize);
        assert!(
            !gc._cache_gcstruct2vtable
                .contains_key(&majit_ir::descr::path_hash("W_CType")),
            "leaf name is not a STRUCT key"
        );
    }

    /// `listobject.py KeyContainer`, `gateway.py BuiltinCode`, and `typeobject.py Layout` are
    /// internal structs without a `#[pyre_class]` app-level typedef.
    /// `publish_pyre_class_vtables` (`heaptracker.py setup_cache_gcstruct2vtable`)
    /// must still publish each vtable so kind-0 `get_size_descr` is born
    /// `is_object()` with the matching typeptr.
    #[test]
    fn publish_makes_hand_registered_structs_objects() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        for (path, size, vtable) in [
            (
                "listobject::KeyContainer",
                std::mem::size_of::<pyre_object::listobject::KeyContainer>(),
                &pyre_object::listobject::KEY_CONTAINER_TYPE,
            ),
            (
                "gateway::BuiltinCode",
                std::mem::size_of::<pyre_interpreter::gateway::BuiltinCode>(),
                &pyre_interpreter::gateway::BUILTIN_CODE_TYPE,
            ),
            (
                "typeobject::Layout",
                std::mem::size_of::<pyre_object::typeobject::Layout>(),
                &pyre_object::typeobject::LAYOUT_TYPE,
            ),
        ] {
            let key = majit_ir::descr::path_hash(path);
            let expected_vtable = vtable as *const _ as usize;
            let mut gc = majit_ir::descr::gc_cache().lock();
            assert_eq!(
                gc._cache_gcstruct2vtable.get(&key).map(|(vt, _)| *vt),
                Some(expected_vtable),
            );
            let parent = gc.get_size_descr_fieldless(
                majit_ir::descr::LLType::Struct(key),
                size,
                0,
                false,
                majit_ir::descr::FieldlessShell::HostGroupPending,
            );
            let sd = parent.as_size_descr().expect("SizeDescr");
            assert!(sd.is_object(), "{path} parent must carry the pytype vtable");
            assert_eq!(sd.vtable(), expected_vtable);
        }
    }

    /// `typeobject.py IntMutableCell` / `ObjectMutableCell` are hand
    /// `GcType` W_Root structs. `heaptracker.py get_vtable_for_gcstruct`
    /// / `setup_cache_gcstruct2vtable` covers every vtable class before
    /// any descr is minted, so even a field-parent SizeDescr is born
    /// `is_object()`. Forcing the DECLARED_GROUPS row is that census.
    #[test]
    fn declared_groups_make_mutable_cell_parents_objects() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (_, force) in DECLARED_GROUPS {
            force();
        }
        let int_key = majit_ir::descr::path_hash("celldict::IntMutableCell");
        let obj_key = majit_ir::descr::path_hash("celldict::ObjectMutableCell");
        let int_vtable = &pyre_object::celldict::INT_MUTABLE_CELL_TYPE as *const _ as usize;
        let obj_vtable = &pyre_object::celldict::OBJECT_MUTABLE_CELL_TYPE as *const _ as usize;
        let mut gc = majit_ir::descr::gc_cache().lock();
        let int_parent = gc.get_size_descr_fieldless(
            majit_ir::descr::LLType::Struct(int_key),
            pyre_object::celldict::W_INT_MUTABLE_CELL_OBJECT_SIZE,
            0,
            false,
            majit_ir::descr::FieldlessShell::HostGroupPending,
        );
        let obj_parent = gc.get_size_descr_fieldless(
            majit_ir::descr::LLType::Struct(obj_key),
            pyre_object::celldict::W_OBJECT_MUTABLE_CELL_OBJECT_SIZE,
            0,
            false,
            majit_ir::descr::FieldlessShell::HostGroupPending,
        );
        drop(gc);

        let int_sd = int_parent
            .as_size_descr()
            .expect("IntMutableCell SizeDescr");
        assert!(
            int_sd.is_object(),
            "IntMutableCell parent must carry the pytype vtable"
        );
        assert_eq!(int_sd.vtable(), int_vtable);
        let intvalue = int_mutable_cell_value_descr();
        let intvalue_parent = intvalue
            .as_field_descr()
            .expect("intvalue FieldDescr")
            .get_parent_descr()
            .expect("intvalue parent");
        assert!(Arc::ptr_eq(intvalue_parent, &int_parent));

        let obj_sd = obj_parent
            .as_size_descr()
            .expect("ObjectMutableCell SizeDescr");
        assert!(
            obj_sd.is_object(),
            "ObjectMutableCell parent must carry the pytype vtable"
        );
        assert_eq!(obj_sd.vtable(), obj_vtable);
        let w_value = object_mutable_cell_value_descr();
        let w_value_parent = w_value
            .as_field_descr()
            .expect("w_value FieldDescr")
            .get_parent_descr()
            .expect("w_value parent");
        assert!(Arc::ptr_eq(w_value_parent, &obj_parent));
    }

    /// Kind-0 packed parents of unpublished `#[pyre_class]` STRUCTs mint
    /// through `publish_borrowed_struct_layout` with the serialized
    /// `vtable=0`. That path must inject `_cache_gcstruct2vtable` the way
    /// `get_size_descr` does, so a speculative `kind` read takes
    /// `descr.py is_valid_class_for`.
    #[cfg(feature = "pyre-module")]
    #[test]
    fn pyre_class_vtable_is_injected_into_a_borrowed_kind0_parent() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        let mut found = None;
        pyre_object::lltype::for_each_class_descriptor(|descr| {
            if descr
                .struct_path
                .ends_with("::_cffi_backend::ctypeobj::W_CType")
                || descr.struct_path.ends_with("::ctypeobj::W_CType")
            {
                found = Some(descr);
            }
        });
        let descr = found.expect("W_CType pyre_class descriptor");
        let stripped = match descr.struct_path.split_once("::") {
            Some((_, rest)) => rest,
            None => descr.struct_path,
        };
        let key = majit_ir::descr::path_hash(stripped);
        // `descr.py get_field_descr` is first-wins. A truncated mint of
        // `kind` at listed 0 is reused inside the kind-0 STRUCT walk
        // (`heaptracker.py all_fielddescrs` / `get_fielddescr_index_in`),
        // where `kind` is listed after `w_class`, `size`, flattened
        // `mutate_size`, `name`, and `name_position`. Mint the header
        // leaf whose listed index is 0.
        let group = majit_ir::descr::publish_borrowed_struct_layout(
            u32::MAX,
            descr.object_size,
            0,
            key,
            0,
            true,
            false,
            &[],
            vec![majit_ir::descr::BorrowedField {
                index: 0,
                name: Cow::Borrowed("ob.w_class"),
                field_key: "w_class",
                offset: pyre_object::pyobject::W_CLASS_OFFSET,
                field_size: WORD,
                field_type: Type::Ref,
                flag: majit_ir::descr::ArrayFlag::Pointer,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: Some(true),
                load_is_acquire: false,
                store_is_release: false,
            }],
        );
        assert!(
            group.size_descr.is_object(),
            "borrowed W_CType parent must carry the pytype vtable"
        );
        assert_eq!(group.size_descr.vtable(), descr.pytype_ptr as usize);
        let parent_descr = group.field_descrs[0]
            .get_parent_descr()
            .expect("parent_descr");
        let parent = parent_descr.as_size_descr().expect("SizeDescr");
        assert!(parent.is_object());
        assert_eq!(parent.vtable(), descr.pytype_ptr as usize);
    }

    /// `_cache_gcstruct2vtable` is keyed by the STRUCT
    /// (`heaptracker.setup_cache_gcstruct2vtable`), never a short name.
    /// `W_Compress` is zlib and itertools; a leaf row would inject the
    /// first writer's vtable into the other class.
    #[cfg(feature = "pyre-module")]
    #[test]
    fn pyre_class_vtable_publish_keys_the_struct_not_the_leaf() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        let mut by_leaf: std::collections::HashMap<&str, Vec<&str>> =
            std::collections::HashMap::new();
        let mut full_paths: Vec<&str> = Vec::new();
        pyre_object::lltype::for_each_class_descriptor(|descr| {
            if descr.pytype_ptr.is_null() {
                return;
            }
            let stripped = match descr.struct_path.split_once("::") {
                Some((_, rest)) => rest,
                None => descr.struct_path,
            };
            full_paths.push(stripped);
            if let Some((_, leaf)) = stripped.rsplit_once("::") {
                by_leaf.entry(leaf).or_default().push(stripped);
            }
        });
        let gc = majit_ir::descr::gc_cache().lock();
        for path in &full_paths {
            // The STRUCT key has no raw-identifier sigil (`module::r#struct`).
            let key = majit_ir::descr::path_hash(&path.replace("r#", ""));
            assert!(
                gc._cache_gcstruct2vtable.contains_key(&key),
                "missing vtable row for {path}"
            );
        }
        let mut shared_leaves = 0usize;
        for (leaf, paths) in &by_leaf {
            if paths.len() > 1 {
                shared_leaves += 1;
            }
            let leaf_is_a_full_path = full_paths.iter().any(|p| *p == *leaf);
            if leaf_is_a_full_path {
                continue;
            }
            let leaf_key = majit_ir::descr::path_hash(leaf);
            assert!(
                !gc._cache_gcstruct2vtable.contains_key(&leaf_key),
                "leaf {leaf} must not be a vtable key (paths {paths:?})"
            );
        }
        assert!(
            shared_leaves >= 1,
            "expected W_Compress (zlib vs itertools) to share a leaf"
        );
        let compress = by_leaf.get("W_Compress").expect("W_Compress leaf");
        assert!(
            compress.len() > 1,
            "W_Compress must be shared: {compress:?}"
        );
    }

    #[test]
    fn native_user_mapdict_fields_replace_prepass_placeholder_indices() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(W_INT_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_0000);
        assert_eq!(W_INT_USER_DESCR_GROUP.field_descrs[1].index(), 0x6100_0001);
        assert!(std::sync::Arc::ptr_eq(
            &(W_INT_USER_DESCR_GROUP.field_descrs[2].clone() as DescrRef),
            &int_intval_descr(),
        ));
        // `heaptracker.py all_fielddescrs` recurses into the inlined header
        // and does not re-list those bytes on the child STRUCT. Payload is
        // map, storage, intval; the nested leaf is `all_fielddescrs[0]`.
        assert_eq!(W_INT_USER_DESCR_GROUP.field_descrs.len(), 3);
        assert_eq!(
            W_INT_USER_DESCR_GROUP
                .size_descr
                .as_size_descr()
                .and_then(|sd| sd.class_word_index_in_parent()),
            Some(0)
        );
        assert_eq!(
            W_UNICODE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0010
        );
        assert_eq!(
            W_TUPLE_USER_DESCR_GROUP.field_descrs[1].index(),
            0x6100_0021
        );
        assert_eq!(
            W_FLOAT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0030
        );
        assert_eq!(
            W_FLOAT_USER_DESCR_GROUP.field_descrs[1].index(),
            0x6100_0031
        );
        assert!(std::sync::Arc::ptr_eq(
            &(W_FLOAT_USER_DESCR_GROUP.field_descrs[2].clone() as DescrRef),
            &float_floatval_descr(),
        ));
        assert_eq!(W_FLOAT_USER_DESCR_GROUP.field_descrs.len(), 3);
        assert_eq!(
            W_FLOAT_USER_DESCR_GROUP
                .size_descr
                .as_size_descr()
                .and_then(|sd| sd.class_word_index_in_parent()),
            Some(0)
        );
        assert_eq!(
            W_COMPLEX_USER_DESCR_GROUP.field_descrs[1].index(),
            0x6100_0041
        );
        assert_eq!(
            W_BYTES_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0050
        );
        assert_eq!(
            W_BYTEARRAY_USER_DESCR_GROUP.field_descrs[1].index(),
            0x6100_0061
        );
        assert_eq!(W_LIST_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_0070);
        assert_eq!(W_SET_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_0080);
        assert_eq!(
            W_ARRAY_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0090
        );
        assert_eq!(
            W_WEAKREF_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_00A0
        );
        assert_eq!(
            W_ENUMERATE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_00B0
        );
        assert_eq!(W_MAP_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_00C0);
        assert_eq!(
            W_FILTER_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_00D0
        );
        assert_eq!(W_ZIP_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_00E0);
        assert_eq!(
            W_REVERSED_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_00F0
        );
        assert_eq!(
            W_SUPER_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0100
        );
        assert_eq!(
            W_PROPERTY_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0110
        );
        assert_eq!(
            W_COUNT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0120
        );
        assert_eq!(
            W_REPEAT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0130
        );
        assert_eq!(
            W_TAKEWHILE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0140
        );
        assert_eq!(
            W_DROPWHILE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0150
        );
        assert_eq!(
            W_FILTERFALSE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0160
        );
        assert_eq!(
            W_ISLICE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0170
        );
        assert_eq!(
            W_BATCHED_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0180
        );
        assert_eq!(
            W_PRODUCT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0190
        );
        assert_eq!(
            W_COMBINATIONS_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01A0
        );
        assert_eq!(
            W_COMBINATIONS_WITH_REPLACEMENT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01B0
        );
        assert_eq!(
            W_PERMUTATIONS_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01C0
        );
        assert_eq!(
            W_GROUPBY_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01D0
        );
        assert_eq!(
            W_COMPRESS_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01E0
        );
        assert_eq!(
            W_STARMAP_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_01F0
        );
        assert_eq!(
            W_ACCUMULATE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0200
        );
        assert_eq!(
            W_ZIP_LONGEST_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0210
        );
        assert_eq!(
            W_PAIRWISE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0220
        );
        assert_eq!(
            W_CYCLE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0230
        );
        assert_eq!(
            W_CHAIN_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0240
        );
        assert_eq!(
            W_BUFFERABLE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0250
        );
        assert_eq!(
            W_IDENTITY_DICT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_1010
        );
        assert_eq!(
            W_DEQUE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F00
        );
        assert_eq!(
            W_STRUCT_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F10
        );
        assert_eq!(
            W_GENERIC_ALIAS_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F20
        );
        assert_eq!(W_LONG_USER_DESCR_GROUP.field_descrs[0].index(), 0x6100_0F30);
        assert_eq!(
            W_STATICMETHOD_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F40
        );
        assert_eq!(
            W_CLASSMETHOD_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F50
        );
        assert_eq!(
            W_MODULE_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F60
        );
        assert_eq!(
            W_LOCAL_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F70
        );
        assert_eq!(
            W_BYTESIO_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F80
        );
        assert_eq!(
            W_STRINGIO_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0F90
        );
        assert_eq!(
            W_BUFFEREDREADER_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FA0
        );
        assert_eq!(
            W_BUFFEREDWRITER_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FB0
        );
        assert_eq!(
            W_BUFFEREDRWPAIR_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FC0
        );
        assert_eq!(
            W_BUFFEREDRANDOM_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FD0
        );
        assert_eq!(
            W_TEXTIOWRAPPER_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FE0
        );
        assert_eq!(
            W_FILEIO_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_1000
        );
        #[cfg(all(windows, not(feature = "sandbox")))]
        assert_eq!(
            W_WINCONSOLEIO_USER_DESCR_GROUP.field_descrs[0].index(),
            0x6100_0FF0
        );
        assert_eq!(
            W_INT_USER_DESCR_GROUP.field_descrs[1].field_type(),
            Type::Ref
        );
        assert_eq!(
            W_INT_USER_DESCR_GROUP.field_descrs[0].field_size(),
            core::mem::size_of::<usize>()
        );
        assert_eq!(
            W_UNICODE_USER_DESCR_GROUP.field_descrs[0].field_size(),
            core::mem::size_of::<usize>()
        );
        assert_eq!(
            W_TUPLE_USER_DESCR_GROUP.field_descrs[0].field_size(),
            core::mem::size_of::<usize>()
        );
    }

    fn g9s4_cached(
        key: u64,
        name: &str,
    ) -> Option<std::sync::Arc<majit_ir::descr::SimpleFieldDescr>> {
        majit_ir::descr::gc_cache()
            .lock()
            ._cache_field
            .get(&majit_ir::descr::LLType::Struct(key))
            .and_then(|fields| fields.get(name).cloned())
    }

    fn g9s4_listed_named(
        group: &PyreObjectDescrGroup,
        field_key: &str,
    ) -> std::sync::Arc<dyn FieldDescr> {
        group
            .size_descr
            .all_fielddescrs()
            .iter()
            .find(|fd| fd.field_key() == field_key)
            .unwrap_or_else(|| panic!("listed field {field_key}"))
            .clone()
    }

    /// Inherited leaf is `get_field_descr(gccache, PARENT, name)`: the
    /// parent cache holds it, the child cache does not, and the child's
    /// listed walk keeps that Arc.
    fn g9s4_assert_parent_owned_row(
        parent_path: &str,
        child_path: &str,
        child: &PyreObjectDescrGroup,
        field_key: &str,
    ) {
        let parent_key = majit_ir::descr::path_hash(parent_path);
        let child_key = majit_ir::descr::path_hash(child_path);
        let parent_fd = g9s4_cached(parent_key, field_key)
            .unwrap_or_else(|| panic!("{parent_path}.{field_key} interned"));
        let listed = g9s4_listed_named(child, field_key);
        let parent_ref: std::sync::Arc<dyn FieldDescr> = parent_fd;
        assert!(
            std::sync::Arc::ptr_eq(&listed, &parent_ref),
            "{child_path} listed {field_key} must be the parent Arc"
        );
        assert!(
            g9s4_cached(child_key, field_key).is_none(),
            "{child_path} cache must not hold {field_key}"
        );
        assert!(
            g9s4_cached(child_key, &format!("base.{field_key}")).is_none(),
            "{child_path} cache must not hold the dotted spelling"
        );
    }

    fn g9s4_assert_shipped_payload(child_path: &str, child: &PyreObjectDescrGroup) {
        let child_key = majit_ir::descr::path_hash(child_path);
        let spec = crate::jitcode_runtime::packed_parent_layout_for(child_key)
            .unwrap_or_else(|| panic!("packed record for {child_path}"));
        let listed = child.size_descr.all_fielddescrs();
        for fd in listed
            .iter()
            .filter(|fd| !fd.is_w_class() && !fd.is_typeptr())
        {
            let field_key = fd.field_key();
            let packed = spec
                .all_fielddescrs
                .iter()
                .find(|row| {
                    packed_field_intern_key(row) == field_key || row.field_key() == field_key
                })
                .unwrap_or_else(|| panic!("{child_path} packed row {field_key}"));
            assert_eq!(
                packed.offset,
                fd.offset(),
                "{child_path}.{field_key} offset"
            );
            assert_eq!(
                packed.field_size,
                fd.field_size(),
                "{child_path}.{field_key} size"
            );
            assert_eq!(
                packed.field_type,
                fd.field_type(),
                "{child_path}.{field_key} type"
            );
            assert_eq!(
                packed.field_flag,
                fd.field_flag(),
                "{child_path}.{field_key} flag"
            );
            assert_eq!(
                packed.is_immutable,
                fd.is_immutable(),
                "{child_path}.{field_key} immutable"
            );
            assert_eq!(
                packed.is_quasi_immutable,
                fd.is_quasi_immutable(),
                "{child_path}.{field_key} quasi"
            );
        }
    }

    #[test]
    fn dict_view_subclasses_carry_their_own_vtable() {
        let cases: &[(&PyreObjectDescrGroup, usize, &str)] = &[
            (
                &*W_DICT_VIEW_KEYS_DESCR_GROUP,
                &pyre_object::dictmultiobject::DICT_KEYS_TYPE as *const _ as usize,
                "dictmultiobject::W_DictViewKeysObject",
            ),
            (
                &*W_DICT_VIEW_VALUES_DESCR_GROUP,
                &pyre_object::dictmultiobject::DICT_VALUES_TYPE as *const _ as usize,
                "dictmultiobject::W_DictViewValuesObject",
            ),
            (
                &*W_DICT_VIEW_ITEMS_DESCR_GROUP,
                &pyre_object::dictmultiobject::DICT_ITEMS_TYPE as *const _ as usize,
                "dictmultiobject::W_DictViewItemsObject",
            ),
        ];
        for (group, vtable, path) in cases {
            assert_eq!(group.size_descr.vtable(), *vtable);
            for field_key in ["kind", "w_dict"] {
                let parent = g9s4_listed_named(&*W_DICT_VIEW_DESCR_GROUP, field_key);
                let child = g9s4_listed_named(group, field_key);
                assert!(
                    std::sync::Arc::ptr_eq(&parent, &child),
                    "{path} listed {field_key} must be the parent Arc"
                );
            }
            if crate::jitcode_runtime::packed_parent_layout_for(majit_ir::descr::path_hash(path))
                .is_some()
            {
                g9s4_assert_shipped_payload(path, group);
            }
        }
    }

    #[test]
    fn g9s4_int_user_shipped_parent_owned_intval() {
        g9s4_assert_shipped_payload("intobject::W_IntObjectUser", &W_INT_USER_DESCR_GROUP);
        g9s4_assert_parent_owned_row(
            "intobject::W_IntObject",
            "intobject::W_IntObjectUser",
            &W_INT_USER_DESCR_GROUP,
            "intval",
        );
    }

    #[test]
    fn g9s4_list_user_shipped_parent_owned_length() {
        g9s4_assert_shipped_payload("listobject::W_ListObjectUser", &W_LIST_USER_DESCR_GROUP);
        g9s4_assert_parent_owned_row(
            "listobject::W_ListObject",
            "listobject::W_ListObjectUser",
            &W_LIST_USER_DESCR_GROUP,
            "length",
        );
        g9s4_assert_parent_owned_row(
            "listobject::W_ListObject",
            "listobject::W_ListObjectUser",
            &W_LIST_USER_DESCR_GROUP,
            "items",
        );
    }

    #[test]
    fn g9s4_tuple_user_shipped_parent_owned_wrappeditems() {
        g9s4_assert_shipped_payload("tupleobject::W_TupleObjectUser", &W_TUPLE_USER_DESCR_GROUP);
        g9s4_assert_parent_owned_row(
            "tupleobject::W_TupleObject",
            "tupleobject::W_TupleObjectUser",
            &W_TUPLE_USER_DESCR_GROUP,
            "wrappeditems",
        );
    }

    #[test]
    fn g9s4_super_user_shipped_parent_owned_from_empty_inlined_parent() {
        g9s4_assert_shipped_payload("descriptor::W_SuperUser", &W_SUPER_USER_DESCR_GROUP);
        g9s4_assert_parent_owned_row(
            "descriptor::W_Super",
            "descriptor::W_SuperUser",
            &W_SUPER_USER_DESCR_GROUP,
            "super_type",
        );
    }

    #[test]
    fn g9s4_property_user_shipped_parent_owned_fget() {
        g9s4_assert_shipped_payload("descriptor::W_PropertyUser", &W_PROPERTY_USER_DESCR_GROUP);
        g9s4_assert_parent_owned_row(
            "descriptor::W_Property",
            "descriptor::W_PropertyUser",
            &W_PROPERTY_USER_DESCR_GROUP,
            "fget",
        );
    }

    #[test]
    fn g9s4_generic_alias_user_shipped_parent_owned_origin() {
        g9s4_assert_shipped_payload(
            "_pypy_generic_alias::GenericAliasUser",
            &W_GENERIC_ALIAS_USER_DESCR_GROUP,
        );
        g9s4_assert_parent_owned_row(
            "_pypy_generic_alias::GenericAlias",
            "_pypy_generic_alias::GenericAliasUser",
            &W_GENERIC_ALIAS_USER_DESCR_GROUP,
            "origin",
        );
    }

    #[test]
    fn str_len_descr_keeps_its_unicode_parent_alive() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = str_len_descr();
        let field = descr.as_field_descr().expect("str len FieldDescr");
        assert_eq!(
            field.offset(),
            pyre_object::unicodeobject::UNICODE_LEN_OFFSET
        );
        assert!(field.is_immutable());

        let parent = field
            .get_parent_descr()
            .expect("W_UnicodeObject.len must retain its parent SizeDescr");
        let size = parent
            .as_size_descr()
            .expect("Unicode field parent must be a SizeDescr");
        assert_eq!(
            size.size(),
            pyre_object::unicodeobject::W_UNICODE_OBJECT_SIZE
        );
        assert_eq!(size.type_id(), W_UNICODE_GC_TYPE_ID);
        // `len` is spec index 2. The nested header leaf occupies
        // `all_fielddescrs[0]`, so the same descr sits at position 3.
        let parent_field = size.all_fielddescrs()[3].clone() as DescrRef;
        assert!(std::sync::Arc::ptr_eq(&parent_field, &descr));
    }

    #[test]
    fn pycode_field_descrs_share_parent_and_preserve_specs() {
        let _test_gil = crate::TestGilGuard::acquire();
        // The `always_pure` column is `pycode.py PyCode._immutable_fields_`
        // plus `code_ptr`. `co_firstlineno` is listed upstream, and
        // `code_ptr` is the permanently-live body pointer. Stating it per
        // field rather than asserting a blanket keeps the test able to fail
        // when a field's immutability moves in either direction.
        let expected = [
            (
                pycode_code_ptr_descr(),
                "PyCode.code_ptr",
                pyre_interpreter::pycode::CODE_PTR_OFFSET,
                WORD,
                Type::Int,
                false,
                1,
                true,
            ),
            (
                pycode_co_firstlineno_descr(),
                "PyCode.co_firstlineno_raw",
                pyre_interpreter::pycode::CODE_CO_FIRSTLINENO_RAW_OFFSET,
                std::mem::size_of::<i32>(),
                Type::Int,
                true,
                2,
                true,
            ),
            (
                pycode_w_globals_descr(),
                "PyCode.w_globals",
                pyre_interpreter::pycode::CODE_W_GLOBALS_OFFSET,
                WORD,
                Type::Ref,
                false,
                6,
                true,
            ),
            (
                pycode_hidden_applevel_descr(),
                "PyCode.hidden_applevel",
                pyre_interpreter::pycode::CODE_HIDDEN_APPLEVEL_OFFSET,
                std::mem::size_of::<bool>(),
                Type::Int,
                false,
                8,
                false,
            ),
            (
                pycode_w_name_descr(),
                "PyCode.w_name",
                pyre_interpreter::pycode::CODE_W_NAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                24,
                false,
            ),
            (
                pycode_w_filename_descr(),
                "PyCode.w_filename",
                pyre_interpreter::pycode::CODE_W_FILENAME_OFFSET,
                WORD,
                Type::Ref,
                false,
                25,
                true,
            ),
        ];
        let mut shared_parent = None;
        for (descr, name, offset, field_size, field_type, signed, index_in_parent, always_pure) in
            expected
        {
            let field = descr.as_field_descr().expect("PyCode FieldDescr");
            assert_eq!(field.field_name(), name);
            assert_eq!(field.offset(), offset);
            assert_eq!(field.field_size(), field_size);
            assert_eq!(field.field_type(), field_type);
            assert_eq!(field.is_field_signed(), signed);
            assert_eq!(descr.is_always_pure(), always_pure, "{name}");
            assert_eq!(descr.is_quasi_immutable(), name == "PyCode.w_globals");
            assert_eq!(field.index_in_parent(), index_in_parent);
            let parent = field
                .get_parent_descr()
                .expect("PyCode fields must carry a parent_descr");
            if let Some(expected_parent) = &shared_parent {
                assert!(Arc::ptr_eq(expected_parent, parent));
            } else {
                shared_parent = Some(parent.clone());
            }
        }

        let parent = shared_parent.expect("PyCode group has fields");
        let size = parent
            .as_size_descr()
            .expect("PyCode field parent must be a SizeDescr");
        assert_eq!(
            size.size(),
            std::mem::size_of::<pyre_interpreter::pycode::PyCode>()
        );
        assert_eq!(size.type_id(), pyre_interpreter::pycode::W_CODE_GC_TYPE_ID);
        assert!(size.is_gc_managed());
        assert!(!size.headerless());
        assert!(size.is_object());
        assert_eq!(
            size.vtable(),
            &pyre_interpreter::pycode::CODE_TYPE as *const _ as usize
        );
        // Inherited `PyObject.w_class` occupies `all_fielddescrs[0]`, then
        // every `PyCode` payload field in declaration order, the hidden
        // `mutate_w_globals` / `mutate_w_globals_lock` words
        // (`quasiimmut.py get_mutate_field_name`).
        let names: Vec<&str> = size
            .all_fielddescrs()
            .iter()
            .map(|fd| fd.field_name())
            .collect();
        assert_eq!(
            names,
            [
                "PyObject.w_class",
                "PyCode.code_ptr",
                "PyCode.co_firstlineno_raw",
                "PyCode.filename_bytes",
                "PyCode.co_code_bytes",
                "PyCode.filename_inherits_to_nested",
                "PyCode.w_globals",
                "PyCode.w_weakreflifeline",
                "PyCode.hidden_applevel",
                "PyCode.fast_natural_arity",
                "PyCode.npure_cellvars",
                "PyCode.co_nlocals",
                "PyCode.co_stacksize",
                "PyCode.co_nfreevars",
                "PyCode.co_flags",
                "PyCode.cell_families",
                "PyCode.globals_caches",
                "PyCode.mapdict_caches",
                "PyCode.co_consts_w",
                "PyCode.co_names_w",
                "PyCode.co_varnames",
                "PyCode.co_freevars",
                "PyCode.co_cellvars",
                "PyCode.w_qualname",
                "PyCode.w_name",
                "PyCode.w_filename",
                "PyCode.addr2line_memo",
                "PyCode.loop_header_info",
                "PyCode.mutate_w_globals",
                "PyCode.mutate_w_globals_lock",
                "PyCode.jit_shape",
                "PyCode._signature",
            ]
        );
        // `heaptracker.py get_fielddescr_index_in` numbers after the
        // typeptr skip. The group lists payload fields in `PyCode`
        // declaration order and the mint adds the inherited `w_class`
        // leaf at listed[0], so listed position *is* `index_in_parent`.
        for (i, fd) in size.all_fielddescrs().iter().enumerate() {
            assert_eq!(
                fd.index_in_parent(),
                i,
                "field {} has index_in_parent {} at listed position {}",
                fd.field_name(),
                fd.index_in_parent(),
                i,
            );
        }
    }

    #[test]
    fn pyobject_size_descrs_include_inherited_w_class_gc_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = w_int_size_descr();
        let size = descr.as_size_descr().expect("W_IntObject SizeDescr");
        assert!(
            size.gc_fielddescrs()
                .iter()
                .any(|fd| fd.offset() == W_CLASS_OFFSET),
            "malloc_zero_filled=False requires the inherited PyObject.w_class edge"
        );
    }

    /// Stage 0: `intobject::W_IntObject` is not all-`same` (`intval` status
    /// `immutable`). First all-`same` STRUCT is `error::PyErrorObject`.
    #[test]
    fn a_flipped_group_lists_every_shipped_field_at_its_own_index() {
        let _ = &*PYERROR_DESCR_GROUP;
        let key = majit_ir::descr::struct_key_from_owner_or_name("error::PyErrorObject", "").1;
        let spec = crate::jitcode_runtime::packed_parent_layout_for(key)
            .expect("error::PyErrorObject has a shipped record");
        let size = PYERROR_DESCR_GROUP.size_descr.as_ref();
        let listed = SizeDescr::all_fielddescrs(size);
        assert_eq!(listed.len(), spec.all_fielddescrs.len());
        for (i, fd) in listed.iter().enumerate() {
            assert_eq!(fd.index_in_parent(), i);
        }
        // Declared tuple count after the W_CLASS_OFFSET filter: 16 payload
        // rows. The static lists a trailing `w_class` that the builder drops.
        assert_eq!(PYERROR_DESCR_GROUP.field_descrs.len(), 16);
        let named = field_descr_from_group_named(&*PYERROR_DESCR_GROUP, "kind");
        let listed_kind = listed
            .iter()
            .find(|fd| fd.field_key() == "kind")
            .cloned()
            .expect("kind listed");
        assert!(std::sync::Arc::ptr_eq(&named, &(listed_kind as DescrRef)));
    }

    /// `heaptracker.py all_fielddescrs` lists the inherited header as
    /// `get_field_descr(gccache, PARENT, name)`. A headered record that
    /// opens on that leaf contributes one leading row; a headerless
    /// record contributes none; a headered record that opens on a
    /// payload field is not this shape.
    #[test]
    fn shipped_header_rows_names_the_leading_class_word() {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhFieldSpec, BhSizeSpec};

        let class_word = BhFieldSpec {
            index: 0,
            field_key: "w_class".into(),
            declaring_struct_key: 0,
            name: "PyObject.w_class".into(),
            offset: W_CLASS_OFFSET,
            field_size: WORD,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 0,
            is_class_word: Some(true),
            load_is_acquire: false,
            store_is_release: false,
        };
        let intval = BhFieldSpec {
            index: 1,
            field_key: "intval".into(),
            declaring_struct_key: 0,
            name: "W_IntObject.intval".into(),
            offset: 16,
            field_size: 8,
            field_type: Type::Int,
            field_flag: ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: true,
            is_quasi_immutable: false,
            index_in_parent: 1,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        };
        let spec = BhSizeSpec {
            size: 24,
            type_id: 0,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![class_word.clone(), intval.clone()],
        };
        assert_eq!(shipped_header_rows(&spec, false), Some(1));
        assert_eq!(shipped_header_rows(&spec, true), Some(0));
        let payload_first = BhSizeSpec {
            all_fielddescrs: vec![intval],
            ..spec
        };
        assert_eq!(shipped_header_rows(&payload_first, false), None);
    }

    /// Every layout's class word is the inherited `PyObject` header slot, and
    /// both accessors must name that one field.
    ///
    /// `SimpleFieldDescr` falls back to inferring `is_w_class` from the field
    /// name (`class_word_inferred_from_name`: `== "w_class"` or
    /// `ends_with(".w_class")`) when nothing declared, and
    /// `build_object_descr_group_with_extra_gc_edges` qualifies every name
    /// with the group's simple name.  So a group that declares a payload field
    /// literally called `w_class` publishes *two* descrs reporting
    /// `is_w_class()`, and both accessors take the first — which is the payload
    /// field, at the wrong offset and the wrong slot.
    ///
    /// Both halves are asserted because the two accessors read different lists:
    /// `class_word_field` answers a byte offset off `gc_fielddescrs`, and
    /// `class_word_index_in_parent` a slot position off `all_fielddescrs`.
    /// Each is asserted *per group*, `None` included, since a group that stops
    /// answering is invisible to any check phrased over the groups that still
    /// do.  The two lists differ in what an answer is owed for:
    /// `gc_fielddescrs` carries the shared header edge for every group, so
    /// `class_word_field` must always answer; `all_fielddescrs` holds the
    /// header row only for the groups that list it, so
    /// `class_word_index_in_parent` must answer exactly for those.
    #[test]
    fn every_groups_class_word_is_the_inherited_pyobject_header_slot() {
        let _test_gil = crate::TestGilGuard::acquire();
        let groups: &[(&str, DescrRef)] = &[
            ("Function", w_function_size_descr()),
            ("Method", w_method_size_descr()),
            ("W_ListObject", w_list_size_descr()),
            ("W_ObjectObject", w_object_object_size_descr()),
            ("W_ObjectObjectUser", w_object_object_user_size_descr()),
            ("W_IntObject", w_int_size_descr()),
            ("W_BoolObject", w_bool_size_descr()),
            ("W_RangeIterObject", w_range_iter_size_descr()),
            ("W_RangeObject", w_range_size_descr()),
            ("W_FloatObject", w_float_size_descr()),
            ("W_ComplexObject", w_complex_size_descr()),
            ("W_LongObject", w_long_size_descr()),
            ("W_TupleObject", w_tuple_size_descr()),
            ("W_TupleIter", tuple_iter_size_descr()),
            ("W_FastUnicodeIter", fast_unicode_iter_size_descr()),
            ("W_StringIter", string_iter_size_descr()),
            ("W_ListIter", list_iter_size_descr()),
            ("W_ZipObject", w_zip_size_descr()),
            ("SpecialisedTupleII", specialised_tuple_ii_size_descr()),
            ("SpecialisedTupleFF", specialised_tuple_ff_size_descr()),
            ("SpecialisedTupleOO", specialised_tuple_oo_size_descr()),
            ("PyTraceback", pytraceback_size_descr()),
            ("PyCode", pycode_size_descr()),
            ("W_SliceObject", w_slice_size_descr()),
            ("PyFrame", pyframe_size_descr()),
        ];

        // Violations are accumulated rather than asserted in place: a test that
        // stops at the first bad group reports which one comes *first*, not
        // which ones are wrong, and the population is the finding here.
        // Every group is checked for an answer, not just for a wrong answer,
        // because counting the groups that *did* answer cannot see a group
        // that stopped: one answering group satisfies a population count while
        // every other group is dark.  What "must answer" means differs per
        // accessor and is spelled out at each one below.
        let mut violations: Vec<String> = Vec::new();
        for (label, descr) in groups {
            let size = descr
                .as_size_descr()
                .unwrap_or_else(|| panic!("{label} must be a SizeDescr"));

            // (a) the byte-offset answer names the header slot
            match size.class_word_field() {
                None => violations.push(format!(
                    "{label}: class_word_field() = None — a PyObject layout \
                     whose header row declares nothing"
                )),
                Some(fd) if fd.offset() != W_CLASS_OFFSET => violations.push(format!(
                    "{label}: class_word_field() -> `{}` at offset {} (want the \
                     inherited PyObject header at {W_CLASS_OFFSET})",
                    fd.field_name(),
                    fd.offset(),
                )),
                Some(fd) => {
                    let shared: Arc<dyn FieldDescr> = {
                        let mut gc = majit_ir::descr::gc_cache().lock();
                        shared_pyobject_w_class_descr_in(&mut gc)
                    };
                    if !std::sync::Arc::ptr_eq(fd, &shared) {
                        violations.push(format!(
                            "{label}: class word is `{}`, not the shared PyObject header descr",
                            fd.field_name(),
                        ));
                    }
                }
            }

            // (b) the positional answer indexes that same field.
            // `heaptracker.all_fielddescrs` prepends the nested header leaf, so
            // every headered group lists it and `class_word_index_in_parent`
            // must answer.
            let header_is_positional = size
                .all_fielddescrs()
                .iter()
                .any(|fd| fd.offset() == W_CLASS_OFFSET);
            match (size.class_word_index_in_parent(), header_is_positional) {
                (None, true) => violations.push(format!(
                    "{label}: class_word_index_in_parent() = None while \
                     all_fielddescrs() does carry the header at \
                     {W_CLASS_OFFSET} — the slot lost its declaration and \
                     OptVirtualize's fold stops firing for this layout"
                )),
                (Some(idx), false) => violations.push(format!(
                    "{label}: class_word_index_in_parent() = {idx} while \
                     all_fielddescrs() carries no field at {W_CLASS_OFFSET} — \
                     a payload field is claiming a header row this list does \
                     not hold"
                )),
                (None, false) => {}
                (Some(idx), true) => match size.all_fielddescrs().get(idx) {
                    None => violations.push(format!(
                        "{label}: class_word_index_in_parent() = {idx} is out of \
                         range for all_fielddescrs() (len {})",
                        size.all_fielddescrs().len(),
                    )),
                    Some(fd) if fd.offset() != W_CLASS_OFFSET => violations.push(format!(
                        "{label}: class_word_index_in_parent() = {idx} names \
                             `{}` at offset {} (want the inherited PyObject \
                             header at {W_CLASS_OFFSET})",
                        fd.field_name(),
                        fd.offset(),
                    )),
                    Some(_) => {}
                },
            }
        }

        // This held two `Method` exceptions until the host gained a declaration
        // channel.  `Method` carries a payload field literally called `w_class`
        // — the class the bound function was found on, which
        // `method_w_class_descr` documents as "distinct from the inherited
        // `PyObject.w_class` naming the Method's own type" — and the group
        // factory qualifies it to `Method.w_class`, which the name fallback
        // accepts on the `.w_class` suffix.  It precedes the header row, so
        // `find()` stopped on it in both lists.
        //
        // Now `build_object_descr_group_with_extra_gc_edges` declares
        // `is_class_word: Some(offset == W_CLASS_OFFSET)`, a layout invariant a
        // name rule cannot express, and the exceptions retired.  The
        // declaration also outranks the guess on a `get_field_descr` cache hit
        // and rides `BhFieldSpec` through serialization, so neither a
        // name-only producer arriving first nor a blackhole round trip can put
        // the payload field back.
        assert!(
            violations.is_empty(),
            "{} of {} groups resolve a class word that is not the inherited \
             PyObject header — a payload field is shadowing its layout's \
             header row:\n  {}",
            violations.len(),
            groups.len(),
            violations.join("\n  "),
        );
    }

    /// Every listed `mutate_*` word is a pointer field in `gc_fielddescrs`.
    ///
    /// `rclass.py InstanceRepr._setup_repr` appends `('mutate_' + name,
    /// OBJECTPTR)`. `heaptracker.gc_fielddescrs` lists it;
    /// `rewrite.py clear_gc_fields` stores NULL into it at every JIT
    /// allocation (`malloc_zero_filled = false`). An Int listed row
    /// drops that clear.
    #[test]
    fn every_declared_mutate_word_is_a_cleared_pointer_field() {
        force_all_declared_groups();
        let gc = majit_ir::descr::gc_cache().lock();
        let mut violations: Vec<String> = Vec::new();
        let mut seen_keys: Vec<u64> = Vec::new();
        let mut check_size = |label: &str, size: &dyn SizeDescr| {
            let key = size.cache_key();
            if seen_keys.contains(&key) {
                return;
            }
            seen_keys.push(key);
            let gc_fields = size.gc_fielddescrs();
            for fd in size.all_fielddescrs() {
                if !field_key_is_mutate_word(fd.field_key()) {
                    continue;
                }
                let pointer = fd.is_pointer_field();
                let gc_listed = gc_fields.iter().any(|gc_fd| Arc::ptr_eq(gc_fd, fd));
                if pointer && gc_listed {
                    continue;
                }
                violations.push(format!(
                    "{label} key={:#x} field={} type={:?} is_pointer_field={pointer} \
                     gc_listed={gc_listed}",
                    key,
                    fd.field_key(),
                    fd.field_type(),
                ));
            }
        };
        for (def_path, _) in DECLARED_GROUPS {
            let raw_key = majit_ir::descr::path_hash_for_gc_kind(def_path, false);
            let gc_key = majit_ir::descr::path_hash_for_gc_kind(def_path, true);
            for key in [raw_key, gc_key] {
                let Some(size_ref) = gc._cache_size.get(&majit_ir::descr::LLType::Struct(key))
                else {
                    continue;
                };
                let Some(size) = size_ref.as_size_descr() else {
                    continue;
                };
                check_size(def_path, size);
            }
        }
        for entry in MODULE_USER_LAYOUT_DESCR_GROUPS.iter() {
            check_size(entry.def_path, entry.group.size_descr.as_ref());
        }
        assert!(
            violations.is_empty(),
            "{} listed mutate word(s) are not pointer fields in \
             gc_fielddescrs — JIT allocation will not NULL them:\n  {}",
            violations.len(),
            violations.join("\n  "),
        );
    }

    #[test]
    fn jit_emitted_tracebacks_instances_and_their_storage_use_the_nursery() {
        let _test_gil = crate::TestGilGuard::acquire();
        let traceback_descr = pytraceback_size_descr();
        let traceback_size = traceback_descr
            .as_size_descr()
            .expect("PyTraceback SizeDescr");
        assert!(
            !traceback_size.non_moving(),
            "JIT traceback refs are GC-map roots or traced object fields and must use the nursery"
        );

        let instance_descr = w_object_object_size_descr();
        let instance_size = instance_descr
            .as_size_descr()
            .expect("W_ObjectObject SizeDescr");
        assert!(
            !instance_size.non_moving(),
            "`alloc_instance_object` takes the nursery, and so does the JIT"
        );
        let user_instance = w_object_object_user_size_descr()
            .as_size_descr()
            .expect("W_ObjectObjectUser SizeDescr")
            .non_moving();
        assert!(
            !user_instance,
            "a _getusercls carrier is the same nursery W_ObjectObject allocation"
        );

        let storage_descr = crate::state::pyobject_gcarray_descr();
        let storage_array = storage_descr
            .as_array_descr()
            .expect("mapdict storage ArrayDescr");
        assert!(
            !storage_array.non_moving(),
            "mapdict storage is a nursery GcArray(GCREF); instance_walk_boxed_storage forwards the slot"
        );
    }

    /// `W_ObjectObjectUser` is the same payload as `W_ObjectObject` with a
    /// different vtable (`typedef.py` `_getusercls`). The field Arcs stay
    /// one index space; the STRUCT key and GC tid do not.
    #[test]
    fn object_user_size_descr_shares_w_object_object_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        use std::sync::Arc;

        let exact = w_object_object_size_descr();
        let user = w_object_object_user_size_descr();
        let exact_sd = exact.as_size_descr().expect("W_ObjectObject SizeDescr");
        let user_sd = user.as_size_descr().expect("W_ObjectObjectUser SizeDescr");
        assert_eq!(
            user_sd.type_id(),
            pyre_object::objectobject::W_OBJECT_OBJECT_USER_GC_TYPE_ID
        );
        assert_eq!(
            user_sd.vtable(),
            &pyre_object::pyobject::INSTANCE_USER_TYPE as *const _ as usize
        );
        assert_eq!(
            exact_sd.type_id(),
            pyre_object::objectobject::W_OBJECT_OBJECT_GC_TYPE_ID
        );
        assert_eq!(user_sd.size(), exact_sd.size());
        assert!(!user_sd.non_moving());
        assert_eq!(user.index(), super::W_OBJECT_OBJECT_USER_SIZE_INDEX);
        assert_ne!(user.index(), exact.index());
        assert_ne!(user_sd.cache_key(), 0);
        assert_ne!(user_sd.cache_key(), exact_sd.cache_key());
        assert_eq!(
            majit_ir::descr::gc_cache()
                .lock()
                .resolve_struct_tid(user_sd.cache_key()),
            Some(pyre_object::objectobject::W_OBJECT_OBJECT_USER_GC_TYPE_ID)
        );
        // `heaptracker.py all_fielddescrs` recurses into the inlined
        // `PyObject` header (`w_class`) then lists `map` and `storage`.
        // A spec that names the same header bytes is that nested field,
        // not a fourth descr.
        assert_eq!(exact_sd.all_fielddescrs().len(), 3);
        assert_eq!(
            exact_sd.all_fielddescrs().len(),
            user_sd.all_fielddescrs().len()
        );
        for (exact_field, user_field) in exact_sd
            .all_fielddescrs()
            .iter()
            .zip(user_sd.all_fielddescrs().iter())
        {
            assert!(Arc::ptr_eq(exact_field, user_field));
        }
        // `heaptracker.py all_fielddescrs` recurses into the inlined
        // `PyObject` header and numbers `w_class` first (`typeptr`/`ob_type`
        // is skipped). The trailing duplicate class word is a dropped hack:
        // `class_word_index_in_parent` is the header leaf's slot, 0.
        assert_eq!(user_sd.class_word_index_in_parent(), Some(0));
        assert_eq!(
            user_sd.all_fielddescrs()[0].offset(),
            pyre_object::pyobject::W_CLASS_OFFSET
        );
        assert!(user_sd.all_fielddescrs()[0].is_w_class());
    }

    /// `mapdict.py Object(W_Root)` is its own mixin carrier. A GETFIELD of
    /// `map` / `storage` on that receiver must use this STRUCT's fields;
    /// `W_ObjectObject`'s descrs have another parent cache_key, and
    /// `slot_holds_field` then folds the read to null (`getfield-slot-unlisted`).
    #[test]
    fn mapdict_object_map_descr_is_not_w_object_object_map() {
        let _test_gil = crate::TestGilGuard::acquire();
        let carrier = pyre_object::mapdict::Object {
            ob_header: pyre_object::pyobject::PyObject {
                ob_type: &pyre_object::mapdict::MAPDICT_OBJECT_TYPE,
                w_class: pyre_object::PY_NULL,
            },
            map: std::ptr::null(),
            storage: std::ptr::null_mut(),
        };
        let obj = &carrier as *const _ as pyre_object::PyObjectRef;
        let map = unsafe { mapdict_map_descr(obj) };
        let storage = unsafe { mapdict_storage_descr(obj) };
        let map_fd = map.as_field_descr().expect("Object map FieldDescr");
        let storage_fd = storage.as_field_descr().expect("Object storage FieldDescr");
        assert_eq!(map_fd.field_key(), "map");
        assert_eq!(storage_fd.field_key(), "storage");
        assert_eq!(
            map_fd.offset(),
            std::mem::offset_of!(pyre_object::mapdict::Object, map)
        );
        assert_eq!(
            storage_fd.offset(),
            std::mem::offset_of!(pyre_object::mapdict::Object, storage)
        );
        assert!(
            map_fd.field_name() == "Object.map"
                || map_fd.field_name().ends_with("mapdict::Object.map"),
            "{}",
            map_fd.field_name()
        );
        let object_map = object_map_descr();
        let object_storage = object_storage_descr();
        assert!(!std::sync::Arc::ptr_eq(&map, &object_map));
        assert!(!std::sync::Arc::ptr_eq(&storage, &object_storage));
        let map_parent = map_fd.get_parent_descr().expect("Object map parent");
        let map_sd = map_parent.as_size_descr().expect("Object SizeDescr");
        let object_parent = object_map
            .as_field_descr()
            .expect("W_ObjectObject map FieldDescr")
            .get_parent_descr()
            .expect("W_ObjectObject map parent");
        let object_sd = object_parent
            .as_size_descr()
            .expect("W_ObjectObject SizeDescr");
        assert_ne!(map_sd.cache_key(), object_sd.cache_key());
        assert_eq!(
            map_sd.cache_key(),
            majit_ir::descr::path_hash("mapdict::Object")
        );
        assert_eq!(
            map_sd.vtable(),
            &pyre_object::mapdict::MAPDICT_OBJECT_TYPE as *const _ as usize
        );

        let inst = pyre_object::W_ObjectObject {
            ob_header: pyre_object::pyobject::PyObject {
                ob_type: &pyre_object::pyobject::INSTANCE_TYPE,
                w_class: pyre_object::PY_NULL,
            },
            map: std::ptr::null(),
            storage: std::ptr::null_mut(),
        };
        let inst_obj = &inst as *const _ as pyre_object::PyObjectRef;
        let inst_map = unsafe { mapdict_map_descr(inst_obj) };
        let inst_storage = unsafe { mapdict_storage_descr(inst_obj) };
        assert!(std::sync::Arc::ptr_eq(&inst_map, &object_map));
        assert!(std::sync::Arc::ptr_eq(&inst_storage, &object_storage));

        let exc_header = pyre_object::pyobject::PyObject {
            ob_type: &pyre_object::interp_exceptions::BASE_EXCEPTION_USER_TYPE,
            w_class: pyre_object::PY_NULL,
        };
        let exc = &exc_header as *const _ as pyre_object::PyObjectRef;
        let exc_map = unsafe { mapdict_map_descr(exc) };
        let exc_storage = unsafe { mapdict_storage_descr(exc) };
        assert_eq!(
            exc_map.as_field_descr().expect("exc map").offset(),
            EXC_USER_MAP_OFFSET
        );
        assert_eq!(
            exc_storage.as_field_descr().expect("exc storage").offset(),
            EXC_USER_STORAGE_OFFSET
        );
        assert!(!std::sync::Arc::ptr_eq(&exc_map, &map));
        assert!(!std::sync::Arc::ptr_eq(&exc_map, &object_map));

        let ext_header = pyre_object::pyobject::PyObject {
            ob_type: &pyre_object::interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE,
            w_class: pyre_object::PY_NULL,
        };
        let ext = &ext_header as *const _ as pyre_object::PyObjectRef;
        let ext_map = unsafe { mapdict_map_descr(ext) };
        let ext_storage = unsafe { mapdict_storage_descr(ext) };
        assert_eq!(
            ext_map.as_field_descr().expect("ext map").offset(),
            EXC_EXTENDED_USER_MAP_OFFSET
        );
        assert_eq!(
            ext_storage.as_field_descr().expect("ext storage").offset(),
            EXC_EXTENDED_USER_STORAGE_OFFSET
        );
        assert!(!std::sync::Arc::ptr_eq(&ext_map, &map));
        assert!(!std::sync::Arc::ptr_eq(&ext_map, &object_map));
    }

    /// The named `pyframe_*_descr` accessors locate their descr by
    /// `field_key` in `PYFRAME_DESCR_GROUP` (`descr.py get_field_descr`).
    /// A group reorder cannot hand out a neighbouring field's descr.
    #[test]
    fn pyframe_field_descr_accessors_name_their_own_offsets() {
        let _test_gil = crate::TestGilGuard::acquire();
        use crate::frame_layout as fl;
        let offset = |descr: DescrRef| descr.as_field_descr().expect("PyFrame FieldDescr").offset();
        let cases: [(&str, DescrRef, usize); 12] = [
            ("pycode", pyframe_code_descr(), fl::PYFRAME_PYCODE_OFFSET),
            (
                "locals_cells_stack_w",
                pyframe_locals_cells_stack_descr(),
                fl::PYFRAME_LOCALS_CELLS_STACK_OFFSET,
            ),
            (
                "valuestackdepth",
                pyframe_stack_depth_descr(),
                fl::PYFRAME_VALUESTACKDEPTH_OFFSET,
            ),
            (
                "last_instr",
                pyframe_next_instr_descr(),
                fl::PYFRAME_LAST_INSTR_OFFSET,
            ),
            ("flags", pyframe_flags_descr(), fl::PYFRAME_FLAGS_OFFSET),
            (
                "failed_attr_cleanup",
                pyframe_failed_attr_cleanup_descr(),
                fl::PYFRAME_FAILED_ATTR_CLEANUP_OFFSET,
            ),
            (
                "debugdata",
                pyframe_debugdata_descr(),
                fl::PYFRAME_DEBUGDATA_OFFSET,
            ),
            (
                "vable_token",
                pyframe_vable_token_descr(),
                fl::PYFRAME_VABLE_TOKEN_OFFSET,
            ),
            (
                "f_generator_wref",
                pyframe_f_generator_wref_descr(),
                fl::PYFRAME_F_GENERATOR_WREF_OFFSET,
            ),
            (
                "w_yielding_from",
                pyframe_w_yielding_from_descr(),
                fl::PYFRAME_W_YIELDING_FROM_OFFSET,
            ),
            (
                "f_backref",
                pyframe_f_backref_descr(),
                fl::PYFRAME_F_BACKREF_OFFSET,
            ),
            (
                "w_builtin",
                pyframe_w_builtin_descr(),
                fl::PYFRAME_W_BUILTIN_OFFSET,
            ),
        ];
        for (name, descr, want) in cases {
            assert_eq!(offset(descr), want, "pyframe descr accessor for {name}");
        }
    }

    /// Named `list_*_descr` accessors resolve by `get_field_descr`'s
    /// `fieldname` key, not a payload-vector index. After
    /// `heaptracker.py all_fielddescrs` started prepending `PyObject.w_class`
    /// and the group factory dropped the trailing duplicate, a hardcoded
    /// index was past the end of the payload vector and answered a
    /// neighbouring field.
    #[test]
    fn list_storage_descrs_name_their_own_offsets() {
        let _test_gil = crate::TestGilGuard::acquire();
        let offset = |descr: DescrRef| descr.as_field_descr().expect("list FieldDescr").offset();
        let cases: [(&str, DescrRef, usize); 3] = [
            (
                "length",
                list_length_descr(),
                std::mem::offset_of!(W_ListObject, length),
            ),
            (
                "items",
                list_items_descr(),
                std::mem::offset_of!(W_ListObject, items),
            ),
            (
                "strategy",
                list_strategy_descr(),
                std::mem::offset_of!(W_ListObject, strategy),
            ),
        ];
        for (name, descr, want) in cases {
            let field = descr.as_field_descr().expect("list FieldDescr");
            assert_eq!(
                offset(descr.clone()),
                want,
                "list descr accessor for {name}"
            );
            assert_eq!(field.field_key(), name, "list descr field_key for {name}");
            assert!(
                field.get_parent_descr().is_some(),
                "{name} must carry a parent_descr"
            );
        }
    }

    #[test]
    fn pyframe_size_descr_clears_the_vable_token_slot() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = pyframe_size_descr();
        let size = descr.as_size_descr().expect("PyFrame SizeDescr");
        assert!(
            size.all_fielddescrs().iter().any(|fd| {
                majit_ir::descr::cache_fieldname(fd.field_key()) == "vable_token"
                    && fd.offset() == crate::frame_layout::PYFRAME_VABLE_TOKEN_OFFSET
            }),
            "heaptracker.py all_fielddescrs includes vable_token so the \
             codewriter's store resolves through the same Arc"
        );
        assert!(
            size.gc_fielddescrs().iter().any(|fd| {
                majit_ir::descr::cache_fieldname(fd.field_key()) == "vable_token"
                    && fd.offset() == crate::frame_layout::PYFRAME_VABLE_TOKEN_OFFSET
                    && fd.field_type() == Type::Ref
            }),
            "VirtualizableInstanceRepr._setup_repr_llfields types the token \
             GCREF, so it is a gc_fielddescrs row clear_gc_fields zeroes"
        );
    }

    /// Every listed PyFrame descr offset is the host `offset_of!`. An LLBC
    /// row that reused another field's name at a different byte (Windows
    /// `vable_token` at 16 vs rust 64) fails here on that host.
    #[test]
    fn pyframe_listed_descr_offsets_match_host_offset_of() {
        let _test_gil = crate::TestGilGuard::acquire();
        LazyLock::force(&PYFRAME_DESCR_GROUP);
        let size = pyframe_size_descr();
        let sd = size.as_size_descr().expect("PyFrame SizeDescr");
        let want = [
            ("w_class", pyre_object::pyobject::W_CLASS_OFFSET),
            ("pycode", crate::frame_layout::PYFRAME_PYCODE_OFFSET),
            (
                "locals_cells_stack_w",
                crate::frame_layout::PYFRAME_LOCALS_CELLS_STACK_OFFSET,
            ),
            (
                "valuestackdepth",
                crate::frame_layout::PYFRAME_VALUESTACKDEPTH_OFFSET,
            ),
            ("last_instr", crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET),
            ("flags", crate::frame_layout::PYFRAME_FLAGS_OFFSET),
            (
                "failed_attr_cleanup",
                crate::frame_layout::PYFRAME_FAILED_ATTR_CLEANUP_OFFSET,
            ),
            ("debugdata", crate::frame_layout::PYFRAME_DEBUGDATA_OFFSET),
            (
                "vable_token",
                crate::frame_layout::PYFRAME_VABLE_TOKEN_OFFSET,
            ),
            (
                "f_generator_wref",
                crate::frame_layout::PYFRAME_F_GENERATOR_WREF_OFFSET,
            ),
            (
                "w_yielding_from",
                crate::frame_layout::PYFRAME_W_YIELDING_FROM_OFFSET,
            ),
            ("f_backref", crate::frame_layout::PYFRAME_F_BACKREF_OFFSET),
            ("w_builtin", crate::frame_layout::PYFRAME_W_BUILTIN_OFFSET),
        ];
        let listed = sd.all_fielddescrs();
        assert_eq!(listed.len(), want.len(), "PyFrame all_fielddescrs length");
        for (i, ((name, offset), row)) in want.iter().zip(listed.iter()).enumerate() {
            assert_eq!(
                majit_ir::descr::cache_fieldname(row.field_key()),
                *name,
                "listed[{i}] field_key"
            );
            assert_eq!(
                row.offset(),
                *offset,
                "listed {name} offset must equal host offset_of!"
            );
            assert_eq!(
                row.index_in_parent(),
                i,
                "listed[{i}] ({name}) index_in_parent"
            );
        }
        let named = pyframe_vable_token_descr();
        let named_fd = named.as_field_descr().expect("vable_token FieldDescr");
        assert_eq!(
            majit_ir::descr::cache_fieldname(named_fd.field_key()),
            "vable_token"
        );
        assert_eq!(
            named_fd.offset(),
            crate::frame_layout::PYFRAME_VABLE_TOKEN_OFFSET
        );
    }

    /// `descr.py get_field_descr` caches one object per `(STRUCT, fieldname)`.
    /// The descr that lookup returns for each PyFrame field is the row in
    /// `size_descr.all_fielddescrs`, and that row's `index_in_parent` is its
    /// position (`heaptracker.py all_fielddescrs` / `get_fielddescr_index_in`).
    #[test]
    fn pyframe_get_field_descr_is_the_size_descrs_listed_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        LazyLock::force(&PYFRAME_DESCR_GROUP);
        let size = pyframe_size_descr();
        let sd = size.as_size_descr().expect("PyFrame SizeDescr");
        let listed = sd.all_fielddescrs();
        assert!(
            !listed.is_empty(),
            "PyFrame SizeDescr.all_fielddescrs must not be empty"
        );
        let key = majit_ir::descr::LLType::Struct(sd.cache_key());
        let mut gc = majit_ir::descr::gc_cache().lock();
        for (i, row) in listed.iter().enumerate() {
            let fd = row.as_field_descr().expect("all_fielddescrs row");
            assert_eq!(
                fd.index_in_parent(),
                i,
                "all_fielddescrs()[{i}] index_in_parent"
            );
            // Nested leaves are cached by `(INNER, fieldname)`
            // (`descr.py get_field_descr` / `heaptracker.all_fielddescrs`).
            let lookup_key = fd
                .get_parent_descr()
                .and_then(|parent| {
                    parent
                        .as_size_descr()
                        .map(|size| majit_ir::descr::LLType::Struct(size.cache_key()))
                })
                .unwrap_or_else(|| key.clone());
            let cached = gc.get_field_descr(
                lookup_key,
                fd.field_key(),
                Some(fd.field_name()),
                fd.offset(),
                fd.field_size(),
                fd.field_type(),
                fd.is_immutable(),
                fd.is_quasi_immutable(),
                fd.field_flag(),
                row.index(),
                false,
                Some(i),
                false,
                false,
            );
            assert!(
                std::ptr::eq(
                    std::sync::Arc::as_ptr(&cached) as *const (),
                    std::sync::Arc::as_ptr(row) as *const (),
                ),
                "get_field_descr({:?}) must be all_fielddescrs()[{i}]",
                fd.field_key(),
            );
        }
    }

    #[test]
    fn exception_size_descr_clears_every_runtime_traced_gc_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (descr, _, _, _) = w_exception_descrs(ExcKind::BaseException);
        let size = descr.as_size_descr().expect("W_BaseException SizeDescr");
        assert_eq!(size.size(), W_BASE_EXCEPTION_SIZE);
        let mut actual: Vec<usize> = size.gc_fielddescrs().iter().map(|fd| fd.offset()).collect();
        actual.sort_unstable();
        actual.dedup();

        let mut expected = W_BASE_EXCEPTION_GC_PTR_OFFSETS.to_vec();
        expected.push(W_CLASS_OFFSET);
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(actual, expected);

        let (user, _, _, _) = w_exception_descrs(ExcKind::ValueError);
        let user = user.as_size_descr().expect("W_BaseExceptionUser SizeDescr");
        assert_eq!(user.size(), W_BASE_EXCEPTION_USER_SIZE);
        let mut user_actual: Vec<usize> =
            user.gc_fielddescrs().iter().map(|fd| fd.offset()).collect();
        user_actual.sort_unstable();
        user_actual.dedup();
        let mut user_expected = W_BASE_EXCEPTION_GC_PTR_OFFSETS.to_vec();
        user_expected.push(EXC_USER_MAP_OFFSET);
        user_expected.push(EXC_USER_STORAGE_OFFSET);
        user_expected.push(W_CLASS_OFFSET);
        user_expected.sort_unstable();
        user_expected.dedup();
        assert_eq!(user_actual, user_expected);
        assert!(
            user.extra_clear_field_offsets().is_empty(),
            "MapdictStorageMixin.map is a GCREF; clear_gc_fields zeros it"
        );
    }

    /// `heaptracker.py all_fielddescrs` skips `typeptr` and recurses into the
    /// inlined header, so the nested `PyObject.w_class` leaf is
    /// `all_fielddescrs[0]` and `all_fielddescrs(S)[i].get_index() == i`.
    /// The spec list still ends with its own class word.
    #[test]
    fn w_base_exception_field_indices_match_all_fielddescrs_order() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (descr, _, _, _) = w_exception_descrs(ExcKind::BaseException);
        let fields = descr
            .as_size_descr()
            .expect("W_BaseException SizeDescr")
            .all_fielddescrs();
        // Nested `PyObject.w_class` at slot 0 (`heaptracker.py
        // all_fielddescrs` recursion), then the seven declaration-order
        // payload fields. The trailing duplicate class word was a hack
        // `get_field_descr` never produced.
        assert_eq!(fields.len(), 8);
        for (i, field) in fields.iter().enumerate() {
            assert_eq!(
                field.index_in_parent(),
                i,
                "{} at offset {} has index_in_parent {}, not {i}",
                field.field_name(),
                field.offset(),
                field.index_in_parent(),
            );
        }
        // The trailing entry is the spec class word at `W_CLASS_OFFSET`.
        // The leading entry is that same offset, already below `kind`, so
        // only the span that excludes the trailing word has to increase.
        let last_increasing = fields.len() - 2;
        for i in 0..last_increasing {
            assert!(
                fields[i].offset() < fields[i + 1].offset(),
                "offsets 1..={last_increasing} must be strictly increasing: {}@{} then {}@{}",
                fields[i].field_name(),
                fields[i].offset(),
                fields[i + 1].field_name(),
                fields[i + 1].offset(),
            );
        }
        let last = fields.last().expect("group is non-empty");
        assert_ne!(last.offset(), W_CLASS_OFFSET);
        assert!(!last.is_w_class());

        let (user, _, _, _) = w_exception_descrs(ExcKind::ValueError);
        let user_size = user.as_size_descr().expect("W_BaseExceptionUser SizeDescr");
        assert_eq!(user_size.size(), W_BASE_EXCEPTION_USER_SIZE);
        assert_eq!(user_size.type_id(), W_BASE_EXCEPTION_USER_GC_TYPE_ID);
        let user_fields = user_size.all_fielddescrs();
        // Header leaf, the seven slim fields, then `map` and `storage`.
        assert_eq!(user_fields.len(), 10);
        assert_eq!(user_fields[0].offset(), W_CLASS_OFFSET);
        assert!(user_fields[0].is_w_class());
        assert_eq!(user_fields[8].offset(), EXC_USER_MAP_OFFSET);
        // Display name is `STRUCT._name + '.' + fieldname` (`get_field_descr`).
        // The packed record's STRUCT._name is the owner path.
        assert_eq!(
            user_fields[8].field_name(),
            "interp_exceptions::W_BaseExceptionUser.map"
        );
        assert_eq!(user_fields[9].offset(), EXC_USER_STORAGE_OFFSET);
        assert_eq!(
            user_fields[9].field_name(),
            "interp_exceptions::W_BaseExceptionUser.storage"
        );
        assert_ne!(user_fields[8].index(), user_fields[9].index());
        let user_last = user_fields.last().expect("user group is non-empty");
        assert_eq!(user_last.offset(), EXC_USER_STORAGE_OFFSET);
        assert!(!user_last.is_w_class());
    }

    #[test]
    fn oserror_size_descr_uses_the_extended_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (descr, _, _, _) = w_exception_descrs(ExcKind::OSError);
        let size = descr
            .as_size_descr()
            .expect("W_ExceptionExtended SizeDescr");
        assert_eq!(size.size(), W_EXCEPTION_EXTENDED_SIZE);
        assert_eq!(size.type_id(), W_EXCEPTION_EXTENDED_GC_TYPE_ID);
        assert!(size.size() > W_BASE_EXCEPTION_SIZE);
        let (user, _, _, _) = w_exception_descrs_for(ExcKind::FileNotFoundError, true);
        let user = user
            .as_size_descr()
            .expect("W_ExceptionExtendedUser SizeDescr");
        assert_eq!(user.size(), W_EXCEPTION_EXTENDED_USER_SIZE);
        assert_eq!(user.type_id(), W_EXCEPTION_EXTENDED_USER_GC_TYPE_ID);
    }

    /// `heaptracker.py all_fielddescrs` recurses into the inlined `base` with
    /// `get_field_descr(gccache, INNER, name)`: every layout holds the
    /// `W_BaseException` FieldDescr object for an inherited field, at the
    /// index `get_fielddescr_index_in` gives it there, and it keeps the
    /// `W_BaseException` SizeDescr as its parent.
    #[test]
    fn derived_exception_layouts_share_the_base_struct_field_descrs() {
        let _test_gil = crate::TestGilGuard::acquire();
        let fields_of = |kind, user| {
            let (size, ..) = w_exception_descrs_for(kind, user);
            size.as_size_descr()
                .expect("exception SizeDescr")
                .all_fielddescrs()
                .to_vec()
        };
        let (base_size, ..) = w_exception_descrs_for(ExcKind::BaseException, false);
        let base = fields_of(ExcKind::BaseException, false);
        let extended = fields_of(ExcKind::UnicodeEncodeError, false);
        // Leading class word, then `kind` .. `w_dict`.
        for derived in [
            fields_of(ExcKind::ValueError, true),
            extended.clone(),
            fields_of(ExcKind::OSError, false),
            fields_of(ExcKind::FileNotFoundError, true),
        ] {
            for i in 1..=7 {
                assert!(
                    std::ptr::addr_eq(Arc::as_ptr(&base[i]), Arc::as_ptr(&derived[i])),
                    "{} and {} are two descrs for one field",
                    base[i].field_name(),
                    derived[i].field_name(),
                );
                assert_eq!(derived[i].index_in_parent(), i);
                let parent = derived[i].get_parent_descr().expect("parent SizeDescr");
                assert!(std::ptr::addr_eq(
                    Arc::as_ptr(parent),
                    Arc::as_ptr(&base_size)
                ));
            }
        }
        assert_eq!(base[2].offset(), EXC_ARGS_W_OFFSET);
        // `W_ExceptionExtendedUser.base` is `W_ExceptionExtended`: its own
        // fields are that struct's descrs too.
        let extended_user = fields_of(ExcKind::FileNotFoundError, true);
        assert_eq!(extended[8].offset(), EXC_W_OBJECT_OFFSET);
        for i in 8..extended.len() - 1 {
            assert!(std::ptr::addr_eq(
                Arc::as_ptr(&extended[i]),
                Arc::as_ptr(&extended_user[i])
            ));
        }
        assert_eq!(
            w_exception_descrs_for(ExcKind::UnicodeEncodeError, false)
                .3
                .index(),
            base[2].index(),
        );
    }

    #[test]
    fn g9s4_slim_exception_user_shipped_parent_owned_args_w() {
        with_w_exception_group_for(ExcKind::ValueError, true, |user| {
            g9s4_assert_shipped_payload("interp_exceptions::W_BaseExceptionUser", user);
            g9s4_assert_parent_owned_row(
                "interp_exceptions::W_BaseException",
                "interp_exceptions::W_BaseExceptionUser",
                user,
                "args_w",
            );
        });
    }

    #[test]
    fn g9s4_extended_exception_shipped_parent_owned_args_w() {
        with_w_exception_group_for(ExcKind::OSError, false, |ext| {
            g9s4_assert_shipped_payload("interp_exceptions::W_ExceptionExtended", ext);
            g9s4_assert_parent_owned_row(
                "interp_exceptions::W_BaseException",
                "interp_exceptions::W_ExceptionExtended",
                ext,
                "args_w",
            );
        });
    }

    #[test]
    fn g9s4_extended_exception_user_shipped_parent_owned_args_w() {
        with_w_exception_group_for(ExcKind::FileNotFoundError, true, |user| {
            g9s4_assert_shipped_payload("interp_exceptions::W_ExceptionExtendedUser", user);
            g9s4_assert_parent_owned_row(
                "interp_exceptions::W_ExceptionExtended",
                "interp_exceptions::W_ExceptionExtendedUser",
                user,
                "w_object",
            );
        });
    }

    #[test]
    fn test_field_descr_indices_are_stable_and_distinct() {
        let _test_gil = crate::TestGilGuard::acquire();
        let a = make_field_descr(8, 8, Type::Int, false);
        let b = make_field_descr(8, 8, Type::Int, false);
        let c = make_field_descr(16, 8, Type::Int, false);

        // Anonymous factories mint a unique STRUCT per call, so two
        // identical layouts intern distinct HeapCache ids.
        assert_ne!(a.index(), b.index());
        assert_ne!(a.index(), c.index());
        assert_ne!(b.index(), c.index());
        assert!(
            (FIELD_DESCR_TAG..ARRAY_DESCR_TAG).contains(&a.index())
                && (FIELD_DESCR_TAG..ARRAY_DESCR_TAG).contains(&b.index())
                && (FIELD_DESCR_TAG..ARRAY_DESCR_TAG).contains(&c.index())
        );
    }

    #[test]
    fn named_fields_with_shared_layout_intern_distinct_heapcache_indices() {
        let _test_gil = crate::TestGilGuard::acquire();
        let w_f_trace = frame_debug_data_w_f_trace_descr();
        let locals = pyframe_locals_cells_stack_descr();
        let args_w = w_exception_descrs_for(ExcKind::BaseException, false).3;
        assert_ne!(w_f_trace.index(), locals.index());
        assert_ne!(w_f_trace.index(), args_w.index());
        assert_ne!(locals.index(), args_w.index());
        let can_change = function_can_change_code_descr();
        let imag = complex_imag_descr();
        assert_ne!(can_change.index(), imag.index());
    }

    #[test]
    fn ec_accounted_activation_is_a_gc_pointer_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let field = ec_accounted_activation_descr();
        let fd = field
            .as_field_descr()
            .expect("accounted_activation FieldDescr");
        assert_eq!(fd.field_type(), Type::Ref);
        assert!(fd.is_pointer_field());
        assert_eq!(
            fd.offset(),
            pyre_interpreter::EC_ACCOUNTED_ACTIVATION_OFFSET
        );
        assert!(std::sync::Arc::ptr_eq(
            &field,
            &field_descr_from_group_named(&*EC_DESCR_GROUP, "accounted_activation")
        ));
    }

    #[test]
    fn ec_w_tracefunc_quasi_is_the_group_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        let field = ec_w_tracefunc_descr();
        assert!(std::sync::Arc::ptr_eq(
            &field,
            &field_descr_from_group_named(&*EC_DESCR_GROUP, "w_tracefunc")
        ));
        let mutate = mutate_descr_for_quasi_field(&field)
            .expect("ExecutionContext.w_tracefunc has mutate_w_tracefunc");
        assert!(std::sync::Arc::ptr_eq(
            &mutate,
            &ec_mutate_w_tracefunc_descr()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate,
            &field_descr_from_group_named(&*EC_DESCR_GROUP, "mutate_w_tracefunc")
        ));
        assert!(function_mutate_descr_for_field(&field).is_none());
        assert!(function_mutate_descr_for_field(&function_code_descr()).is_some());
        assert!(field.is_quasi_immutable());
        assert!(!mutate.is_quasi_immutable());
    }

    #[test]
    fn ec_profilefunc_quasi_is_the_group_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        let field = ec_profilefunc_descr();
        assert!(std::sync::Arc::ptr_eq(
            &field,
            &field_descr_from_group_named(&*EC_DESCR_GROUP, "profilefunc")
        ));
        let mutate = mutate_descr_for_quasi_field(&field)
            .expect("ExecutionContext.profilefunc has mutate_profilefunc");
        assert!(std::sync::Arc::ptr_eq(
            &mutate,
            &ec_mutate_profilefunc_descr()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate,
            &field_descr_from_group_named(&*EC_DESCR_GROUP, "mutate_profilefunc")
        ));
        assert!(function_mutate_descr_for_field(&field).is_none());
        assert!(field.is_quasi_immutable());
        assert!(!mutate.is_quasi_immutable());
    }

    #[test]
    fn function_mutate_descr_for_field_is_the_group_mutate_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cases: &[(DescrRef, &str)] = &[
            (function_code_descr(), "mutate_code"),
            (function_w_globals_descr(), "mutate_w_func_globals_obj"),
            (function_closure_descr(), "mutate_closure"),
            (function_defs_w_descr(), "mutate_defs_w"),
            (function_name_descr(), "mutate_name"),
            (function_w_qualname_descr(), "mutate_w_qualname"),
            (function_w_objclass_descr(), "mutate_w_objclass"),
            (function_w_text_signature_descr(), "mutate_w_text_signature"),
            (function_w_kw_defs_descr(), "mutate_w_kw_defs"),
        ];
        for (field, mutate_key) in cases {
            let mutate = function_mutate_descr_for_field(field)
                .unwrap_or_else(|| panic!("Function ? field {mutate_key}"));
            let expected = field_descr_from_group_named(&*FUNCTION_DESCR_GROUP, mutate_key);
            assert!(
                std::sync::Arc::ptr_eq(&mutate, &expected),
                "{mutate_key} must be the FUNCTION_DESCR_GROUP row"
            );
        }
        assert!(function_mutate_descr_for_field(&module_dict_version_descr()).is_none());
        assert!(function_mutate_descr_for_field(&function_w_name_descr()).is_none());
        assert!(function_mutate_descr_for_field(&type_version_tag_descr()).is_none());
    }

    #[test]
    fn type_mutate_descr_for_field_is_the_group_mutate_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        let version = type_version_tag_descr();
        let name = type_name_obj_descr();
        let mro = field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mro_w");
        let mutate_version = type_mutate_descr_for_field(&version)
            .expect("W_TypeObject.version_tag has mutate_version_tag");
        let mutate_name =
            type_mutate_descr_for_field(&name).expect("W_TypeObject.w_name has mutate_w_name");
        let mutate_mro =
            type_mutate_descr_for_field(&mro).expect("W_TypeObject.mro_w has mutate_mro_w");
        assert!(std::sync::Arc::ptr_eq(
            &mutate_version,
            &type_mutate_version_tag_descr()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_name,
            &type_mutate_w_name_descr()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_mro,
            &type_mutate_mro_w_descr()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_version,
            &field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mutate_version_tag")
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_name,
            &field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mutate_w_name")
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_mro,
            &field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mutate_mro_w")
        ));
        assert!(type_mutate_descr_for_field(&function_code_descr()).is_none());
        assert!(type_mutate_descr_for_field(&module_dict_version_descr()).is_none());
        assert!(type_mutate_descr_for_field(&type_mutate_version_tag_descr()).is_none());

        let version_field = version.as_field_descr().expect("version_tag is a field");
        let mutate_field = mutate_version
            .as_field_descr()
            .expect("mutate_version_tag is a field");
        let version_parent = version_field
            .get_parent_descr()
            .expect("version_tag parent SizeDescr");
        let mutate_parent = mutate_field
            .get_parent_descr()
            .expect("mutate_version_tag parent SizeDescr");
        assert!(std::sync::Arc::ptr_eq(version_parent, mutate_parent));
        assert!(version.is_quasi_immutable());
        assert!(name.is_quasi_immutable());
        assert!(mro.is_quasi_immutable());
        assert!(!mutate_version.is_quasi_immutable());
        assert_eq!(
            version_field.offset(),
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, version_tag),
        );
        assert_eq!(version_field.field_size(), 8);
        assert_eq!(version_field.field_type(), Type::Int);
        let name_field = name.as_field_descr().expect("w_name is a field");
        assert_eq!(
            name_field.offset(),
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, w_name),
        );
        assert_eq!(name_field.field_size(), WORD);
        assert_eq!(name_field.field_type(), Type::Ref);
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&version).expect("parent lookup of mutate_version_tag"),
            &mutate_version
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&name).expect("parent lookup of mutate_w_name"),
            &mutate_name
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&mro).expect("parent lookup of mutate_mro_w"),
            &mutate_mro
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&function_code_descr())
                .expect("Function.code parent lookup"),
            &function_mutate_descr_for_field(&function_code_descr()).unwrap()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&module_dict_version_descr())
                .expect("ModuleDictStrategy.version parent lookup"),
            &module_dict_mutate_version_descr()
        ));
    }

    #[test]
    fn w_type_version_tag_canonical_descr_uses_acquire_and_release() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (name, acquire) in [("load", true), ("store", false)] {
            let version = field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "version_tag");
            let mutate =
                field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mutate_version_tag");
            let version = version.as_field_descr().expect("version_tag is a field");
            let mutate = mutate
                .as_field_descr()
                .expect("mutate_version_tag is a field");
            let (version_flag, mutate_flag) = if acquire {
                (version.load_is_acquire(), mutate.load_is_acquire())
            } else {
                (version.store_is_release(), mutate.store_is_release())
            };
            assert!(version_flag, "{name}: version_tag");
            assert!(!mutate_flag, "{name}: mutate_version_tag");
        }
    }

    #[test]
    fn type_object_custom_trace_gc_edges_are_pointer_fielddescrs() {
        let _test_gil = crate::TestGilGuard::acquire();
        LazyLock::force(&W_TYPE_OBJECT_DESCR_GROUP);
        let size = W_TYPE_OBJECT_DESCR_GROUP
            .size_descr
            .as_size_descr()
            .expect("W_TypeObject SizeDescr");
        let gc_keys: Vec<&str> = size
            .gc_fielddescrs()
            .iter()
            .map(|fd| fd.field_key())
            .collect();
        for name in [
            "mro_w",
            "bases",
            "dict",
            "lifeline",
            "w_qualname",
            "w_doc",
            "name",
            "qualname",
            "w_class",
            "w_name",
            "mutate_mro_w",
        ] {
            assert!(
                gc_keys.iter().any(|key| *key == name),
                "{name} must be a gc_fielddescrs Type::Ref row so SETFIELD_GC \
                 emits COND_CALL_GC_WB and clear_gc_fields zeros the slot"
            );
        }
        let mro = field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mro_w");
        let mro_field = mro.as_field_descr().expect("mro_w is a field");
        assert_eq!(
            mro_field.offset(),
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, mro_w),
        );
        assert_eq!(mro_field.field_size(), WORD);
        assert_eq!(mro_field.field_type(), Type::Ref);
        assert!(mro.is_quasi_immutable());
        let mutate_mro =
            type_mutate_descr_for_field(&mro).expect("W_TypeObject.mro_w has mutate_mro_w");
        assert!(std::sync::Arc::ptr_eq(
            &mutate_mro,
            &field_descr_from_group_named(&*W_TYPE_OBJECT_DESCR_GROUP, "mutate_mro_w")
        ));
        assert!(
            size.extra_clear_field_offsets()
                .contains(&core::mem::offset_of!(
                    pyre_object::typeobject::W_TypeObject,
                    weak_subclasses
                ))
        );
        assert!(
            size.extra_clear_field_offsets()
                .contains(&core::mem::offset_of!(
                    pyre_object::typeobject::W_TypeObject,
                    terminator
                ))
        );
    }

    /// `descr.py get_field_descr(gccache, PyObject, "w_class")` is one Arc;
    /// `heaptracker.py all_fielddescrs` yields that parent leaf for every
    /// subclass, and `rewrite.py handle_malloc_operation` /
    /// `gen_initialize_vtable` recognise it via `class_word_field()`.
    #[test]
    fn type_object_w_class_row_is_the_shared_class_word_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        LazyLock::force(&W_TYPE_OBJECT_DESCR_GROUP);
        let size = W_TYPE_OBJECT_DESCR_GROUP
            .size_descr
            .as_size_descr()
            .expect("W_TypeObject SizeDescr");
        let w_class = size
            .gc_fielddescrs()
            .iter()
            .find(|fd| fd.field_key() == "w_class")
            .expect("W_TypeObject group lists w_class");
        assert!(
            w_class.is_w_class(),
            "W_TypeObject.w_class must declare the class word"
        );
        let class_word = size
            .class_word_field()
            .expect("W_TypeObject SizeDescr has a class word");
        assert!(
            std::sync::Arc::ptr_eq(class_word, w_class),
            "class_word_field() must answer this row"
        );
        let shared = w_class_descr();
        assert_eq!(
            w_class.index(),
            shared.index(),
            "W_TypeObject.w_class must be the shared PyObject.w_class leaf"
        );
    }

    /// `heaptracker.py get_fielddescr_index_in` / `all_fielddescrs`: a
    /// runtime FieldDescr's `index_in_parent` is the field's position in
    /// the owning STRUCT, inlined parent structs flattened first. A
    /// hand-written group that lists only the `?` field numbers that
    /// field 0 and aliases it with `class` at the same slot.
    #[test]
    fn runtime_field_positions_match_the_translated_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        force_all_declared_groups();
        use majit_jitcode::jitcode::BhDescr;

        let mut mismatches: Vec<String> = Vec::new();
        let mut checked = 0usize;
        for bh in crate::jitcode_runtime::all_descrs() {
            let BhDescr::Field {
                owner,
                name,
                index_in_parent: Some(translated),
                ..
            } = bh
            else {
                continue;
            };
            if owner.is_empty() {
                continue;
            }
            let leaf = name.rsplit('.').next().unwrap_or(name.as_str());
            let label = format!("{owner}.{leaf}");
            checked += 1;
            let runtime = make_descr_from_bh(bh);
            let Some(field) = runtime.as_field_descr() else {
                continue;
            };
            let runtime_iip = field.index_in_parent();
            if runtime_iip == *translated {
                continue;
            }
            let line = format!("{label}: runtime {runtime_iip}, translated {translated}");
            if mismatches.iter().any(|seen| seen == &line) {
                continue;
            }
            mismatches.push(line);
        }
        assert!(
            checked > 0,
            "all_descrs() had no Field entries with owner and index_in_parent"
        );
        assert!(
            mismatches.is_empty(),
            "runtime index_in_parent disagrees with the translator:\n{}",
            mismatches.join("\n")
        );
    }

    /// `heaptracker.py all_fielddescrs`: a declared group's SizeDescr lists
    /// the whole STRUCT, each row's `index_in_parent` equal to its position.
    #[test]
    fn declared_groups_list_the_whole_struct() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut diffs: Vec<String> = Vec::new();
        let mut seen: Vec<u64> = Vec::new();
        for (def_path, force) in DECLARED_GROUPS {
            let key = majit_ir::descr::path_hash(def_path);
            let Some(packed) = crate::jitcode_runtime::packed_parent_layout_for(key) else {
                continue;
            };
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            force();
            let gc = majit_ir::descr::gc_cache().lock();
            let Some(size) = gc
                ._cache_size
                .get(&majit_ir::descr::LLType::Struct(key))
                .or_else(|| {
                    gc._cache_size.get(&majit_ir::descr::LLType::Struct(
                        majit_ir::descr::path_hash_for_gc_kind(def_path, true),
                    ))
                })
                .or_else(|| {
                    gc._cache_size.get(&majit_ir::descr::LLType::Struct(
                        majit_ir::descr::path_hash_for_gc_kind(def_path, false),
                    ))
                })
                .and_then(|descr| descr.as_size_descr())
            else {
                diffs.push(format!("{def_path}: no SizeDescr after force"));
                continue;
            };
            let listed = size.all_fielddescrs();
            // `AuditHolder` leaves out only its trailing `hooks_w`, a two-word
            // boxed slice, so the rows it does list keep their positions.
            let omits_trailing_slice = def_path.ends_with("AuditHolder")
                && listed.len() + 1 == packed.all_fielddescrs.len();
            if listed.len() != packed.all_fielddescrs.len() && !omits_trailing_slice {
                diffs.push(format!(
                    "{def_path}: len runtime {} packed {}",
                    listed.len(),
                    packed.all_fielddescrs.len()
                ));
            }
            let n = listed.len().min(packed.all_fielddescrs.len());
            for i in 0..n {
                let runtime = &listed[i];
                let translated = &packed.all_fielddescrs[i];
                if runtime.offset() != translated.offset {
                    diffs.push(format!(
                        "{def_path}[{i}] {}: offset runtime {} packed {}",
                        runtime.field_key(),
                        runtime.offset(),
                        translated.offset
                    ));
                }
                if runtime.index_in_parent() != translated.index_in_parent {
                    diffs.push(format!(
                        "{def_path}[{i}] {}: index_in_parent runtime {} packed {}",
                        runtime.field_key(),
                        runtime.index_in_parent(),
                        translated.index_in_parent
                    ));
                }
            }
        }
        assert!(
            diffs.is_empty(),
            "declared SizeDescr disagrees with the packed STRUCT:\n{}",
            diffs.join("\n")
        );
    }

    #[test]
    fn mapdict_mutate_descr_for_field_is_the_group_mutate_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::mapdict::{
            CachedAttributeHolder, PLAIN_ATTRIBUTE_CLASS, PlainAttribute, TERMINATOR_CLASS,
            Terminator, UnboxedPlainAttribute,
        };
        let cases: &[(
            DescrRef,
            DescrRef,
            &str,
            usize,
            usize,
            Type,
            &'static majit_ir::descr::SimpleDescrGroup,
            usize,
        )] = &[
            (
                terminator_allow_unboxing_descr(),
                terminator_mutate_allow_unboxing_descr(),
                "allow_unboxing",
                core::mem::offset_of!(Terminator, allow_unboxing),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                &*TERMINATOR_DESCR_GROUP,
                &TERMINATOR_CLASS as *const _ as usize,
            ),
            (
                plain_attribute_ever_mutated_descr(),
                plain_attribute_mutate_ever_mutated_descr(),
                "ever_mutated",
                core::mem::offset_of!(PlainAttribute, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                &*PLAIN_ATTRIBUTE_DESCR_GROUP,
                &PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
            ),
            (
                unboxed_plain_attribute_ever_mutated_descr(),
                unboxed_plain_attribute_mutate_ever_mutated_descr(),
                "ever_mutated",
                core::mem::offset_of!(UnboxedPlainAttribute, base)
                    + core::mem::offset_of!(PlainAttribute, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                &*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP,
                &PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
            ),
            (
                holder_attr_descr(),
                holder_mutate_attr_descr(),
                "attr",
                core::mem::offset_of!(CachedAttributeHolder, attr),
                core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::MapRef>>(),
                Type::Ref,
                &*HOLDER_DESCR_GROUP,
                0,
            ),
            (
                holder_typ_descr(),
                holder_mutate_typ_descr(),
                "typ",
                core::mem::offset_of!(CachedAttributeHolder, typ),
                core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::UnboxType>>(),
                Type::Ref,
                &*HOLDER_DESCR_GROUP,
                0,
            ),
        ];
        for (field, expected_mutate, key, offset, field_size, field_type, group, vtable) in cases {
            let mutate = mutate_descr_for_quasi_field(field)
                .unwrap_or_else(|| panic!("mapdict ? field {key} has mutate_{key}"));
            assert!(
                std::sync::Arc::ptr_eq(&mutate, expected_mutate),
                "mutate_{key} accessor must be the group row"
            );
            assert!(
                std::sync::Arc::ptr_eq(
                    &mutate,
                    &field_descr_from_group_named(*group, &format!("mutate_{key}"))
                ),
                "mutate_{key} must be the group row"
            );
            let field_fd = field.as_field_descr().expect("watched field");
            let mutate_fd = mutate.as_field_descr().expect("mutate field");
            let field_parent = field_fd.get_parent_descr().expect("watched parent");
            let mutate_parent = mutate_fd.get_parent_descr().expect("mutate parent");
            assert!(std::sync::Arc::ptr_eq(field_parent, mutate_parent));
            let sd = field_parent.as_size_descr().expect("parent SizeDescr");
            assert!(sd.is_gc_managed());
            assert_eq!(sd.headerless(), sd.type_id() == 0);
            assert_eq!(sd.type_id(), 0);
            assert_eq!(sd.vtable(), *vtable);
            assert!(field.is_quasi_immutable());
            assert!(!mutate.is_quasi_immutable());
            assert_eq!(field_fd.offset(), *offset);
            assert_eq!(field_fd.field_size(), *field_size);
            assert_eq!(field_fd.field_type(), *field_type);
            assert_eq!(field_fd.field_key(), *key);
            // `heaptracker.py get_fielddescr_index_in` counts from the start
            // of the object, so a row's index is its place in the whole
            // STRUCT, not in the declared subset.
            let whole = crate::jitcode_runtime::packed_parent_layout_for(sd.cache_key())
                .expect("shipped STRUCT record");
            let listed = sd.all_fielddescrs();
            assert_eq!(listed.len(), whole.all_fielddescrs.len(), "{key}");
            for descr in &group.field_descrs {
                let slot = descr.index_in_parent();
                assert_eq!(
                    whole.all_fielddescrs[slot].offset,
                    descr.offset(),
                    "{}",
                    descr.field_key()
                );
                assert_eq!(listed[slot].offset(), descr.offset());
            }
        }
        assert!(std::sync::Arc::ptr_eq(
            &unboxed_plain_attribute_ever_mutated_descr(),
            &plain_attribute_ever_mutated_descr(),
        ));
        // `AbstractAttribute` is the inlined prefix of a map node: its rows
        // keep their index under every node, and no node field shares one.
        // A node read through it has a class inside the subclass bounds.
        let prefix = crate::jitcode_runtime::packed_parent_layout_for(majit_ir::descr::path_hash(
            "mapdict::AbstractAttribute",
        ))
        .expect("AbstractAttribute STRUCT record");
        assert!(prefix.is_gc_managed && !prefix.headerless);
        let prefix = prefix.all_fielddescrs.len();
        for descr in [
            terminator_allow_unboxing_descr(),
            plain_attribute_ever_mutated_descr(),
            unboxed_plain_attribute_ever_mutated_descr(),
        ] {
            let slot = descr.as_field_descr().unwrap().index_in_parent();
            assert!(slot >= prefix, "slot {slot} aliases an inherited field");
        }
        for descr in &ABSTRACT_ATTRIBUTE_DESCR_GROUP.field_descrs {
            let sd = descr.get_parent_descr().expect("parent");
            let sd = sd.as_size_descr().expect("parent SizeDescr");
            assert!(sd.is_gc_managed());
            assert_eq!(sd.headerless(), sd.type_id() == 0);
            assert_eq!(
                sd.vtable(),
                &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize
            );
            assert!(descr.is_immutable() && !descr.is_quasi_immutable());
        }
        assert!(mapdict_group_for_owner("mapdict::AbstractAttribute").is_some());
        assert!(mapdict_group_for_owner("Terminator").is_none());
        assert!(mapdict_group_for_owner("ullbc::Terminator").is_none());
        assert!(mapdict_group_for_owner("mapdict::Terminator").is_some());
        assert!(mapdict_group_for_owner("pyre_object::mapdict::Terminator").is_some());
        assert!(mapdict_group_for_owner("mapdict::UnboxedPlainAttribute").is_some());
        assert!(mapdict_group_for_owner("pyre_object::mapdict::UnboxedPlainAttribute").is_some());
    }

    #[test]
    fn mapdict_abstract_attribute_descrs_accept_every_map_node() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::mapdict::{
            AbstractAttribute, PlainAttribute, Terminator, UnboxedPlainAttribute,
        };
        let terminator =
            field_descr_from_group_named(&*ABSTRACT_ATTRIBUTE_DESCR_GROUP, "terminator");
        let terminator_fd = terminator.as_field_descr().expect("terminator FieldDescr");
        let terminator_parent = terminator_fd.get_parent_descr().expect("terminator parent");
        let sd = terminator_parent
            .as_size_descr()
            .expect("AbstractAttribute SizeDescr");
        assert!(sd.is_gc_managed());
        assert_eq!(sd.headerless(), sd.type_id() == 0);
        assert_eq!(sd.type_id(), 0);
        assert_eq!(
            sd.vtable(),
            &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize
        );
        let terminator_sd = terminator_parent
            .as_size_descr()
            .expect("terminator SizeDescr");
        assert!(terminator_sd.is_gc_managed());
        assert_eq!(terminator_sd.headerless(), terminator_sd.type_id() == 0);
        assert_eq!(terminator_sd.type_id(), 0);
        assert_eq!(
            terminator_sd.vtable(),
            &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize
        );
        assert!(terminator_fd.is_immutable());
        assert!(!terminator.is_quasi_immutable());
        assert!(std::ptr::eq(
            mapdict_group_for_owner("mapdict::AbstractAttribute").expect("owner"),
            &*ABSTRACT_ATTRIBUTE_DESCR_GROUP,
        ));
        assert!(std::ptr::eq(
            mapdict_group_for_struct_id(majit_ir::descr::path_hash("mapdict::AbstractAttribute"))
                .expect("struct_id"),
            &*ABSTRACT_ATTRIBUTE_DESCR_GROUP,
        ));
        assert!(mapdict_group_for_owner("AbstractAttribute").is_none());
        let terminator_off = core::mem::offset_of!(AbstractAttribute, terminator);
        assert_eq!(
            terminator_fd.offset(),
            core::mem::offset_of!(Terminator, base) + terminator_off
        );
        assert_eq!(
            terminator_fd.offset(),
            core::mem::offset_of!(PlainAttribute, base) + terminator_off
        );
        assert_eq!(
            terminator_fd.offset(),
            core::mem::offset_of!(UnboxedPlainAttribute, base)
                + core::mem::offset_of!(PlainAttribute, base)
                + terminator_off
        );
        let whole = crate::jitcode_runtime::packed_parent_layout_for(sd.cache_key())
            .expect("shipped STRUCT record");
        let listed = sd.all_fielddescrs();
        for descr in &ABSTRACT_ATTRIBUTE_DESCR_GROUP.field_descrs {
            let slot = descr.index_in_parent();
            assert_eq!(
                whole.all_fielddescrs[slot].offset,
                descr.offset(),
                "{}",
                descr.field_key()
            );
            assert_eq!(listed[slot].offset(), descr.offset());
        }
        assert!(listed.iter().all(|row| row.offset() != 0));
        assert_eq!(core::mem::offset_of!(AbstractAttribute, super_), 0);
        for group in [
            &*ABSTRACT_ATTRIBUTE_DESCR_GROUP,
            &*TERMINATOR_DESCR_GROUP,
            &*PLAIN_ATTRIBUTE_DESCR_GROUP,
            &*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP,
        ] {
            assert!(
                group
                    .size_descr
                    .all_fielddescrs()
                    .iter()
                    .all(|row| row.offset() != 0)
            );
        }
    }

    #[test]
    fn map_node_groups_list_the_field_descrs_of_their_parent() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::mapdict::PlainAttribute;
        let abstract_terminator = ABSTRACT_ATTRIBUTE_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == "terminator")
            .expect("AbstractAttribute.terminator");
        let abstract_ptr = std::sync::Arc::as_ptr(abstract_terminator) as *const ();
        for group in [
            &*TERMINATOR_DESCR_GROUP,
            &*PLAIN_ATTRIBUTE_DESCR_GROUP,
            &*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP,
        ] {
            let listed_terminator = group
                .size_descr
                .all_fielddescrs()
                .iter()
                .find(|descr| descr.field_key() == "terminator")
                .expect("inlined terminator");
            assert_eq!(
                std::sync::Arc::as_ptr(listed_terminator) as *const (),
                abstract_ptr
            );
        }
        let back_off = core::mem::offset_of!(PlainAttribute, back);
        let plain_back = PLAIN_ATTRIBUTE_DESCR_GROUP
            .size_descr
            .all_fielddescrs()
            .iter()
            .find(|descr| descr.offset() == back_off)
            .expect("PlainAttribute.back");
        let unboxed_back = UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP
            .size_descr
            .all_fielddescrs()
            .iter()
            .find(|descr| descr.offset() == back_off)
            .expect("UnboxedPlainAttribute.back");
        assert_eq!(
            std::sync::Arc::as_ptr(plain_back) as *const (),
            std::sync::Arc::as_ptr(unboxed_back) as *const ()
        );
    }

    #[test]
    fn mapdict_mutate_descr_offset_lands_on_quasiimmut_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::mapdict::{
            AbstractAttribute, CachedAttributeHolder, PlainAttribute, Terminator,
            UnboxedPlainAttribute,
        };
        use std::cell::Cell;
        use std::sync::atomic::AtomicPtr;

        let term = Terminator {
            base: AbstractAttribute {
                super_: pyre_object::InstanceHeader {
                    typeptr: &pyre_object::mapdict::TERMINATOR_CLASS,
                },
                terminator: std::ptr::null(),
                cache_attrs: AtomicPtr::new(std::ptr::null_mut()),
            },
            w_cls: pyre_object::PY_NULL,
            allow_unboxing: Cell::new(true),
            mutate_allow_unboxing: pyre_object::quasiimmut::null_mutate_word(),
            mutate_allow_unboxing_lock: pyre_object::quasiimmut::null_mutate_lock(),
        };
        let mutate = terminator_mutate_allow_unboxing_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let via = (&term as *const Terminator as *const u8).wrapping_add(off);
        let direct = std::ptr::addr_of!(term.mutate_allow_unboxing) as *const u8;
        assert_eq!(via, direct);

        let plain = PlainAttribute {
            base: AbstractAttribute {
                super_: pyre_object::InstanceHeader {
                    typeptr: &pyre_object::mapdict::PLAIN_ATTRIBUTE_CLASS,
                },
                terminator: std::ptr::null(),
                cache_attrs: AtomicPtr::new(std::ptr::null_mut()),
            },
            name: pyre_object::unicodeobject::prebuilt_str_storage("x"),
            attrkind: 0,
            storageindex: 0,
            num_attributes: 1,
            back: std::ptr::null(),
            ever_mutated: Cell::new(false),
            mutate_ever_mutated: pyre_object::quasiimmut::null_mutate_word(),
            mutate_ever_mutated_lock: pyre_object::quasiimmut::null_mutate_lock(),
            order: 0,
        };
        let mutate = plain_attribute_mutate_ever_mutated_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let via = (&plain as *const PlainAttribute as *const u8).wrapping_add(off);
        let direct = std::ptr::addr_of!(plain.mutate_ever_mutated) as *const u8;
        assert_eq!(via, direct);

        let unboxed = UnboxedPlainAttribute {
            base: PlainAttribute {
                base: AbstractAttribute {
                    super_: pyre_object::InstanceHeader {
                        typeptr: &pyre_object::mapdict::UNBOXED_PLAIN_ATTRIBUTE_CLASS,
                    },
                    terminator: std::ptr::null(),
                    cache_attrs: AtomicPtr::new(std::ptr::null_mut()),
                },
                name: pyre_object::unicodeobject::prebuilt_str_storage("x"),
                attrkind: 0,
                storageindex: 0,
                num_attributes: 1,
                back: std::ptr::null(),
                ever_mutated: Cell::new(false),
                mutate_ever_mutated: pyre_object::quasiimmut::null_mutate_word(),
                mutate_ever_mutated_lock: pyre_object::quasiimmut::null_mutate_lock(),
                order: 0,
            },
            typ: &pyre_object::pyobject::INT_TYPE as *const _,
            listindex: 0,
            firstunwrapped: true,
        };
        let mutate = unboxed_plain_attribute_mutate_ever_mutated_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let via = (&unboxed as *const UnboxedPlainAttribute as *const u8).wrapping_add(off);
        let direct = std::ptr::addr_of!(unboxed.base.mutate_ever_mutated) as *const u8;
        assert_eq!(via, direct);

        let holder = CachedAttributeHolder {
            order: 0,
            attr: Cell::new(std::ptr::null()),
            mutate_attr: pyre_object::quasiimmut::null_mutate_word(),
            mutate_attr_lock: pyre_object::quasiimmut::null_mutate_lock(),
            typ: Cell::new(std::ptr::null()),
            mutate_typ: pyre_object::quasiimmut::null_mutate_word(),
            mutate_typ_lock: pyre_object::quasiimmut::null_mutate_lock(),
        };
        let mutate_attr = holder_mutate_attr_descr();
        let off = mutate_attr.as_field_descr().expect("mutate descr").offset();
        let via = (&holder as *const CachedAttributeHolder as *const u8).wrapping_add(off);
        assert_eq!(via, &holder.mutate_attr as *const _ as *const u8);
        let mutate_typ = holder_mutate_typ_descr();
        let off = mutate_typ.as_field_descr().expect("mutate descr").offset();
        let via = (&holder as *const CachedAttributeHolder as *const u8).wrapping_add(off);
        assert_eq!(via, &holder.mutate_typ as *const _ as *const u8);
    }

    #[test]
    fn d24_mutate_descr_for_field_is_the_group_mutate_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_object::nestedscope::CellFamily;
        let cases: &[(
            DescrRef,
            DescrRef,
            &str,
            usize,
            usize,
            Type,
            &'static majit_ir::descr::SimpleDescrGroup,
            bool,
        )] = &[
            (
                cell_family_ever_mutated_descr(),
                cell_family_mutate_ever_mutated_descr(),
                "ever_mutated",
                core::mem::offset_of!(CellFamily, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                &*CELL_FAMILY_DESCR_GROUP,
                true,
            ),
            (
                audit_holder_hooks_descr(),
                audit_holder_mutate_hooks_armed_descr(),
                "hooks_armed",
                core::mem::offset_of!(pyre_interpreter::module::sys::vm::AuditHolder, hooks_armed),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                &*AUDIT_HOLDER_DESCR_GROUP,
                true,
            ),
            (
                property_fget_descr(),
                property_mutate_fget_descr(),
                "fget",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fget),
                WORD,
                Type::Ref,
                &*W_PROPERTY_DESCR_GROUP,
                false,
            ),
            (
                property_fset_descr(),
                property_mutate_fset_descr(),
                "fset",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fset),
                WORD,
                Type::Ref,
                &*W_PROPERTY_DESCR_GROUP,
                false,
            ),
            (
                property_fdel_descr(),
                property_mutate_fdel_descr(),
                "fdel",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fdel),
                WORD,
                Type::Ref,
                &*W_PROPERTY_DESCR_GROUP,
                false,
            ),
            (
                gil_ready_descr(),
                gil_ready_mutate_descr(),
                "gil_ready",
                core::mem::offset_of!(pyre_object::gil_ready::GilReadyState, gil_ready),
                8,
                Type::Int,
                &*GIL_READY_DESCR_GROUP,
                true,
            ),
            (
                gil_disabled_descr(),
                gil_disabled_mutate_descr(),
                "gil_disabled",
                core::mem::offset_of!(pyre_object::gil_ready::GilReadyState, gil_disabled),
                8,
                Type::Int,
                &*GIL_READY_DESCR_GROUP,
                true,
            ),
        ];
        for (field, expected_mutate, key, offset, field_size, field_type, group, headerless) in
            cases
        {
            let mutate = mutate_descr_for_quasi_field(field)
                .unwrap_or_else(|| panic!("{key} has mutate_{key}"));
            assert!(
                std::sync::Arc::ptr_eq(&mutate, expected_mutate),
                "mutate_{key} accessor must be the group row"
            );
            assert!(std::sync::Arc::ptr_eq(
                &mutate,
                &field_descr_from_group_named(*group, &format!("mutate_{key}"))
            ));
            let field_fd = field.as_field_descr().expect("watched field");
            let mutate_fd = mutate.as_field_descr().expect("mutate field");
            let field_parent = field_fd.get_parent_descr().expect("watched parent");
            let mutate_parent = mutate_fd.get_parent_descr().expect("mutate parent");
            assert!(std::sync::Arc::ptr_eq(field_parent, mutate_parent));
            let sd = field_parent.as_size_descr().expect("parent SizeDescr");
            assert_eq!(sd.headerless(), *headerless);
            if std::ptr::eq(*group, &*CELL_FAMILY_DESCR_GROUP) {
                assert!(sd.is_gc_managed());
                assert_eq!(sd.headerless(), sd.type_id() == 0);
                assert_eq!(sd.vtable(), 0);
            }
            assert!(field.is_quasi_immutable());
            assert!(!mutate.is_quasi_immutable());
            assert_eq!(field_fd.offset(), *offset);
            assert_eq!(field_fd.field_size(), *field_size);
            assert_eq!(field_fd.field_type(), *field_type);
            assert_eq!(field_fd.field_key(), *key);
            // `make_declared_simple_group` keeps packed `index_in_parent`
            // when the shipped record agrees. `W_Property` packed listing
            // has the class word plus `w_doc`/`w_name`/`getter_doc` between
            // the accessors and the mutate pair, so the declared subset is
            // not `0..n`. Identity of the mutate row is the check above.
        }
        let sm = staticmethod_w_function_quasi_descr();
        let sm_mutate = mutate_descr_for_quasi_field(&sm)
            .expect("StaticMethod.w_function has mutate_w_function");
        assert!(std::sync::Arc::ptr_eq(
            &sm,
            &field_descr_from_group_named(&*W_STATICMETHOD_DESCR_GROUP, "w_function")
        ));
        assert!(std::sync::Arc::ptr_eq(
            &sm_mutate,
            &staticmethod_mutate_w_function_descr()
        ));
        let cm = classmethod_w_function_quasi_descr();
        let cm_mutate = mutate_descr_for_quasi_field(&cm)
            .expect("ClassMethod.w_function has mutate_w_function");
        assert!(std::sync::Arc::ptr_eq(
            &cm,
            &field_descr_from_group_named(&*W_CLASSMETHOD_DESCR_GROUP, "w_function")
        ));
        assert!(std::sync::Arc::ptr_eq(
            &cm_mutate,
            &classmethod_mutate_w_function_descr()
        ));
    }

    #[test]
    fn cell_family_mutate_descr_offset_lands_on_quasiimmut_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let family = pyre_object::nestedscope::CellFamily::new("x".to_string());
        let mutate = cell_family_mutate_ever_mutated_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let via =
            (&family as *const pyre_object::nestedscope::CellFamily as *const u8).wrapping_add(off);
        let direct = &family.mutate_ever_mutated as *const _ as *const u8;
        assert_eq!(via, direct);
    }

    #[test]
    fn audit_holder_mutate_descr_offset_lands_on_quasiimmut_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let holder = pyre_interpreter::module::sys::vm::AuditHolder::new();
        let mutate = audit_holder_mutate_hooks_armed_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let via = (&holder as *const pyre_interpreter::module::sys::vm::AuditHolder as *const u8)
            .wrapping_add(off);
        let direct = &holder.mutate_hooks_armed as *const _ as *const u8;
        assert_eq!(via, direct);
    }

    #[test]
    fn test_array_descr_indices_are_distinct_per_call() {
        let _test_gil = crate::TestGilGuard::acquire();
        // PyPy `descr.py:350-351 cache[ARRAY_OR_STRUCT]` keys on ARRAY
        // object identity; `make_array_descr` callers without an
        // identity carrier (`array_type_id = None`) each produce a
        // distinct ARRAY → distinct `descr_id`.  Singleton semantics
        // require routing through `make_array_descr_with_full_id` with
        // a stable identity string instead.
        let a = make_array_descr(0, 8, None, Type::Int, false);
        let b = make_array_descr(0, 8, None, Type::Int, false);
        let c = make_array_descr(0, 8, None, Type::Ref, false);

        assert_ne!(a.index(), b.index());
        assert_ne!(a.index(), c.index());
        assert_ne!(b.index(), c.index());
    }

    #[test]
    fn test_array_descr_with_full_id_singleton_per_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `descr.py get_array_descr` cache hit on
        // `LLType::Array(path_hash(atid))` returns the existing Arc
        // — `make_array_descr_with_full_id` with the same identity
        // string is a singleton.
        let a = crate::descr::make_array_descr_with_full_id(
            0,
            8,
            0,
            None,
            Type::Int,
            false,
            Some("pyre::test_singleton_id".to_string()),
            false,
            true,
        );
        let b = crate::descr::make_array_descr_with_full_id(
            0,
            8,
            0,
            None,
            Type::Int,
            false,
            Some("pyre::test_singleton_id".to_string()),
            false,
            true,
        );
        assert!(
            std::sync::Arc::ptr_eq(&a, &b),
            "same identity carrier must collapse to the same Arc"
        );
    }

    #[test]
    fn make_call_descr_from_bh_round_trips_most_general_effectinfo() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::EffectInfo;
        use majit_jitcode::jitcode::BhCallDescr;

        let bh = BhCallDescr::from_arg_classes("r".to_string(), 'r', EffectInfo::MOST_GENERAL);

        let descr = make_call_descr_from_bh(&bh);
        let call = descr
            .as_call_descr()
            .expect("make_call_descr_from_bh must produce a CallDescr-shaped descr");

        assert_eq!(call.arg_types(), &[Type::Ref]);
        assert_eq!(call.result_type(), Type::Ref);
        assert_eq!(call.result_size(), 8);
        assert!(!call.is_result_signed());
        assert_eq!(call.get_extra_info(), &EffectInfo::MOST_GENERAL);
        assert!(call.get_extra_info().check_can_raise(false));
    }

    #[test]
    fn make_call_descr_from_bh_round_trips_cannot_raise_effectinfo() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::{EffectInfo, ExtraEffect, OopSpecIndex};
        use majit_jitcode::jitcode::BhCallDescr;

        let extra_info = EffectInfo::const_new(ExtraEffect::CannotRaise, OopSpecIndex::None);
        let bh = BhCallDescr::from_arg_classes("ir".to_string(), 'v', extra_info.clone());

        let descr = make_call_descr_from_bh(&bh);
        let call = descr
            .as_call_descr()
            .expect("make_call_descr_from_bh must produce a CallDescr-shaped descr");

        assert_eq!(call.arg_types(), &[Type::Int, Type::Ref]);
        assert_eq!(call.result_type(), Type::Void);
        assert_eq!(call.result_size(), 0);
        assert_eq!(call.get_extra_info(), &extra_info);
        assert!(!call.get_extra_info().check_can_raise(false));
    }

    #[test]
    fn make_call_descr_from_bh_preserves_singlefloat_result_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::EffectInfo;
        use majit_jitcode::jitcode::{BhCallDescr, CallResultErasedKey};

        let bh = BhCallDescr::from_arg_classes("S".to_string(), 'S', EffectInfo::MOST_GENERAL);

        assert_eq!(bh.arg_classes, "S");
        assert_eq!(bh.result_type, 'S');
        assert_eq!(bh.result_size, 4);
        assert!(!bh.result_signed);
        assert_eq!(bh.result_erased, CallResultErasedKey::SingleFloat);

        let descr = make_call_descr_from_bh(&bh);
        let call = descr
            .as_call_descr()
            .expect("make_call_descr_from_bh must produce a CallDescr-shaped descr");

        assert_eq!(call.arg_types(), &[Type::Int]);
        assert_eq!(call.result_type(), Type::Int);
        // descr.py `get_result_type()` parity — the raw 'S' char
        // must survive the BhCallDescr -> CallDescr conversion, so
        // downstream consumers can distinguish singlefloat from a real
        // int result.  pyre's `result_class()` returns the raw char
        // (matches `descr.py get_result_type()`); the normalized
        // form per descr.py (collapsing 'S' → 'i') is not yet
        // exposed as a separate method but the underlying `result_type`
        // is already `Type::Int`, which is the normalized view.
        assert_eq!(call.result_class(), 'S');
        assert_eq!(call.result_size(), 4);
        assert!(!call.is_result_signed());
    }

    #[test]
    fn make_call_descr_from_bh_without_translated_effect_interns() {
        use majit_ir::EffectInfo;
        use majit_jitcode::jitcode::BhCallDescr;

        let bh = BhCallDescr::from_arg_classes("r".to_string(), 'r', EffectInfo::MOST_GENERAL);
        assert!(bh.translated_effect_info_id.is_none());
        let a = make_call_descr_from_bh(&bh);
        let b = make_call_descr_from_bh(&bh);
        assert!(
            std::sync::Arc::ptr_eq(&a, &b),
            "descr.py get_call_descr: two calldescrs with the same key are the same object"
        );
    }

    #[test]
    fn make_call_descr_from_bh_keeps_s_and_l_result_class_apart() {
        use majit_ir::EffectInfo;
        use majit_jitcode::jitcode::{BhCallDescr, CallResultErasedKey};

        let extra = EffectInfo::MOST_GENERAL;
        let word = std::mem::size_of::<usize>();
        let bh_s = BhCallDescr {
            arg_classes: "i".to_string(),
            result_type: 'S',
            result_signed: false,
            result_size: word,
            result_erased: CallResultErasedKey::Float,
            void_word_abi: false,
            extra_info: extra.clone(),
            translated_effect_info_id: None,
            fn_ptr_stub: 0,
            call_stub: std::sync::OnceLock::new(),
        };
        let bh_l = BhCallDescr {
            arg_classes: "i".to_string(),
            result_type: 'L',
            result_signed: false,
            result_size: word,
            result_erased: CallResultErasedKey::Float,
            void_word_abi: false,
            extra_info: extra,
            translated_effect_info_id: None,
            fn_ptr_stub: 0,
            call_stub: std::sync::OnceLock::new(),
        };
        let s = make_call_descr_from_bh(&bh_s);
        let l = make_call_descr_from_bh(&bh_l);
        assert_eq!(s.as_call_descr().unwrap().result_class(), 'S');
        assert_eq!(l.as_call_descr().unwrap().result_class(), 'L');
        assert!(
            !std::sync::Arc::ptr_eq(&s, &l),
            "func_key keeps result_class so 'S' and 'L' do not share a CallDescr"
        );
    }

    /// `descr.py get_call_descr` `RESULT_ERASED`: Address and Unsigned
    /// share an IR `Type::Int` unsigned word and stay two descrs.
    #[test]
    fn make_call_descr_from_bh_keeps_address_and_unsigned_result_erased_apart() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::EffectInfo;
        use majit_jitcode::jitcode::{BhCallDescr, CallResultErasedKey};

        let extra = EffectInfo::MOST_GENERAL;
        let word = std::mem::size_of::<usize>();
        let bh_u = BhCallDescr {
            arg_classes: "i".to_string(),
            result_type: 'i',
            result_signed: false,
            result_size: word,
            result_erased: CallResultErasedKey::Unsigned,
            void_word_abi: false,
            extra_info: extra.clone(),
            translated_effect_info_id: None,
            fn_ptr_stub: 0,
            call_stub: std::sync::OnceLock::new(),
        };
        let bh_a = BhCallDescr {
            arg_classes: "i".to_string(),
            result_type: 'i',
            result_signed: false,
            result_size: word,
            result_erased: CallResultErasedKey::Address,
            void_word_abi: false,
            extra_info: extra,
            translated_effect_info_id: None,
            fn_ptr_stub: 0,
            call_stub: std::sync::OnceLock::new(),
        };
        let u = make_call_descr_from_bh(&bh_u);
        let a = make_call_descr_from_bh(&bh_a);
        assert!(
            !std::sync::Arc::ptr_eq(&u, &a),
            "func_key keeps RESULT_ERASED so Address and Unsigned do not share a CallDescr"
        );
        let again_bh = BhCallDescr::from_call_descr(a.as_call_descr().unwrap());
        assert_eq!(again_bh.result_erased, CallResultErasedKey::Address);
        let a2 = make_call_descr_from_bh(&again_bh);
        assert!(
            std::sync::Arc::ptr_eq(&a, &a2),
            "from_call_descr keeps RESULT_ERASED so re-intern hits the same Arc"
        );
    }

    #[test]
    fn make_jit_w_long_calldescrs_intern() {
        let fits_a = make_jit_w_long_fits_int_calldescr();
        let fits_b = make_jit_w_long_fits_int_calldescr();
        assert!(
            std::sync::Arc::ptr_eq(&fits_a, &fits_b),
            "descr.py get_call_descr: jit_w_long_fits_int is one interned CallDescr"
        );
        let toint_a = make_jit_w_long_toint_calldescr();
        let toint_b = make_jit_w_long_toint_calldescr();
        assert!(
            std::sync::Arc::ptr_eq(&toint_a, &toint_b),
            "descr.py get_call_descr: jit_w_long_toint is one interned CallDescr"
        );
        assert!(
            !std::sync::Arc::ptr_eq(&fits_a, &toint_a),
            "CannotRaise and ElidableCannotRaise are distinct EffectInfo keys"
        );
    }

    /// A class-word declaration must survive serialization into a blackhole
    /// spec and back.
    ///
    /// `BhFieldSpec` is the only channel between a layout producer and the
    /// descriptors rebuilt from `descrs.bin`, so a flag it does not carry is a
    /// flag the far side has to guess — and the guess
    /// (`class_word_inferred_from_name`) reads a name, which a *payload* field
    /// can spell exactly like its layout's header row. The synthetic layout
    /// below is that shape: the payload at offset 24 is the one the name rule
    /// picks, and the header at offset 8 is the one the layout declares.
    #[test]
    fn a_class_word_declaration_survives_the_blackhole_round_trip() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhFieldSpec, BhSizeSpec};

        let spec = |field_key: &str,
                    name: &str,
                    offset: usize,
                    index_in_parent: usize,
                    is_class_word: bool| {
            majit_ir::descr::SimpleFieldDescrSpec {
                index: index_in_parent as u32,
                field_key: field_key.to_string(),
                name: name.to_string(),
                offset,
                field_size: 8,
                field_type: Type::Ref,
                is_immutable: false,
                is_quasi_immutable: false,
                flag: ArrayFlag::Pointer,
                virtualizable: false,
                index_in_parent,
                is_class_word: Some(is_class_word),
                load_is_acquire: false,
                store_is_release: false,
            }
        };
        let group = majit_ir::descr::make_simple_descr_group_keyed(
            u32::MAX,
            32,
            0,
            majit_ir::descr::path_hash(
                "pyre_jit_trace::descr::tests::a_class_word_declaration_survives_the_blackhole_round_trip::Synth",
            ),
            0,
            true,
            &[
                spec("w_class", "Synth.w_class", 24, 0, false),
                spec("header", "Synth.header", 8, 1, true),
            ],
        );
        assert_eq!(
            group.size_descr.class_word_field().map(|fd| fd.offset()),
            Some(8),
            "the declaration outranks the name on the producing side"
        );

        let wire: Vec<BhFieldSpec> = group
            .size_descr
            .all_fielddescrs()
            .iter()
            .map(|fd| BhFieldSpec::from_field_descr(fd.as_ref()))
            .collect();
        assert_eq!(
            (wire[0].is_class_word, wire[1].is_class_word),
            (Some(false), Some(true)),
            "the wire must carry the declaration, not the name's answer"
        );

        let bytes = bincode::serialize(&wire).expect("BhFieldSpec is a wire record");
        let wire: Vec<BhFieldSpec> = bincode::deserialize(&bytes).expect("round trip");

        // A `type_id` used by no other test: `simple_descr_group_from_bh_size`
        // publishes into the process-global `gc_cache`, and an existing slot
        // would answer from the producing side and prove nothing.
        let rebuilt = simple_descr_group_from_bh_size(&BhSizeSpec {
            size: 32,
            type_id: 0xc1a5_0000_57ea_d001,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: wire,
        });
        assert_eq!(
            rebuilt.size_descr.class_word_field().map(|fd| fd.offset()),
            Some(8),
            "a rebuilt descr that re-guessed from the name would answer the \
             payload field at offset 24"
        );
        assert_eq!(
            rebuilt.size_descr.class_word_index_in_parent(),
            Some(1),
            "the positional answer must index the declared header row"
        );
    }

    #[test]
    fn make_descr_from_bh_field_preserves_parent_name_index() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhSizeSpec};

        let parent = BhSizeSpec {
            size: 24,
            type_id: 7,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![
                BhFieldSpec {
                    index: 0,
                    field_key: "next".into(),
                    declaring_struct_key: 0,
                    name: "Cell.next".into(),
                    offset: 8,
                    field_size: 8,
                    field_type: Type::Ref,
                    field_flag: ArrayFlag::Pointer,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: None,
                    load_is_acquire: false,
                    store_is_release: false,
                },
                BhFieldSpec {
                    index: 1,
                    field_key: "value".into(),
                    declaring_struct_key: 0,
                    name: "Cell.value".into(),
                    offset: 16,
                    field_size: 8,
                    field_type: Type::Int,
                    field_flag: ArrayFlag::Signed,
                    is_field_signed: true,
                    is_immutable: true,
                    is_quasi_immutable: false,
                    index_in_parent: 1,
                    is_class_word: None,
                    load_is_acquire: false,
                    store_is_release: false,
                },
            ],
        };

        let descr = make_descr_from_bh(&BhDescr::Field {
            offset: 16,
            field_size: 8,
            field_type: Type::Int,
            field_flag: ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: true,
            is_quasi_immutable: false,
            index_in_parent: Some(1),
            parent: Some(std::sync::Arc::new(parent)),
            name: "value".into(),
            owner: "Cell".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        let field = descr.as_field_descr().expect("Field BhDescr -> FieldDescr");

        assert_eq!(field.field_name(), "Cell.value");
        assert_eq!(field.index_in_parent(), 1);
        assert_eq!(field.offset(), 16);
        assert!(field.is_immutable());
        let parent = field
            .get_parent_descr()
            .expect("FieldDescr.parent_descr must be preserved");
        let size = parent
            .as_size_descr()
            .expect("parent_descr must be a SizeDescr");
        assert_eq!(size.size(), 24);
        assert_eq!(size.type_id(), 7);
        assert_eq!(size.all_fielddescrs().len(), 2);
        assert_eq!(size.all_fielddescrs()[1].field_name(), "Cell.value");
    }

    #[test]
    fn make_descr_from_bh_size_assigns_fields_onto_get_size_descr_shell() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{ArrayFlag, LLType, gc_cache};
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec};

        // Unique cache key: get_size_descr / register_keyed_size share the
        // process-global GcCache.
        let type_id: u64 = 0xf1b1_5000_f0b0_0001;
        let shell = {
            let mut gc = gc_cache().lock();
            gc.get_size_descr_fieldless(
                LLType::Struct(type_id),
                16,
                0,
                false,
                majit_ir::descr::FieldlessShell::HostGroupPending,
            )
        };
        assert!(
            shell
                .as_size_descr()
                .expect("get_size_descr returns a SizeDescr")
                .all_fielddescrs()
                .is_empty(),
            "get_size_descr mints a fieldless shell (descr.py before heaptracker assignment)"
        );

        let hydrated = make_descr_from_bh(&BhDescr::Size {
            size: 16,
            type_id,
            vtable: 0,
            owner: String::new(),
            all_fielddescrs: vec![BhFieldSpec {
                index: 0,
                field_key: "payload".into(),
                declaring_struct_key: 0,
                name: "Shell.payload".into(),
                offset: 0,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
            is_gc_managed: true,
        });
        let fields = hydrated
            .as_size_descr()
            .expect("Size BhDescr -> SizeDescr")
            .all_fielddescrs();
        assert_eq!(
            fields.len(),
            1,
            "the BhDescr list must land on cache[STRUCT] so force_box can walk it"
        );
        assert_eq!(fields[0].field_key(), "payload");
        assert!(
            std::sync::Arc::ptr_eq(&shell, &hydrated),
            "descr.py mutates the SizeDescr get_size_descr already returned"
        );
    }

    #[test]
    fn make_descr_from_bh_size_does_not_adopt_a_vtable_foreign_cache_hit() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{ArrayFlag, LLType, gc_cache};
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec};

        let type_id: u64 = 0xf1b1_5000_f0b0_00d1;
        let foreign = {
            let mut gc = gc_cache().lock();
            gc.get_size_descr_fieldless(
                LLType::Struct(type_id),
                72,
                0x1000,
                false,
                majit_ir::descr::FieldlessShell::HostGroupPending,
            )
        };
        assert_eq!(
            foreign.as_size_descr().expect("foreign SizeDescr").size(),
            72
        );
        assert_ne!(
            foreign.as_size_descr().expect("foreign SizeDescr").vtable(),
            0
        );

        let hydrated = make_descr_from_bh(&BhDescr::Size {
            size: 72,
            type_id,
            vtable: 0,
            owner: String::new(),
            all_fielddescrs: vec![BhFieldSpec {
                index: 0,
                field_key: "__discriminant".into(),
                declaring_struct_key: 0,
                name: "Result.__discriminant".into(),
                offset: 0,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
            is_gc_managed: true,
        });
        let sd = hydrated.as_size_descr().expect("Size BhDescr -> SizeDescr");
        assert_eq!(sd.size(), 72);
        assert_eq!(sd.vtable(), 0, "plain new must not inherit a class vtable");
        assert!(
            !std::sync::Arc::ptr_eq(&foreign, &hydrated),
            "descr.py get_size_descr is one SizeDescr per STRUCT; a vtable-0 new is not the class"
        );
        assert_eq!(
            sd.cache_key(),
            majit_ir::descr::distinct_struct_cache_key(type_id, 72, 0)
        );
    }

    use majit_ir::descr::ArrayFlag;
    use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhSizeSpec};

    fn fat_parent(type_id: u64, field_size: usize) -> std::sync::Arc<BhSizeSpec> {
        std::sync::Arc::new(BhSizeSpec {
            size: 232,
            type_id,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![BhFieldSpec {
                index: 0,
                field_key: "localspluskinds".into(),
                declaring_struct_key: 0,
                name: "CodeObject.localspluskinds".into(),
                offset: 216,
                field_size,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: true,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
        })
    }

    fn bh_field(
        parent: &std::sync::Arc<BhSizeSpec>,
        name: &str,
        offset: usize,
        field_size: usize,
        field_type: Type,
        field_flag: ArrayFlag,
        index_in_parent: Option<usize>,
    ) -> DescrRef {
        make_descr_from_bh(&BhDescr::Field {
            offset,
            field_size,
            field_type,
            field_flag,
            is_field_signed: false,
            is_immutable: true,
            is_quasi_immutable: false,
            index_in_parent,
            parent: Some(std::sync::Arc::clone(parent)),
            name: name.into(),
            owner: "CodeObject".into(),
            load_is_acquire: false,
            store_is_release: false,
        })
    }

    /// `fielddescrof` stamps one parent slot on both fat-pointer words.
    /// `HeapCache` keys by `Descr::index()`, so the words need different keys
    /// when that slot does not describe both accesses.
    #[test]
    fn make_descr_from_bh_fat_parts_do_not_share_heapcache_index() {
        let _test_gil = crate::TestGilGuard::acquire();
        let wide = fat_parent(0xFA70_DA7A_0000_0001, 16);
        let data = bh_field(
            &wide,
            "localspluskinds.data",
            216,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
            Some(0),
        );
        let len = bh_field(
            &wide,
            "localspluskinds.len",
            224,
            8,
            Type::Int,
            ArrayFlag::Unsigned,
            Some(0),
        );
        assert_ne!(data.index(), len.index());
        assert_ne!(data.index(), 0);
        assert_ne!(len.index(), 0);
        assert_eq!(data.as_field_descr().unwrap().offset(), 216);
        assert_eq!(len.as_field_descr().unwrap().offset(), 224);

        // The data word is the parent field itself. It keeps the slot so a
        // read of the field and a read of `.data` stay one cache entry.
        let exact = fat_parent(0xFA70_DA7A_0000_0002, 8);
        let data = bh_field(
            &exact,
            "localspluskinds.data",
            216,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
            Some(0),
        );
        let len = bh_field(
            &exact,
            "localspluskinds.len",
            224,
            8,
            Type::Int,
            ArrayFlag::Unsigned,
            Some(0),
        );
        assert_ne!(data.index(), 0);
        assert_ne!(len.index(), 0);
        assert_ne!(data.index(), len.index());

        // A stale slot on a field that is not a split part keeps the position.
        // Only the suffixed vec/fat accesses move.
        let stale_parent = std::sync::Arc::new(BhSizeSpec {
            size: 32,
            type_id: 0xFA70_DA7A_0000_0003,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![BhFieldSpec {
                index: 0,
                field_key: "buffer".into(),
                declaring_struct_key: 0,
                name: "Owner.buffer".into(),
                offset: 16,
                field_size: 8,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
        });
        let count = bh_field(
            &stale_parent,
            "count",
            24,
            8,
            Type::Int,
            ArrayFlag::Unsigned,
            Some(0),
        );
        assert_ne!(count.index(), 0);

        // `&dyn` data word `imp` and vtable word `imp.vtable` share one slot.
        // The vtable read must not reuse the data word's heapcache key.
        // The producer numbers after skipping typeptr, so `imp` at listed
        // position 0 has index 0. `index` 1 is the heapcache token.
        let dyn_parent = std::sync::Arc::new(BhSizeSpec {
            size: 32,
            type_id: 0xFA70_DA7A_0000_0006,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![BhFieldSpec {
                index: 1,
                field_key: "imp".into(),
                declaring_struct_key: 0,
                name: "SetStrategyRef.imp".into(),
                offset: 8,
                field_size: 8,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
        });
        let imp = bh_field(
            &dyn_parent,
            "imp",
            8,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
            Some(0),
        );
        let vtable = bh_field(
            &dyn_parent,
            "imp.vtable",
            16,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
            Some(1),
        );
        assert_ne!(imp.index(), 0);
        assert_ne!(vtable.index(), imp.index());
        assert_eq!(vtable.as_field_descr().unwrap().offset(), 16);
    }

    /// The tracing pool resolves a field through `field_descr_ref_from_bh`,
    /// not `make_descr_from_bh`.  The same two fat-pointer words have to
    /// leave that path with different `Descr::index()` values, because that
    /// is the key `HeapCache` consults while the walk records the read.
    #[test]
    fn field_descr_ref_from_bh_fat_parts_do_not_share_heapcache_index() {
        let _test_gil = crate::TestGilGuard::acquire();
        fn walk(
            parent: &std::sync::Arc<BhSizeSpec>,
            name: &str,
            offset: usize,
            field_size: usize,
            field_type: Type,
            field_flag: ArrayFlag,
        ) -> DescrRef {
            majit_metainterp::field_descr_ref_from_bh(&BhDescr::Field {
                offset,
                field_size,
                field_type,
                field_flag,
                is_field_signed: false,
                is_immutable: true,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: Some(std::sync::Arc::clone(parent)),
                name: name.into(),
                owner: "CodeObject".into(),
                load_is_acquire: false,
                store_is_release: false,
            })
            .1
        }

        let wide = fat_parent(0xFA70_DA7A_0000_0004, 16);
        let data = walk(
            &wide,
            "localspluskinds.data",
            216,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
        );
        let len = walk(
            &wide,
            "localspluskinds.len",
            224,
            8,
            Type::Int,
            ArrayFlag::Unsigned,
        );
        assert_ne!(data.index(), len.index());
        assert_ne!(data.index(), 0);
        assert_ne!(len.index(), 0);

        let exact = fat_parent(0xFA70_DA7A_0000_0005, 8);
        let data = walk(
            &exact,
            "localspluskinds.data",
            216,
            8,
            Type::Ref,
            ArrayFlag::Pointer,
        );
        let len = walk(
            &exact,
            "localspluskinds.len",
            224,
            8,
            Type::Int,
            ArrayFlag::Unsigned,
        );
        assert_ne!(data.index(), 0);
        assert_ne!(len.index(), data.index());

        let dyn_parent = std::sync::Arc::new(BhSizeSpec {
            size: 32,
            type_id: 0xFA70_DA7A_0000_0007,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![BhFieldSpec {
                index: 1,
                field_key: "imp".into(),
                declaring_struct_key: 0,
                name: "SetStrategyRef.imp".into(),
                offset: 8,
                field_size: 8,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            }],
        });
        let imp = majit_metainterp::field_descr_ref_from_bh(&BhDescr::Field {
            offset: 8,
            field_size: 8,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: Some(std::sync::Arc::clone(&dyn_parent)),
            name: "imp".into(),
            owner: "DictStrategy".into(),
            load_is_acquire: false,
            store_is_release: false,
        })
        .1;
        let vtable = majit_metainterp::field_descr_ref_from_bh(&BhDescr::Field {
            offset: 16,
            field_size: 8,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: Some(dyn_parent),
            name: "imp.vtable".into(),
            owner: "DictStrategy".into(),
            load_is_acquire: false,
            store_is_release: false,
        })
        .1;
        assert_ne!(imp.index(), 0);
        assert_ne!(vtable.index(), imp.index());
        assert_eq!(vtable.as_field_descr().unwrap().offset(), 16);
    }

    /// A build-time `setarrayitem_gc` on a list's int block and the walker's
    /// own `getarrayitem_gc_i` name one ArrayDescr, or the heap cache keeps
    /// the pre-store read alive across the store.
    #[test]
    fn make_descr_from_bh_list_int_block_is_the_runtime_gcarray_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::BhDescr;
        let token = &pyre_object::TYPED_ITEMS_BLOCK_INT_TOKEN;
        let atid = majit_jitcode::codewriter::jtransform::LIST_INT_ITEMS_ARRAY;
        let bridged = make_descr_from_bh(&BhDescr::Array {
            base_size: token.base_size,
            itemsize: token.item_size,
            len_offset: Some(token.len_offset),
            type_id: majit_ir::descr::path_hash(atid),
            gc_type_id: 0,
            item_type: Type::Int,
            is_array_of_pointers: false,
            is_array_of_structs: false,
            is_item_signed: true,
            is_gc_managed: true,
            ei_index: u32::MAX,
            array_type_id: Some(atid.to_string()),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        });
        let runtime = crate::state::int_gcarray_descr();
        assert!(std::sync::Arc::ptr_eq(&bridged, &runtime));
        // `BhDescr::from_array_descr` drops the spelling; `cache_key` alone
        // still finds the published descr.
        let round_trip = make_descr_from_bh(&BhDescr::from_array_descr(
            runtime.as_array_descr().expect("ArrayDescr"),
        ));
        assert!(std::sync::Arc::ptr_eq(&round_trip, &runtime));
        assert_ne!(runtime.as_array_descr().unwrap().type_id(), 0);
        // `opimpl_new_array` allocates from `BhDescr::resolve_gc_tid` with
        // `gc_type_id: 0`; that lookup must recover the runtime tid, not
        // a truncated `path_hash`.
        assert_eq!(
            BhDescr::Array {
                base_size: token.base_size,
                itemsize: token.item_size,
                len_offset: Some(token.len_offset),
                type_id: majit_ir::descr::path_hash(atid),
                gc_type_id: 0,
                item_type: Type::Int,
                is_array_of_pointers: false,
                is_array_of_structs: false,
                is_item_signed: true,
                is_gc_managed: true,
                ei_index: u32::MAX,
                array_type_id: Some(atid.to_string()),
                interior_fields: Vec::new(),
                load_is_acquire: false,
            }
            .resolve_gc_tid(),
            runtime.as_array_descr().unwrap().type_id(),
        );
    }

    #[test]
    fn make_descr_from_bh_array_preserves_load_is_acquire() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::BhDescr;
        let array = |load_is_acquire: bool| BhDescr::Array {
            base_size: 0,
            itemsize: 8,
            len_offset: None,
            type_id: 0,
            gc_type_id: 0,
            item_type: Type::Int,
            is_array_of_pointers: false,
            is_array_of_structs: false,
            is_item_signed: false,
            is_gc_managed: false,
            ei_index: u32::MAX,
            array_type_id: Some(if load_is_acquire {
                "majit::raw_carray_atomic_u64_w7_acquire_roundtrip".into()
            } else {
                "majit::raw_carray_u64_w7_acquire_roundtrip".into()
            }),
            interior_fields: Vec::new(),
            load_is_acquire,
        };
        let bridged = make_descr_from_bh(&array(true));
        let again = make_descr_from_bh(&array(true));
        assert!(
            bridged
                .as_array_descr()
                .expect("ArrayDescr")
                .load_is_acquire()
        );
        assert!(Arc::ptr_eq(&bridged, &again));
        let plain = make_descr_from_bh(&array(false));
        assert!(!Arc::ptr_eq(&bridged, &plain));
        assert!(
            !plain
                .as_array_descr()
                .expect("ArrayDescr")
                .load_is_acquire()
        );
    }

    /// Dispatch intern (`intern_bh_array_descr` / `intern_array_descr_with`)
    /// then the runtime factory: `_cache_array` is consulted whenever
    /// `array_cache_key(...) != 0`, including `packed_cache_key == 0`
    /// with an `array_type_id`.
    #[test]
    fn dispatch_then_factory_share_array_descr_when_packed_key_is_zero() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{ArrayFlag, SimpleArrayDescr, array_cache_key, gc_cache};
        use majit_jitcode::jitcode::BhDescr;
        use std::sync::Arc;

        let item_size = 13;
        let atid = majit_ir::descr::raw_carray_array_type_id(Type::Int, item_size, false);
        let cache_key = array_cache_key(0, Some(atid.as_str()), 0);
        assert_ne!(cache_key, 0);
        let dispatched = {
            let mut gc = gc_cache().lock();
            gc.intern_array_descr_with(majit_ir::descr::LLType::Array(cache_key), false, || {
                let mut ad = SimpleArrayDescr::with_flag(
                    u32::MAX,
                    0,
                    item_size,
                    0,
                    Type::Int,
                    ArrayFlag::Unsigned,
                );
                ad.set_is_gc_managed(false);
                ad.set_cache_key(cache_key);
                Arc::new(ad)
            })
        };
        let factory = raw_carray_descr(Type::Int, item_size, false);
        assert!(
            Arc::ptr_eq(&dispatched, &factory),
            "raw_carray_descr must reuse the dispatch-interned ARRAY"
        );
        let bridged = make_descr_from_bh(&BhDescr::Array {
            base_size: 0,
            itemsize: item_size,
            len_offset: None,
            type_id: 0,
            gc_type_id: 0,
            item_type: Type::Int,
            is_array_of_pointers: false,
            is_array_of_structs: false,
            is_item_signed: false,
            is_gc_managed: false,
            ei_index: u32::MAX,
            array_type_id: Some(atid),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        });
        assert!(
            Arc::ptr_eq(&dispatched, &bridged),
            "make_descr_from_bh must reuse the dispatch-interned ARRAY"
        );
    }

    fn assert_raw_carray_word_layout(descr: &DescrRef, item_size: usize, signed: bool) {
        let ad = descr.as_array_descr().expect("ArrayDescr");
        assert_eq!(ad.base_size(), 0);
        assert_eq!(ad.item_size(), item_size);
        assert_eq!(ad.is_item_signed(), signed);
        assert!(ad.is_array_of_primitives());
        assert!(ad.len_descr().is_none());
    }

    #[test]
    fn raw_carray_atomic_descr_reuses_gccache_and_is_not_plain() {
        use majit_ir::descr::{ArrayFlag, SimpleArrayDescr, array_cache_key, gc_cache};
        use std::sync::Arc;

        let item_size = 15;
        let atid = majit_ir::descr::raw_carray_atomic_array_type_id(Type::Int, item_size, false);
        let cache_key = array_cache_key(0, Some(atid.as_str()), 0);
        assert_ne!(cache_key, 0);
        let interned = {
            let mut gc = gc_cache().lock();
            gc.intern_array_descr_with(majit_ir::descr::LLType::Array(cache_key), true, || {
                let mut ad = SimpleArrayDescr::with_flag(
                    u32::MAX,
                    0,
                    item_size,
                    0,
                    Type::Int,
                    ArrayFlag::Unsigned,
                );
                ad.set_is_gc_managed(false);
                ad.set_cache_key(cache_key);
                Arc::new(ad.with_load_is_acquire(true))
            })
        };
        let factory = raw_carray_atomic_descr(Type::Int, item_size, false);
        let again = raw_carray_atomic_descr(Type::Int, item_size, false);
        assert!(
            Arc::ptr_eq(&interned, &factory),
            "raw_carray_atomic_descr must reuse the interned ARRAY"
        );
        assert!(Arc::ptr_eq(&factory, &again));
        assert_raw_carray_word_layout(&factory, item_size, false);
        assert!(
            factory
                .as_array_descr()
                .expect("ArrayDescr")
                .load_is_acquire()
        );
        let plain = raw_carray_descr(Type::Int, item_size, false);
        assert!(!Arc::ptr_eq(&factory, &plain));
    }

    #[test]
    fn recursion_limit_word_descr_is_the_atomic_carray_arc() {
        use std::sync::Arc;
        let item_size = pyre_interpreter::module::sys::state::RECURSION_LIMIT_WORD_SIZE;
        let a = crate::jitcode_dispatch::recursion_limit_word_descr();
        let b = crate::jitcode_dispatch::recursion_limit_word_descr();
        let helper = raw_carray_atomic_descr(Type::Int, item_size, false);
        assert!(Arc::ptr_eq(&a, &b));
        assert!(Arc::ptr_eq(&a, &helper));
        assert_raw_carray_word_layout(&a, item_size, false);
    }

    #[test]
    fn make_descr_from_bh_non_gc_array_keeps_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::BhDescr;
        let bridged = make_descr_from_bh(&BhDescr::Array {
            base_size: 8,
            itemsize: 8,
            len_offset: Some(0),
            type_id: 0,
            gc_type_id: 0,
            item_type: Type::Int,
            is_array_of_pointers: false,
            is_array_of_structs: false,
            is_item_signed: true,
            is_gc_managed: false,
            ei_index: u32::MAX,
            array_type_id: Some("test::NonGcVarsizeArray".to_string()),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        });
        let ad = bridged.as_array_descr().expect("ArrayDescr");
        assert_eq!(ad.base_size(), 8);
        assert!(!ad.is_gc_managed());
        assert!(ad.len_descr().is_some());
        assert_eq!(ad.item_size(), 8);
    }

    /// Opcode `BhDescr::Array.type_id` is the producer `cache_key`
    /// (`cpu.arraydescrof` / `descr.py get_array_descr`). Packed `type_id`
    /// is the only gccache slot; dump spelling is not a second key.
    #[test]
    fn make_descr_from_bh_array_publishes_packed_cache_key() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{LLType, gc_cache};
        use majit_ir::effectinfo::DescrSetMember;
        use majit_jitcode::jitcode::BhDescr;
        let cache_key = majit_ir::descr::path_hash("GcArray<char>");
        let descr = make_descr_from_bh(&BhDescr::Array {
            base_size: 0,
            itemsize: 4,
            len_offset: None,
            type_id: cache_key,
            gc_type_id: u32::MAX,
            item_type: Type::Int,
            is_array_of_pointers: false,
            is_array_of_structs: false,
            is_item_signed: false,
            is_gc_managed: true,
            ei_index: 6,
            array_type_id: Some("GcArray<char>".into()),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        });
        assert!(
            gc_cache()
                .lock()
                ._cache_array
                .contains_key(&LLType::Array(cache_key)),
            "gccache must own packed type_id {cache_key}"
        );
        match descr_from_set_member(&DescrSetMember::Array {
            array_id: cache_key,
        }) {
            SetMemberLookup::Resolved(d) => assert!(Arc::ptr_eq(&d, &descr)),
            SetMemberLookup::AbsentContainer => {
                panic!("stamp lookup of packed cache_key: AbsentContainer")
            }
            SetMemberLookup::Ambiguous => panic!("stamp lookup of packed cache_key: Ambiguous"),
        }
    }

    /// A traced integer-dict `NEW_ARRAY_CLEAR` must keep the collector
    /// tid `register_dict_entries` published, not the sequential id
    /// `init_array_descr` mints for an unknown ARRAY.
    ///
    /// `BhDescr.gc_type_id` is 0 (legacy serialized rows). The runtime
    /// ARRAY slot is consulted first, so the bridged descr is that Arc
    /// and carries whatever tid `i64_pyobject_entries_gc_type_id` has
    /// already published. Do not overwrite the process-global atomic:
    /// `runtime_gcarray_descr` stamps `_cache_array` in place.
    #[test]
    fn make_descr_from_bh_i64_entries_uses_registered_gc_tid() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::BhDescr;
        type K = i64;
        type V = pyre_object::PyObjectRef;
        let atid = "GcArray<pyre_object::rordereddict_entries::Entry<i64,*mut PyObject>>";
        let packed = majit_ir::descr::path_hash("pr9b-distinct-key");
        assert_ne!(packed, 0);
        assert_ne!(packed, majit_ir::descr::path_hash(atid));
        let runtime =
            crate::state::runtime_gcarray_descr(atid, packed).expect("DICTENTRYARRAY descr");
        let bridged = make_descr_from_bh(&BhDescr::Array {
            base_size: std::mem::offset_of!(pyre_object::rordereddict::GcEntries<K, V>, items),
            itemsize: std::mem::size_of::<pyre_object::rordereddict::Entry<K, V>>(),
            len_offset: Some(std::mem::offset_of!(
                pyre_object::rordereddict::GcEntries<K, V>,
                length
            )),
            type_id: packed,
            gc_type_id: 0,
            item_type: Type::Ref,
            is_array_of_pointers: false,
            is_array_of_structs: true,
            is_item_signed: false,
            is_gc_managed: true,
            ei_index: u32::MAX,
            array_type_id: Some(atid.to_string()),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        });
        assert!(std::sync::Arc::ptr_eq(&bridged, &runtime));
        let array = bridged.as_array_descr().expect("ArrayDescr");
        let published = pyre_object::rordereddict::i64_pyobject_entries_gc_type_id();
        if published != 0 {
            assert_eq!(array.type_id(), published);
        }
        assert!(array.is_array_of_structs());
    }

    /// An entry-struct array whose parent `SizeDescr` was minted before its
    /// fields existed still has to publish every interior slot
    /// `opcode_published_descr_members` will stamp.
    #[test]
    fn empty_owner_interior_fields_publish_the_effectinfo_slot() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{LLType, gc_cache};
        use majit_ir::effectinfo::DescrSetMember;
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};

        let owner_id =
            majit_ir::descr::path_hash("pyre_jit_trace::descr::tests::empty_owner_interior::Entry");
        let array_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::empty_owner_interior::GcArray",
        );
        assert_ne!(owner_id, 0);
        assert_ne!(array_id, 0);
        let owner = BhSizeSpec {
            owner: String::new(),
            size: 32,
            type_id: owner_id,
            vtable: 0,
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: Vec::new(),
        };
        let spec =
            |index_in_parent: usize, field_key: &str, offset: usize, field_type, field_flag| {
                BhFieldSpec {
                    index: index_in_parent as u32,
                    field_key: field_key.into(),
                    declaring_struct_key: 0,
                    name: format!("T{owner_id}.{field_key}"),
                    offset,
                    field_size: 8,
                    field_type,
                    field_flag,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent,
                    is_class_word: None,
                    load_is_acquire: false,
                    store_is_release: false,
                }
            };
        let key = spec(0, "key", 0, Type::Ref, majit_ir::descr::ArrayFlag::Pointer);
        let hash = spec(
            3,
            "f_hash",
            24,
            Type::Int,
            majit_ir::descr::ArrayFlag::Unsigned,
        );
        let interior = |index, field: BhFieldSpec| BhInteriorFieldSpec {
            index,
            field,
            owner: owner.clone(),
        };
        let _restored = make_descr_from_bh(&BhDescr::InteriorField {
            array: Box::new(BhDescr::Array {
                base_size: 8,
                itemsize: 32,
                len_offset: Some(0),
                type_id: array_id,
                gc_type_id: 0,
                item_type: Type::Ref,
                is_array_of_pointers: false,
                is_array_of_structs: true,
                is_item_signed: false,
                is_gc_managed: true,
                ei_index: u32::MAX,
                array_type_id: None,
                interior_fields: vec![interior(0, key), interior(3, hash)],
                load_is_acquire: false,
            }),
            field: Box::new(BhDescr::Field {
                offset: 8,
                field_size: 1,
                field_type: Type::Int,
                field_flag: majit_ir::descr::ArrayFlag::Unsigned,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(1),
                parent: None,
                name: "f_valid".into(),
                owner: String::new(),
                load_is_acquire: false,
                store_is_release: false,
            }),
        });

        let stamp = |name: &str, ei_index: u32| {
            super::stamp_effect_info_descr(
                &DescrSetMember::InteriorField {
                    array_id,
                    name: name.to_string(),
                },
                ei_index,
            );
        };
        stamp("f_hash", 11);
        stamp("key", 12);

        let gc = gc_cache().lock();
        assert!(
            gc._cache_size.contains_key(&LLType::Struct(owner_id)),
            "descr.py get_size_descr(gccache, REALARRAY.OF) parents the interior field",
        );
        let stored = |name: &str| {
            gc._cache_interiorfield
                .get(&(LLType::Array(array_id), name.to_string(), String::new()))
                .unwrap_or_else(|| panic!("{name} interior slot missing"))
                .clone()
        };
        let hash_descr = stored("f_hash");
        let key_descr = stored("key");
        drop(gc);
        assert_eq!(hash_descr.get_ei_index(), 11);
        assert_eq!(key_descr.get_ei_index(), 12);
        let hash_field = hash_descr
            .as_interior_field_descr()
            .expect("f_hash InteriorFieldDescr")
            .field_descr();
        assert_eq!(hash_field.offset(), 24);
        assert_eq!(hash_field.index_in_parent(), 3);
        assert!(hash_field.get_parent_descr().is_some());
        let key_field = key_descr
            .as_interior_field_descr()
            .expect("key InteriorFieldDescr")
            .field_descr();
        assert_eq!(key_field.offset(), 0);
        assert_eq!(key_field.index_in_parent(), 0);
        assert!(key_field.get_parent_descr().is_some());
    }

    /// `descr.py get_interiorfield_descr` miss: the field half is
    /// `get_field_descr(gc_ll_descr, REALARRAY.OF, name)` after
    /// `get_size_descr(gccache, REALARRAY.OF)`, so two empty-owner
    /// resolutions share the `_cache_field[(STRUCT, fieldname)]` Arc
    /// and that parent.
    #[test]
    fn empty_owner_interior_field_is_the_gccache_field_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{LLType, gc_cache};
        use majit_jitcode::jitcode::{BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};
        use std::sync::Arc;

        let owner_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::empty_owner_interior_gccache::Entry",
        );
        let array_id_a = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::empty_owner_interior_gccache::GcArrayA",
        );
        let array_id_b = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::empty_owner_interior_gccache::GcArrayB",
        );
        assert_ne!(owner_id, 0);
        assert_ne!(array_id_a, 0);
        assert_ne!(array_id_b, 0);
        assert_ne!(array_id_a, array_id_b);

        let owner = BhSizeSpec {
            owner: String::new(),
            size: 32,
            type_id: owner_id,
            vtable: 0,
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: Vec::new(),
        };
        let field = BhFieldSpec {
            index: 0,
            field_key: "f_hash".into(),
            declaring_struct_key: 0,
            name: format!("T{owner_id}.f_hash"),
            offset: 24,
            field_size: 8,
            field_type: Type::Int,
            field_flag: majit_ir::descr::ArrayFlag::Unsigned,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 3,
            is_class_word: None,
            load_is_acquire: false,
            store_is_release: false,
        };
        let interiors = [BhInteriorFieldSpec {
            index: 0,
            field: field.clone(),
            owner,
        }];
        let resolve = |array_id| {
            make_struct_array_descr_full_keyed(
                u32::MAX,
                8,
                32,
                Some(0),
                0,
                array_id,
                Type::Ref,
                &interiors,
                true,
            )
        };
        let cached_leaf = |owner_id: u64, field_key: &str| {
            gc_cache()
                .lock()
                ._cache_field
                .get(&LLType::Struct(owner_id))
                .and_then(|inner| inner.get(field_key))
                .cloned()
                .expect("_cache_field[(owner STRUCT, field_key)]")
        };
        let interior_leaf = |array: &DescrRef| {
            array
                .as_array_descr()
                .expect("ArrayDescr")
                .get_all_interiorfielddescrs()
                .expect("interior fields")[0]
                .clone()
        };
        let first = resolve(array_id_a);
        let cached_first = cached_leaf(owner_id, field.field_key());
        let second = resolve(array_id_b);
        let cached_second = cached_leaf(owner_id, field.field_key());
        assert!(
            Arc::ptr_eq(&cached_first, &cached_second),
            "two empty-owner resolutions share the _cache_field Arc"
        );
        let first_ifd = interior_leaf(&first);
        let second_ifd = interior_leaf(&second);
        let first_leaf = first_ifd
            .as_interior_field_descr()
            .expect("InteriorFieldDescr")
            .field_descr();
        let second_leaf = second_ifd
            .as_interior_field_descr()
            .expect("InteriorFieldDescr")
            .field_descr();
        assert!(
            std::ptr::addr_eq(first_leaf, second_leaf),
            "two empty-owner resolutions share one field-half Arc"
        );
        assert!(
            std::ptr::addr_eq(first_leaf, cached_first.as_ref() as &dyn FieldDescr),
            "field half is the _cache_field entry"
        );
        assert!(first_leaf.get_parent_descr().is_some());
        assert!(second_leaf.get_parent_descr().is_some());
    }

    /// `BhDescr::from_field_descr` stores `FieldDescr.field_key()` as
    /// `BhDescr::Field.name` with an empty owner. Ordinary ARRAY.OF
    /// interiors use a bare key (`f_hash`); a `repr(transparent)`
    /// one-field leaf uses the dotted leaf the codewriter published
    /// (`descr.py get_interiorfield_descr` `(ARRAY, name, arrayfieldname)`).
    /// The restore cache key must equal that member name, including when
    /// the leaf itself contains a dot.
    #[test]
    fn dotted_interior_field_name_round_trips_the_codewriter_member() {
        use majit_ir::descr::{LLType, gc_cache};
        use majit_ir::effectinfo::DescrSetMember;
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};

        let restore_array_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::dotted_interior::restore::GcArray",
        );
        let listed_array_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::dotted_interior::listed::GcArray",
        );
        let owner_id =
            majit_ir::descr::path_hash("pyre_jit_trace::descr::tests::dotted_interior::Entry");
        assert_ne!(restore_array_id, 0);
        assert_ne!(listed_array_id, 0);
        assert_ne!(owner_id, 0);

        let array = |array_id, interior_fields| BhDescr::Array {
            base_size: 8,
            itemsize: 32,
            len_offset: Some(0),
            type_id: array_id,
            gc_type_id: 0,
            item_type: Type::Ref,
            is_array_of_pointers: false,
            is_array_of_structs: true,
            is_item_signed: false,
            is_gc_managed: true,
            ei_index: u32::MAX,
            array_type_id: None,
            interior_fields,
            load_is_acquire: false,
        };
        let field = |name: &str, owner: &str| BhDescr::Field {
            offset: 0,
            field_size: 8,
            field_type: Type::Ref,
            field_flag: majit_ir::descr::ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: name.into(),
            owner: owner.into(),
            load_is_acquire: false,
            store_is_release: false,
        };

        // Production restore: empty `interior_fields` (the array descr
        // did not carry `all_interiorfielddescrs`) and `from_field_descr`
        // spelling of the inner field.
        let _restore = make_descr_from_bh(&BhDescr::InteriorField {
            array: Box::new(array(restore_array_id, Vec::new())),
            field: Box::new(field("key.__pos_0", "")),
        });

        let dotted = BhFieldSpec {
            index: 0,
            field_key: "key.__pos_0".into(),
            declaring_struct_key: 0,
            name: "Entry.key.__pos_0".into(),
            offset: 0,
            field_size: 8,
            field_type: Type::Ref,
            field_flag: majit_ir::descr::ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 0,
            is_class_word: None,
            load_is_acquire: false,
            store_is_release: false,
        };
        let hash = BhFieldSpec {
            index: 1,
            field_key: "f_hash".into(),
            declaring_struct_key: 0,
            name: "Entry.f_hash".into(),
            offset: 8,
            field_size: 8,
            field_type: Type::Int,
            field_flag: majit_ir::descr::ArrayFlag::Unsigned,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 1,
            is_class_word: None,
            load_is_acquire: false,
            store_is_release: false,
        };
        let owner = BhSizeSpec {
            owner: "Entry".into(),
            size: 32,
            type_id: owner_id,
            vtable: 0,
            is_gc_managed: true,
            is_immutable: false,
            headerless: false,
            all_fielddescrs: vec![dotted.clone(), hash.clone()],
        };
        let listed = |field: BhFieldSpec| BhInteriorFieldSpec {
            index: field.index,
            field,
            owner: owner.clone(),
        };
        // Found-in-owner-list path: display name still has `STRUCT.` and
        // the leaf itself is dotted. Ordinary `f_hash` stays a bare key.
        let _listed = make_descr_from_bh(&BhDescr::InteriorField {
            array: Box::new(array(listed_array_id, vec![listed(dotted), listed(hash)])),
            field: Box::new(field("Entry.f_hash", "Entry")),
        });

        let stamp = |array_id, name: &str, ei_index: u32| {
            super::stamp_effect_info_descr(
                &DescrSetMember::InteriorField {
                    array_id,
                    name: name.to_string(),
                },
                ei_index,
            );
        };
        stamp(restore_array_id, "key.__pos_0", 31);
        stamp(listed_array_id, "key.__pos_0", 32);
        stamp(listed_array_id, "f_hash", 33);

        let gc = gc_cache().lock();
        let stored = |array_id, name: &str| {
            gc._cache_interiorfield
                .get(&(LLType::Array(array_id), name.to_string(), String::new()))
                .unwrap_or_else(|| panic!("{name} interior slot missing"))
                .clone()
        };
        assert_eq!(stored(restore_array_id, "key.__pos_0").get_ei_index(), 31);
        assert_eq!(stored(listed_array_id, "key.__pos_0").get_ei_index(), 32);
        assert_eq!(stored(listed_array_id, "f_hash").get_ei_index(), 33);
        assert!(
            gc._cache_interiorfield
                .get(&(
                    LLType::Array(restore_array_id),
                    "__pos_0".to_string(),
                    String::new()
                ))
                .is_none(),
            "dot-split must not cache the dotted leaf under its last segment"
        );
    }

    #[test]
    fn make_descr_from_bh_items_block_capacity_with_parent_is_canonical() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhSizeSpec};

        let capacity = BhFieldSpec {
            index: 0,
            field_key: "capacity".into(),
            declaring_struct_key: 0,
            name: "ItemsBlock.capacity".into(),
            offset: 0,
            field_size: std::mem::size_of::<usize>(),
            field_type: Type::Int,
            field_flag: ArrayFlag::Unsigned,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 0,
            is_class_word: None,
            load_is_acquire: false,
            store_is_release: false,
        };
        let parent = BhSizeSpec {
            size: std::mem::size_of::<usize>(),
            type_id: 3938139489201595032,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: vec![capacity.clone()],
        };
        let descr = make_descr_from_bh(&BhDescr::Field {
            offset: capacity.offset,
            field_size: capacity.field_size,
            field_type: capacity.field_type,
            field_flag: capacity.field_flag,
            is_field_signed: capacity.is_field_signed,
            is_immutable: capacity.is_immutable,
            is_quasi_immutable: capacity.is_quasi_immutable,
            index_in_parent: Some(capacity.index_in_parent),
            parent: Some(std::sync::Arc::new(parent)),
            name: "capacity".into(),
            owner: "ItemsBlock".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        let canonical = items_block_capacity_descr();

        assert!(
            std::sync::Arc::ptr_eq(&descr, &canonical),
            "the build-time parent must not mint a second capacity FieldDescr",
        );
        assert_eq!(descr.index(), canonical.index());
    }

    #[test]
    fn make_descr_from_bh_bridges_codewriter_list_header_fields_to_group() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        // The `w_list_append` body reads `list.{strategy,length,items}`
        // directly. The codewriter mints these as a `SimpleFieldDescr` with no
        // parent_descr backreference, which `ensure_ptr_info_arg0` rejects.
        // The bridge must route them to the canonical group entries so
        // `get_parent_descr()` is populated (and the offset matches).
        for (name, expected, ty) in [
            ("strategy", list_strategy_descr(), Type::Int),
            ("length", list_length_descr(), Type::Int),
            ("items", list_items_descr(), Type::Ref),
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset: 0,
                field_size: 8,
                field_type: ty,
                field_flag: ArrayFlag::Signed,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: None,
                name: name.into(),
                owner: "W_ListObject".into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            let field = descr.as_field_descr().expect("Field BhDescr -> FieldDescr");
            assert!(
                field.get_parent_descr().is_some(),
                "{name} must carry a parent_descr after the bridge",
            );
            assert_eq!(
                field.offset(),
                expected.as_field_descr().unwrap().offset(),
                "{name} offset must match the W_LIST_DESCR_GROUP entry",
            );
        }
    }

    #[test]
    fn list_subclass_storage_is_cleared_by_allocation_descrs() {
        let _test_gil = crate::TestGilGuard::acquire();
        let list_size = w_list_size_descr();
        let list_gc_offsets: Vec<_> = list_size
            .as_size_descr()
            .unwrap()
            .gc_fielddescrs()
            .iter()
            .map(|field| field.offset())
            .collect();
        let user_size = W_LIST_USER_DESCR_GROUP.size_descr.clone();
        let user_gc_offsets: Vec<_> = user_size
            .as_size_descr()
            .unwrap()
            .gc_fielddescrs()
            .iter()
            .map(|field| field.offset())
            .collect();
        assert!(user_gc_offsets.contains(&std::mem::offset_of!(
            pyre_object::listobject::W_ListObjectUser,
            storage
        )));
        assert!(list_gc_offsets.contains(&std::mem::offset_of!(W_ListObject, items)));
    }

    #[test]
    fn list_user_map_index_in_parent_follows_inlined_list_payload() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `heaptracker.py all_fielddescrs` / `get_fielddescr_index_in`: the
        // generated `_getusercls` layout keeps the realbase FieldDescr
        // objects at the parent's slots. `W_ListObject.length` is slot 1;
        // `W_ListObjectUser.map` must mint after that walk so
        // `OptHeap::field_slot_index` does not alias GETFIELD map with
        // GETFIELD length on one PtrInfo.
        let map_iip = W_LIST_USER_DESCR_GROUP.field_descrs[0].index_in_parent();
        let length_iip = list_length_descr()
            .as_field_descr()
            .expect("list length is a field descr")
            .index_in_parent();
        assert_ne!(map_iip, length_iip);
        assert!(map_iip > length_iip);
    }

    #[test]
    fn bare_gcstruct_descr_reconciles_at_path_hash() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cases: &[(
            &str,
            u32,
            fn(u32),
            fn() -> DescrRef,
            fn() -> u32,
            usize,
            &[usize],
        )] = &[
            (
                "stringbuilder",
                0x00AB_CDEF,
                pyre_object::rbuilder::set_stringbuilder_gc_type_id,
                stringbuilder_size_descr,
                pyre_object::rbuilder::stringbuilder_gc_type_id,
                40,
                &[0, 32],
            ),
            (
                "stringpiece",
                0x00BE_EF01,
                pyre_object::rbuilder::set_stringpiece_gc_type_id,
                stringpiece_size_descr,
                pyre_object::rbuilder::stringpiece_gc_type_id,
                16,
                &[0, 8],
            ),
        ];
        for (name, seed, set_tid, size_descr, get_tid, expect_size, expect_offsets) in cases {
            set_tid(*seed);
            let size = size_descr();
            let sd = size
                .as_size_descr()
                .unwrap_or_else(|| panic!("case {name} is a SizeDescr"));
            let published_tid = get_tid();
            assert_eq!(sd.size(), *expect_size, "case {name} body size");
            assert!(!sd.headerless(), "case {name} must be a headered GcStruct");
            assert!(sd.is_gc_managed(), "case {name} is GC-managed");
            let traced: Vec<usize> = sd.gc_fielddescrs().iter().map(|f| f.offset()).collect();
            assert_eq!(&traced, expect_offsets, "case {name} traced offsets");
            assert_eq!(sd.type_id(), published_tid, "case {name} published tid");
            assert_eq!(
                sd.cache_key(),
                majit_ir::descr::path_hash(name),
                "case {name} path hash",
            );
            let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(name));
            let resolved = majit_ir::descr::gc_cache()
                .lock()
                ._cache_size
                .get(&key)
                .cloned()
                .unwrap_or_else(|| panic!("case {name} descr registered under its path_hash key"));
            let resolved = resolved
                .as_size_descr()
                .unwrap_or_else(|| panic!("case {name} resolved entry is a SizeDescr"));
            assert_eq!(resolved.size(), *expect_size, "case {name} resolved size");
            assert_eq!(
                resolved.type_id(),
                published_tid,
                "case {name} resolved tid"
            );
            let resolved_traced: Vec<usize> = resolved
                .gc_fielddescrs()
                .iter()
                .map(|f| f.offset())
                .collect();
            assert_eq!(
                &resolved_traced, expect_offsets,
                "case {name} resolved offsets"
            );
        }
    }

    #[test]
    fn ec_descr_group_forced_before_tid_publication_is_restamped() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Private SizeDescr built the way `EC_DESCR_GROUP` is born while
        // `EXECUTION_CONTEXT_GC_TYPE_ID` is unpublished: STRUCT path-hash
        // cache key, truncated-key sentinel as `type_id`, headered GC
        // layout, vtable 0. A private cache is the only table that sees
        // this Arc, so the stamping helper and `register_unresolved_struct_tids`
        // (`gc.py init_size_descr`) never touch a process-global descriptor.
        let cache_key = majit_ir::descr::path_hash("executioncontext::ExecutionContext");
        let mut sd = majit_ir::descr::SimpleSizeDescr::new(
            u32::MAX,
            pyre_interpreter::EC_SIZE,
            cache_key as u32,
        );
        sd.set_cache_key(cache_key);
        assert!(
            cache_key > u32::MAX as u64,
            "struct_tid_is_unresolved requires a 64-bit cache key"
        );
        assert!(
            majit_ir::descr::struct_tid_is_unresolved(cache_key, sd.type_id()),
            "unpublished construction stores the truncated cache-key sentinel"
        );
        assert!(sd.is_gc_managed());
        assert!(!sd.headerless());
        let published_tid = 0x00EC_0001;
        super::restamp_size_descr_if_unresolved(&sd, published_tid);
        assert_eq!(sd.type_id(), published_tid);
        assert!(!majit_ir::descr::struct_tid_is_unresolved(
            cache_key,
            sd.type_id()
        ));
        let size: DescrRef = std::sync::Arc::new(sd);
        let mut gc = majit_ir::descr::GcCache::new();
        gc.register_keyed_size(majit_ir::descr::LLType::Struct(cache_key), size.clone());
        let minted_tid = 0x00EC_FFFF;
        let count = gc.register_unresolved_struct_tids(|_, _| minted_tid);
        assert_eq!(count, 0);
        assert_eq!(
            size.as_size_descr()
                .expect("private EC SizeDescr")
                .type_id(),
            published_tid
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_codewriter_box_payload_fields_to_group() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        // A codewriter-lowered body reads a box payload through the producer's
        // struct-layout descr: `W_IntObject` is modeled with a header, so its
        // `intval` lands at `index_in_parent` = 2.  The walker materializes the
        // same box through the single-field `W_*_DESCR_GROUP` (`index` = 0).
        // The bridge must return the group entry so the optimizer's
        // identity-keyed virtual-field cache matches the box-creation descr.
        for (owner, name, expected, ty) in [
            ("W_IntObject", "intval", int_intval_descr(), Type::Int),
            (
                "pyre_object::intobject::W_IntObject",
                "intval",
                int_intval_descr(),
                Type::Int,
            ),
            ("W_BoolObject", "intval", bool_intval_descr(), Type::Int),
            (
                "W_FloatObject",
                "floatval",
                float_floatval_descr(),
                Type::Float,
            ),
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset: 16,
                field_size: 8,
                field_type: ty,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(2),
                parent: None,
                name: name.into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, &expected),
                "{owner}.{name} must bridge to the canonical group entry Arc",
            );
        }
    }

    /// A `PyObject.w_class` `BhDescr` describing the same access as the
    /// canonical header descr (`fielddescrof` / `canonical_field_owner`).
    fn w_class_bh(owner: &str, field_size: usize) -> majit_jitcode::jitcode::BhDescr {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        BhDescr::Field {
            offset: pyre_object::pyobject::W_CLASS_OFFSET,
            field_size,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Signed,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            // slot 0 is `ob_type`; `w_class` is slot 1 of the header.
            index_in_parent: Some(1),
            parent: None,
            name: "w_class".into(),
            owner: owner.into(),
            load_is_acquire: false,
            store_is_release: false,
        }
    }

    /// The shared `PyObject` header's `w_class` is one Arc (`descr.py`
    /// `get_field_descr(gccache, PyObject, "w_class")`) at the reserved
    /// walker index. The Python class is mapdict-mutable
    /// (`BaseUserClassMapdict.setclass`); typeptr stays the allocation
    /// vtable (`rclass.py OBJECT` is immutable, not `?`).
    #[test]
    fn w_class_descr_is_mutable_with_reserved_index() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = w_class_descr();
        assert!(descr.as_field_descr().is_some_and(|f| f.is_w_class()));
        assert!(!descr.is_always_pure());
        assert!(!descr.is_quasi_immutable());
        assert_eq!(descr.index(), OBJECT_W_CLASS_INDEX);
    }

    /// `descr.py get_field_descr` first-wins: `get_field_descr_declaring`
    /// stores the shared leaf and does not replace a cache occupant.
    #[test]
    fn w_class_descr_registers_without_replacing_a_cached_row() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{LLType, gc_cache, path_hash};
        let _ = w_class_descr();
        let gc = gc_cache().lock();
        let key = LLType::Struct(path_hash("pyobject::PyObject"));
        assert!(
            gc._cache_field
                .get(&key)
                .and_then(|inner| inner.get("w_class"))
                .is_some(),
            "pyobject::PyObject must have a w_class cache row"
        );
    }

    #[test]
    fn make_descr_from_bh_size_and_kind0_parent_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        {
            // make_descr_from_bh_size_reuses_declared_int_group
            let bh = BhDescr::Size {
                size: std::mem::size_of::<pyre_object::intobject::W_IntObject>(),
                type_id: majit_ir::descr::path_hash("intobject::W_IntObject"),
                vtable: 1,
                owner: "intobject::W_IntObject".into(),
                is_gc_managed: true,
                all_fielddescrs: vec![majit_jitcode::jitcode::BhFieldSpec {
                    index: 0,
                    field_key: "intval".into(),
                    declaring_struct_key: 0,
                    name: "W_IntObject.intval".into(),
                    offset: 16,
                    field_size: 8,
                    field_type: Type::Int,
                    field_flag: ArrayFlag::Signed,
                    is_field_signed: true,
                    is_immutable: true,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: None,
                    load_is_acquire: false,
                    store_is_release: false,
                }],
            };
            let descr = make_descr_from_bh(&bh);
            assert!(std::sync::Arc::ptr_eq(&descr, &w_int_size_descr()));
        }
        {
            // publish_kind0_parent_layout_inserts_an_undeclared_field_once
            use majit_jitcode::jitcode::BhFieldSpec;

            let type_id = majit_ir::descr::path_hash("startup_probe::NotARealStruct");
            let spec = majit_jitcode::jitcode::BhSizeSpec {
                size: 16,
                type_id,
                vtable: 1,
                owner: String::new(),
                is_gc_managed: true,
                headerless: false,
                is_immutable: false,
                all_fielddescrs: vec![BhFieldSpec {
                    index: 0,
                    field_key: "probe".into(),
                    declaring_struct_key: 0,
                    name: "NotARealStruct.probe".into(),
                    offset: 8,
                    field_size: 8,
                    field_type: Type::Int,
                    field_flag: ArrayFlag::Signed,
                    is_field_signed: true,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: None,
                    load_is_acquire: false,
                    store_is_release: false,
                }],
            };
            publish_kind0_parent_layout(spec.clone());
            let key = majit_ir::descr::LLType::Struct(type_id);
            let first = majit_ir::descr::gc_cache()
                .lock()
                ._cache_field
                .get(&key)
                .and_then(|fields| fields.get("probe"))
                .cloned()
                .expect("undeclared parent layout publishes its field");
            publish_kind0_parent_layout(spec.clone());
            let second = majit_ir::descr::gc_cache()
                .lock()
                ._cache_field
                .get(&key)
                .and_then(|fields| fields.get("probe"))
                .cloned()
                .expect("second publish keeps the field");
            assert!(std::sync::Arc::ptr_eq(&first, &second));
            assert!(kind0_size_already_published(type_id));
            assert!(!kind0_size_already_published(0));
            // Same field count as the cached size: the packed names are the
            // row `get_field_descr` already stored.
            assert!(kind0_layout_already_published(type_id, 1));
            assert!(!kind0_layout_already_published(type_id, 2));
            assert!(!kind0_layout_already_published(0, 1));
            // The miss path forces module user layouts once (`descr.py`
            // `get_size_descr`). Their size rows are already cached.
            for entry in MODULE_USER_LAYOUT_DESCR_GROUPS.iter() {
                let laid_out =
                    majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(entry.def_path));
                assert!(
                    majit_ir::descr::gc_cache()
                        .lock()
                        ._cache_size
                        .contains_key(&laid_out),
                    "{}",
                    entry.def_path
                );
            }
        }
    }

    /// A declared group that lists a subset still owns the STRUCT.
    /// Packed leftover names intern through `get_field_descr` so an
    /// EffectInfo member that names them resolves (`descr.py`).
    #[test]
    fn publish_kind0_parent_layout_interns_leftover_on_a_declared_subset() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::{ArrayFlag, SimpleFieldDescrSpec};
        use majit_ir::effectinfo::DescrSetMember;
        use majit_jitcode::jitcode::{BhFieldSpec, BhSizeSpec};

        let type_id = majit_ir::descr::path_hash("d1_leftover_probe::SubsetStruct");
        let listed = SimpleFieldDescrSpec {
            index: u32::MAX,
            field_key: "listed".into(),
            name: "SubsetStruct.listed".into(),
            offset: 0,
            field_size: 8,
            field_type: Type::Int,
            is_immutable: false,
            is_quasi_immutable: false,
            flag: ArrayFlag::Unsigned,
            virtualizable: false,
            is_class_word: Some(false),
            index_in_parent: 0,
            load_is_acquire: false,
            store_is_release: false,
        };
        let group = majit_ir::descr::make_simple_descr_group_keyed_with_headerless(
            u32::MAX,
            16,
            0,
            type_id,
            0,
            false,
            true,
            false,
            &[listed],
            &[],
        );
        let listed_descr = group.field_descrs[0].clone();
        let spec = BhSizeSpec {
            size: 16,
            type_id,
            vtable: 0,
            owner: "d1_leftover_probe::SubsetStruct".into(),
            is_gc_managed: false,
            headerless: true,
            is_immutable: false,
            all_fielddescrs: vec![
                BhFieldSpec {
                    index: 0,
                    field_key: "listed".into(),
                    declaring_struct_key: 0,
                    name: "SubsetStruct.listed".into(),
                    offset: 0,
                    field_size: 8,
                    field_type: Type::Int,
                    field_flag: ArrayFlag::Unsigned,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: Some(false),
                    load_is_acquire: false,
                    store_is_release: false,
                },
                BhFieldSpec {
                    index: 1,
                    field_key: "leftover".into(),
                    declaring_struct_key: 0,
                    name: "SubsetStruct.leftover".into(),
                    offset: 8,
                    field_size: 8,
                    field_type: Type::Int,
                    field_flag: ArrayFlag::Unsigned,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 1,
                    is_class_word: Some(false),
                    load_is_acquire: false,
                    store_is_release: false,
                },
            ],
        };
        publish_kind0_parent_layout(spec);
        let key = majit_ir::descr::LLType::Struct(type_id);
        let leftover = majit_ir::descr::gc_cache()
            .lock()
            ._cache_field
            .get(&key)
            .and_then(|fields| fields.get("leftover"))
            .cloned()
            .expect("leftover packed field interned under the declared STRUCT");
        let listed_after = majit_ir::descr::gc_cache()
            .lock()
            ._cache_field
            .get(&key)
            .and_then(|fields| fields.get("listed"))
            .cloned()
            .expect("listed field stays interned");
        assert!(std::sync::Arc::ptr_eq(&listed_after, &listed_descr));
        assert!(!std::sync::Arc::ptr_eq(&leftover, &listed_descr));
        assert_ne!(leftover.index(), listed_descr.index());
        let lookup = descr_from_set_member(&DescrSetMember::Field {
            struct_id: type_id,
            field_name: "leftover".into(),
        });
        let SetMemberLookup::Resolved(found) = lookup else {
            panic!("leftover EffectInfo member did not resolve uniquely");
        };
        let leftover_ref: DescrRef = leftover;
        assert!(std::sync::Arc::ptr_eq(&found, &leftover_ref));
    }

    fn g9s3_int_field(
        key: &str,
        declaring: u64,
        offset: usize,
        index: usize,
        name: &str,
    ) -> majit_jitcode::jitcode::BhFieldSpec {
        use majit_ir::descr::ArrayFlag;
        majit_jitcode::jitcode::BhFieldSpec {
            index: index as u32,
            field_key: key.into(),
            declaring_struct_key: declaring,
            name: name.into(),
            offset,
            field_size: 8,
            field_type: Type::Int,
            field_flag: ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: index,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    }

    fn g9s3_size(
        owner: &str,
        type_id: u64,
        size: usize,
        fields: Vec<majit_jitcode::jitcode::BhFieldSpec>,
    ) -> majit_jitcode::jitcode::BhSizeSpec {
        majit_jitcode::jitcode::BhSizeSpec {
            size,
            type_id,
            vtable: 0,
            owner: owner.into(),
            is_gc_managed: false,
            headerless: true,
            is_immutable: false,
            all_fielddescrs: fields,
        }
    }

    fn g9s3_cached(
        key: u64,
        name: &str,
    ) -> Option<std::sync::Arc<majit_ir::descr::SimpleFieldDescr>> {
        majit_ir::descr::gc_cache()
            .lock()
            ._cache_field
            .get(&majit_ir::descr::LLType::Struct(key))
            .and_then(|inner| inner.get(name))
            .cloned()
    }

    fn g9s3_assert_parent_child_cache(parent_id: u64, child_id: u64) {
        let parent_x = g9s3_cached(parent_id, "x").expect("Parent.x interned");
        assert!(
            g9s3_cached(child_id, "x").is_none(),
            "Child must not intern x"
        );
        assert!(
            g9s3_cached(child_id, "base.x").is_none(),
            "Child must not intern base.x"
        );
        let child_y = g9s3_cached(child_id, "y").expect("Child.y interned");
        let child_size = majit_ir::descr::gc_cache()
            .lock()
            ._cache_size
            .get(&majit_ir::descr::LLType::Struct(child_id))
            .cloned()
            .expect("Child SizeDescr");
        let listed = child_size
            .as_size_descr()
            .expect("SizeDescr")
            .all_fielddescrs();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].offset(), 0);
        assert_eq!(listed[0].index_in_parent(), 0);
        assert_eq!(listed[1].offset(), 8);
        assert_eq!(listed[1].index_in_parent(), 1);
        let parent_x_dyn: Arc<dyn FieldDescr> = parent_x;
        let child_y_dyn: Arc<dyn FieldDescr> = child_y;
        assert!(std::sync::Arc::ptr_eq(&listed[0], &parent_x_dyn));
        assert!(std::sync::Arc::ptr_eq(&listed[1], &child_y_dyn));
    }

    /// Kind-0 publication interned a packed `(Parent, x)` under Parent and
    /// listed that Arc first on Child (`get_field_descr`).
    #[test]
    fn g9s3_kind0_parent_owned_row_shares_parent_arc() {
        let parent_id = majit_ir::descr::path_hash("g9s3_k0_Parent");
        let child_id = majit_ir::descr::path_hash("g9s3_k0_Child");
        let parent = g9s3_size(
            "g9s3_k0_Parent",
            parent_id,
            8,
            vec![g9s3_int_field("x", 0, 0, 0, "g9s3_k0_Parent.x")],
        );
        let child = g9s3_size(
            "g9s3_k0_Child",
            child_id,
            16,
            vec![
                g9s3_int_field("x", parent_id, 0, 0, "g9s3_k0_Parent.x"),
                g9s3_int_field("y", 0, 8, 1, "g9s3_k0_Child.y"),
            ],
        );
        publish_kind0_parent_layout(parent);
        publish_kind0_parent_layout(child);
        g9s3_assert_parent_child_cache(parent_id, child_id);
    }

    /// Static borrowed publication keeps `declaring_struct_key` and interned
    /// the inherited row under Parent.
    #[test]
    fn g9s3_borrowed_parent_owned_row_shares_parent_arc() {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{StaticParentField, StaticParentLayout};

        let parent_id = majit_ir::descr::path_hash("g9s3_br_Parent");
        let child_id = majit_ir::descr::path_hash("g9s3_br_Child");
        let static_field = |key, declaring, offset, index, name| StaticParentField {
            index: index as u32,
            name,
            field_key: key,
            declaring_struct_key: declaring,
            offset,
            field_size: 8,
            field_type: Type::Int,
            field_flag: ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: index,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        };
        publish_borrowed_parent_layout(StaticParentLayout {
            size: 8,
            type_id: parent_id,
            vtable: 0,
            is_gc_managed: false,
            headerless: true,
            is_immutable: false,
            owner: "g9s3_br_Parent",
            fields: vec![static_field("x", 0, 0, 0, "g9s3_br_Parent.x")],
        });
        publish_borrowed_parent_layout(StaticParentLayout {
            size: 16,
            type_id: child_id,
            vtable: 0,
            is_gc_managed: false,
            headerless: true,
            is_immutable: false,
            owner: "g9s3_br_Child",
            fields: vec![
                static_field("x", parent_id, 0, 0, "g9s3_br_Parent.x"),
                static_field("y", 0, 8, 1, "g9s3_br_Child.y"),
            ],
        });
        g9s3_assert_parent_child_cache(parent_id, child_id);
    }

    /// Owned Size decode and `field_descr_from_bh_field` share Parent's Arc.
    #[test]
    fn g9s3_owned_decode_and_field_descr_from_bh_field_share_parent_arc() {
        use majit_jitcode::jitcode::BhDescr;

        let parent_id = majit_ir::descr::path_hash("g9s3_ow_Parent");
        let child_id = majit_ir::descr::path_hash("g9s3_ow_Child");
        let parent = g9s3_size(
            "g9s3_ow_Parent",
            parent_id,
            8,
            vec![g9s3_int_field("x", 0, 0, 0, "g9s3_ow_Parent.x")],
        );
        let child = g9s3_size(
            "g9s3_ow_Child",
            child_id,
            16,
            vec![
                g9s3_int_field("x", parent_id, 0, 0, "g9s3_ow_Parent.x"),
                g9s3_int_field("y", 0, 8, 1, "g9s3_ow_Child.y"),
            ],
        );
        let parent_size = make_descr_from_bh(&BhDescr::Size {
            size: parent.size,
            type_id: parent.type_id,
            vtable: parent.vtable,
            owner: parent.owner.clone(),
            all_fielddescrs: parent.all_fielddescrs.clone(),
            is_gc_managed: parent.is_gc_managed,
        });
        assert_eq!(
            parent_size
                .as_size_descr()
                .expect("Parent SizeDescr")
                .all_fielddescrs()
                .len(),
            1
        );
        let child_size = make_descr_from_bh(&BhDescr::Size {
            size: child.size,
            type_id: child.type_id,
            vtable: child.vtable,
            owner: child.owner.clone(),
            all_fielddescrs: child.all_fielddescrs.clone(),
            is_gc_managed: child.is_gc_managed,
        });
        assert_eq!(
            child_size
                .as_size_descr()
                .expect("Child SizeDescr")
                .all_fielddescrs()
                .len(),
            2
        );
        g9s3_assert_parent_child_cache(parent_id, child_id);

        let from_bh = field_descr_from_bh_field(&child.all_fielddescrs[0], Some(&child), Some(0));
        let parent_x = g9s3_cached(parent_id, "x").expect("Parent.x");
        let parent_x_ref: DescrRef = parent_x.clone();
        assert!(std::sync::Arc::ptr_eq(&from_bh, &parent_x_ref));

        let field_bh = make_descr_from_bh(&BhDescr::Field {
            offset: 0,
            field_size: 8,
            field_type: Type::Int,
            field_flag: majit_ir::descr::ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: Some(std::sync::Arc::new(child)),
            name: "x".into(),
            owner: "g9s3_ow_Child".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        let parent_x_ref: DescrRef = parent_x;
        assert!(std::sync::Arc::ptr_eq(&field_bh, &parent_x_ref));
    }

    /// A non-first nested STRUCT stays `(Child, "nested.x")`.
    #[test]
    fn g9s3_non_first_nested_stays_child_owned() {
        let nested_id = majit_ir::descr::path_hash("g9s3_nf_Nested");
        let child_id = majit_ir::descr::path_hash("g9s3_nf_Child");
        let child = g9s3_size(
            "g9s3_nf_Child",
            child_id,
            16,
            vec![
                g9s3_int_field("y", 0, 0, 0, "g9s3_nf_Child.y"),
                g9s3_int_field("nested.x", 0, 8, 1, "g9s3_nf_Child.nested.x"),
            ],
        );
        publish_kind0_parent_layout(child);
        assert!(g9s3_cached(child_id, "nested.x").is_some());
        assert!(g9s3_cached(child_id, "x").is_none());
        assert!(g9s3_cached(nested_id, "x").is_none());
        assert!(g9s3_cached(nested_id, "nested.x").is_none());
    }

    #[test]
    fn make_descr_from_bh_bridges_pyobject_w_class_to_the_walker_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        let canonical = w_class_descr();
        let width = canonical
            .as_field_descr()
            .expect("w_class descr")
            .field_size();
        let owner = "pyobject::PyObject";
        let descr = make_descr_from_bh(&w_class_bh(owner, width));
        assert!(
            std::sync::Arc::ptr_eq(&descr, &canonical),
            "{owner}.w_class must bridge to the walker's w_class descr Arc",
        );
    }

    /// `descr.py` `get_field_descr` is first-wins: a later request for
    /// `(PyObject, w_class)` with a different width still receives the
    /// cached descr. The special-case bridge declines on a width mismatch,
    /// then intern hits that same Arc.
    #[test]
    fn make_descr_from_bh_w_class_width_mismatch_keeps_interned_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        let canonical = w_class_descr();
        let narrower = canonical
            .as_field_descr()
            .expect("w_class descr")
            .field_size()
            / 2;
        let cached_width = canonical
            .as_field_descr()
            .expect("w_class descr")
            .field_size();

        let owner = "pyobject::PyObject";
        let descr = make_descr_from_bh(&w_class_bh(owner, narrower));
        assert!(
            std::sync::Arc::ptr_eq(&descr, &canonical),
            "{owner}.w_class must keep the interned descr on a width mismatch",
        );
        assert_eq!(
            descr.as_field_descr().map(|f| f.field_size()),
            Some(cached_width),
        );
    }

    #[test]
    fn gil_ready_descr_is_quasi_immutable_and_always_pure() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = gil_ready_descr();
        assert!(descr.is_quasi_immutable());
        assert!(descr.is_always_pure());
        assert!(
            std::sync::Arc::ptr_eq(
                &descr,
                &field_descr_from_group_named(&*GIL_READY_DESCR_GROUP, "gil_ready")
            ),
            "gil_ready must be the interned group row"
        );
        let field = descr.as_field_descr().expect("field descr");
        assert_eq!(field.offset(), 0);
        assert_eq!(field.field_size(), 8);
        assert_eq!(field.field_type(), Type::Int);
        assert_eq!(field.field_key(), "gil_ready");
        let mutate = mutate_descr_for_quasi_field(&descr).expect("gil_ready has mutate_gil_ready");
        assert!(std::sync::Arc::ptr_eq(&mutate, &gil_ready_mutate_descr()));
        assert_eq!(
            GIL_READY_DESCR_GROUP.size_descr.size(),
            std::mem::size_of::<pyre_object::gil_ready::GilReadyState>()
        );
        assert!(GIL_READY_DESCR_GROUP.size_descr.headerless());
        for (i, row) in GIL_READY_DESCR_GROUP.field_descrs.iter().enumerate() {
            assert_eq!(row.index_in_parent(), i, "{}", row.field_key());
        }
    }

    #[test]
    fn gil_ready_mutate_descr_offset_lands_on_the_static_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mutate = gil_ready_mutate_descr();
        let off = mutate.as_field_descr().expect("mutate descr").offset();
        let state = &raw const pyre_object::gil_ready::GIL_READY_STATE;
        let via = (state as *const u8).wrapping_add(off);
        // Field projection of `static mut` is a mutable-static place.
        let direct = unsafe { &raw const pyre_object::gil_ready::GIL_READY_STATE.mutate_gil_ready };
        assert_eq!(via, direct as *const u8);
    }

    #[test]
    fn make_descr_from_bh_bridges_gil_ready_to_the_quasi_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical = gil_ready_descr();
        let disabled = gil_disabled_descr();
        let disabled_offset = disabled.as_field_descr().expect("field descr").offset();
        assert_ne!(disabled_offset, 0);
        for (owner, name, offset, canonical) in [
            "GilReadyState",
            "gil_ready::GilReadyState",
            "pyre_object::gil_ready::GilReadyState",
        ]
        .into_iter()
        .flat_map(|owner| {
            [
                (owner, "gil_ready", 0, &canonical),
                (owner, "gil_disabled", disabled_offset, &disabled),
            ]
        }) {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: None,
                name: name.into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, canonical),
                "{owner}.{name} must bridge to the quasi descr",
            );
        }

        let narrow = make_descr_from_bh(&BhDescr::Field {
            offset: 0,
            field_size: 4,
            field_type: Type::Int,
            field_flag: ArrayFlag::Signed,
            is_field_signed: true,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "gil_ready".into(),
            owner: "GilReadyState".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            !std::sync::Arc::ptr_eq(&narrow, &canonical),
            "a 4-byte spelling must not bridge onto the 8-byte cell",
        );
    }

    #[test]
    fn descr_from_set_member_bridges_gil_ready() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (field_name, canonical) in [
            ("gil_ready", gil_ready_descr()),
            ("mutate_gil_ready", gil_ready_mutate_descr()),
            ("gil_disabled", gil_disabled_descr()),
            ("mutate_gil_disabled", gil_disabled_mutate_descr()),
        ] {
            let lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
                struct_id: majit_ir::descr::path_hash("pyre_object::gil_ready::GilReadyState"),
                field_name: field_name.into(),
            });
            let SetMemberLookup::Resolved(descr) = lookup else {
                panic!("{field_name} Field member must resolve");
            };
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{field_name} Field member must bridge to the group row",
            );
        }
    }

    #[test]
    fn module_dict_mutate_version_descr_is_pointer_sized_ref() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = module_dict_mutate_version_descr();
        let field = descr.as_field_descr().expect("field descr");
        let offset = pyre_object::celldict::MODULE_DICT_MUTATE_VERSION_OFFSET;
        assert_eq!(field.offset(), offset);
        assert_eq!(field.field_size(), WORD);
        assert_eq!(field.field_type(), Type::Ref);
        assert_eq!(field.field_key(), "mutate_version");
    }

    #[test]
    fn module_dict_strategy_field_descrs_have_parent_and_index() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        let version = module_dict_version_descr();
        let mutate = module_dict_mutate_version_descr();
        let version_field = version.as_field_descr().expect("version field descr");
        let mutate_field = mutate.as_field_descr().expect("mutate_version field descr");
        let version_parent = version_field
            .get_parent_descr()
            .expect("version parent SizeDescr");
        let mutate_parent = mutate_field
            .get_parent_descr()
            .expect("mutate_version parent SizeDescr");
        assert!(
            std::sync::Arc::ptr_eq(version_parent, mutate_parent),
            "both fields share the ModuleDictStrategy SizeDescr",
        );
        assert_eq!(
            version_parent.as_size_descr().map(|sd| sd.size()),
            Some(core::mem::size_of::<
                pyre_object::celldict::ModuleDictStrategy,
            >()),
        );
        assert_eq!(
            version_parent.as_size_descr().map(|sd| sd.vtable()),
            Some(&pyre_object::celldict::module_dict_class::VTABLE as *const _ as usize),
        );
        let caches_size = core::mem::size_of::<
            parking_lot::Mutex<Option<pyre_object::celldict::GlobalCacheRegistry>>,
        >();
        assert_eq!(version_field.index_in_parent(), 0);
        let caches = &MODULE_DICT_STRATEGY_DESCR_GROUP.field_descrs[1];
        assert_eq!(caches.field_key(), "caches");
        assert_eq!(
            caches.offset(),
            core::mem::offset_of!(pyre_object::celldict::ModuleDictStrategy, caches),
        );
        assert_eq!(caches.field_type(), Type::Int);
        assert_eq!(caches.field_size(), caches_size);
        assert_eq!(caches.field_flag(), ArrayFlag::Struct);
        assert_eq!(caches.index_in_parent(), 1);
        assert_eq!(mutate_field.index_in_parent(), 2);
        let mutate_lock = &MODULE_DICT_STRATEGY_DESCR_GROUP.field_descrs[3];
        assert_eq!(mutate_lock.field_key(), "mutate_version_lock");
        assert_eq!(mutate_lock.index_in_parent(), 3);
        for (i, descr) in MODULE_DICT_STRATEGY_DESCR_GROUP
            .field_descrs
            .iter()
            .enumerate()
        {
            assert_eq!(descr.index_in_parent(), i, "{}", descr.field_key());
        }
        assert_ne!(version.index(), 0);
        assert!(
            (FIELD_DESCR_TAG..ARRAY_DESCR_TAG).contains(&version.index())
                || (version.index() >> 24) >= 0x40,
            "interned or reserved HeapCache id, got {:#x}",
            version.index()
        );
        assert!(version.is_quasi_immutable());
        assert!(version.is_always_pure());
        assert_eq!(
            version_field.offset(),
            core::mem::offset_of!(pyre_object::celldict::ModuleDictStrategy, version),
        );
        assert_eq!(version_field.field_size(), 8);
        assert_eq!(version_field.field_type(), Type::Ref);
    }

    /// `heaptracker.setup_cache_gcstruct2vtable` has a row for every strategy
    /// class, and `get_size_descr` reads it, so a mint without a vtable is
    /// still an object. A strategy has no app-level class, so its class table
    /// answers no `w_class`.
    #[test]
    fn dict_strategy_classes_publish_their_class_tables() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        let mut paths = Vec::new();
        pyre_object::lltype::for_each_instance_repr_class(|class| {
            let (_, stripped) = class.struct_path.split_once("::").expect("crate path");
            let vtable = class.vtable as *const _ as usize;
            let key = majit_ir::descr::path_hash(stripped);
            let published = majit_ir::descr::gc_cache()
                .lock()
                ._cache_gcstruct2vtable
                .get(&key)
                .map(|(vtable, _)| *vtable);
            assert_eq!(published, Some(vtable), "{stripped}");
            assert_eq!(w_class_obj_for_vtable(vtable), None, "{stripped}");
            paths.push(stripped);
        });
        for path in [
            "celldict::ModuleDictStrategy",
            "dictmultiobject::EmptyDictStrategy",
            "dictmultiobject::EmptyKwargsDictStrategy",
            "objspace::std::classdict::ClassDictStrategy",
            "objspace::std::mapdict::MapDictStrategy",
        ] {
            assert!(paths.contains(&path), "{path}: {paths:?}");
        }
    }

    #[test]
    fn map_node_classes_publish_their_class_tables() {
        let _test_gil = crate::TestGilGuard::acquire();
        publish_pyre_class_vtables();
        for (path, vtable) in [
            (
                "mapdict::AbstractAttribute",
                &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize,
            ),
            (
                "mapdict::Terminator",
                &pyre_object::mapdict::TERMINATOR_CLASS as *const _ as usize,
            ),
            (
                "mapdict::DictTerminator",
                &pyre_object::mapdict::DICT_TERMINATOR_CLASS as *const _ as usize,
            ),
            (
                "mapdict::NoDictTerminator",
                &pyre_object::mapdict::NO_DICT_TERMINATOR_CLASS as *const _ as usize,
            ),
            (
                "mapdict::DevolvedDictTerminator",
                &pyre_object::mapdict::DEVOLVED_DICT_TERMINATOR_CLASS as *const _ as usize,
            ),
            (
                "mapdict::PlainAttribute",
                &pyre_object::mapdict::PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
            ),
            (
                "mapdict::UnboxedPlainAttribute",
                &pyre_object::mapdict::UNBOXED_PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
            ),
        ] {
            let key = majit_ir::descr::path_hash(path);
            let published = majit_ir::descr::gc_cache()
                .lock()
                ._cache_gcstruct2vtable
                .get(&key)
                .map(|(vtable, _)| *vtable);
            assert_eq!(published, Some(vtable), "{path}");
        }
    }

    #[test]
    fn dict_strategy_base_has_its_own_class_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        let group = &*DICT_STRATEGY_DESCR_GROUP;
        let size = group.size_descr.as_ref();
        assert_eq!(
            size.size(),
            core::mem::size_of::<pyre_object::dictstrategy::DictStrategy>()
        );
        assert!(size.is_object());
        assert_eq!(
            size.vtable(),
            &pyre_object::dictstrategy::DICT_STRATEGY_CLASS as *const _ as usize
        );
        assert!(size.all_fielddescrs().is_empty());
        assert_eq!(size.headerless(), size.type_id() == 0);
        let typeptr = &group.field_descrs[0];
        assert!(typeptr.is_typeptr());
        assert_eq!(typeptr.offset(), 0);
        assert_eq!(typeptr.field_size(), WORD);
        assert_eq!(typeptr.field_type(), Type::Int);
        assert!(typeptr.is_always_pure());
    }

    #[test]
    fn w_module_dict_mstrategy_is_quasi_on_an_object_parent() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mstrategy = module_dict_object_mstrategy_descr();
        let mutate = module_dict_object_mutate_mstrategy_descr();
        let mstrategy_field = mstrategy.as_field_descr().expect("mstrategy field descr");
        let mutate_field = mutate
            .as_field_descr()
            .expect("mutate_mstrategy field descr");
        let mstrategy_parent = mstrategy_field
            .get_parent_descr()
            .expect("mstrategy parent SizeDescr");
        let mutate_parent = mutate_field
            .get_parent_descr()
            .expect("mutate_mstrategy parent SizeDescr");
        assert!(
            std::sync::Arc::ptr_eq(mstrategy_parent, mutate_parent),
            "both fields share the W_ModuleDictObject SizeDescr",
        );
        let sd = mstrategy_parent.as_size_descr().expect("size descr");
        assert!(sd.is_object());
        assert_eq!(sd.type_id(), W_MODULE_DICT_GC_TYPE_ID);
        assert_eq!(
            sd.vtable(),
            &pyre_object::dictmultiobject::MODULE_DICT_TYPE as *const _ as usize,
        );
        assert_eq!(
            sd.size(),
            pyre_object::dictmultiobject::W_MODULE_DICT_OBJECT_SIZE,
        );
        assert!(mstrategy.is_quasi_immutable());
        assert!(mstrategy.is_always_pure());
        assert_eq!(
            mstrategy_field.offset(),
            core::mem::offset_of!(pyre_object::dictmultiobject::W_ModuleDictObject, mstrategy),
        );
        assert_eq!(mstrategy_field.field_type(), Type::Ref);
        assert_eq!(
            mutate_field.offset(),
            core::mem::offset_of!(
                pyre_object::dictmultiobject::W_ModuleDictObject,
                mutate_mstrategy
            ),
        );
        let found = mutate_descr_for_quasi_field(&mstrategy).expect("mutate_mstrategy sibling");
        assert!(
            std::sync::Arc::ptr_eq(&found, &mutate),
            "mutate_descr_for_quasi_field must return the group mutate_mstrategy row",
        );
    }

    /// The strategy pin and the read inside the dispatch body are one field:
    /// `heapcache.py` keys `getfield` by the descr index, so a second index
    /// would read the promoted strategy again.
    #[test]
    fn dict_strategy_pin_reads_the_field_the_dispatch_reads() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let pin = dict_dstrategy_descr();
        let body = make_descr_from_bh(&BhDescr::Field {
            offset: core::mem::offset_of!(pyre_object::dictmultiobject::W_DictObject, dstrategy),
            field_size: WORD,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(1),
            parent: None,
            name: "dstrategy".into(),
            owner: "dictmultiobject::W_DictObject".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert_eq!(pin.index(), body.index());
        assert_eq!(
            pin.as_field_descr().expect("field descr").field_type(),
            Type::Ref
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_module_dict_mutate_version() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical = module_dict_mutate_version_descr();
        let offset = pyre_object::celldict::MODULE_DICT_MUTATE_VERSION_OFFSET;
        for owner in [
            "ModuleDictStrategy",
            "celldict::ModuleDictStrategy",
            "pyre_object::celldict::ModuleDictStrategy",
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset,
                field_size: WORD,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: None,
                name: "mutate_version".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{owner}.mutate_version must bridge to the Type::Ref descr",
            );
        }

        let narrow = make_descr_from_bh(&BhDescr::Field {
            offset,
            field_size: WORD / 2,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "mutate_version".into(),
            owner: "ModuleDictStrategy".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            !std::sync::Arc::ptr_eq(&narrow, &canonical),
            "a size that is not the pointer word does not bridge",
        );
    }

    #[test]
    fn module_w_dict_descr_is_always_pure() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = module_w_dict_descr();
        let field = descr.as_field_descr().expect("Module.w_dict field descr");
        assert!(descr.is_always_pure());
        assert!(!descr.is_quasi_immutable());
        assert_eq!(field.field_key(), "w_dict");
        assert_eq!(
            field.offset(),
            core::mem::offset_of!(pyre_object::module::Module, w_dict),
        );
        assert_eq!(field.field_size(), WORD);
        assert_eq!(field.field_type(), Type::Ref);
        let parent = field
            .get_parent_descr()
            .expect("Module.w_dict must retain its parent SizeDescr");
        assert_eq!(
            parent.as_size_descr().map(|sd| sd.size()),
            Some(pyre_object::module::W_MODULE_OBJECT_SIZE),
        );
        assert_eq!(
            parent.as_size_descr().map(|sd| sd.type_id()),
            Some(W_MODULE_GC_TYPE_ID),
        );
    }

    #[test]
    fn module_dict_object_mstrategy_descr_is_quasi_immutable() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mstrategy = module_dict_object_mstrategy_descr();
        let mutate = module_dict_object_mutate_mstrategy_descr();
        let mstrategy_field = mstrategy.as_field_descr().expect("mstrategy field descr");
        let mutate_field = mutate
            .as_field_descr()
            .expect("mutate_mstrategy field descr");
        let mstrategy_parent = mstrategy_field
            .get_parent_descr()
            .expect("mstrategy parent SizeDescr");
        let mutate_parent = mutate_field
            .get_parent_descr()
            .expect("mutate_mstrategy parent SizeDescr");
        assert!(
            std::sync::Arc::ptr_eq(mstrategy_parent, mutate_parent),
            "both fields share the W_ModuleDictObject SizeDescr",
        );
        assert_eq!(
            mstrategy_parent.as_size_descr().map(|sd| sd.size()),
            Some(pyre_object::dictmultiobject::W_MODULE_DICT_OBJECT_SIZE),
        );
        assert!(mstrategy.is_quasi_immutable());
        assert!(mstrategy.is_always_pure());
        assert!(!mutate.is_quasi_immutable());
        assert_eq!(mstrategy_field.field_key(), "mstrategy");
        assert_eq!(
            mstrategy_field.offset(),
            core::mem::offset_of!(pyre_object::dictmultiobject::W_ModuleDictObject, mstrategy),
        );
        assert_eq!(mstrategy_field.field_size(), WORD);
        assert_eq!(mstrategy_field.field_type(), Type::Ref);
        assert_eq!(mutate_field.field_key(), "mutate_mstrategy");
        assert_eq!(
            mutate_field.offset(),
            core::mem::offset_of!(
                pyre_object::dictmultiobject::W_ModuleDictObject,
                mutate_mstrategy
            ),
        );
        assert_eq!(mutate_field.field_size(), WORD);
        assert_eq!(mutate_field.field_type(), Type::Ref);
        let mutate_lock = module_dict_object_field_descr("mutate_mstrategy_lock");
        let mutate_lock_field = mutate_lock
            .as_field_descr()
            .expect("mutate_mstrategy_lock field descr");
        assert_eq!(mutate_lock_field.field_key(), "mutate_mstrategy_lock");
        assert_eq!(
            mutate_lock_field.offset(),
            core::mem::offset_of!(
                pyre_object::dictmultiobject::W_ModuleDictObject,
                mutate_mstrategy_lock
            ),
        );
        assert!(std::sync::Arc::ptr_eq(
            &mutate_descr_for_quasi_field(&mstrategy).expect("parent lookup of mutate_mstrategy"),
            &mutate
        ));
        assert_eq!(
            W_MODULE_DICT_DESCR_GROUP.field_descrs[1].field_key(),
            "mstrategy"
        );
        assert_eq!(
            W_MODULE_DICT_DESCR_GROUP.field_descrs[3].field_key(),
            "mutate_mstrategy"
        );
        assert_eq!(
            W_MODULE_DICT_DESCR_GROUP.field_descrs[4].field_key(),
            "mutate_mstrategy_lock"
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_module_dict_object_mstrategy() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical = module_dict_object_mstrategy_descr();
        let offset =
            core::mem::offset_of!(pyre_object::dictmultiobject::W_ModuleDictObject, mstrategy);
        for owner in [
            "W_ModuleDictObject",
            "dictmultiobject::W_ModuleDictObject",
            "pyre_object::dictmultiobject::W_ModuleDictObject",
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset,
                field_size: WORD,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(1),
                parent: None,
                name: "mstrategy".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{owner}.mstrategy must bridge to the quasi descr",
            );
            assert!(descr.is_quasi_immutable());
        }
    }

    #[test]
    fn make_descr_from_bh_bridges_module_dict_object_mutate_mstrategy() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical = module_dict_object_mutate_mstrategy_descr();
        let offset = core::mem::offset_of!(
            pyre_object::dictmultiobject::W_ModuleDictObject,
            mutate_mstrategy
        );
        for owner in [
            "W_ModuleDictObject",
            "dictmultiobject::W_ModuleDictObject",
            "pyre_object::dictmultiobject::W_ModuleDictObject",
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset,
                field_size: WORD,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: None,
                name: "mutate_mstrategy".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{owner}.mutate_mstrategy must bridge to the Type::Ref descr",
            );
        }

        let narrow = make_descr_from_bh(&BhDescr::Field {
            offset,
            field_size: WORD / 2,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Pointer,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "mutate_mstrategy".into(),
            owner: "W_ModuleDictObject".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            !std::sync::Arc::ptr_eq(&narrow, &canonical),
            "a size that is not the pointer word does not bridge",
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_module_dict_version() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical = module_dict_version_descr();
        let offset = core::mem::offset_of!(pyre_object::celldict::ModuleDictStrategy, version);
        for owner in [
            "ModuleDictStrategy",
            "celldict::ModuleDictStrategy",
            "pyre_object::celldict::ModuleDictStrategy",
        ] {
            let descr = make_descr_from_bh(&BhDescr::Field {
                offset,
                field_size: 8,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(0),
                parent: None,
                name: "version".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{owner}.version must bridge to the quasi descr",
            );
        }

        let narrow = make_descr_from_bh(&BhDescr::Field {
            offset,
            field_size: 4,
            field_type: Type::Int,
            field_flag: ArrayFlag::Unsigned,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "version".into(),
            owner: "ModuleDictStrategy".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            !std::sync::Arc::ptr_eq(&narrow, &canonical),
            "a 4-byte spelling must not bridge onto the 8-byte version cell",
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_function_code_and_mutate_code() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical_code = function_code_descr();
        let canonical_mutate = function_mutate_descr_for_field(&canonical_code)
            .expect("Function.code has mutate_code");
        let code_offset = pyre_interpreter::function::FUNCTION_CODE_OFFSET;
        let mutate_offset = pyre_interpreter::function::FUNCTION_MUTATE_CODE_OFFSET;
        for owner in [
            "Function",
            "function::Function",
            "pyre_interpreter::function::Function",
        ] {
            for name in ["code", "Function.code"] {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset: code_offset,
                    field_size: WORD,
                    field_type: Type::Ref,
                    field_flag: ArrayFlag::Pointer,
                    is_field_signed: false,
                    is_immutable: true,
                    is_quasi_immutable: true,
                    index_in_parent: Some(0),
                    parent: None,
                    name: name.into(),
                    owner: owner.into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, &canonical_code),
                    "{owner}.{name} must bridge to Function.code"
                );
            }
            for name in ["mutate_code", "Function.mutate_code"] {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset: mutate_offset,
                    field_size: WORD,
                    field_type: Type::Ref,
                    field_flag: ArrayFlag::Pointer,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: Some(0),
                    parent: None,
                    name: name.into(),
                    owner: owner.into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, &canonical_mutate),
                    "{owner}.{name} must bridge to Function.mutate_code"
                );
            }
        }

        let nested = make_descr_from_bh(&BhDescr::Field {
            offset: mutate_offset,
            field_size: 2 * WORD,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Struct,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "mutate_code".into(),
            owner: "Function".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            std::sync::Arc::ptr_eq(&nested, &canonical_mutate),
            "a two-word STRUCT spelling must still bridge onto Function.mutate_code"
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_type_version_tag_and_w_name() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        let canonical_version = type_version_tag_descr();
        let canonical_name = type_name_obj_descr();
        let canonical_mutate_version = type_mutate_version_tag_descr();
        let canonical_mutate_name = type_mutate_w_name_descr();
        let canonical_mutate_mro = type_mutate_mro_w_descr();
        let version_offset =
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, version_tag);
        let name_offset = core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, w_name);
        let mutate_version_offset =
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, mutate_version_tag);
        let mutate_name_offset =
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, mutate_w_name);
        let mutate_mro_offset =
            core::mem::offset_of!(pyre_object::typeobject::W_TypeObject, mutate_mro_w);
        for owner in [
            "W_TypeObject",
            "typeobject::W_TypeObject",
            "pyre_object::typeobject::W_TypeObject",
        ] {
            let version = make_descr_from_bh(&BhDescr::Field {
                offset: version_offset,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Unsigned,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: true,
                index_in_parent: Some(0),
                parent: None,
                name: "version_tag".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&version, &canonical_version),
                "{owner}.version_tag must bridge to the group row"
            );
            let name = make_descr_from_bh(&BhDescr::Field {
                offset: name_offset,
                field_size: WORD,
                field_type: Type::Ref,
                field_flag: ArrayFlag::Pointer,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: true,
                index_in_parent: Some(0),
                parent: None,
                name: "w_name".into(),
                owner: owner.into(),
                load_is_acquire: false,
                store_is_release: false,
            });
            assert!(
                std::sync::Arc::ptr_eq(&name, &canonical_name),
                "{owner}.w_name must bridge to the group row"
            );
            for (name, offset, canonical) in [
                (
                    "mutate_version_tag",
                    mutate_version_offset,
                    &canonical_mutate_version,
                ),
                ("mutate_w_name", mutate_name_offset, &canonical_mutate_name),
                ("mutate_mro_w", mutate_mro_offset, &canonical_mutate_mro),
            ] {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset,
                    field_size: WORD,
                    field_type: Type::Ref,
                    field_flag: ArrayFlag::Pointer,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: Some(0),
                    parent: None,
                    name: name.into(),
                    owner: owner.into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, canonical),
                    "{owner}.{name} must bridge to the group mutate row"
                );
            }
        }

        let nested = make_descr_from_bh(&BhDescr::Field {
            offset: mutate_version_offset,
            field_size: 2 * WORD,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Struct,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "mutate_version_tag".into(),
            owner: "W_TypeObject".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            std::sync::Arc::ptr_eq(&nested, &canonical_mutate_version),
            "a two-word STRUCT spelling must still bridge onto mutate_version_tag"
        );
    }

    #[test]
    fn descr_from_set_member_bridges_type_version_tag_and_w_name() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (field_name, canonical) in [
            ("version_tag", type_version_tag_descr()),
            ("w_name", type_name_obj_descr()),
            ("mutate_version_tag", type_mutate_version_tag_descr()),
            ("mutate_w_name", type_mutate_w_name_descr()),
            ("mutate_mro_w", type_mutate_mro_w_descr()),
        ] {
            let lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
                struct_id: majit_ir::descr::path_hash("typeobject::W_TypeObject"),
                field_name: field_name.into(),
            });
            let SetMemberLookup::Resolved(descr) = lookup else {
                panic!("{field_name} Field member must resolve");
            };
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{field_name} Field member must bridge to the group row"
            );
        }
    }

    #[test]
    fn make_descr_from_bh_bridges_mapdict_quasi_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;
        use pyre_object::mapdict::{
            CachedAttributeHolder, PlainAttribute, Terminator, UnboxedPlainAttribute,
        };

        let cases: &[(&[&str], &str, usize, usize, Type, bool, DescrRef)] = &[
            (
                &[
                    "mapdict::Terminator",
                    "pyre_object::mapdict::Terminator",
                    "objspace::std::mapdict::Terminator",
                ],
                "allow_unboxing",
                core::mem::offset_of!(Terminator, allow_unboxing),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                true,
                terminator_allow_unboxing_descr(),
            ),
            (
                &[
                    "mapdict::Terminator",
                    "pyre_object::mapdict::Terminator",
                    "objspace::std::mapdict::Terminator",
                ],
                "mutate_allow_unboxing",
                core::mem::offset_of!(Terminator, mutate_allow_unboxing),
                WORD,
                Type::Ref,
                false,
                terminator_mutate_allow_unboxing_descr(),
            ),
            (
                &[
                    "mapdict::PlainAttribute",
                    "pyre_object::mapdict::PlainAttribute",
                ],
                "ever_mutated",
                core::mem::offset_of!(PlainAttribute, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                true,
                plain_attribute_ever_mutated_descr(),
            ),
            (
                &[
                    "mapdict::PlainAttribute",
                    "pyre_object::mapdict::PlainAttribute",
                ],
                "mutate_ever_mutated",
                core::mem::offset_of!(PlainAttribute, mutate_ever_mutated),
                WORD,
                Type::Ref,
                false,
                plain_attribute_mutate_ever_mutated_descr(),
            ),
            (
                &[
                    "mapdict::UnboxedPlainAttribute",
                    "pyre_object::mapdict::UnboxedPlainAttribute",
                ],
                "ever_mutated",
                core::mem::offset_of!(UnboxedPlainAttribute, base)
                    + core::mem::offset_of!(PlainAttribute, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                true,
                unboxed_plain_attribute_ever_mutated_descr(),
            ),
            (
                &[
                    "mapdict::UnboxedPlainAttribute",
                    "pyre_object::mapdict::UnboxedPlainAttribute",
                ],
                "mutate_ever_mutated",
                core::mem::offset_of!(UnboxedPlainAttribute, base)
                    + core::mem::offset_of!(PlainAttribute, mutate_ever_mutated),
                WORD,
                Type::Ref,
                false,
                unboxed_plain_attribute_mutate_ever_mutated_descr(),
            ),
            (
                &[
                    "mapdict::CachedAttributeHolder",
                    "pyre_object::mapdict::CachedAttributeHolder",
                ],
                "attr",
                core::mem::offset_of!(CachedAttributeHolder, attr),
                core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::MapRef>>(),
                Type::Ref,
                true,
                holder_attr_descr(),
            ),
            (
                &[
                    "mapdict::CachedAttributeHolder",
                    "pyre_object::mapdict::CachedAttributeHolder",
                ],
                "mutate_attr",
                core::mem::offset_of!(CachedAttributeHolder, mutate_attr),
                WORD,
                Type::Ref,
                false,
                holder_mutate_attr_descr(),
            ),
            (
                &[
                    "mapdict::CachedAttributeHolder",
                    "pyre_object::mapdict::CachedAttributeHolder",
                ],
                "typ",
                core::mem::offset_of!(CachedAttributeHolder, typ),
                core::mem::size_of::<std::cell::Cell<pyre_object::mapdict::UnboxType>>(),
                Type::Ref,
                true,
                holder_typ_descr(),
            ),
            (
                &[
                    "mapdict::CachedAttributeHolder",
                    "pyre_object::mapdict::CachedAttributeHolder",
                ],
                "mutate_typ",
                core::mem::offset_of!(CachedAttributeHolder, mutate_typ),
                WORD,
                Type::Ref,
                false,
                holder_mutate_typ_descr(),
            ),
        ];
        for (owners, name, offset, field_size, field_type, is_quasi, canonical) in cases {
            let flag = if *field_type == Type::Ref {
                ArrayFlag::Pointer
            } else {
                ArrayFlag::Unsigned
            };
            for owner in *owners {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset: *offset,
                    field_size: *field_size,
                    field_type: *field_type,
                    field_flag: flag,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: *is_quasi,
                    index_in_parent: Some(0),
                    parent: None,
                    name: (*name).into(),
                    owner: (*owner).into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, canonical),
                    "{owner}.{name} must bridge to the group row"
                );
            }
        }

        let nested = make_descr_from_bh(&BhDescr::Field {
            offset: core::mem::offset_of!(Terminator, mutate_allow_unboxing),
            field_size: 2 * WORD,
            field_type: Type::Ref,
            field_flag: ArrayFlag::Struct,
            is_field_signed: false,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: Some(0),
            parent: None,
            name: "mutate_allow_unboxing".into(),
            owner: "mapdict::Terminator".into(),
            load_is_acquire: false,
            store_is_release: false,
        });
        assert!(
            std::sync::Arc::ptr_eq(&nested, &terminator_mutate_allow_unboxing_descr()),
            "a two-word STRUCT spelling must still bridge onto mutate_allow_unboxing"
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_d24_quasi_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;
        use pyre_interpreter::module::sys::vm::AuditHolder;
        use pyre_object::nestedscope::CellFamily;

        let cases: &[(&[&str], &str, usize, usize, Type, bool, DescrRef)] = &[
            (
                &[
                    "nestedscope::CellFamily",
                    "pyre_object::nestedscope::CellFamily",
                ],
                "ever_mutated",
                core::mem::offset_of!(CellFamily, ever_mutated),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                true,
                cell_family_ever_mutated_descr(),
            ),
            (
                &[
                    "nestedscope::CellFamily",
                    "pyre_object::nestedscope::CellFamily",
                ],
                "mutate_ever_mutated",
                core::mem::offset_of!(CellFamily, mutate_ever_mutated),
                WORD,
                Type::Ref,
                false,
                cell_family_mutate_ever_mutated_descr(),
            ),
            (
                &[
                    "module::sys::vm::AuditHolder",
                    "pyre_interpreter::module::sys::vm::AuditHolder",
                ],
                "hooks_armed",
                core::mem::offset_of!(AuditHolder, hooks_armed),
                core::mem::size_of::<std::cell::Cell<bool>>(),
                Type::Int,
                true,
                audit_holder_hooks_descr(),
            ),
            (
                &[
                    "module::sys::vm::AuditHolder",
                    "pyre_interpreter::module::sys::vm::AuditHolder",
                ],
                "mutate_hooks_armed",
                core::mem::offset_of!(AuditHolder, mutate_hooks_armed),
                WORD,
                Type::Ref,
                false,
                audit_holder_mutate_hooks_armed_descr(),
            ),
            (
                &[
                    "GilReadyState",
                    "gil_ready::GilReadyState",
                    "pyre_object::gil_ready::GilReadyState",
                ],
                "gil_ready",
                0,
                8,
                Type::Int,
                true,
                gil_ready_descr(),
            ),
            (
                &[
                    "GilReadyState",
                    "gil_ready::GilReadyState",
                    "pyre_object::gil_ready::GilReadyState",
                ],
                "mutate_gil_ready",
                std::mem::offset_of!(pyre_object::gil_ready::GilReadyState, mutate_gil_ready),
                WORD,
                Type::Ref,
                false,
                gil_ready_mutate_descr(),
            ),
            (
                &[
                    "GilReadyState",
                    "gil_ready::GilReadyState",
                    "pyre_object::gil_ready::GilReadyState",
                ],
                "gil_disabled",
                std::mem::offset_of!(pyre_object::gil_ready::GilReadyState, gil_disabled),
                8,
                Type::Int,
                true,
                gil_disabled_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "fget",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fget),
                WORD,
                Type::Ref,
                true,
                property_fget_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "mutate_fget",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, mutate_fget),
                WORD,
                Type::Ref,
                false,
                property_mutate_fget_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "fset",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fset),
                WORD,
                Type::Ref,
                true,
                property_fset_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "mutate_fset",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, mutate_fset),
                WORD,
                Type::Ref,
                false,
                property_mutate_fset_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "fdel",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, fdel),
                WORD,
                Type::Ref,
                true,
                property_fdel_descr(),
            ),
            (
                &[
                    "descriptor::W_Property",
                    "pyre_object::descriptor::W_Property",
                ],
                "mutate_fdel",
                core::mem::offset_of!(pyre_object::descriptor::W_Property, mutate_fdel),
                WORD,
                Type::Ref,
                false,
                property_mutate_fdel_descr(),
            ),
            (
                &[
                    "function::StaticMethod",
                    "pyre_object::function::StaticMethod",
                ],
                "w_function",
                pyre_object::function::STATICMETHOD_W_FUNCTION_OFFSET,
                WORD,
                Type::Ref,
                true,
                staticmethod_w_function_quasi_descr(),
            ),
            (
                &[
                    "function::StaticMethod",
                    "pyre_object::function::StaticMethod",
                ],
                "mutate_w_function",
                pyre_object::function::STATICMETHOD_MUTATE_W_FUNCTION_OFFSET,
                WORD,
                Type::Ref,
                false,
                staticmethod_mutate_w_function_descr(),
            ),
            (
                &[
                    "function::ClassMethod",
                    "pyre_object::function::ClassMethod",
                ],
                "w_function",
                pyre_object::function::CLASSMETHOD_W_FUNCTION_OFFSET,
                WORD,
                Type::Ref,
                true,
                classmethod_w_function_quasi_descr(),
            ),
            (
                &[
                    "function::ClassMethod",
                    "pyre_object::function::ClassMethod",
                ],
                "mutate_w_function",
                pyre_object::function::CLASSMETHOD_MUTATE_W_FUNCTION_OFFSET,
                WORD,
                Type::Ref,
                false,
                classmethod_mutate_w_function_descr(),
            ),
        ];
        for (owners, name, offset, field_size, field_type, is_quasi, canonical) in cases {
            for owner in *owners {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset: *offset,
                    field_size: *field_size,
                    field_type: *field_type,
                    field_flag: if *field_type == Type::Ref {
                        ArrayFlag::Pointer
                    } else {
                        ArrayFlag::Unsigned
                    },
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: *is_quasi,
                    index_in_parent: None,
                    parent: None,
                    name: (*name).into(),
                    owner: (*owner).into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, canonical),
                    "{owner}.{name} must bridge to the group row"
                );
            }
        }
    }

    #[test]
    fn descr_from_set_member_bridges_mapdict_quasi_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (struct_path, field_name, canonical) in [
            (
                "mapdict::Terminator",
                "allow_unboxing",
                terminator_allow_unboxing_descr(),
            ),
            (
                "pyre_object::mapdict::Terminator",
                "mutate_allow_unboxing",
                terminator_mutate_allow_unboxing_descr(),
            ),
            (
                "mapdict::PlainAttribute",
                "ever_mutated",
                plain_attribute_ever_mutated_descr(),
            ),
            (
                "objspace::std::mapdict::PlainAttribute",
                "mutate_ever_mutated",
                plain_attribute_mutate_ever_mutated_descr(),
            ),
            (
                "mapdict::UnboxedPlainAttribute",
                "ever_mutated",
                unboxed_plain_attribute_ever_mutated_descr(),
            ),
            (
                "objspace::std::mapdict::UnboxedPlainAttribute",
                "mutate_ever_mutated",
                unboxed_plain_attribute_mutate_ever_mutated_descr(),
            ),
            (
                "mapdict::CachedAttributeHolder",
                "attr",
                holder_attr_descr(),
            ),
            (
                "pyre_object::mapdict::CachedAttributeHolder",
                "mutate_attr",
                holder_mutate_attr_descr(),
            ),
            ("mapdict::CachedAttributeHolder", "typ", holder_typ_descr()),
            (
                "pyre_object::mapdict::CachedAttributeHolder",
                "mutate_typ",
                holder_mutate_typ_descr(),
            ),
        ] {
            let lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
                struct_id: majit_ir::descr::path_hash(struct_path),
                field_name: field_name.into(),
            });
            let SetMemberLookup::Resolved(descr) = lookup else {
                panic!("{struct_path}.{field_name} Field member must resolve");
            };
            assert!(
                std::sync::Arc::ptr_eq(&descr, &canonical),
                "{struct_path}.{field_name} Field member must bridge to the group row"
            );
        }
    }

    #[test]
    fn descr_from_set_member_bridges_module_dict_version_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (field, canonical) in [
            ("version", module_dict_version_descr()),
            ("mutate_version", module_dict_mutate_version_descr()),
        ] {
            let lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
                struct_id: majit_ir::descr::path_hash("pyre_object::celldict::ModuleDictStrategy"),
                field_name: field.into(),
            });
            let SetMemberLookup::Resolved(descr) = lookup else {
                panic!("{field} Field member must resolve");
            };
            let bridge_msg = if field == "version" {
                "version Field member must bridge to the quasi descr"
            } else {
                "mutate_version Field member must bridge to the Type::Ref descr"
            };
            assert!(std::sync::Arc::ptr_eq(&descr, &canonical), "{bridge_msg}");
        }
    }

    #[test]
    fn descr_from_set_member_bridges_module_dict_object_mstrategy() {
        let _test_gil = crate::TestGilGuard::acquire();
        let canonical = module_dict_object_mstrategy_descr();
        let lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
            struct_id: majit_ir::descr::path_hash(
                "pyre_object::dictmultiobject::W_ModuleDictObject",
            ),
            field_name: "mstrategy".into(),
        });
        let SetMemberLookup::Resolved(descr) = lookup else {
            panic!("mstrategy Field member must resolve");
        };
        assert!(
            std::sync::Arc::ptr_eq(&descr, &canonical),
            "mstrategy Field member must bridge to the quasi descr",
        );
        let mutate_lookup = descr_from_set_member(&majit_ir::effectinfo::DescrSetMember::Field {
            struct_id: majit_ir::descr::path_hash(
                "pyre_object::dictmultiobject::W_ModuleDictObject",
            ),
            field_name: "mutate_mstrategy".into(),
        });
        let SetMemberLookup::Resolved(mutate) = mutate_lookup else {
            panic!("mutate_mstrategy Field member must resolve");
        };
        assert!(
            std::sync::Arc::ptr_eq(&mutate, &module_dict_object_mutate_mstrategy_descr()),
            "mutate_mstrategy Field member must bridge to the group row",
        );
    }

    /// The hand-lowered handler ops and translated execution-context helpers
    /// address the same three words through the same descriptor objects.
    /// `pypy/jit/backend/llsupport/descr.py GcCache.get_field_descr` has no
    /// second identity for a field merely because a different graph read it.
    /// Flatten's shared we_are_jitted block reads `FrameDebugData.w_f_trace`
    /// through `flatten_descr_by_ptr`.  Reconstruct that BhDescr here and
    /// require `make_descr_from_bh` to return the declared group Arc — heap
    /// CSE keys on descr identity, and a parallel mint (`T{cache_key}.…`)
    /// records a getfield at every opcode instead of one GuardFalse.
    #[test]
    fn make_descr_from_bh_roundtrips_flatten_w_f_trace_to_declared_group() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::{BhDescr, bh_field_specs_from_size_descr};

        let canonical = frame_debug_data_w_f_trace_descr();
        let field = canonical
            .as_field_descr()
            .expect("w_f_trace is a FieldDescr");
        let display_name = field.field_name();
        let field_key = field.field_key();
        let owner = if display_name == field_key {
            ""
        } else {
            display_name
                .strip_suffix(field_key)
                .and_then(|prefix| prefix.strip_suffix('.'))
                .unwrap_or("")
        };
        let parent = field.get_parent_descr().and_then(|parent| {
            parent.as_size_descr().map(|size| {
                std::sync::Arc::new(majit_jitcode::jitcode::BhSizeSpec {
                    size: size.size(),
                    type_id: size.cache_key(),
                    vtable: size.vtable() as u64,
                    owner: owner.to_string(),
                    is_gc_managed: size.is_gc_managed(),
                    headerless: size.headerless(),
                    is_immutable: size.is_immutable(),
                    all_fielddescrs: bh_field_specs_from_size_descr(size),
                })
            })
        });
        let descr = make_descr_from_bh(&BhDescr::Field {
            offset: field.offset(),
            field_size: field.field_size(),
            field_type: field.field_type(),
            field_flag: field.field_flag(),
            is_field_signed: field.is_field_signed(),
            is_immutable: field.is_immutable(),
            is_quasi_immutable: canonical.is_quasi_immutable(),
            index_in_parent: Some(field.index_in_parent()),
            parent,
            name: display_name.to_string(),
            owner: owner.to_string(),
            load_is_acquire: field.stored_load_is_acquire(),
            store_is_release: field.stored_store_is_release(),
        });
        let got = descr.as_field_descr().expect("FieldDescr");
        assert!(
            std::sync::Arc::ptr_eq(&descr, &canonical),
            "flatten w_f_trace BhDescr must rebuild as the declared group Arc, got {}",
            got.field_name(),
        );
    }

    #[test]
    fn make_descr_from_bh_bridges_execution_context_fields_to_declared_group() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;

        for (name, offset, canonical) in [
            (
                "sys_exc_value",
                pyre_interpreter::EC_SYS_EXC_VALUE_OFFSET,
                ec_sys_exc_value_descr(),
            ),
            (
                "topframeref",
                pyre_interpreter::EC_TOPFRAMEREF_OFFSET,
                ec_topframeref_descr(),
            ),
            (
                "accounted_activation",
                pyre_interpreter::EC_ACCOUNTED_ACTIVATION_OFFSET,
                ec_accounted_activation_descr(),
            ),
            (
                "w_tracefunc",
                pyre_interpreter::EC_W_TRACEFUNC_OFFSET,
                ec_w_tracefunc_descr(),
            ),
            (
                "profilefunc",
                pyre_interpreter::EC_PROFILEFUNC_OFFSET,
                ec_profilefunc_descr(),
            ),
            (
                "current_gen_or_coroutine",
                pyre_interpreter::EC_CURRENT_GEN_OR_COROUTINE_OFFSET,
                ec_current_gen_or_coroutine_descr(),
            ),
        ] {
            let (field_size, field_type) = if name == "profilefunc" {
                (std::mem::size_of::<usize>(), Type::Int)
            } else {
                (std::mem::size_of::<pyre_object::PyObjectRef>(), Type::Ref)
            };
            for owner in [
                "ExecutionContext",
                "executioncontext::ExecutionContext",
                "pyre_interpreter::executioncontext::ExecutionContext",
            ] {
                let descr = make_descr_from_bh(&BhDescr::Field {
                    offset,
                    field_size,
                    field_type,
                    field_flag: ArrayFlag::Pointer,
                    is_field_signed: false,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: None,
                    parent: None,
                    name: name.into(),
                    owner: owner.into(),
                    load_is_acquire: false,
                    store_is_release: false,
                });
                assert!(
                    std::sync::Arc::ptr_eq(&descr, &canonical),
                    "{owner}.{name} must use the declared EC field Arc",
                );
            }
        }
    }

    #[test]
    fn make_descr_from_bh_struct_array_preserves_type_and_interior_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhDescr, BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};

        let fields = vec![
            BhFieldSpec {
                index: 0,
                field_key: "x".into(),
                declaring_struct_key: 0,
                name: "Point.x".into(),
                offset: 0,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            },
            BhFieldSpec {
                index: 1,
                field_key: "y".into(),
                declaring_struct_key: 0,
                name: "Point.y".into(),
                offset: 8,
                field_size: 8,
                field_type: Type::Float,
                field_flag: ArrayFlag::Float,
                is_field_signed: false,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 1,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            },
        ];
        let owner = BhSizeSpec {
            size: 16,
            type_id: 11,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: fields.clone(),
        };
        let interior_fields = vec![
            BhInteriorFieldSpec {
                index: 0,
                field: fields[0].clone(),
                owner: owner.clone(),
            },
            BhInteriorFieldSpec {
                index: 1,
                field: fields[1].clone(),
                owner,
            },
        ];

        let descr = make_descr_from_bh(&BhDescr::Array {
            base_size: 8,
            itemsize: 16,
            len_offset: Some(0),
            type_id: 42,
            gc_type_id: 0,
            item_type: Type::Ref,
            is_array_of_pointers: false,
            is_array_of_structs: true,
            is_item_signed: false,
            // GcArray of Point structs (header-carrying), so the descr keeps
            // the GUARD_GC_TYPE gate.
            is_gc_managed: true,
            ei_index: u32::MAX,
            array_type_id: None,
            interior_fields,
            load_is_acquire: false,
        });
        let array = descr.as_array_descr().expect("Array BhDescr -> ArrayDescr");

        assert!(array.is_array_of_structs());
        // Before the freeze-close hook, `init_array_descr` leaves
        // `UNSET_GC_TYPE_ID`. After it, the tid is the collector id
        // (`gc.py` `init_array_descr` / `TypeLayoutBuilder.get_type_id`).
        // Tid 0 is reserved (`gctypelayout.py`). Identity is `cache_key`.
        assert_ne!(array.type_id(), 0);
        assert_eq!(array.cache_key(), 42);
        assert_eq!(array.item_type(), Type::Ref);
        let interior = array
            .get_all_interiorfielddescrs()
            .expect("struct array must preserve interior field descrs");
        assert_eq!(interior.len(), 2);
        let second = interior[1]
            .as_interior_field_descr()
            .expect("interior field descr shape");
        assert_eq!(second.field_descr().field_name(), "Point.y");
        let parent = second
            .field_descr()
            .get_parent_descr()
            .expect("interior field parent_descr must be preserved");
        assert_eq!(parent.as_size_descr().unwrap().size(), 16);
    }

    fn interior_field_bh(
        type_id: u64,
        array_type_id: Option<String>,
        field_name: &str,
        interior_fields: Vec<majit_jitcode::jitcode::BhInteriorFieldSpec>,
    ) -> majit_jitcode::jitcode::BhDescr {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::BhDescr;
        let (offset, index_in_parent) = if field_name == "y" { (8, 1) } else { (0, 0) };
        BhDescr::InteriorField {
            array: Box::new(BhDescr::Array {
                base_size: 8,
                itemsize: 16,
                len_offset: Some(0),
                type_id,
                gc_type_id: 0,
                item_type: Type::Ref,
                is_array_of_pointers: false,
                is_array_of_structs: true,
                is_item_signed: false,
                is_gc_managed: true,
                ei_index: u32::MAX,
                array_type_id,
                interior_fields,
                load_is_acquire: false,
            }),
            field: Box::new(BhDescr::Field {
                offset,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: Some(index_in_parent),
                parent: None,
                name: field_name.into(),
                owner: String::new(),
                load_is_acquire: false,
                store_is_release: false,
            }),
        }
    }

    fn interior_field_specs(owner_id: u64) -> Vec<majit_jitcode::jitcode::BhInteriorFieldSpec> {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};
        let fields = vec![
            BhFieldSpec {
                index: 0,
                field_key: "x".into(),
                declaring_struct_key: 0,
                name: "Point.x".into(),
                offset: 0,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            },
            BhFieldSpec {
                index: 1,
                field_key: "y".into(),
                declaring_struct_key: 0,
                name: "Point.y".into(),
                offset: 8,
                field_size: 8,
                field_type: Type::Int,
                field_flag: ArrayFlag::Signed,
                is_field_signed: true,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 1,
                is_class_word: None,
                load_is_acquire: false,
                store_is_release: false,
            },
        ];
        let owner = BhSizeSpec {
            size: 16,
            type_id: owner_id,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: fields.clone(),
        };
        vec![
            BhInteriorFieldSpec {
                index: 0,
                field: fields[0].clone(),
                owner: owner.clone(),
            },
            BhInteriorFieldSpec {
                index: 1,
                field: fields[1].clone(),
                owner,
            },
        ]
    }

    fn assert_interior_field_identity(a: &DescrRef, b: &DescrRef) {
        use std::sync::Arc;
        assert!(
            Arc::ptr_eq(a, b),
            "same ARRAY and field name must share one InteriorFieldDescr"
        );
        let ifd = a.as_interior_field_descr().expect("InteriorFieldDescr");
        if let Some(attached) = ifd.array_descr().get_all_interiorfielddescrs() {
            assert!(
                attached.iter().any(|d| Arc::ptr_eq(d, a)),
                "interior descr must be in the array's all_interiorfielddescrs"
            );
        }
    }

    /// `descr.py get_interiorfield_descr` `(ARRAY, name, arrayfieldname)`:
    /// `type_id == 0` with `array_type_id` still interned under
    /// `array_cache_key`, so two restores share one Arc.
    #[test]
    fn make_descr_from_bh_interior_field_reuses_descr_for_zero_packed_key() {
        let _test_gil = crate::TestGilGuard::acquire();
        let atid = "pyre_jit_trace::descr::tests::interior_zero_packed::GcArray";
        let owner_id =
            majit_ir::descr::path_hash("pyre_jit_trace::descr::tests::interior_zero_packed::Entry");
        assert_ne!(majit_ir::descr::array_cache_key(0, Some(atid), 0), 0);
        let interiors = interior_field_specs(owner_id);
        let bh = |name: &str| interior_field_bh(0, Some(atid.to_string()), name, interiors.clone());
        let a = make_descr_from_bh(&bh("x"));
        let b = make_descr_from_bh(&bh("x"));
        assert_interior_field_identity(&a, &b);
    }

    /// Same identity as the zero-packed case, keyed on a nonzero packed
    /// `BhDescr::Array.type_id`.
    #[test]
    fn make_descr_from_bh_interior_field_reuses_descr_for_nonzero_packed_type_id() {
        let _test_gil = crate::TestGilGuard::acquire();
        let type_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::interior_nonzero_packed::GcArray",
        );
        let owner_id = majit_ir::descr::path_hash(
            "pyre_jit_trace::descr::tests::interior_nonzero_packed::Entry",
        );
        assert_ne!(type_id, 0);
        let interiors = interior_field_specs(owner_id);
        let bh = |name: &str| interior_field_bh(type_id, None, name, interiors.clone());
        let a = make_descr_from_bh(&bh("x"));
        let b = make_descr_from_bh(&bh("x"));
        assert_interior_field_identity(&a, &b);
    }

    /// `descr.py get_interiorfield_descr` is one descr per `(ARRAY, name)`.
    #[test]
    fn make_descr_from_bh_interior_field_different_name_is_a_different_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        use std::sync::Arc;
        let atid = "pyre_jit_trace::descr::tests::interior_diff_name::GcArray";
        let owner_id =
            majit_ir::descr::path_hash("pyre_jit_trace::descr::tests::interior_diff_name::Entry");
        let interiors = interior_field_specs(owner_id);
        let bh = |name: &str| interior_field_bh(0, Some(atid.to_string()), name, interiors.clone());
        let x = make_descr_from_bh(&bh("x"));
        let y = make_descr_from_bh(&bh("y"));
        assert!(!Arc::ptr_eq(&x, &y));
    }

    /// `pyobject_gcarray_descr` is `cpu.arraydescrof(GcArray(OBJECTPTR))`:
    /// the runtime singleton must occupy the same `cache[ARRAY]` slot the
    /// codewriter names (`OBJECT_REF_GCARRAY_TYPE_ID`) so short-preamble
    /// `resolve_array_tid` recovers `PY_OBJECT_ARRAY_GC_TYPE_ID`.
    #[test]
    fn pyobject_gcarray_descr_publishes_under_the_codewriter_array_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = crate::state::pyobject_gcarray_descr();
        let array = descr
            .as_array_descr()
            .expect("pyobject_gcarray_descr must be an ArrayDescr");
        let atid = majit_jitcode::codewriter::jtransform::OBJECT_REF_GCARRAY_TYPE_ID;
        let cache_key = majit_ir::descr::path_hash(atid);
        assert_eq!(array.type_id(), PY_OBJECT_ARRAY_GC_TYPE_ID);
        assert_eq!(
            majit_ir::descr::gc_cache()
                .lock()
                .resolve_array_tid(cache_key),
            Some(PY_OBJECT_ARRAY_GC_TYPE_ID),
        );
    }

    /// `int_gcarray_descr` / `float_gcarray_descr` occupy the same
    /// `cache[ARRAY]` slots the codewriter names (`LIST_INT_ITEMS_ARRAY` /
    /// `LIST_FLOAT_ITEMS_ARRAY`) so `BhDescr::resolve_gc_tid` recovers the
    /// collector tid `GcLLDescr_framework.init_array_descr` wrote.
    #[test]
    fn typed_items_gcarray_descrs_publish_under_the_codewriter_array_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        crate::state::publish_typed_items_gcarray_descrs();
        for (descr, atid) in [
            (
                crate::state::int_gcarray_descr(),
                majit_jitcode::codewriter::jtransform::LIST_INT_ITEMS_ARRAY,
            ),
            (
                crate::state::float_gcarray_descr(),
                majit_jitcode::codewriter::jtransform::LIST_FLOAT_ITEMS_ARRAY,
            ),
        ] {
            let array = descr
                .as_array_descr()
                .expect("typed items gcarray descr must be an ArrayDescr");
            let cache_key = majit_ir::descr::path_hash(atid);
            assert_eq!(
                majit_ir::descr::gc_cache()
                    .lock()
                    .resolve_array_tid(cache_key),
                Some(array.type_id()),
            );
        }
    }

    /// `[str]` is `GcArray(GCREF)` after `externalvsinternal(..., gcref=True)`
    /// (`rmodel.py`). `get_array_descr` keys that ARRAY once, so
    /// `runtime_gcarray_descr("[str]")` is `pyobject_gcarray_descr`
    /// (`OBJECT_REF_GCARRAY_TYPE_ID`, tid [`PY_OBJECT_ARRAY_GC_TYPE_ID`],
    /// [`ITEMS_BLOCK_TOKEN`]). Items are GC pointers.
    #[test]
    fn str_list_gcarray_descr_shares_the_object_items_array() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = crate::state::runtime_gcarray_descr("[str]", 0)
            .expect("[str] must resolve through the object-items ARRAY");
        let array = descr
            .as_array_descr()
            .expect("str-list gcarray descr must be an ArrayDescr");
        let token = &pyre_object::ITEMS_BLOCK_TOKEN;
        let atid = majit_jitcode::codewriter::jtransform::OBJECT_REF_GCARRAY_TYPE_ID;
        assert_eq!(array.base_size(), token.base_size);
        assert_eq!(array.item_size(), token.item_size);
        assert_eq!(array.item_type(), Type::Ref);
        assert!(array.is_array_of_pointers());
        assert!(!array.is_array_of_structs());
        assert_eq!(array.type_id(), PY_OBJECT_ARRAY_GC_TYPE_ID);
        assert_eq!(
            majit_ir::descr::gc_cache()
                .lock()
                .resolve_array_tid(majit_ir::descr::path_hash(atid)),
            Some(PY_OBJECT_ARRAY_GC_TYPE_ID),
        );
        let via_object =
            crate::state::runtime_gcarray_descr(atid, 0).expect("object-items ARRAY identity");
        assert_eq!(
            via_object.as_array_descr().unwrap().type_id(),
            PY_OBJECT_ARRAY_GC_TYPE_ID
        );
    }

    fn mismatching_list_items_packed(atid: &str, tag: &str) -> u64 {
        let packed = majit_ir::descr::path_hash(&format!(
            "pyre_jit_trace::descr::tests::list_items_packed_mismatch::{atid}::{tag}"
        ));
        let name_key = majit_ir::descr::interned_array_gccache_key(atid);
        assert_ne!(packed, 0);
        assert_ne!(packed, name_key);
        packed
    }

    fn list_items_array_bh(
        atid: &str,
        packed: u64,
        token: &pyre_object::ArrayToken,
        item_type: Type,
        is_item_signed: bool,
        ei_index: u32,
    ) -> majit_jitcode::jitcode::BhDescr {
        majit_jitcode::jitcode::BhDescr::Array {
            base_size: token.base_size,
            itemsize: token.item_size,
            len_offset: Some(token.len_offset),
            type_id: packed,
            gc_type_id: 0,
            item_type,
            is_array_of_pointers: item_type == Type::Ref,
            is_array_of_structs: false,
            is_item_signed,
            is_gc_managed: true,
            ei_index,
            array_type_id: Some(atid.to_string()),
            interior_fields: Vec::new(),
            load_is_acquire: false,
        }
    }

    /// `descr.py get_array_descr` keys `_cache_array` on the ARRAY lltype
    /// (`interned_array_gccache_key_of`). A LIST_* dump spelling with a
    /// packed key that is not that ARRAY's name key is a different ARRAY.
    #[test]
    fn runtime_gcarray_descr_mismatching_packed_key_is_not_the_list_items_singleton() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::codewriter::jtransform::{LIST_INT_ITEMS_ARRAY, LIST_OBJ_ITEMS_ARRAY};
        let cases = [
            (LIST_OBJ_ITEMS_ARRAY, crate::state::pyobject_gcarray_descr()),
            (LIST_INT_ITEMS_ARRAY, crate::state::int_gcarray_descr()),
        ];
        for (atid, singleton) in cases {
            let name_key = majit_ir::descr::interned_array_gccache_key(atid);
            assert!(Arc::ptr_eq(
                &crate::state::runtime_gcarray_descr(atid, 0)
                    .expect("packed 0 is the list-items ARRAY"),
                &singleton,
            ));
            assert!(Arc::ptr_eq(
                &crate::state::runtime_gcarray_descr(atid, name_key)
                    .expect("name key is the list-items ARRAY"),
                &singleton,
            ));
            let packed = mismatching_list_items_packed(atid, "runtime");
            assert_ne!(packed, singleton.as_array_descr().unwrap().cache_key());
            match crate::state::runtime_gcarray_descr(atid, packed) {
                None => {}
                Some(descr) => assert!(
                    !Arc::ptr_eq(&descr, &singleton),
                    "{atid} mismatching packed key must not be the list-items singleton"
                ),
            }
        }
    }

    /// Restoring a non-struct `BhDescr::Array` whose spelling is a LIST_*
    /// name but whose packed `type_id` is a different ARRAY must mint a
    /// descr keyed on that packed id (`descr.py get_array_descr`) and
    /// must not `set_ei_index` on the list-items singleton
    /// (`effectinfo.py`).
    #[test]
    fn make_descr_from_bh_list_items_mismatching_packed_key_is_not_the_singleton() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::codewriter::jtransform::{LIST_INT_ITEMS_ARRAY, LIST_OBJ_ITEMS_ARRAY};
        let cases = [
            (
                LIST_OBJ_ITEMS_ARRAY,
                &pyre_object::ITEMS_BLOCK_TOKEN,
                Type::Ref,
                false,
                crate::state::pyobject_gcarray_descr(),
            ),
            (
                LIST_INT_ITEMS_ARRAY,
                &pyre_object::TYPED_ITEMS_BLOCK_INT_TOKEN,
                Type::Int,
                true,
                crate::state::int_gcarray_descr(),
            ),
        ];
        for (i, (atid, token, item_type, is_item_signed, singleton)) in
            cases.into_iter().enumerate()
        {
            let ei_before = singleton.get_ei_index();
            let packed_a = mismatching_list_items_packed(atid, "restore_a");
            let packed_b = mismatching_list_items_packed(atid, "restore_b");
            assert_ne!(packed_a, packed_b);
            assert_ne!(packed_a, singleton.as_array_descr().unwrap().cache_key());
            assert_ne!(packed_b, singleton.as_array_descr().unwrap().cache_key());
            let ei_a = 7101 + i as u32 * 10;
            let ei_b = ei_a + 1;
            let a = make_descr_from_bh(&list_items_array_bh(
                atid,
                packed_a,
                token,
                item_type,
                is_item_signed,
                ei_a,
            ));
            let b = make_descr_from_bh(&list_items_array_bh(
                atid,
                packed_b,
                token,
                item_type,
                is_item_signed,
                ei_b,
            ));
            assert!(!Arc::ptr_eq(&a, &singleton));
            assert!(!Arc::ptr_eq(&b, &singleton));
            assert!(!Arc::ptr_eq(&a, &b));
            assert_eq!(a.as_array_descr().unwrap().cache_key(), packed_a);
            assert_eq!(b.as_array_descr().unwrap().cache_key(), packed_b);
            assert_eq!(a.get_ei_index(), ei_a);
            assert_eq!(b.get_ei_index(), ei_b);
            assert_eq!(singleton.get_ei_index(), ei_before);
        }
    }
}

/// CallDescr for `pyre_object::longobject::jit_w_long_fits_int(obj) -> i64`.
/// `rbigint.fits_int()` is not annotated `@jit.elidable` upstream; it is only
/// used as a cannot-raise runtime guard before the elidable `toint()` call.
pub fn make_jit_w_long_fits_int_calldescr() -> DescrRef {
    // llmodel.py calldescrof → descr.py get_call_descr. Signature is
    // (Ref) -> Int, EF_CANNOT_RAISE; result_class is result_class_of(Int).
    majit_ir::descr::gc_cache().lock().get_call_descr(
        vec![Type::Ref],
        Type::Int,
        true,
        std::mem::size_of::<usize>(),
        majit_ir::EffectInfo::new(
            majit_ir::ExtraEffect::CannotRaise,
            majit_ir::OopSpecIndex::None,
        ),
    )
}

/// CallDescr for `pyre_object::longobject::jit_w_long_toint(obj) -> i64`.
/// `W_LongObject.toint()` (longobject.py) → `rbigint.toint()`
/// (rbigint.py) — `EF_ELIDABLE_CANNOT_RAISE` because the caller
/// emits a fits_int GUARD_TRUE before invoking; OverflowError is
/// statically unreachable post-guard.
pub fn make_jit_w_long_toint_calldescr() -> DescrRef {
    // llmodel.py calldescrof → descr.py get_call_descr. Signature is
    // (Ref) -> Int, EF_ELIDABLE_CANNOT_RAISE; result_class is result_class_of(Int).
    majit_ir::descr::gc_cache().lock().get_call_descr(
        vec![Type::Ref],
        Type::Int,
        true,
        std::mem::size_of::<usize>(),
        majit_ir::EffectInfo::new(
            majit_ir::ExtraEffect::ElidableCannotRaise,
            majit_ir::OopSpecIndex::None,
        ),
    )
}

fn simple_field_spec_from_bh(
    spec: &majit_jitcode::jitcode::BhFieldSpec,
) -> majit_ir::descr::SimpleFieldDescrSpec {
    let mut out = majit_ir::descr::SimpleFieldDescrSpec {
        index: spec.index,
        field_key: spec.field_key().to_string(),
        name: spec.name.clone(),
        offset: spec.offset,
        field_size: spec.field_size,
        field_type: spec.field_type,
        is_immutable: spec.is_immutable,
        is_quasi_immutable: spec.is_quasi_immutable,
        flag: spec.field_flag,
        virtualizable: false,
        // The producer's declaration, carried straight through — `None`
        // included, so a spec that declared nothing leaves the question to the
        // name fallback instead of arriving as a declaration of a guess.
        is_class_word: spec.is_class_word,
        index_in_parent: spec.index_in_parent,
        load_is_acquire: spec.load_is_acquire,
        store_is_release: spec.store_is_release,
    };
    stamp_vtable_method_field_spec(&mut out);
    out
}

/// A rustc vtable slot does not change. `SizeDescr.all_fielddescrs` is
/// the intern identity `get_field_descr` returns, so a `{vtable}`
/// `method_*` row that arrived as a fn-pointer Ref stays mutable unless
/// it is stamped here (`jtransform.handle_getfield_typeptr` analog:
/// the slot read is a pure load off a promoted vtable).
fn stamp_vtable_method_field_spec(spec: &mut majit_ir::descr::SimpleFieldDescrSpec) {
    let leaf = if spec.field_key.is_empty() {
        spec.name.rsplit('.').next().unwrap_or("")
    } else {
        spec.field_key
            .rsplit('.')
            .next()
            .unwrap_or(spec.field_key.as_str())
    };
    if leaf.starts_with("method_") && spec.name.contains("{vtable}") {
        spec.is_immutable = true;
        spec.field_type = Type::Int;
        spec.flag = majit_ir::descr::ArrayFlag::Unsigned;
    }
}

/// `descr.py get_size_descr` cache parity.
///
/// PyPy `gc_cache._cache_size[STRUCT]` keys on the **STRUCT object
/// identity**, not on its layout — two distinct RPython STRUCTs that
/// share `(size, vtable, fieldlist)` get distinct `SizeDescr` Arcs.
/// Pyre's analogue of "STRUCT identity" is `BhSizeSpec.type_id`
/// (`jit_struct.rs:__majit_type_id` → `path_hash(module_path::TypeName)`):
/// every struct type has a unique `type_id`, and two RPython STRUCTs
/// with coincidentally-identical layout end up with distinct
/// `type_id`s.  Keying the cache on `type_id` alone matches PyPy's
/// per-type identity, where structural-equality keying (the prior
/// `BhSizeSpec`-by-value variant) would have collapsed identity for
/// layout-coincident-but-logically-distinct structs.
///
/// `spec.type_id == 0` is the legacy fallback path
/// (`assembler.rs`'s `bh_size_spec_from_callcontrol` stamps zero
/// when the analyzer-time callcontrol has no host-type carrier).
/// Without a STRUCT-identity carrier we MUST NOT key the cache by
/// the zero sentinel — different STRUCTs with `type_id == 0` would
/// alias onto the first one inserted (`or_insert` "first wins"),
/// silently mixing their field tables.  PyPy's `_cache_size[STRUCT]`
/// never aliases distinct STRUCTs; absent a real identity carrier,
/// the closest orthodox behaviour is "each call is a distinct
/// STRUCT" — mint fresh per call.
/// Every STRUCT this module declares a descriptor group for, by the def path
/// the group is registered under.
///
/// `build_object_descr_group_with_def_path` keys a group as
/// `path_hash(def_path)`, which is the `GcCache` `(STRUCT, fieldname)`
/// namespace a serialized `BhDescr` resolves into as well.  The two producers
/// do not carry the same information: a group spells out `descr.py
/// STRUCT._immutable_field(fieldname)` for each field, while the codewriter's
/// `immutable_fields_by_struct` is empty for the whole LLBC pipeline, so every
/// field a `BhDescr` describes reads as plain mutable.  `GcCache` hands the
/// slot to whoever asks first and returns it unchanged after that, so without
/// forcing the group here the rank a field ends up carrying is decided by
/// which of the two reached it first -- and a `BhDescr` that got there first
/// takes the declaration off every field of the STRUCT at once.
///
/// A group that does not reach that namespace is absent from the list:
/// `EC` mints through the unkeyed factory, and `PYTRACEBACK` is registered
/// under `cache_key_name` `"PyTraceback"` rather than a BhDescr STRUCT path.
static PYERROR_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::error::PyErrorObject;
    // Positional order is declaration order with the two `ob_header` words
    // dropped, matching `heaptracker.py all_fielddescrs` /
    // `get_fielddescr_index_in`. The inherited `PyObject.w_class` leaf is
    // prepended by the group factory; a trailing duplicate is filtered.
    let ptr = |key, offset| (key, offset, WORD, Type::Ref, false, false, false);
    let int = |key, offset, size, signed| (key, offset, size, Type::Int, signed, false, false);
    build_object_descr_group_with_def_path(
        std::mem::size_of::<PyErrorObject>(),
        <PyErrorObject as pyre_object::lltype::GcType>::type_id(),
        &pyre_interpreter::error::PYERROR_TYPE as *const _ as usize,
        &[
            int(
                "kind",
                std::mem::offset_of!(PyErrorObject, kind),
                std::mem::size_of::<pyre_interpreter::error::PyErrorKind>(),
                false,
            ),
            ptr("w_type", pyre_interpreter::error::PYERROR_W_TYPE_OFFSET),
            ptr("message", pyre_interpreter::error::PYERROR_MESSAGE_OFFSET),
            ptr(
                "exc_object",
                pyre_interpreter::error::PYERROR_EXC_OBJECT_OFFSET,
            ),
            ptr(
                "application_traceback",
                pyre_interpreter::error::PYERROR_APPLICATION_TRACEBACK_OFFSET,
            ),
            int(
                "attach_tb",
                std::mem::offset_of!(PyErrorObject, attach_tb),
                std::mem::size_of::<bool>(),
                false,
            ),
            int(
                "context_recorded",
                std::mem::offset_of!(PyErrorObject, context_recorded),
                std::mem::size_of::<bool>(),
                false,
            ),
            int(
                "arg_err",
                std::mem::offset_of!(PyErrorObject, arg_err),
                std::mem::size_of::<pyre_interpreter::error::ArgErrClass>(),
                false,
            ),
            int(
                "reraise_lasti",
                std::mem::offset_of!(PyErrorObject, reraise_lasti),
                std::mem::size_of::<i32>(),
                true,
            ),
            ptr(
                "w_name_context",
                pyre_interpreter::error::PYERROR_W_NAME_CONTEXT_OFFSET,
            ),
            ptr(
                "w_obj_context",
                pyre_interpreter::error::PYERROR_W_OBJ_CONTEXT_OFFSET,
            ),
            ptr("fmt_x0", pyre_interpreter::error::PYERROR_FMT_X0_OFFSET),
            ptr(
                "fmt_xstring0",
                pyre_interpreter::error::PYERROR_FMT_XSTRING0_OFFSET,
            ),
            ptr(
                "fmt_xstring1",
                pyre_interpreter::error::PYERROR_FMT_XSTRING1_OFFSET,
            ),
            int(
                "fmt_code",
                std::mem::offset_of!(PyErrorObject, fmt_code),
                std::mem::size_of::<u8>(),
                false,
            ),
            int(
                "fmt_withname",
                std::mem::offset_of!(PyErrorObject, fmt_withname),
                std::mem::size_of::<bool>(),
                false,
            ),
            ptr(
                "w_class",
                std::mem::offset_of!(PyErrorObject, ob_header.w_class),
            ),
        ],
        "PyErrorObject",
        "error::PyErrorObject",
    )
});

pub fn pyerror_exc_object_descr() -> DescrRef {
    field_descr_from_group_named(&*PYERROR_DESCR_GROUP, "exc_object")
}

/// `error.py OperationError.w_type`. `pyopcode.py FOR_ITER` `e.match` is
/// `space.exception_match(self.w_type, w_check_class)` and never reads
/// the application instance.
pub fn pyerror_w_type_descr() -> DescrRef {
    field_descr_from_group_named(&*PYERROR_DESCR_GROUP, "w_type")
}

pub fn pyerror_application_traceback_descr() -> DescrRef {
    field_descr_from_group_named(&*PYERROR_DESCR_GROUP, "application_traceback")
}

static S_APPLICATION_EXCEPTION_DESCR_GROUP: LazyLock<PyreObjectDescrGroup> = LazyLock::new(|| {
    use pyre_interpreter::pyopcode::SApplicationException;
    let ptr = |key, offset| (key, offset, WORD, Type::Ref, false, true, false);
    let int = |key, offset, size, signed| (key, offset, size, Type::Int, signed, true, false);
    build_object_descr_group_with_def_path(
        std::mem::size_of::<SApplicationException>(),
        <SApplicationException as pyre_object::lltype::GcType>::type_id(),
        &pyre_interpreter::pyopcode::S_APPLICATION_EXCEPTION_TYPE as *const _ as usize,
        &[
            ptr(
                "operr",
                pyre_interpreter::pyopcode::S_APPLICATION_EXCEPTION_OPERR_OFFSET,
            ),
            ptr(
                "throw0",
                pyre_interpreter::pyopcode::S_APPLICATION_EXCEPTION_THROW0_OFFSET,
            ),
            ptr(
                "throw1",
                pyre_interpreter::pyopcode::S_APPLICATION_EXCEPTION_THROW1_OFFSET,
            ),
            ptr(
                "throw2",
                pyre_interpreter::pyopcode::S_APPLICATION_EXCEPTION_THROW2_OFFSET,
            ),
            int(
                "throw_argc",
                std::mem::offset_of!(SApplicationException, throw_argc),
                std::mem::size_of::<usize>(),
                false,
            ),
            ptr(
                "w_class",
                std::mem::offset_of!(SApplicationException, ob_header.w_class),
            ),
        ],
        "SApplicationException",
        "pyopcode::SApplicationException",
    )
});

static DECLARED_GROUPS: &[(&str, fn())] = &[
    ("intobject::W_IntObject", || {
        LazyLock::force(&W_INT_DESCR_GROUP);
    }),
    ("intobject::W_IntObjectUser", || {
        LazyLock::force(&W_INT_USER_DESCR_GROUP);
    }),
    ("floatobject::W_FloatObject", || {
        LazyLock::force(&W_FLOAT_DESCR_GROUP);
    }),
    ("floatobject::W_FloatObjectUser", || {
        LazyLock::force(&W_FLOAT_USER_DESCR_GROUP);
    }),
    ("complexobject::W_ComplexObject", || {
        LazyLock::force(&W_COMPLEX_DESCR_GROUP);
    }),
    ("error::PyErrorObject", || {
        LazyLock::force(&PYERROR_DESCR_GROUP);
    }),
    ("pytraceback::PyTraceback", || {
        LazyLock::force(&PYTRACEBACK_DESCR_GROUP);
    }),
    ("pyopcode::SApplicationException", || {
        LazyLock::force(&S_APPLICATION_EXCEPTION_DESCR_GROUP);
    }),
    ("complexobject::W_ComplexObjectUser", || {
        LazyLock::force(&W_COMPLEX_USER_DESCR_GROUP);
    }),
    ("longobject::W_LongObject", || {
        LazyLock::force(&W_LONG_DESCR_GROUP);
    }),
    ("boolobject::W_BoolObject", || {
        LazyLock::force(&W_BOOL_DESCR_GROUP);
    }),
    ("unicodeobject::W_UnicodeObject", || {
        LazyLock::force(&W_UNICODE_DESCR_GROUP);
    }),
    ("unicodeobject::W_UnicodeObjectUser", || {
        LazyLock::force(&W_UNICODE_USER_DESCR_GROUP);
    }),
    ("bytesobject::W_BytesObject", || {
        LazyLock::force(&W_BYTES_DESCR_GROUP);
    }),
    ("bytesobject::W_BytesObjectUser", || {
        LazyLock::force(&W_BYTES_USER_DESCR_GROUP);
    }),
    ("bytearrayobject::W_BytearrayObject", || {
        LazyLock::force(&W_BYTEARRAY_DESCR_GROUP);
    }),
    ("bytearrayobject::W_BytearrayObjectUser", || {
        LazyLock::force(&W_BYTEARRAY_USER_DESCR_GROUP);
    }),
    ("setobject::W_SetObject", || {
        LazyLock::force(&W_SET_DESCR_GROUP);
    }),
    ("functional::W_IntRangeIterator", || {
        LazyLock::force(&RANGE_ITER_DESCR_GROUP);
    }),
    ("functional::W_IntRangeStepOneIterator", || {
        LazyLock::force(&RANGE_ITER_STEP_ONE_DESCR_GROUP);
    }),
    ("functional::W_IntRangeOneArgIterator", || {
        LazyLock::force(&RANGE_ITER_ONE_ARG_DESCR_GROUP);
    }),
    ("operation::_CallableIterator", || {
        LazyLock::force(&CALLABLE_ITERATOR_DESCR_GROUP);
    }),
    ("functional::W_Range", || {
        LazyLock::force(&RANGE_DESCR_GROUP);
    }),
    ("functional::W_Zip", || {
        LazyLock::force(&W_ZIP_DESCR_GROUP);
    }),
    ("iterobject::W_SeqIterObject", || {
        LazyLock::force(&SEQ_ITER_DESCR_GROUP);
    }),
    ("iterobject::W_TupleIterObject", || {
        LazyLock::force(&TUPLE_ITER_DESCR_GROUP);
    }),
    ("iterobject::W_FastUnicodeIterObject", || {
        LazyLock::force(&FAST_UNICODE_ITER_DESCR_GROUP);
    }),
    ("objspace::std::iterobject::W_StringIterObject", || {
        LazyLock::force(&STRING_ITER_DESCR_GROUP);
    }),
    ("iterobject::W_ListIterObject", || {
        LazyLock::force(&LIST_ITER_DESCR_GROUP);
    }),
    ("function::Function", || {
        LazyLock::force(&FUNCTION_DESCR_GROUP);
    }),
    ("function::Method", || {
        LazyLock::force(&W_METHOD_DESCR_GROUP);
    }),
    ("function::StaticMethod", || {
        LazyLock::force(&W_STATICMETHOD_DESCR_GROUP);
    }),
    ("function::ClassMethod", || {
        LazyLock::force(&W_CLASSMETHOD_DESCR_GROUP);
    }),
    ("dictmultiobject::W_DictObject", || {
        LazyLock::force(&W_DICT_DESCR_GROUP);
        LazyLock::force(&W_DICT_LOOKUP_NS_DESCR);
    }),
    ("dictmultiobject::W_ModuleDictObject", || {
        LazyLock::force(&W_MODULE_DICT_DESCR_GROUP);
    }),
    ("pyre_object::dictmultiobject::W_ModuleDictObject", || {
        LazyLock::force(&W_MODULE_DICT_DESCR_GROUP);
    }),
    ("dictmultiobject::W_DictViewObject", || {
        LazyLock::force(&W_DICT_VIEW_DESCR_GROUP);
    }),
    ("dictmultiobject::W_DictViewKeysObject", || {
        LazyLock::force(&W_DICT_VIEW_KEYS_DESCR_GROUP);
    }),
    ("dictmultiobject::W_DictViewValuesObject", || {
        LazyLock::force(&W_DICT_VIEW_VALUES_DESCR_GROUP);
    }),
    ("dictmultiobject::W_DictViewItemsObject", || {
        LazyLock::force(&W_DICT_VIEW_ITEMS_DESCR_GROUP);
    }),
    ("celldict::ObjectMutableCell", || {
        LazyLock::force(&W_OBJECT_MUTABLE_CELL_DESCR_GROUP);
    }),
    ("celldict::IntMutableCell", || {
        LazyLock::force(&W_INT_MUTABLE_CELL_DESCR_GROUP);
    }),
    ("nestedscope::Cell", || {
        LazyLock::force(&W_CELL_DESCR_GROUP);
    }),
    ("generator::GeneratorIterator", || {
        LazyLock::force(&W_GENERATOR_ITERATOR_DESCR_GROUP);
    }),
    ("memoryview::W_MemoryView", || {
        LazyLock::force(&W_MEMORYVIEW_DESCR_GROUP);
    }),
    ("descriptor::W_Super", || {
        LazyLock::force(&W_SUPER_DESCR_GROUP);
    }),
    ("listobject::W_ListObject", || {
        LazyLock::force(&W_LIST_DESCR_GROUP);
    }),
    ("listobject::W_ListObjectUser", || {
        LazyLock::force(&W_LIST_USER_DESCR_GROUP);
    }),
    ("setobject::W_SetObjectUser", || {
        LazyLock::force(&W_SET_USER_DESCR_GROUP);
    }),
    ("interp_array::W_ArrayUser", || {
        LazyLock::force(&W_ARRAY_USER_DESCR_GROUP);
    }),
    ("weakref::W_WeakrefUser", || {
        LazyLock::force(&W_WEAKREF_USER_DESCR_GROUP);
    }),
    ("functional::W_EnumerateUser", || {
        LazyLock::force(&W_ENUMERATE_USER_DESCR_GROUP);
    }),
    ("functional::W_MapUser", || {
        LazyLock::force(&W_MAP_USER_DESCR_GROUP);
    }),
    ("functional::W_FilterUser", || {
        LazyLock::force(&W_FILTER_USER_DESCR_GROUP);
    }),
    ("functional::W_ZipUser", || {
        LazyLock::force(&W_ZIP_USER_DESCR_GROUP);
    }),
    ("functional::W_ReversedIteratorUser", || {
        LazyLock::force(&W_REVERSED_USER_DESCR_GROUP);
    }),
    ("descriptor::W_SuperUser", || {
        LazyLock::force(&W_SUPER_USER_DESCR_GROUP);
    }),
    ("descriptor::W_PropertyUser", || {
        LazyLock::force(&W_PROPERTY_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_CountUser", || {
        LazyLock::force(&W_COUNT_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_RepeatUser", || {
        LazyLock::force(&W_REPEAT_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_TakeWhileUser", || {
        LazyLock::force(&W_TAKEWHILE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_DropWhileUser", || {
        LazyLock::force(&W_DROPWHILE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_FilterFalseUser", || {
        LazyLock::force(&W_FILTERFALSE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_ISliceUser", || {
        LazyLock::force(&W_ISLICE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_BatchedUser", || {
        LazyLock::force(&W_BATCHED_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_ProductUser", || {
        LazyLock::force(&W_PRODUCT_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_CombinationsUser", || {
        LazyLock::force(&W_COMBINATIONS_USER_DESCR_GROUP);
    }),
    (
        "interp_itertools::W_CombinationsWithReplacementUser",
        || {
            LazyLock::force(&W_COMBINATIONS_WITH_REPLACEMENT_USER_DESCR_GROUP);
        },
    ),
    ("interp_itertools::W_PermutationsUser", || {
        LazyLock::force(&W_PERMUTATIONS_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_GroupByIterator", || {
        LazyLock::force(&W_GROUPBY_ITERATOR_DESCR_GROUP);
    }),
    ("interp_itertools::W_TeeChainedListNode", || {
        LazyLock::force(&W_TEE_DATAOBJECT_DESCR_GROUP);
    }),
    ("interp_itertools::W_TeeIterable", || {
        LazyLock::force(&W_TEE_ITERABLE_DESCR_GROUP);
    }),
    ("interp_itertools::W_GroupByUser", || {
        LazyLock::force(&W_GROUPBY_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_CompressUser", || {
        LazyLock::force(&W_COMPRESS_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_StarMapUser", || {
        LazyLock::force(&W_STARMAP_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_AccumulateUser", || {
        LazyLock::force(&W_ACCUMULATE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_ZipLongestUser", || {
        LazyLock::force(&W_ZIP_LONGEST_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_PairwiseUser", || {
        LazyLock::force(&W_PAIRWISE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_CycleUser", || {
        LazyLock::force(&W_CYCLE_USER_DESCR_GROUP);
    }),
    ("interp_itertools::W_ChainUser", || {
        LazyLock::force(&W_CHAIN_USER_DESCR_GROUP);
    }),
    (
        "module::__pypy__::interp_buffer::bufferable_impl::W_BufferableUser",
        || {
            LazyLock::force(&W_BUFFERABLE_USER_DESCR_GROUP);
        },
    ),
    (
        "module::__pypy__::interp_identitydict::W_IdentityDictUser",
        || {
            LazyLock::force(&W_IDENTITY_DICT_USER_DESCR_GROUP);
        },
    ),
    ("module::_collections::W_DequeUser", || {
        LazyLock::force(&W_DEQUE_USER_DESCR_GROUP);
    }),
    ("module::struct::W_StructUser", || {
        LazyLock::force(&W_STRUCT_USER_DESCR_GROUP);
    }),
    ("_pypy_generic_alias::GenericAliasUser", || {
        LazyLock::force(&W_GENERIC_ALIAS_USER_DESCR_GROUP);
    }),
    ("longobject::W_LongObjectUser", || {
        LazyLock::force(&W_LONG_USER_DESCR_GROUP);
    }),
    ("function::StaticMethodUser", || {
        LazyLock::force(&W_STATICMETHOD_USER_DESCR_GROUP);
    }),
    ("function::ClassMethodUser", || {
        LazyLock::force(&W_CLASSMETHOD_USER_DESCR_GROUP);
    }),
    ("Module", || {
        LazyLock::force(&W_MODULE_DESCR_GROUP);
    }),
    ("module::Module", || {
        LazyLock::force(&W_MODULE_DESCR_GROUP);
    }),
    ("pyre_object::module::Module", || {
        LazyLock::force(&W_MODULE_DESCR_GROUP);
    }),
    ("module::ModuleUser", || {
        LazyLock::force(&W_MODULE_USER_DESCR_GROUP);
    }),
    ("module::thread::local_class::W_LocalUser", || {
        LazyLock::force(&W_LOCAL_USER_DESCR_GROUP);
    }),
    ("module::_io::interp_bytesio::W_BytesIOUser", || {
        LazyLock::force(&W_BYTESIO_USER_DESCR_GROUP);
    }),
    ("module::_io::interp_stringio::W_StringIOUser", || {
        LazyLock::force(&W_STRINGIO_USER_DESCR_GROUP);
    }),
    (
        "module::_io::interp_bufferedio::W_BufferedReaderUser",
        || {
            LazyLock::force(&W_BUFFEREDREADER_USER_DESCR_GROUP);
        },
    ),
    ("module::_io::buffered_writer::W_BufferedWriterUser", || {
        LazyLock::force(&W_BUFFEREDWRITER_USER_DESCR_GROUP);
    }),
    ("module::_io::buffered_rwpair::W_BufferedRWPairUser", || {
        LazyLock::force(&W_BUFFEREDRWPAIR_USER_DESCR_GROUP);
    }),
    ("module::_io::buffered_random::W_BufferedRandomUser", || {
        LazyLock::force(&W_BUFFEREDRANDOM_USER_DESCR_GROUP);
    }),
    ("module::_io::interp_textio::W_TextIOWrapperUser", || {
        LazyLock::force(&W_TEXTIOWRAPPER_USER_DESCR_GROUP);
    }),
    ("module::_io::interp_fileio::W_FileIOUser", || {
        LazyLock::force(&W_FILEIO_USER_DESCR_GROUP);
    }),
    #[cfg(all(windows, not(feature = "sandbox")))]
    (
        "module::_io::interp_win32consoleio::W_WinConsoleIOUser",
        || {
            LazyLock::force(&W_WINCONSOLEIO_USER_DESCR_GROUP);
        },
    ),
    ("tupleobject::W_TupleObject", || {
        LazyLock::force(&W_TUPLE_DESCR_GROUP);
    }),
    ("tupleobject::W_TupleObjectUser", || {
        LazyLock::force(&W_TUPLE_USER_DESCR_GROUP);
    }),
    (
        "specialisedtupleobject::W_SpecialisedTupleObject_ii",
        || {
            LazyLock::force(&SPECIALISED_TUPLE_II_DESCR_GROUP);
        },
    ),
    (
        "specialisedtupleobject::W_SpecialisedTupleObject_ff",
        || {
            LazyLock::force(&SPECIALISED_TUPLE_FF_DESCR_GROUP);
        },
    ),
    (
        "specialisedtupleobject::W_SpecialisedTupleObject_oo",
        || {
            LazyLock::force(&SPECIALISED_TUPLE_OO_DESCR_GROUP);
        },
    ),
    ("object_array::ItemsBlock", || {
        LazyLock::force(&ITEMS_BLOCK_DESCR_GROUP);
    }),
    ("rbigint::RBigIntPair", || {
        LazyLock::force(&RBIGINT_PAIR_DESCR_GROUP);
    }),
    ("pyframe::FrameDebugData", || {
        LazyLock::force(&FRAME_DEBUG_DATA_DESCR_GROUP);
        let _ = frame_debug_data_alloc_size_descr();
    }),
    ("pyframe::PyFrame", || {
        LazyLock::force(&PYFRAME_DESCR_GROUP);
    }),
    ("pycode::PyCode", || {
        LazyLock::force(&PYCODE_DESCR_GROUP);
    }),
    ("pyframe::frame_locals_proxy::FrameLocalsProxy", || {
        LazyLock::force(&FRAME_LOCALS_PROXY_DESCR_GROUP);
    }),
    ("sliceobject::W_SliceObject", || {
        LazyLock::force(&W_SLICE_DESCR_GROUP);
    }),
    ("objectobject::W_ObjectObject", || {
        LazyLock::force(&W_OBJECT_OBJECT_DESCR_GROUP);
    }),
    ("objectobject::W_ObjectObjectUser", || {
        let _ = w_object_object_user_size_descr();
    }),
    ("interp_exceptions::W_BaseException", || {
        let _ = w_exception_descrs_for(ExcKind::BaseException, false);
    }),
    ("interp_exceptions::W_BaseExceptionUser", || {
        let _ = w_exception_descrs_for(ExcKind::ValueError, true);
    }),
    ("interp_exceptions::W_ExceptionExtended", || {
        let _ = w_exception_descrs_for(ExcKind::OSError, false);
    }),
    ("interp_exceptions::W_StopIteration", || {
        let _ = w_exception_descrs_for(ExcKind::StopIteration, false);
    }),
    ("interp_exceptions::W_AttributeError", || {
        let _ = w_exception_descrs_for(ExcKind::AttributeError, false);
    }),
    ("interp_exceptions::W_SyntaxError", || {
        let _ = w_exception_descrs_for(ExcKind::SyntaxError, false);
    }),
    ("interp_exceptions::W_SystemExit", || {
        let _ = w_exception_descrs_for(ExcKind::SystemExit, false);
    }),
    ("interp_exceptions::W_UnicodeEncodeError", || {
        let _ = w_exception_descrs_for(ExcKind::UnicodeEncodeError, false);
    }),
    ("interp_exceptions::W_UnicodeDecodeError", || {
        let _ = w_exception_descrs_for(ExcKind::UnicodeDecodeError, false);
    }),
    ("interp_exceptions::W_UnicodeTranslateError", || {
        let _ = w_exception_descrs_for(ExcKind::UnicodeTranslateError, false);
    }),
    ("interp_exceptions::W_ImportError", || {
        let _ = w_exception_descrs_for(ExcKind::ImportError, false);
    }),
    ("interp_exceptions::W_NameError", || {
        let _ = w_exception_descrs_for(ExcKind::NameError, false);
    }),
    ("interp_exceptions::W_ExceptionExtendedUser", || {
        let _ = w_exception_descrs_for(ExcKind::FileNotFoundError, true);
    }),
    ("executioncontext::ExecutionContext", || {
        LazyLock::force(&EC_DESCR_GROUP);
    }),
    ("gil_ready::GilReadyState", || {
        LazyLock::force(&GIL_READY_DESCR_GROUP);
    }),
    ("pyre_object::gil_ready::GilReadyState", || {
        LazyLock::force(&GIL_READY_DESCR_GROUP);
    }),
    ("dictstrategy::DictStrategy", || {
        LazyLock::force(&DICT_STRATEGY_DESCR_GROUP);
    }),
    ("pyre_object::dictstrategy::DictStrategy", || {
        LazyLock::force(&DICT_STRATEGY_DESCR_GROUP);
    }),
    ("celldict::ModuleDictStrategy", || {
        LazyLock::force(&MODULE_DICT_STRATEGY_DESCR_GROUP);
    }),
    ("pyre_object::celldict::ModuleDictStrategy", || {
        LazyLock::force(&MODULE_DICT_STRATEGY_DESCR_GROUP);
    }),
    ("W_ModuleDictObject", || {
        LazyLock::force(&W_MODULE_DICT_DESCR_GROUP);
    }),
    ("typeobject::W_TypeObject", || {
        LazyLock::force(&W_TYPE_OBJECT_DESCR_GROUP);
    }),
    ("pyre_object::typeobject::W_TypeObject", || {
        LazyLock::force(&W_TYPE_OBJECT_DESCR_GROUP);
    }),
    ("mapdict::Object", || {
        LazyLock::force(&MAPDICT_OBJECT_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::Object", || {
        LazyLock::force(&MAPDICT_OBJECT_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::Object", || {
        LazyLock::force(&MAPDICT_OBJECT_DESCR_GROUP);
    }),
    ("mapdict::AbstractAttribute", || {
        LazyLock::force(&ABSTRACT_ATTRIBUTE_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::AbstractAttribute", || {
        LazyLock::force(&ABSTRACT_ATTRIBUTE_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::AbstractAttribute", || {
        LazyLock::force(&ABSTRACT_ATTRIBUTE_DESCR_GROUP);
    }),
    ("mapdict::Terminator", || {
        LazyLock::force(&TERMINATOR_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::Terminator", || {
        LazyLock::force(&TERMINATOR_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::Terminator", || {
        LazyLock::force(&TERMINATOR_DESCR_GROUP);
    }),
    ("mapdict::PlainAttribute", || {
        LazyLock::force(&PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::PlainAttribute", || {
        LazyLock::force(&PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::PlainAttribute", || {
        LazyLock::force(&PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("mapdict::UnboxedPlainAttribute", || {
        LazyLock::force(&UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::UnboxedPlainAttribute", || {
        LazyLock::force(&UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::UnboxedPlainAttribute", || {
        LazyLock::force(&UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP);
    }),
    ("mapdict::CachedAttributeHolder", || {
        LazyLock::force(&HOLDER_DESCR_GROUP);
    }),
    ("pyre_object::mapdict::CachedAttributeHolder", || {
        LazyLock::force(&HOLDER_DESCR_GROUP);
    }),
    ("objspace::std::mapdict::CachedAttributeHolder", || {
        LazyLock::force(&HOLDER_DESCR_GROUP);
    }),
    ("nestedscope::CellFamily", || {
        LazyLock::force(&CELL_FAMILY_DESCR_GROUP);
    }),
    ("pyre_object::nestedscope::CellFamily", || {
        LazyLock::force(&CELL_FAMILY_DESCR_GROUP);
    }),
    ("module::sys::vm::AuditHolder", || {
        LazyLock::force(&AUDIT_HOLDER_DESCR_GROUP);
    }),
    ("pyre_interpreter::module::sys::vm::AuditHolder", || {
        LazyLock::force(&AUDIT_HOLDER_DESCR_GROUP);
    }),
    ("descriptor::W_Property", || {
        LazyLock::force(&W_PROPERTY_DESCR_GROUP);
    }),
    ("pyre_object::descriptor::W_Property", || {
        LazyLock::force(&W_PROPERTY_DESCR_GROUP);
    }),
];

/// The [`DECLARED_GROUPS`] rows by the `GcCache` key each one owns.
///
/// `descr.py get_size_descr` keys `cache[STRUCT]`; a raw STRUCT is interned
/// under `path_hash_for_gc_kind(path, false)` and a GcStruct under
/// `path_hash_for_gc_kind(path, true)`; each row is reachable under both, so a
/// lookup forces only the requested STRUCT's group.
static DECLARED_GROUP_BY_KEY: LazyLock<std::collections::HashMap<u64, fn()>> =
    LazyLock::new(|| {
        DECLARED_GROUPS
            .iter()
            .flat_map(|(def_path, force)| {
                [
                    (
                        majit_ir::descr::path_hash_for_gc_kind(def_path, false),
                        *force,
                    ),
                    (
                        majit_ir::descr::path_hash_for_gc_kind(def_path, true),
                        *force,
                    ),
                ]
            })
            .collect()
    });

/// `heaptracker.py` `setup_cache_gcstruct2vtable`.
///
/// Walk every `#[pyre_class]` descriptor and every
/// `for_each_instance_repr_class` entry and register its class table as
/// the STRUCT's vtable under the crate-stripped `path_hash`, matching
/// `heaptracker.py` `_cache_gcstruct2vtable[GCSTRUCT]` (the STRUCT
/// object, never a short name). Analyzer `get_size_descr(..., vtable=0)`
/// then mints an `is_object()` SizeDescr. `DECLARED_GROUPS` already does
/// this for the core types it names; pyre-module classes such as
/// `W_CType` have no row, and without this census their field descrs
/// fail `protect_speculative_field`'s non-object typeid equality.
///
/// Does not mint a SizeDescr: a fieldless shell would steal
/// `all_fielddescrs` from the later layout producer.
pub(crate) fn publish_pyre_class_vtables() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(publish_pyre_class_vtables_inner);
}

/// Second pass after the collector has stamped `TypeIdCell`s.
///
/// Runs after kind-0 decode stamps tids, matching
/// `heaptracker.py` `setup_cache_gcstruct2vtable`.
pub(crate) fn refresh_pyre_class_vtable_tids() {
    publish_pyre_class_vtables_inner();
}

/// The collector id a class published through `cell`, or 0 while `build_gc`
/// has not stamped it.
fn published_class_tid(cell: &pyre_object::lltype::TypeIdCell) -> u32 {
    if cell.is_unassigned() { 0 } else { cell.get() }
}

fn publish_pyre_class_vtables_inner() {
    // Walk the class table without `GcCache`. The Once must not wait on
    // that mutex: a holder that then calls `publish_pyre_class_vtables`
    // (`force_declared_group`) would invert the order.
    let mut rows = Vec::new();
    let mut publish = |struct_path: &str, vtable: usize, cell: &pyre_object::lltype::TypeIdCell| {
        if vtable == 0 {
            return;
        }
        // `module_path!()` spells a raw identifier with its sigil
        // (`module::r#struct`), the STRUCT key does not.
        let (module_path, name) = struct_path.rsplit_once("::").unwrap_or(("", struct_path));
        rows.push((
            majit_ir::descr::path_hash_stripped_crate(module_path, name),
            vtable,
            published_class_tid(cell),
        ));
    };
    pyre_object::lltype::for_each_class_descriptor(|descr| {
        publish(
            descr.struct_path,
            descr.pytype_ptr as usize,
            descr.gc_type_id,
        );
    });
    // `instance_reprs` entries whose class table extends the root table with
    // typed method fields (`dictmultiobject.py DictStrategy` subclasses).
    pyre_object::lltype::for_each_instance_repr_class(|class| {
        publish(
            class.struct_path,
            class.vtable as *const _ as usize,
            class.gc_type_id,
        );
    });
    // `listobject.py class KeyContainer(W_Root)` is an internal W_Root with no
    // `#[pyre_class]` app-level typedef. Register its typeptr and collector tid
    // in `_cache_gcstruct2vtable` (`heaptracker.py setup_cache_gcstruct2vtable`)
    // so kind-0 `get_size_descr` for `listobject::KeyContainer` stamps
    // `ob_type = &KEY_CONTAINER_TYPE` and `KEY_CONTAINER_GC_TYPE_ID` instead of
    // `vtable = 0`.
    publish(
        "pyre_object::listobject::KeyContainer",
        &pyre_object::listobject::KEY_CONTAINER_TYPE as *const _ as usize,
        &pyre_object::listobject::KEY_CONTAINER_GC_TYPE_ID,
    );
    // No typedef either: `mapdict.py class Object(W_Root)`,
    // `mapdict.py AbstractAttribute` and its subclasses,
    // `celldict.py class VersionTag(object)`, and the box that holds a
    // `weakref.ref` where a GC reference is stored.
    publish(
        "pyre_object::mapdict::Object",
        &pyre_object::mapdict::MAPDICT_OBJECT_TYPE as *const _ as usize,
        &pyre_object::mapdict::MAPDICT_OBJECT_GC_TYPE_ID_CELL,
    );
    publish(
        "pyre_object::celldict::VersionTag",
        &pyre_object::celldict::VERSION_TAG_TYPE as *const _ as usize,
        &pyre_object::celldict::W_VERSION_TAG_GC_TYPE_ID_CELL,
    );
    publish(
        "pyre_object::mapdict::AbstractAttribute",
        &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_CLASS as *const _ as usize,
        &pyre_object::mapdict::ABSTRACT_ATTRIBUTE_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::Terminator",
        &pyre_object::mapdict::TERMINATOR_CLASS as *const _ as usize,
        &pyre_object::mapdict::TERMINATOR_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::DictTerminator",
        &pyre_object::mapdict::DICT_TERMINATOR_CLASS as *const _ as usize,
        &pyre_object::mapdict::DICT_TERMINATOR_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::NoDictTerminator",
        &pyre_object::mapdict::NO_DICT_TERMINATOR_CLASS as *const _ as usize,
        &pyre_object::mapdict::NO_DICT_TERMINATOR_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::DevolvedDictTerminator",
        &pyre_object::mapdict::DEVOLVED_DICT_TERMINATOR_CLASS as *const _ as usize,
        &pyre_object::mapdict::DEVOLVED_DICT_TERMINATOR_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::PlainAttribute",
        &pyre_object::mapdict::PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
        &pyre_object::mapdict::PLAIN_ATTRIBUTE_GC_TYPE_ID,
    );
    publish(
        "pyre_object::mapdict::UnboxedPlainAttribute",
        &pyre_object::mapdict::UNBOXED_PLAIN_ATTRIBUTE_CLASS as *const _ as usize,
        &pyre_object::mapdict::UNBOXED_PLAIN_ATTRIBUTE_GC_TYPE_ID,
    );
    publish(
        "pyre_object::weakref::GcWeakrefBox",
        &pyre_object::weakref::GC_WEAKREF_BOX_TYPE as *const _ as usize,
        &pyre_object::weakref::GC_WEAKREF_BOX_GC_TYPE_ID_CELL,
    );
    // `gateway.py class BuiltinCode(Code)` has no `#[pyre_class]` typedef
    // either. Without its typeptr and collector tid the translated
    // `BuiltinCode` field descrs carry a minted tid, and
    // `optimizer.py protect_speculative_field` rejects every constant
    // builtin.
    publish(
        "pyre_interpreter::gateway::BuiltinCode",
        &pyre_interpreter::gateway::BUILTIN_CODE_TYPE as *const _ as usize,
        &pyre_interpreter::gateway::BUILTIN_CODE_GC_TYPE_ID_CELL,
    );
    // `typeobject.py class Layout(object)` is internal too, and
    // `W_TypeObject.layout?` folds to a constant Layout.
    publish(
        "pyre_object::typeobject::Layout",
        &pyre_object::typeobject::LAYOUT_TYPE as *const _ as usize,
        &pyre_object::typeobject::LAYOUT_GC_TYPE_ID_CELL,
    );
    // `dictproxyobject.py class W_DictProxyObject(W_Root)` declares its layout
    // by hand, without `#[pyre_class]`.
    publish(
        "pyre_object::dictproxyobject::W_DictProxyObject",
        &pyre_object::pyobject::MAPPING_PROXY_TYPE as *const _ as usize,
        &pyre_object::dictproxyobject::W_DICT_PROXY_GC_TYPE_ID_CELL,
    );
    let mut gc = majit_ir::descr::gc_cache().lock();
    for (hash, vtable, tid) in rows {
        gc.register_gcstruct_vtable(hash, vtable, tid);
    }
}

/// Force this module's own group for `cache_key`, if it declares one, so the
/// declaration takes the STRUCT's `(STRUCT, fieldname)` slots before a
/// serialized `BhDescr` can.
///
/// Idempotent and cheap after the first call for a STRUCT: the group is a
/// `LazyLock` and the second force is a load. A key this module does not
/// declare still forces [`MODULE_USER_LAYOUT_DESCR_GROUPS`] once. Its
/// constructor publishes every `def_path` (`descr.py` `get_size_descr`).
/// Matching `path_hash` on each miss does not select a row.
fn force_declared_group(cache_key: u64) {
    publish_pyre_class_vtables();
    if let Some(force) = DECLARED_GROUP_BY_KEY.get(&cache_key) {
        force();
        return;
    }
    std::sync::LazyLock::force(&MODULE_USER_LAYOUT_DESCR_GROUPS);
}

/// Publish every runtime object group into `gc_cache._cache_size` before
/// synthetic struct tids are allocated.
///
/// `descr.py get_size_descr` keeps one SizeDescr per STRUCT, and
/// `GcLLDescr_framework.init_size_descr` stamps that object's tid from
/// `TypeLayoutBuilder.get_type_id`. Each group here already carries its
/// collector id. Forcing it first makes that object the cache entry, so
/// `register_unresolved_struct_tids` skips it instead of assigning a
/// synthetic id to a second descr for the same key.
pub fn force_declared_object_groups() {
    for (_, force) in DECLARED_GROUPS {
        force();
    }
}

/// `descr.py` `get_size_descr` reads a cache translation already filled.
/// `pyjitpl.py` `finish_setup_descrs` does not hash a side table once per row.
pub(crate) fn force_all_declared_groups() {
    force_declared_object_groups();
    std::sync::LazyLock::force(&MODULE_USER_LAYOUT_DESCR_GROUPS);
}

/// Last `::` segment of a STRUCT spelling. A name with no `::` is itself.
fn census_last_path_segment(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// Hidden `mutate_<name>` / `mutate_<name>_lock` word
/// (`rclass.py InstanceRepr._setup_repr` / `quasiimmut.py
/// get_mutate_field_name`). The last dotted segment is the field
/// name: an inlined parent spells `base.mutate_fget`.
fn field_key_is_mutate_word(field_key: &str) -> bool {
    field_key
        .rsplit('.')
        .next()
        .unwrap_or(field_key)
        .starts_with("mutate_")
}

/// Owner string a packed record carries, or the display-name prefix the
/// codewriter wrote as `bh_field_name(owner, field)` when `BhSizeSpec.owner`
/// is empty (`bh_size_spec_for` stores `String::new()`).
fn census_packed_layout_owner(spec: &majit_jitcode::jitcode::BhSizeSpec) -> &str {
    if !spec.owner.is_empty() {
        return spec.owner.as_str();
    }
    for field in &spec.all_fielddescrs {
        if let Some((prefix, _)) = field.name.rsplit_once('.')
            && !prefix.is_empty()
        {
            return prefix;
        }
    }
    ""
}

/// Which hasher of `spelling` yields `want`, in the order `bh_size_type_id`
/// consults: `path_hash`, then `path_hash_for_gc_kind` (gc / raw), then
/// `struct_id_for_name`. `path_hash_for_gc_kind(s, true)` is `path_hash(s)`.
fn census_hash_reproduces(spelling: &str, want: u64) -> Option<&'static str> {
    if majit_ir::descr::path_hash(spelling) == want {
        Some("path_hash")
    } else if majit_ir::descr::path_hash_for_gc_kind(spelling, true) == want {
        Some("path_hash_for_gc_kind(gc=true)")
    } else if majit_ir::descr::path_hash_for_gc_kind(spelling, false) == want {
        Some("path_hash_for_gc_kind(gc=false)")
    } else if majit_ir::descr::struct_id_for_name(spelling).is_some_and(|id| id.as_u64() == want) {
        Some("struct_id_for_name")
    } else {
        None
    }
}

/// Spellings hashed outside [`DECLARED_GROUPS`] / dual-publish last segments.
///
/// `shared_pyobject_w_class_descr_in` hashes `pyobject::PyObject`.
/// `build_bare_gcstruct_descr_group` hashes `stringbuilder` / `stringpiece` /
/// `rlist.LIST`. `frame_debug_data_alloc_size_descr` hashes
/// `pyframe::FrameDebugData.gc`. `PYTRACEBACK_DESCR_GROUP` keys
/// `cache_key_name` `"PyTraceback"` (`struct_key_from_owner_or_name`).
const CENSUS_EXTRA_SPELLINGS: &[&str] = &[
    "pyobject::PyObject",
    "stringbuilder",
    "stringpiece",
    "rlist::RList",
    "pyframe::FrameDebugData.gc",
    "FrameDebugData",
    "PyTraceback",
    "pytraceback::PyTraceback",
];

fn census_try_spelling(spelling: &str, key: u64, found: &mut String, fallback: &mut String) {
    if !found.is_empty() {
        return;
    }
    if majit_ir::descr::path_hash(spelling) == key {
        found.push_str(spelling);
        return;
    }
    if fallback.is_empty() && census_hash_reproduces(spelling, key).is_some() {
        fallback.push_str(spelling);
    }
}

/// Recover the string the declared side hashed for `key`.
///
/// Groups store only the `path_hash` / `struct_key_from_owner_or_name` u64
/// (`descr.py get_size_descr` keys on the lltype STRUCT object). Recompute
/// from the spellings those producers hash: [`DECLARED_GROUPS`] def-path and
/// dual-published last segment, [`CENSUS_EXTRA_SPELLINGS`], crate-stripped
/// `#[pyre_class]` paths, then a field display-name prefix.
fn census_spelling_for_key(key: u64, field_names: &[String], class_paths: &[&str]) -> String {
    let mut found = String::new();
    let mut fallback = String::new();
    for (def_path, _) in DECLARED_GROUPS {
        census_try_spelling(def_path, key, &mut found, &mut fallback);
        if let Some((_, leaf)) = def_path.rsplit_once("::") {
            census_try_spelling(leaf, key, &mut found, &mut fallback);
        }
    }
    for spelling in CENSUS_EXTRA_SPELLINGS {
        census_try_spelling(spelling, key, &mut found, &mut fallback);
    }
    for path in class_paths {
        census_try_spelling(path, key, &mut found, &mut fallback);
        let stripped = match path.split_once("::") {
            Some((_, rest)) => rest,
            None => path,
        };
        if stripped != *path {
            census_try_spelling(stripped, key, &mut found, &mut fallback);
        }
        let leaf = census_last_path_segment(stripped);
        if leaf != stripped {
            census_try_spelling(leaf, key, &mut found, &mut fallback);
        }
    }
    for name in field_names {
        if let Some((prefix, _)) = name.rsplit_once('.') {
            census_try_spelling(prefix, key, &mut found, &mut fallback);
        }
    }
    if !found.is_empty() {
        found
    } else if !fallback.is_empty() {
        fallback
    } else {
        "?".to_string()
    }
}

/// Env-gated census of declared STRUCTs against `descr_layouts.bin`.
///
/// `descr.py get_size_descr` is the one producer per STRUCT. This print
/// names every declared cache row and whether a shipped record of the
/// same key exists, before `publish_packed_parent_layouts` walks the
/// packed table.
pub(crate) fn declared_group_census(packed: &[u8]) {
    let mut records = Vec::new();
    let mut rest = packed;
    while !rest.is_empty() {
        let (spec, consumed) = majit_jitcode::jitcode::BhSizeSpec::unpack_from(rest);
        rest = &rest[consumed..];
        records.push(spec);
    }

    struct DeclaredField {
        field_key: String,
        field_name: String,
        offset: usize,
        field_size: usize,
        field_type: Type,
        field_flag: majit_ir::descr::ArrayFlag,
        is_immutable: bool,
        is_quasi_immutable: bool,
        index_in_parent: usize,
        is_header: bool,
        gc_listed: bool,
    }
    struct DeclaredRow {
        key: u64,
        size: usize,
        vtable: usize,
        headerless: bool,
        fields: Vec<DeclaredField>,
    }

    let mut class_paths: Vec<&str> = Vec::new();
    pyre_object::lltype::for_each_class_descriptor(|descr| {
        class_paths.push(descr.struct_path);
    });

    let snapshot: Vec<DeclaredRow> = {
        let gc = majit_ir::descr::gc_cache().lock();
        let mut rows = Vec::new();
        for (lltype, size_ref) in &gc._cache_size {
            let majit_ir::descr::LLType::Struct(key) = *lltype else {
                continue;
            };
            let Ok(size) = majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(
                size_ref.clone(),
            ) else {
                continue;
            };
            let listed = SizeDescr::all_fielddescrs(size.as_ref());
            let gc_fields = SizeDescr::gc_fielddescrs(size.as_ref());
            let fields = listed
                .iter()
                .map(|fd| DeclaredField {
                    field_key: fd.field_key().to_string(),
                    field_name: fd.field_name().to_string(),
                    offset: fd.offset(),
                    field_size: fd.field_size(),
                    field_type: fd.field_type(),
                    field_flag: fd.field_flag(),
                    is_immutable: fd.is_immutable(),
                    is_quasi_immutable: fd.is_quasi_immutable(),
                    index_in_parent: fd.index_in_parent(),
                    is_header: fd.is_w_class() || fd.is_typeptr(),
                    gc_listed: gc_fields.iter().any(|gc_fd| Arc::ptr_eq(gc_fd, fd)),
                })
                .collect();
            rows.push(DeclaredRow {
                key,
                size: size.size(),
                vtable: size.vtable(),
                headerless: size.headerless(),
                fields,
            });
        }
        rows
    };

    for row in &snapshot {
        let matching: Vec<&majit_jitcode::jitcode::BhSizeSpec> = records
            .iter()
            .filter(|spec| spec.type_id == row.key)
            .collect();
        let owner = matching
            .first()
            .map(|spec| spec.owner.as_str())
            .unwrap_or("?");
        let packed_n = matching
            .first()
            .map(|spec| spec.all_fielddescrs.len().to_string())
            .unwrap_or_else(|| "none".to_string());
        let identical = matching.windows(2).all(|pair| {
            pair[0].size == pair[1].size
                && pair[0].all_fielddescrs.len() == pair[1].all_fielddescrs.len()
                && pair[0]
                    .all_fielddescrs
                    .iter()
                    .zip(&pair[1].all_fielddescrs)
                    .all(|(left, right)| {
                        left.field_key() == right.field_key()
                            && left.offset == right.offset
                            && left.field_size == right.field_size
                            && left.field_type == right.field_type
                    })
        });
        let field_names: Vec<String> = row
            .fields
            .iter()
            .filter(|field| !field.is_header)
            .map(|field| field.field_name.clone())
            .collect();
        let spelling = census_spelling_for_key(row.key, &field_names, &class_paths);
        eprintln!(
            "[declared-census] struct key={:#x} owner={} declared={} packed={} records={} identical={} vtable={} headerless={} spelling={}",
            row.key,
            owner,
            row.fields.len(),
            packed_n,
            matching.len(),
            identical,
            u8::from(row.vtable != 0),
            row.headerless,
            spelling,
        );

        let first = matching.first().copied();
        if let Some(spec) = first {
            for (j, packed_field) in spec.all_fielddescrs.iter().enumerate() {
                eprintln!(
                    "[declared-census] packed key={:#x} slot={} name={} field_key={} row_struct_key={:#x} offset={} size={} type={:?} flag={:?} imm={} quasi={} class_word={:?}",
                    row.key,
                    j,
                    packed_field.name,
                    packed_field.field_key(),
                    packed_field_struct_key(spec, packed_field),
                    packed_field.offset,
                    packed_field.field_size,
                    packed_field.field_type,
                    packed_field.field_flag,
                    packed_field.is_immutable,
                    packed_field.is_quasi_immutable,
                    packed_field.is_class_word,
                );
            }
        }
        let mut all_payload_same = true;
        let mut positions_agree = first.is_some();
        for (decl_slot, field) in row.fields.iter().enumerate() {
            if field.is_header {
                continue;
            }
            let packed_slot = first.and_then(|spec| {
                spec.all_fielddescrs.iter().position(|packed_field| {
                    packed_field_intern_key(packed_field) == field.field_key
                        || packed_field.field_key() == field.field_key
                })
            });
            if packed_slot != Some(field.index_in_parent) {
                positions_agree = false;
            }
            let status = match (first, packed_slot) {
                (None, _) | (_, None) => "absent",
                (Some(spec), Some(j)) => {
                    let packed_field = &spec.all_fielddescrs[j];
                    if packed_field.offset != field.offset {
                        "offset"
                    } else if packed_field.field_size != field.field_size {
                        "size"
                    } else if packed_field.field_type != field.field_type {
                        "type"
                    } else if packed_field.field_flag != field.field_flag {
                        "flag"
                    } else if packed_field.is_immutable != field.is_immutable {
                        "immutable"
                    } else if packed_field.is_quasi_immutable != field.is_quasi_immutable {
                        "quasi"
                    } else {
                        "same"
                    }
                }
            };
            if status != "same" {
                all_payload_same = false;
            }
            let packed_slot_text = packed_slot
                .map(|j| j.to_string())
                .unwrap_or_else(|| "-".to_string());
            if field_key_is_mutate_word(&field.field_key) {
                eprintln!(
                    "[declared-census] field key={:#x} name={} status={} decl_slot={} packed_slot={} listed_type={:?} gc_listed={}",
                    row.key,
                    field.field_key,
                    status,
                    decl_slot,
                    packed_slot_text,
                    field.field_type,
                    field.gc_listed,
                );
            } else {
                eprintln!(
                    "[declared-census] field key={:#x} name={} status={} decl_slot={} packed_slot={}",
                    row.key, field.field_key, status, decl_slot, packed_slot_text,
                );
            }
            eprintln!(
                "[declared-census] decl key={:#x} slot={} name={} offset={} size={} type={:?} flag={:?} imm={} quasi={}",
                row.key,
                decl_slot,
                field.field_key,
                field.offset,
                field.field_size,
                field.field_type,
                field.field_flag,
                field.is_immutable,
                field.is_quasi_immutable,
            );
        }

        if let Some(spec) = first {
            let packed_only = spec
                .all_fielddescrs
                .iter()
                .filter(|packed_field| {
                    let intern_key = packed_field_intern_key(packed_field);
                    let packed_key = packed_field.field_key();
                    !row.fields
                        .iter()
                        .any(|field| intern_key == field.field_key || packed_key == field.field_key)
                })
                .count();
            eprintln!(
                "[declared-census] extra key={:#x} packed_only={}",
                row.key, packed_only,
            );
        }

        // `source=shipped` is every non-header listed field `status=same`
        // (offset/size/type/flag/imm/quasi), matching
        // `shipped_rows_for_declaration` / `make_declared_simple_group`.
        // `positions_agree` is the older position-only verdict
        // (`index_in_parent` coincides with the packed slot).
        let source = if first.is_some() && all_payload_same {
            "shipped"
        } else {
            "declared"
        };
        eprintln!(
            "[declared-census] producer key={:#x} listed={} source={} positions_agree={}",
            row.key,
            row.fields.len(),
            source,
            positions_agree,
        );

        if matching.is_empty() {
            let decl_leaf = census_last_path_segment(&spelling);
            let mut printed = 0usize;
            for spec in &records {
                if printed >= 3 {
                    break;
                }
                let rec_owner = census_packed_layout_owner(spec);
                let rec_leaf = census_last_path_segment(rec_owner);
                if spelling == "?" || decl_leaf.is_empty() || rec_leaf != decl_leaf {
                    continue;
                }
                eprintln!(
                    "[declared-census] cand key={:#x} rec_type_id={:#x} rec_owner={} rec_gc={} rec_size={} decl_size={}",
                    row.key, spec.type_id, rec_owner, spec.is_gc_managed, spec.size, row.size,
                );
                let via = census_hash_reproduces(rec_owner, spec.type_id).unwrap_or("none");
                eprintln!(
                    "[declared-census] cand_hash key={:#x} rec_type_id={:#x} rec_owner={} via={} spelling={}",
                    row.key, spec.type_id, rec_owner, via, rec_owner,
                );
                printed += 1;
            }
        }
    }

    let mut nonzero_declaring = 0usize;
    let mut packed_row_total = 0usize;
    for spec in &records {
        for packed_field in &spec.all_fielddescrs {
            packed_row_total += 1;
            if packed_field.declaring_struct_key != 0 {
                nonzero_declaring += 1;
            }
        }
    }
    eprintln!(
        "[declared-census] packed_rows nonzero_declaring_struct_key={} total={}",
        nonzero_declaring, packed_row_total,
    );
}

/// `descr.py` `get_size_descr` / `get_field_descr` return the cached descr.
/// `force_declared_group` already published this STRUCT, so rebuilding it
/// from the serialized spec would clone every field name and mint a second
/// size descr that `register_keyed_size` then discards (the runtime group
/// owns the vtable). A vtable-less shell still falls through: that path is
/// the one `register_keyed_size` may upgrade.
fn published_declared_group(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
) -> Option<majit_ir::descr::SimpleDescrGroup> {
    if spec.type_id == 0 {
        return None;
    }
    let key = majit_ir::descr::LLType::Struct(spec.type_id);
    let gc = majit_ir::descr::gc_cache().lock();
    let size_ref = gc._cache_size.get(&key)?.clone();
    let size_descr =
        majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref).ok()?;
    // A vtable-less *shell* still falls through: that path is the one
    // `register_keyed_size` may upgrade.  A headerless layout that
    // already published its fields (`FrameDebugData`) is the declared
    // group — returning None here mints a parallel SizeDescr and a
    // second Arc for every field.
    if size_descr.vtable() == 0 && size_descr.all_fielddescrs().is_empty() {
        return None;
    }
    // A declared group that lists a subset (mapdict tail only) still owns
    // the STRUCT. Rebuilding from the packed kind-0 walk would reuse those
    // FieldDescr objects inside a longer listed list and trip
    // `listed_fielddescrs` (`descr.py get_field_descr` is first-wins).
    // Skip packed names the runtime group did not mint; the SizeDescr walk
    // stays the declared list. Leftover names are interned into
    // `_cache_field` by [`intern_packed_fields_into_gccache`].
    // Parent-owned rows intern under `declaring_struct_key`, not `key`.
    let mut field_descrs = Vec::with_capacity(spec.all_fielddescrs.len());
    for field in &spec.all_fielddescrs {
        let intern_key = packed_field_intern_key(field);
        let row_key = majit_ir::descr::LLType::Struct(packed_field_struct_key(spec, field));
        let Some(descr) = gc._cache_field.get(&row_key).and_then(|fields| {
            fields
                .get(intern_key)
                .or_else(|| fields.get(field.field_key()))
        }) else {
            continue;
        };
        if let Some(is_class_word) = field.is_class_word {
            descr.declare_class_word(is_class_word);
        }
        field_descrs.push(descr.clone());
    }
    Some(majit_ir::descr::SimpleDescrGroup {
        size_descr,
        field_descrs,
    })
}

/// Collector tid `register_minted_exception_classes` stored for this
/// TYPE, or `fallback` when the spec is not a minted class.
///
/// `GcLLDescr_framework.init_size_descr` writes
/// `TypeLayoutBuilder.get_type_id` into `descr.tid`. The fallback is the
/// truncated cache key the structural spec already carried.
fn minted_size_collector_tid(owner: &str, vtable: u64, fallback: u32) -> u32 {
    crate::minted_exception_classes::minted_exception_collector_tid(owner, vtable)
        .unwrap_or(fallback)
}

/// Stamp that id onto the cached SizeDescr and fix it there.
///
/// Parent layouts publish before kind-0 decode stamps tids
/// (`materialize_gccache_owned_descrs`: `publish_pyre_class_vtables`,
/// then `decode_kind0_descrs` which publishes packed parents before
/// parentless slots, then `drain_unresolved_gccache_tids`). The tid has
/// to be on the descr before that drain. A different nonzero collector
/// tid already on the slot is a host group that won the STRUCT key
/// (`descr.py` one SizeDescr per STRUCT); leave it. A zero or unresolved
/// tid is the structural placeholder and takes the minted id.
fn bind_minted_size_descr(cache_key: u64, owner: &str, vtable: u64) {
    let Some(sd) = interned_simple_size_descr(cache_key) else {
        return;
    };
    if let Some(tid) =
        crate::minted_exception_classes::minted_exception_collector_tid(owner, vtable)
    {
        stamp_size_descr_collector_tid(&sd, cache_key, tid);
        return;
    }
    bind_dict_storage_size_descr(&sd, cache_key, owner);
}

/// `gc.py` `GcLLDescr_framework.init_size_descr` stamps `descr.tid` from
/// `TypeLayoutBuilder.get_type_id(STRUCT)`. Each dict-storage STRUCT's
/// SizeDescr must carry the cell tid `register_traced_storage_box`
/// published. Assembler `OpKind::New` packs `BhSizeSpec.owner` empty;
/// STRUCT identity is `BhSizeSpec.type_id` and the field-name prefix.
/// Row `owner` is that STRUCT spelling. Distinct RDict specializations
/// keep distinct rows. Interpreter birth is
/// `try_gc_alloc_young_nonmoving_no_collect_raw` for the RDict
/// storages (`malloc_young_nonmoving_storage!`) and
/// `gc_alloc_nursery_storage_box` for kwargs.
struct DictStorageSizeBind {
    owner: &'static str,
    cell_tid: fn() -> u32,
    non_moving: bool,
}

const DICT_STORAGE_SIZE_BINDS: &[DictStorageSizeBind] = &[
    DictStorageSizeBind {
        owner: "rordereddict::RDict<ObjectKey,*mut PyObject,ObjectKeyBuildHasher>",
        cell_tid: pyre_object::dictmultiobject::object_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<IdentityKey,*mut PyObject,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::identitydict::identity_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<i64,*mut PyObject,BuildHasherDefault<IntKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::int_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<BytesKey,*mut PyObject,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::bytes_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<UnicodeKey,*mut PyObject,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::unicode_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<IdentityKey,i64,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::identity_memo_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<UnicodeKey,i64,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::unicode_memo_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<BytesKey,i64,BuildHasherDefault<ObjectKeyHasher>>",
        cell_tid: pyre_object::dictmultiobject::bytes_memo_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<StrKey,*mut PyObject,BuildHasherDefault<StrKeyHasher>>",
        cell_tid: pyre_object::celldict::module_dict_storage_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "rordereddict::RDict<ObjectKey,(),ObjectKeyBuildHasher>",
        cell_tid: pyre_object::setobject::set_items_gc_type_id,
        non_moving: true,
    },
    DictStorageSizeBind {
        owner: "Tuple<*mut RList,*mut RList>",
        cell_tid: pyre_object::kwargsdict::kwargs_dict_storage_gc_type_id,
        non_moving: false,
    },
];

fn interned_simple_size_descr(cache_key: u64) -> Option<Arc<majit_ir::descr::SimpleSizeDescr>> {
    if cache_key == 0 {
        return None;
    }
    let key = majit_ir::descr::LLType::Struct(cache_key);
    let gc = majit_ir::descr::gc_cache().lock();
    let size_ref = gc._cache_size.get(&key).cloned()?;
    majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref).ok()
}

fn stamp_size_descr_collector_tid(sd: &majit_ir::descr::SimpleSizeDescr, cache_key: u64, tid: u32) {
    let current = majit_ir::descr::SizeDescr::type_id(sd);
    if current == 0 || majit_ir::descr::struct_tid_is_unresolved(cache_key, current) {
        sd.set_type_id(tid);
        sd.fix_collector_tid();
    } else if current == tid {
        sd.fix_collector_tid();
    }
}

/// The STRUCT keys each [`DICT_STORAGE_SIZE_BINDS`] row answers to, in row
/// order. Every decoded size descr asks for all of them.
static DICT_STORAGE_SIZE_KEYS: std::sync::LazyLock<Vec<[u64; 2]>> =
    std::sync::LazyLock::new(|| {
        DICT_STORAGE_SIZE_BINDS
            .iter()
            .map(|row| {
                [
                    majit_ir::descr::StructId::from_canonical_spelling(row.owner).as_u64(),
                    majit_ir::descr::path_hash(row.owner),
                ]
            })
            .collect()
    });

fn interned_size_descr_has_owner_prefix(
    sd: &majit_ir::descr::SimpleSizeDescr,
    owner: &str,
) -> bool {
    majit_ir::descr::SizeDescr::all_fielddescrs(sd)
        .iter()
        .any(|fd| {
            fd.field_name()
                .strip_prefix(owner)
                .is_some_and(|rest| rest.starts_with('.'))
        })
}

fn dict_storage_size_bind_for(
    cache_key: u64,
    owner: &str,
    sd: &majit_ir::descr::SimpleSizeDescr,
) -> Option<&'static DictStorageSizeBind> {
    DICT_STORAGE_SIZE_BINDS
        .iter()
        .zip(DICT_STORAGE_SIZE_KEYS.iter())
        .find(|(row, keys)| {
            owner == row.owner
                || (cache_key != 0 && keys.contains(&cache_key))
                || interned_size_descr_has_owner_prefix(sd, row.owner)
        })
        .map(|(row, _)| row)
}

fn bind_dict_storage_size_descr(
    sd: &majit_ir::descr::SimpleSizeDescr,
    cache_key: u64,
    owner: &str,
) {
    let Some(row) = dict_storage_size_bind_for(cache_key, owner, sd) else {
        return;
    };
    let tid = (row.cell_tid)();
    if tid == 0 {
        return;
    }
    stamp_size_descr_collector_tid(sd, cache_key, tid);
    sd.set_non_moving(row.non_moving);
}

/// If a dict-storage SizeDescr is already interned and still carries the
/// truncated cache-key sentinel, stamp the published cell tid onto that
/// same SizeDescr. Does not force the group: a later force reads the
/// published collector cell, and `register_unresolved_struct_tids` then
/// sees a collector tid and mints nothing for it.
pub fn restamp_dict_storage_size_descrs_if_unresolved() {
    let gc = majit_ir::descr::gc_cache().lock();
    for (key, size_ref) in &gc._cache_size {
        let majit_ir::descr::LLType::Struct(cache_key) = *key else {
            continue;
        };
        let Ok(sd) =
            majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref.clone())
        else {
            continue;
        };
        bind_dict_storage_size_descr(&sd, cache_key, "");
    }
}

fn simple_descr_group_from_bh_size(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
) -> majit_ir::descr::SimpleDescrGroup {
    if spec.type_id != 0 {
        force_declared_group(spec.type_id);
        if let Some(group) = published_declared_group(spec) {
            intern_packed_fields_into_gccache(spec);
            bind_minted_size_descr(spec.type_id, &spec.owner, spec.vtable);
            return group;
        }
    }
    if spec.type_id == 0 {
        // Never intern under STRUCT key 0. Prefer the serialized owner;
        // fall back to the display-name prefix, then a unique spelling so
        // empty-owner STRUCTs stay distinct.
        let display = spec
            .all_fielddescrs
            .first()
            .map(|f| f.name.as_str())
            .unwrap_or("");
        let (_, cache_key) = majit_ir::descr::struct_key_from_owner_or_name(&spec.owner, display);
        let (listed, own) = intern_packed_field_rows(spec, cache_key);
        let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
            u32::MAX,
            spec.size,
            spec.type_id as u32,
            cache_key,
            spec.vtable as usize,
            spec.is_gc_managed,
            spec.headerless,
            spec.is_immutable,
            &[],
            &[],
            &listed,
        );
        bind_own_fields_to_size(&group.size_descr, &own);
        bind_minted_size_descr(cache_key, &spec.owner, spec.vtable);
        return group;
    }
    // The spec describes every field as plain mutable: the codewriter's
    // `immutable_fields_by_struct` is empty for the whole LLBC pipeline, so a
    // serialized `BhDescr` carries no `descr.py:229
    // STRUCT._immutable_field(fieldname)` rank.  `force_declared_group` above
    // asked first; this mint runs only when that publication did not already
    // cover every field (`published_declared_group`).
    // `descr.py get_size_descr` + `:218-239 get_field_descr`
    // keyed publish: GcCache is the sole owner/cache for this STRUCT.
    // `init_size_descr` passes `get_type_id` as the tid, and the cache
    // key stays the STRUCT identity.
    // Parent-owned rows intern under the nested STRUCT; key-0 own rows
    // intern under this STRUCT. Listed order is the walker's flattened
    // order (`heaptracker.py all_fielddescrs`).
    let tid = minted_size_collector_tid(&spec.owner, spec.vtable, spec.type_id as u32);
    let (listed, own) = intern_packed_field_rows(spec, spec.type_id);
    let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
        u32::MAX,
        spec.size,
        tid,
        spec.type_id,
        spec.vtable as usize,
        spec.is_gc_managed,
        spec.headerless,
        spec.is_immutable,
        &[],
        &[],
        &listed,
    );
    bind_own_fields_to_size(&group.size_descr, &own);
    bind_minted_size_descr(spec.type_id, &spec.owner, spec.vtable);
    group
}

/// Field counts for STRUCT rows that already carry a vtable.
///
/// `descr.py` `get_size_descr` returns the cached row. `pyjitpl.py`
/// `finish_setup_descrs` does not lock `GcCache` again for every packed
/// record to notice that. One pass fills this table; a later record compares
/// `type_id` and the field count.
pub(crate) fn kind0_vtable_field_counts() -> Vec<(u64, u32)> {
    let gc = majit_ir::descr::gc_cache().lock();
    let mut rows = Vec::new();
    for (key, size_ref) in &gc._cache_size {
        let majit_ir::descr::LLType::Struct(type_id) = *key else {
            continue;
        };
        let Ok(size) =
            majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref.clone())
        else {
            continue;
        };
        if size.vtable() == 0 {
            continue;
        }
        let Ok(nfields) =
            u32::try_from(majit_ir::descr::SizeDescr::all_fielddescrs(size.as_ref()).len())
        else {
            continue;
        };
        rows.push((type_id, nfields));
    }
    rows.sort_unstable();
    rows
}

/// `descr.py` `get_size_descr` / `get_field_descr` — the STRUCT row is
/// already in `GcCache`, carries a vtable, and lists the same fields the
/// packed record would rebuild. A count mismatch still mints: a declared
/// group can carry gc edges the packed list does not.
pub(crate) fn kind0_layout_already_published(type_id: u64, nfields: u32) -> bool {
    if type_id == 0 {
        return false;
    }
    let key = majit_ir::descr::LLType::Struct(type_id);
    let gc = majit_ir::descr::gc_cache().lock();
    let Some(size_ref) = gc._cache_size.get(&key).cloned() else {
        return false;
    };
    let Ok(size) = majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref)
    else {
        return false;
    };
    if size.vtable() == 0 {
        return false;
    }
    majit_ir::descr::SizeDescr::all_fielddescrs(size.as_ref()).len() == nfields as usize
}

/// STRUCT keys `GcCache` already holds a size or field row for, taken in one
/// lock.
///
/// `descr.py` `get_size_descr` consults the cache once per STRUCT.
/// `finish_setup_descrs` does not lock again for every parentless slot.
/// A nonempty `_cache_field` row counts: that STRUCT is treated
/// as already published even when `_cache_size` has no entry.
pub(crate) fn kind0_present_struct_ids() -> Vec<u64> {
    let gc = majit_ir::descr::gc_cache().lock();
    let mut ids = Vec::new();
    for key in gc._cache_size.keys() {
        let majit_ir::descr::LLType::Struct(type_id) = *key else {
            continue;
        };
        if type_id != 0 {
            ids.push(type_id);
        }
    }
    for (key, fields) in &gc._cache_field {
        if fields.is_empty() {
            continue;
        }
        let majit_ir::descr::LLType::Struct(type_id) = *key else {
            continue;
        };
        if type_id != 0 {
            ids.push(type_id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Type ids `descr.py` `get_size_descr` already holds.
///
/// `pyjitpl.py` `finish_setup_descrs` does not lock `GcCache` again for every
/// parentless size slot. One pass records a row with a vtable or a field
/// list. A vtable-less shell with no fields stays out, so a later slot can
/// still upgrade it through `register_keyed_size`.
pub(crate) fn kind0_published_size_ids() -> Vec<u64> {
    let gc = majit_ir::descr::gc_cache().lock();
    let mut ids = Vec::new();
    for (key, size_ref) in &gc._cache_size {
        let majit_ir::descr::LLType::Struct(type_id) = *key else {
            continue;
        };
        if type_id == 0 {
            continue;
        }
        let Ok(size) =
            majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref.clone())
        else {
            continue;
        };
        if size.vtable() == 0
            && majit_ir::descr::SizeDescr::all_fielddescrs(size.as_ref()).is_empty()
        {
            continue;
        }
        ids.push(type_id);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// `descr.py` `get_size_descr` — the STRUCT row is already in `GcCache`.
/// A later size slot is that descr: do not bincode its field list again.
/// A vtable-less shell with no fields still decodes, so `register_keyed_size`
/// can upgrade it.
pub(crate) fn kind0_size_already_published(type_id: u64) -> bool {
    if type_id == 0 {
        return false;
    }
    let key = majit_ir::descr::LLType::Struct(type_id);
    let gc = majit_ir::descr::gc_cache().lock();
    let Some(size_ref) = gc._cache_size.get(&key).cloned() else {
        return false;
    };
    majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleSizeDescr>(size_ref).is_ok_and(
        |size| {
            size.vtable() != 0
                || !majit_ir::descr::SizeDescr::all_fielddescrs(size.as_ref()).is_empty()
        },
    )
}

/// descr.py `get_field_descr` fieldname for a packed parent row.
///
/// The map key is the STRUCT-local name. A vacant `field_key` on the wire
/// still carries the printable `STRUCT.field` display in `name`.
fn packed_field_intern_key(field: &majit_jitcode::jitcode::BhFieldSpec) -> &str {
    if !field.field_key.is_empty() {
        field.field_key.as_str()
    } else {
        field.name.rsplit('.').next().unwrap_or(field.name.as_str())
    }
}

/// STRUCT key a packed row interned under (`descr.py` `get_field_descr`).
///
/// A nonzero `declaring_struct_key` is that nested STRUCT; 0 is the
/// enclosing size record's `type_id`.
fn packed_field_struct_key(
    size: &majit_jitcode::jitcode::BhSizeSpec,
    row: &majit_jitcode::jitcode::BhFieldSpec,
) -> u64 {
    row.packed_struct_key(size.type_id)
}

fn intern_packed_row_declaring(
    gc: &mut majit_ir::descr::GcCache,
    size: &majit_jitcode::jitcode::BhSizeSpec,
    row: &majit_jitcode::jitcode::BhFieldSpec,
) -> Arc<majit_ir::descr::SimpleFieldDescr> {
    let struct_key = majit_ir::descr::LLType::Struct(packed_field_struct_key(size, row));
    gc.get_field_descr_declaring_spec(struct_key, &row.field_descr_spec())
}

/// Intern packed `all_fielddescrs` in walker order (`descr.py`
/// `get_field_descr`). A nonzero `declaring_struct_key` is the nested
/// STRUCT; key 0 uses `child_cache_key`. Non-first nested STRUCTs can
/// sit between parent-owned leaves, so this is not a prefix split.
fn intern_packed_field_rows(
    spec: &majit_jitcode::jitcode::BhSizeSpec,
    child_cache_key: u64,
) -> (
    Vec<Arc<majit_ir::descr::SimpleFieldDescr>>,
    Vec<Arc<majit_ir::descr::SimpleFieldDescr>>,
) {
    let mut listed = Vec::new();
    let mut own = Vec::new();
    {
        let mut gc = majit_ir::descr::gc_cache().lock();
        for row in &spec.all_fielddescrs {
            let struct_key =
                majit_ir::descr::LLType::Struct(row.packed_struct_key(child_cache_key));
            let fd = gc.get_field_descr_declaring_spec(struct_key, &row.field_descr_spec());
            if row.declaring_struct_key == 0 {
                own.push(fd.clone());
            }
            listed.push(fd);
        }
    }
    (listed, own)
}

fn bind_own_fields_to_size(
    size: &Arc<majit_ir::descr::SimpleSizeDescr>,
    own: &[Arc<majit_ir::descr::SimpleFieldDescr>],
) {
    let parent: DescrRef = size.clone();
    for fd in own {
        fd.set_parent_descr(&parent);
    }
}

/// `descr.py` `get_field_descr`: intern each packed field whose
/// `(STRUCT, fieldname)` slot is still vacant.
///
/// A declared group can list a subset of `heaptracker.all_fielddescrs`.
/// That listed ranking stays on the SizeDescr; leftover names still occupy
/// `_cache_field` so an EffectInfo member that names them resolves.
pub(crate) fn intern_packed_fields_into_gccache(spec: &majit_jitcode::jitcode::BhSizeSpec) {
    if spec.type_id == 0 {
        return;
    }
    let mut gc = majit_ir::descr::gc_cache().lock();
    for field in &spec.all_fielddescrs {
        let row_key = packed_field_struct_key(spec, field);
        if row_key == 0 {
            continue;
        }
        let struct_key = majit_ir::descr::LLType::Struct(row_key);
        let intern_key = packed_field_intern_key(field);
        let already = gc._cache_field.get(&struct_key).and_then(|inner| {
            inner
                .get(intern_key)
                .or_else(|| inner.get(field.field_key()))
        });
        if already.is_some() {
            continue;
        }
        let _ = intern_packed_row_declaring(&mut gc, spec, field);
    }
}

pub(crate) fn publish_kind0_parent_layout(spec: majit_jitcode::jitcode::BhSizeSpec) {
    if spec.type_id == 0 {
        return;
    }
    // `descr.py` `get_field_descr` returns the cached row. A declared group
    // already filled the listed fields; leftover packed names still have to
    // occupy `_cache_field` (`get_field_descr` on a cache miss).
    force_declared_group(spec.type_id);
    if published_declared_group(&spec).is_some() {
        intern_packed_fields_into_gccache(&spec);
        bind_minted_size_descr(spec.type_id, &spec.owner, spec.vtable);
        return;
    }
    let cache_key = spec.type_id;
    let vtable = spec.vtable;
    let owner = spec.owner.clone();
    let tid = minted_size_collector_tid(&owner, vtable, cache_key as u32);
    let (listed, own) = intern_packed_field_rows(&spec, cache_key);
    let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
        u32::MAX,
        spec.size,
        tid,
        cache_key,
        vtable as usize,
        spec.is_gc_managed,
        spec.headerless,
        spec.is_immutable,
        &[],
        &[],
        &listed,
    );
    bind_own_fields_to_size(&group.size_descr, &own);
    bind_minted_size_descr(cache_key, &owner, vtable);
}

/// `descr.py` `get_field_descr` for a STRUCT that is not cached yet.
/// Field names stay the packed record's bytes.
pub(crate) fn publish_borrowed_parent_layout(layout: majit_jitcode::jitcode::StaticParentLayout) {
    if layout.type_id == 0 {
        return;
    }
    let owner = layout.owner;
    let vtable = layout.vtable;
    let cache_key = layout.type_id;
    let tid = minted_size_collector_tid(owner, vtable, cache_key as u32);
    let mut listed = Vec::new();
    let mut own = Vec::new();
    {
        let mut gc = majit_ir::descr::gc_cache().lock();
        for field in &layout.fields {
            let struct_key = majit_ir::descr::LLType::Struct(field.packed_struct_key(cache_key));
            let fd = gc.get_field_descr_declaring_spec(struct_key, &field.field_descr_spec());
            if field.declaring_struct_key == 0 {
                own.push(fd.clone());
            }
            listed.push(fd);
        }
    }
    let group = majit_ir::descr::make_simple_descr_group_keyed_with_inlined_parent(
        u32::MAX,
        layout.size,
        tid,
        cache_key,
        vtable as usize,
        layout.is_gc_managed,
        layout.headerless,
        layout.is_immutable,
        &[],
        &[],
        &listed,
    );
    bind_own_fields_to_size(&group.size_descr, &own);
    bind_minted_size_descr(cache_key, owner, vtable);
}

/// `claimed_index` is the descr's own `index_in_parent` claim, passed beside
/// `field` rather than read off it: `BhFieldSpec` is the shape of a PARENT's
/// field-list entry, where every index is a real position, so its field is a
/// plain `usize` and cannot carry the "never resolved a slot" state that a
/// standalone `BhDescr::Field` can be in. Flattening it here is what made the
/// unresolved-mint table unsplittable.
fn field_descr_from_bh_field(
    field: &majit_jitcode::jitcode::BhFieldSpec,
    parent: Option<&majit_jitcode::jitcode::BhSizeSpec>,
    claimed_index: Option<usize>,
) -> DescrRef {
    if let Some(parent) = parent {
        // `descr.py get_field_descr` cache-hit: when the parent
        // STRUCT is published in `_cache_size`, walk its
        // `all_fielddescrs()` directly so the returned Arc is the
        // runtime `PyreFieldDescr` (or analyzer-published
        // `SimpleFieldDescr`).  Both back-reference the same parent
        // SizeDescr via `parent_descr` (descr.py), so the
        // an adapter wrapper is unnecessary on this path — analyzer
        // raw-set Arcs and runtime allocator descrs share
        // one identity slot.
        let row_key = packed_field_struct_key(parent, field);
        if row_key != 0 {
            let key = majit_ir::descr::LLType::Struct(row_key);
            let field_key = field.field_key();
            let mut gc = majit_ir::descr::gc_cache().lock();
            // `descr.py cache[STRUCT][fieldname]` hit.
            if let Some(fd) = gc
                ._cache_field
                .get(&key)
                .and_then(|inner| inner.get(field_key))
            {
                return fd.clone() as DescrRef;
            }
            // Miss with the parent STRUCT published: mint through
            // `descr.py get_field_descr` so this resolution and the
            // walker's (`pyjitpl/dispatch.rs field_descr_ref_from_bh`) share
            // one Arc.  `descr.py parent_descr = get_size_descr(STRUCT)`
            // needs the `_cache_size` slot, so only take this route when it
            // is populated.
            if gc._cache_size.contains_key(&key) {
                let fd = gc.get_field_descr_declaring(
                    key,
                    &field_key,
                    Some(field.name.as_str()),
                    field.offset,
                    field.field_size,
                    field.field_type,
                    field.is_immutable,
                    field.is_quasi_immutable,
                    field.field_flag,
                    field.index,
                    false,
                    claimed_index,
                    // This is the route that lets a serialized spec populate
                    // the `(STRUCT, fieldname)` slot a layout producer will
                    // later find cached, so it carries the declaration rather
                    // than leaving the name fallback to seed it.
                    field.is_class_word,
                    field.load_is_acquire,
                    field.store_is_release,
                );
                return fd as DescrRef;
            }
        }
        // Cache miss / non-keyed parent — fall back to the descr group
        // field itself; the keyed path minted it through get_field_descr.
        let group = simple_descr_group_from_bh_size(parent);
        if let Some((pos, _)) =
            parent.all_fielddescrs.iter().enumerate().find(|(_, spec)| {
                spec.offset == field.offset && spec.field_key() == field.field_key()
            })
        {
            if let Some(descr) = group.field_descrs.get(pos) {
                return descr.clone() as DescrRef;
            }
        }
    }

    let owner = parent.map(|p| p.owner.as_str()).unwrap_or("");
    let (struct_key, _) = majit_ir::descr::struct_key_from_owner_or_name(owner, &field.name);
    // `get_field_descr` already stores the Arc in `_cache_field`, which
    // `setup_descrs` walks. Do not call `register_field` while this guard
    // is live: that helper locks `gc_cache` again.
    majit_ir::descr::gc_cache()
        .lock()
        .get_field_descr_declaring(
            struct_key,
            field.field_key(),
            Some(field.name.as_str()),
            field.offset,
            field.field_size,
            field.field_type,
            field.is_immutable,
            field.is_quasi_immutable,
            field.field_flag,
            u32::MAX,
            false,
            claimed_index,
            field.is_class_word,
            field.load_is_acquire,
            field.store_is_release,
        ) as DescrRef
}

/// Heapcache identity for one `BhDescr::Field` access.
///
/// `heaptracker.get_fielddescr_index_in` numbers a field by its slot, and
/// `HeapCache` keys a read by `Descr::index()`.  `fielddescrof` keeps that
/// slot on a `Vec` or fat-pointer part, then moves the offset and suffixes
/// the name (`.data`, `.len`, `.buf`, `.vtable`).  `.vtable` is the vtable word
/// of `&dyn`.  The two words then share one index, so a later read of the
/// vtable returns the data word.
///
/// A suffixed part whose parent slot does not describe this access takes
/// `u32::MAX` (interned at mint). A part that still describes the slot keeps
/// the position, and so does every access that is not one of those parts.
fn heapcache_index_for_field_access(
    index_in_parent: Option<usize>,
    parent: Option<&majit_jitcode::jitcode::BhSizeSpec>,
    name: &str,
    offset: usize,
    field_size: usize,
    field_type: Type,
    _is_field_signed: bool,
) -> u32 {
    let slot_describes_access = match (index_in_parent, parent) {
        (Some(index), Some(parent_spec)) => {
            parent_spec.all_fielddescrs.get(index).is_some_and(|spec| {
                spec.offset == offset
                    && spec.field_size == field_size
                    && spec.field_type == field_type
            })
        }
        _ => false,
    };
    let split_part = name.ends_with(".data")
        || name.ends_with(".len")
        || name.ends_with(".buf")
        || name.ends_with(".vtable");
    if parent.is_some() && index_in_parent.is_some() && split_part && !slot_describes_access {
        return u32::MAX;
    }
    match index_in_parent {
        Some(index) => index as u32,
        None => u32::MAX,
    }
}

pub(crate) fn bh_field_cache_key<'a>(owner: &str, name: &'a str) -> &'a str {
    // `descr.py` keys `cache[STRUCT][fieldname]` by the field name the
    // STRUCT already stores. The owner prefix is only a printable
    // qualification on the wire, so strip it in place instead of
    // allocating `format!("{owner}.")` on every kind-0 field.
    majit_jitcode::jitcode::bh_field_cache_key(owner, name)
}

/// STRUCT identity `simple_descr_group_from_bh_size` uses for `owner`.
///
/// `descr.py get_interiorfield_descr` then does
/// `get_field_descr(gc_ll_descr, REALARRAY.OF, name)` under that STRUCT.
fn interior_element_struct_key(
    owner: &majit_jitcode::jitcode::BhSizeSpec,
    field: &majit_jitcode::jitcode::BhFieldSpec,
) -> majit_ir::descr::LLType {
    if owner.type_id != 0 {
        majit_ir::descr::LLType::Struct(owner.type_id)
    } else {
        let display = owner
            .all_fielddescrs
            .first()
            .map(|f| f.name.as_str())
            .unwrap_or(field.name.as_str());
        majit_ir::descr::struct_key_from_owner_or_name(&owner.owner, display).0
    }
}

/// Field half of `descr.py get_interiorfield_descr` on a cache miss:
/// `fielddescr = get_field_descr(gc_ll_descr, REALARRAY.OF, name)` after
/// `parent_descr = get_size_descr(gccache, REALARRAY.OF)`.
///
/// `get_size_descr` mints the parent before any field is attached, and
/// `bh_interior_field_specs_from_array_descr` copies that empty
/// `all_fielddescrs`. Intern the leaf through
/// `GcCache::get_field_descr_declaring` so it is the
/// `_cache_field[(STRUCT, fieldname)]` entry and carries the parent.
/// One `gc_cache()` guard covers the size shell and the field; the
/// mutex is not reentrant, so this must not call `gc_cache()` again
/// (and must not force a `LazyLock`) while the guard is held.
fn field_descr_from_interior_element_struct(
    owner: &majit_jitcode::jitcode::BhSizeSpec,
    field: &majit_jitcode::jitcode::BhFieldSpec,
) -> Arc<dyn majit_ir::descr::FieldDescr> {
    use majit_ir::descr::{FieldlessShell, gc_cache};
    let struct_key = interior_element_struct_key(owner, field);
    let mut gc = gc_cache().lock();
    // descr.py get_size_descr(gccache, REALARRAY.OF) — fieldless first half.
    let _parent = gc.get_size_descr_fieldless(
        struct_key.clone(),
        owner.size,
        owner.vtable as usize,
        owner.is_immutable,
        FieldlessShell::HostGroupPending,
    );
    gc.get_field_descr_declaring(
        struct_key,
        field.field_key(),
        Some(field.name.as_str()),
        field.offset,
        field.field_size,
        field.field_type,
        field.is_immutable,
        field.is_quasi_immutable,
        field.field_flag,
        field.index,
        false,
        Some(field.index_in_parent),
        field.is_class_word,
        field.load_is_acquire,
        field.store_is_release,
    ) as Arc<dyn majit_ir::descr::FieldDescr>
}

/// `descr.py get_interiorfield_descr` keys `(ARRAY, name, arrayfieldname)`
/// on the ARRAY's `_cache_array` identity.  The resolved array descr's
/// `cache_key()` is that slot; a still-unstamped descr falls back to the
/// factory key used to intern it.
fn resolved_array_interior_key(array: &dyn majit_ir::descr::ArrayDescr, factory_key: u64) -> u64 {
    match array.cache_key() {
        0 => factory_key,
        key => key,
    }
}

/// `descr.py get_interiorfield_descr` cache-or-mint keyed on the resolved
/// ARRAY identity.  A zero key is an array-of-structs without ARRAY
/// identity — `get_interiorfield_descr` never returns an uncached descr.
fn get_or_mint_interior_field_descr(
    array_descr: &Arc<dyn majit_ir::descr::ArrayDescr>,
    factory_key: u64,
    cache_name: String,
    field_descr: Arc<dyn majit_ir::descr::FieldDescr>,
) -> DescrRef {
    use majit_ir::descr::{LLType, gc_cache};
    let resolved_key = resolved_array_interior_key(array_descr.as_ref(), factory_key);
    if resolved_key == 0 {
        panic!(
            "descr.py get_interiorfield_descr: array-of-structs without ARRAY identity \
             (base_size={}, item_size={})",
            array_descr.base_size(),
            array_descr.item_size(),
        );
    }
    gc_cache().lock().get_interiorfield_descr(
        LLType::Array(resolved_key),
        cache_name,
        String::new(),
        array_descr.clone(),
        field_descr,
    )
}

/// Keyed sibling: accepts the u64 `cache_key` (= `path_hash(array_type_id)`)
/// so the freshly-minted `SimpleArrayDescr` lands in
/// `gc_cache._cache_array[LLType::Array(cache_key)]` in addition to
/// the snapshot order Vec.  Mirrors PyPy `cpu.arraydescrof(ARRAY)`
/// per-ARRAY cache identity (`descr.py get_array_descr`).  `cache_key == 0`
/// is the no-identity sentinel — registers via the non-keyed path.
pub fn make_struct_array_descr_full_keyed(
    descr_index: u32,
    base_size: usize,
    item_size: usize,
    len_offset: Option<usize>,
    type_id: u32,
    cache_key: u64,
    item_type: Type,
    interior_fields: &[majit_jitcode::jitcode::BhInteriorFieldSpec],
    is_gc: bool,
) -> DescrRef {
    use majit_ir::descr::{ArrayFlag, LLType, SimpleArrayDescr, gc_cache, try_downcast_arc};
    // `descr.py get_array_descr(gccache, ARRAY)` cache-or-mint:
    // an `LLType::Array(cache_key)` cache hit returns the existing Arc
    // (the `SimpleArrayDescr` in the slot — from a prior analyzer call
    // or from a runtime mint via `make_array_descr_with_full_id`); only
    // a miss mints a fresh
    // descr.  Matches PyPy `cpu.arraydescrof(ARRAY)` per-ARRAY object
    // identity — both pyre runtime mint sites and analyzer share a
    // single Arc per cache key.  `cache_key == 0` is the no-identity
    // sentinel (legacy non-keyed callers) — mint locally, no cache
    // publication.
    let array_descr_dyn: DescrRef = if cache_key != 0 {
        let array_key = LLType::Array(cache_key);
        let cached = gc_cache().lock().get_array_descr(
            array_key.clone(),
            base_size,
            item_size,
            ArrayFlag::Struct,
            item_type,
            len_offset.is_none(),
            len_offset.unwrap_or(0),
            false,
            '\x00',
            is_gc,
        );
        // PyPy `gc.py init_array_descr` stamps `descr.tid`
        // from `layoutbuilder.get_type_id(A)` — a dense sequential
        // GC type id.  Pyre does not yet port the layoutbuilder
        // analog, so the cache-hit branch only
        // updates the per-trace `descr_index` and leaves
        // `SimpleArrayDescr.type_id` at its mint default (0, set in
        // `get_array_descr`).  The `BhDescr::Array.type_id` payload threaded
        // through this helper is the producer-side `path_hash(array_type_id)`
        // and already lands in `SimpleArrayDescr.cache_key` via the
        // `get_array_descr` cache-miss-mint stamp — structural identity (`cache_key`) is decoupled from GC tid
        // (`type_id`) per the `ArrayDescr::cache_key` trait doc.  Runtime
        // registrations (`SimpleArrayDescr` from the runtime mint
        // factories) carry their real GC tid at mint and win the cache
        // slot.
        cached.set_index(descr_index);
        cached
    } else {
        // No cache identity — local mint.  Two `cache_key == 0`
        // entries are intentionally distinct STRUCTs sharing the
        // no-identity sentinel; per-`make_array_descr` legacy callers
        // rely on this.
        let mut raw_array_descr = SimpleArrayDescr::with_flag(
            descr_index,
            base_size,
            item_size,
            type_id,
            item_type,
            ArrayFlag::Struct,
        );
        raw_array_descr.set_is_gc_managed(is_gc);
        raw_array_descr.lendescr = maybe_array_lendescr_at_offset(len_offset);
        let arc: DescrRef = Arc::new(raw_array_descr);
        majit_ir::descr_registry::register_array(arc.clone());
        arc
    };
    if interior_fields.is_empty() {
        return array_descr_dyn;
    }

    // Upcast the cached array descr to `Arc<dyn ArrayDescr>` for
    // `SimpleInteriorFieldDescr.array_descr` storage.  The cache slot
    // always holds a concrete `SimpleArrayDescr` (analyzer mint,
    // gc_cache internal mint, or runtime mint); downcast to the
    // concrete Arc type, then upcast.
    let array_descr_for_interior: Arc<dyn majit_ir::descr::ArrayDescr> =
        try_downcast_arc::<SimpleArrayDescr>(array_descr_dyn.clone())
            .expect("array descriptor cache must hold SimpleArrayDescr for struct arrays");

    let mut descrs: Vec<DescrRef> = Vec::new();
    for interior in interior_fields {
        let field = &interior.field;
        // A parent list that already holds this row keeps that group's
        // Arc. An empty list (or a list with no matching row) is
        // `descr.py get_interiorfield_descr`'s miss arm:
        // `fielddescr = get_field_descr(gc_ll_descr, REALARRAY.OF, name)`
        // after `get_size_descr(gccache, REALARRAY.OF)`. The SizeDescr
        // `get_size_descr` minted before `heaptracker.all_fielddescrs`
        // has an empty list; intern the leaf through gccache rather than
        // minting a parentless `SimpleFieldDescr` outside `_cache_field`.
        let (field_dyn, cache_name): (Arc<dyn majit_ir::descr::FieldDescr>, String) =
            if interior.owner.all_fielddescrs.is_empty() {
                (
                    field_descr_from_interior_element_struct(&interior.owner, field),
                    field.field_key().to_string(),
                )
            } else {
                let owner_group = simple_descr_group_from_bh_size(&interior.owner);
                let field_pos = interior
                    .owner
                    .all_fielddescrs
                    .iter()
                    .position(|candidate| {
                        candidate.index_in_parent == field.index_in_parent
                            && candidate.name == field.name
                    })
                    .unwrap_or(field.index_in_parent);
                if let Some(field_descr) = owner_group.field_descrs.get(field_pos) {
                    // `descr.py get_interiorfield_descr` keys
                    // `(ARRAY, name, arrayfieldname)` on the field name
                    // `get_field_descr` used as `cache[STRUCT][fieldname]`.
                    // That is `BhFieldSpec::field_key`; strip a `STRUCT.`
                    // owner prefix when the spec still carries one
                    // (`bh_field_cache_key`). A `repr(transparent)` leaf
                    // keeps its dotted `field.leaf` key, same as a bare
                    // `f_hash`.
                    let cache_name =
                        bh_field_cache_key(&interior.owner.owner, field.field_key()).to_string();
                    (field_descr.clone(), cache_name)
                } else {
                    (
                        field_descr_from_interior_element_struct(&interior.owner, field),
                        field.field_key().to_string(),
                    )
                }
            };
        // `descr.py get_interiorfield_descr` cache-or-mint is keyed on
        // the resolved ARRAY's `_cache_array` identity (`cache_key()`),
        // not the factory argument — a `type_id == 0` BhDescr that still
        // carries `array_type_id` interned under `array_cache_key` and
        // must share that slot.  A still-zero key is an invariant
        // violation (`get_interiorfield_descr` never returns an
        // uncached descr).
        let ifd: DescrRef = get_or_mint_interior_field_descr(
            &array_descr_for_interior,
            cache_key,
            cache_name,
            field_dyn,
        );
        // Per-trace `interior.index` stamp matches the analyzer's
        // `cc.interiorfielddescrof` codewriter idx convention.
        ifd.set_index(interior.index);
        descrs.push(ifd);
    }

    // `descr.py get_array_descr` assigns interiors then
    // `gccache.init_array_descr`. Cache-hit first-wins does not
    // re-register.
    gc_cache()
        .lock()
        .attach_array_interiorfielddescrs(&array_descr_dyn, descrs);
    array_descr_dyn
}

/// Concrete `JitCodeDescr` adapter for `inline_call_*` opcodes.
///
/// RPython parity: `JitCode(AbstractDescr)` carries `fnaddr` +
/// `calldescr` + the callee's bytecode body and is emitted directly as
/// the descr operand of `inline_call_*`. The codewriter side surfaces
/// this as `BhDescr::JitCode { jitcode_index, fnaddr, calldescr }`
/// (`majit-jitcode/src/codewriter/jitcode.rs`); the trace-side
/// walker (`jitcode_dispatch.rs::WalkContext`) consumes
/// `&[Arc<dyn Descr>]` and queries `as_jitcode_descr()` /
/// `jitcode_index()`.
///
/// `PyreJitCodeDescr` bridges those two layers: production callers
/// build a `Vec<DescrRef>` from the codewriter's `BhDescr` pool via
/// [`make_descr_from_bh`] (each `BhDescr::JitCode` wraps in this
/// struct so the walker's `as_jitcode_descr() -> Some(&self)` cast
/// succeeds; Field/Array/Size become `PyreFieldDescr` /
/// `SimpleArrayDescr` / `PyreSizeDescr`; `Call` becomes a
/// `MetaCallDescr` carrying the codewriter's `EffectInfo`).
///
/// Tests in `jitcode_dispatch.rs` previously used a `TestJitCodeDescr`
/// duplicate of this shape — production code now goes through the same
/// type so the test fixture can be progressively replaced without
/// behaviour drift.
#[derive(Debug)]
pub struct PyreJitCodeDescr {
    jitcode_index: usize,
}

impl PyreJitCodeDescr {
    /// Build a `PyreJitCodeDescr` with the given runtime jitcode index.
    /// `jitcode_index` indexes into the runtime's all-jitcodes table
    /// (`pyre-jit-trace/src/jitcode_runtime.rs::ALL_JITCODES`); the
    /// walker's `sub_jitcode_lookup` resolves it to the callee's body.
    pub fn new(jitcode_index: usize) -> Self {
        Self { jitcode_index }
    }
}

impl Descr for PyreJitCodeDescr {
    fn as_jitcode_descr(&self) -> Option<&dyn JitCodeDescr> {
        Some(self)
    }
}

impl JitCodeDescr for PyreJitCodeDescr {
    fn jitcode_index(&self) -> usize {
        self.jitcode_index
    }
}

/// Build a `DescrRef` carrying a `PyreJitCodeDescr`. Production callers
/// use this when materializing the descr pool from a codewriter
/// `&[BhDescr]` (`BhDescr::JitCode { jitcode_index, .. }` → this
/// adapter).
pub fn make_jitcode_descr(jitcode_index: usize) -> DescrRef {
    Arc::new(PyreJitCodeDescr::new(jitcode_index))
}

/// Trace-side `SwitchDictDescr` adapter. The bytecode blackhole keeps
/// `BhDescr::Switch` directly; the MIFrame walker needs an `Arc<dyn Descr>`
/// slot for the same `Assembler.descrs` index.
#[derive(Debug)]
pub struct PyreSwitchDescr {
    dict: std::collections::HashMap<i64, usize>,
    const_keys_in_order: Vec<i64>,
}

impl PyreSwitchDescr {
    pub fn new(dict: std::collections::HashMap<i64, usize>) -> Self {
        let mut const_keys_in_order: Vec<i64> = dict.keys().copied().collect();
        const_keys_in_order.sort_unstable();
        Self {
            dict,
            const_keys_in_order,
        }
    }
}

impl Descr for PyreSwitchDescr {
    fn repr(&self) -> String {
        let entries = self
            .const_keys_in_order
            .iter()
            .map(|key| {
                let target = self
                    .dict
                    .get(key)
                    .expect("const_keys_in_order must mirror SwitchDictDescr.dict");
                format!("{key}: {target}")
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("<SwitchDictDescr {{{entries}}}>")
    }

    fn as_switch_descr(&self) -> Option<&dyn SwitchDescr> {
        Some(self)
    }
}

impl SwitchDescr for PyreSwitchDescr {
    fn lookup(&self, value: i64) -> Option<usize> {
        self.dict.get(&value).copied()
    }

    fn const_keys_in_order(&self) -> &[i64] {
        &self.const_keys_in_order
    }
}

#[cfg(test)]
mod switch_descr_tests {
    use super::*;

    #[test]
    fn pyre_switch_descr_repr_matches_rpython_switchdictdescr() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descr = PyreSwitchDescr::new(std::collections::HashMap::from([(9, 23), (5, 17)]));

        assert_eq!(
            <PyreSwitchDescr as Descr>::repr(&descr),
            "<SwitchDictDescr {5: 17, 9: 23}>"
        );
        assert_eq!(descr.const_keys_in_order(), &[5, 9]);
    }
}

/// `assembler.py Assembler.descrs` parity adapter — translate one
/// codewriter-side `BhDescr` slot (`majit-jitcode/src/codewriter/jitcode.rs`)
/// into the matching trace-side `Arc<dyn Descr>` so trace ops emitted
/// by the walker (`crate::jitcode_dispatch::dispatch_via_miframe`) can carry
/// real-content descrs instead of `make_fail_descr` placeholders.
///
/// RPython parity: in upstream the metainterp + blackhole interpreter
/// share one `metainterp_sd.all_descrs` list — the same Python object
/// is the field/array/call descr regardless of which path is reading
/// it. pyre carries the codewriter-side typed list (`BhDescr`) and the
/// trait-side `Arc<dyn Descr>` view (`DescrRef`) as separate Rust
/// types because `Arc<dyn Descr>` cannot be downcast safely; this
/// adapter is the single point that bridges them.
///
/// Every branch builds the same descriptor kind carried by the
/// codewriter-side `BhDescr`:
/// * `Field` — `offset`, `field_size`, `field_type`, signedness, and
///   immutable/quasi-immutable flags are preserved.
/// * `Array` — `base_size`, `itemsize`, `type_id`, item type, signedness,
///   and array-of-structs classification are preserved.
/// * `Size` — `size`, `type_id`, and `vtable` are preserved.
/// * `Call` — `BhCallDescr.arg_classes` (e.g. `"iR"`) maps to
///   `Vec<Type>` per char (`i`->Int, `r`->Ref, `f`->Float; `R`/`I`/`F`
///   var-list markers split into the per-arg base type), and
///   `result_type` (one of `'i','r','f','v'`) maps to the `Type` of
///   the call result. `extra_info` is threaded into
///   `make_call_descr_with_effect`, preserving RPython `call.py:320`
///   effectinfo_from_writeanalyze parity for descr cache keys and
///   residual-call classification.
/// * `Switch` / `VableField` / `VableArray` — trace-side adapters
///   preserve the descriptor slot instead of substituting a fail-descr
///   placeholder.
pub fn make_descr_from_bh(bh: &majit_jitcode::jitcode::BhDescr) -> DescrRef {
    use majit_jitcode::jitcode::BhDescr;
    match bh {
        BhDescr::Field {
            offset,
            field_size,
            field_type,
            field_flag,
            is_field_signed,
            is_immutable,
            is_quasi_immutable,
            index_in_parent,
            parent,
            name,
            owner,
            load_is_acquire,
            store_is_release,
            ..
        } => {
            let field_key = bh_field_cache_key(owner, name);
            // list-append codewriter descr-bridge: `_handle_list_call`
            // (codewriter/jtransform.rs) lowers list ops to the fields
            // `length` / `items` of owner `W_ListObject`, a runtime Rust type
            // absent from the codewriter struct layouts, so the assembler's
            // `fielddescrof` leaves these at offset 0 (the list header). Map
            // them to the canonical `W_LIST_DESCR_GROUP` entries the
            // walker-native list specializations already use.
            //
            // This runs BEFORE the parent-group lookup below, not after: when
            // the codewriter DOES model the parent struct, that lookup answers
            // with the parent group's own entry for the same offset, and the
            // field ends up carrying two descrs — the parent group's for a
            // codewriter-lowered body, `W_LIST_DESCR_GROUP`'s for the
            // walker-native specializations.  The heapcache and the optimizer's
            // heap pass both key on descr identity, so the split silently
            // breaks aliasing: the `w_list_append` sub-walk's
            // `SetfieldGc(length)` does not invalidate the `len(xs)`
            // read that follows it, which then folds to the pre-append length
            // (one skipped `list.pop(0)` per compiled loop entry). One field is
            // one descr — `metainterp_sd.all_descrs` has no second entry for a
            // field just because a different interpreter reached it.
            // Same split, one struct up: the shared `PyObject` header's
            // `w_class`. The walker pins a value's Python-level class by
            // reading offset 8 through `w_class_descr()`; a codewriter-lowered
            // body testing the same header — `is_plain_int1` reading
            // `value.w_class` (listobject.rs) — reaches it through the modelled
            // `PyObject` parent, whose group entry is a different identity for
            // the same field. The pinned constant then never reached the
            // second read, so the strict subclass test stayed symbolic and
            // re-emitted the load plus its null and equality tests.
            //
            // Like the leaves below this runs BEFORE the parent-group lookup,
            // which would otherwise answer with the parent's own entry.
            //
            // Only when the two spellings describe the same memory access.
            // Both universes size a pointer field from the target
            // (`w_class_descr` uses `WORD`, the codewriter
            // `layout::target_word_size()`), so the widths agree on every
            // target; the check stays as the guard that keeps a
            // differently-sized spelling from being widened onto the
            // canonical descr.
            if name.as_str() == "w_class"
                && matches!(
                    owner.as_str(),
                    "PyObject" | "pyre_object::pyobject::PyObject"
                )
            {
                let canonical = w_class_descr();
                if let Some(fd) = canonical.as_field_descr()
                    && fd.offset() == *offset
                    && fd.field_size() == *field_size
                    && fd.field_type() == *field_type
                {
                    return canonical;
                }
            }
            // `ExecutionContext` is the second red portal input and is not a
            // GC object. PUSH_EXC_INFO / POP_EXCEPT and portal guards use the
            // declared `EC_DESCR_GROUP`, while a translated helper body names
            // the same Rust fields through Charon's qualified owner. PyPy's
            // `GcCache.get_field_descr` returns one descriptor object for one
            // `(STRUCT, fieldname)`; keeping a second Arc here makes the heap
            // optimizer miss the intervening `sys_exc_value` read and erase a
            // live handler store. Bridge every EC field the walker itself
            // emits before the generic parent-group lookup, as the shared
            // `PyObject.w_class` bridge above already does.
            if matches!(
                owner.as_str(),
                "ExecutionContext"
                    | "executioncontext::ExecutionContext"
                    | "pyre_interpreter::executioncontext::ExecutionContext"
            ) {
                let canonical = match name.as_str() {
                    "sys_exc_value" => Some(ec_sys_exc_value_descr()),
                    "topframeref" => Some(ec_topframeref_descr()),
                    "accounted_activation" => Some(ec_accounted_activation_descr()),
                    "w_tracefunc" => Some(ec_w_tracefunc_descr()),
                    "profilefunc" => Some(ec_profilefunc_descr()),
                    "current_gen_or_coroutine" => Some(ec_current_gen_or_coroutine_descr()),
                    "mutate_w_tracefunc" => Some(ec_mutate_w_tracefunc_descr()),
                    "mutate_profilefunc" => Some(ec_mutate_profilefunc_descr()),
                    _ => None,
                };
                if let Some(canonical) = canonical
                    && let Some(field) = canonical.as_field_descr()
                    && field.offset() == *offset
                    && field.field_size() == *field_size
                    && field.field_type() == *field_type
                {
                    return canonical;
                }
            }
            // `FrameDebugData` is headerless (`vtable == 0`). A jitcode that
            // reads one of its fields (`get_w_f_trace` behind
            // `executioncontext.rs`'s trace hooks) names it through
            // `flatten_descr_by_ptr`; the parent-group lookup below skips a
            // vtable-less SizeDescr and mints
            // `T{cache_key}.FrameDebugData.w_f_trace`. Heap CSE keys on
            // descr identity, so that parallel mint keeps two reads of one
            // field apart and records a getfield at every opcode. One field
            // is one descr (`descr.py get_field_descr`); bridge to the
            // declared group before that mint, same as ExecutionContext
            // above.
            //
            // Flatten stores the display name (`FrameDebugData.w_f_trace`)
            // and the owner separately. The packed parent may spell the
            // owner `pyframe::FrameDebugData` or with the crate prefix;
            // both hash to the same STRUCT. Offset is the slot
            // `get_field_descr` already published.
            if matches!(
                owner.as_str(),
                "FrameDebugData"
                    | "pyframe::FrameDebugData"
                    | "pyre_interpreter::pyframe::FrameDebugData"
            ) && let Some(canonical) = frame_debug_data_field_descr_at_opt(*offset)
                && let Some(field) = canonical.as_field_descr()
                && field.field_size() == *field_size
                && field.field_type() == *field_type
            {
                return canonical;
            }
            // `GilReadyState.gil_ready` is the process-wide `gil_ready?`
            // word (`gil.py GILThreadLocals._immutable_fields_`);
            // `gil_disabled` is the second such word.
            // `#[jit_immutable_fields]` is on the STRUCT, so
            // `jtransform.py rewrite_op_getfield` emits
            // `record_quasiimmut_field`. The owner is named by leaf or by
            // module path. Bridge to the interned group row before the
            // generic parent lookup mints a mutable twin.
            if (owner.as_str() == "GilReadyState" || owner.as_str().ends_with("::GilReadyState"))
                && let Some(canonical) = gil_state_quasi_descr(name)
            {
                if let Some(field) = canonical.as_field_descr()
                    && field.offset() == *offset
                    && field.field_size() == *field_size
                    && field.field_type() == *field_type
                {
                    return canonical;
                }
            }
            // `ModuleDictStrategy.version` is `celldict.py` `"version?"`.
            // `jtransform.py rewrite_op_getfield` emits `record_quasiimmut_field`
            // for the translated read; the generated
            // `fielddescrof(ModuleDictStrategy, "version")` must be the
            // canonical object so `state.rs quasi_immut_descr` recognises it
            // by index. The codewriter names the owner by leaf or by module
            // path, as `is_pycode_w_globals_descr` does for PyCode's
            // generated `w_globals`. Size 8, Ref.
            if (owner.as_str() == "ModuleDictStrategy"
                || owner.as_str().ends_with("::ModuleDictStrategy"))
                && name.as_str() == "version"
            {
                let canonical = module_dict_version_descr();
                if *field_size == 8 && *field_type == Type::Ref {
                    return canonical;
                }
            }
            // `ModuleDictStrategy.mutate_version` is the hidden OBJECTPTR
            // `rclass.py _setup_repr` adds for `version?`. The codewriter
            // names the owner by leaf or by module path. Bridge to the
            // pointer-sized `Type::Ref` descr before the generic parent
            // lookup mints a twin. Lookup is by name
            // (`descr.py get_field_descr(STRUCT, fieldname)`).
            if (owner.as_str() == "ModuleDictStrategy"
                || owner.as_str().ends_with("::ModuleDictStrategy"))
                && name.as_str() == "mutate_version"
            {
                let canonical = module_dict_mutate_version_descr();
                if let Some(field) = canonical.as_field_descr()
                    && *field_size == field.field_size()
                {
                    return canonical;
                }
            }
            // `module.py Module.w_dict` is `_immutable_fields_ = ["w_dict"]`.
            // `jtransform.py rewrite_op_getfield` emits `getfield_*_pure`;
            // `opimpl_getfield_gc_*` folds ConstPtr+`is_always_pure`. The
            // codewriter names the owner by leaf or by module path. Bridge
            // to the interned group row before the generic parent lookup
            // mints a mutable twin.
            if matches!(
                owner.as_str(),
                "Module" | "module::Module" | "pyre_object::module::Module"
            ) {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_MODULE_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr()
                        && field.field_size() == *field_size
                        && field.field_type() == *field_type
                    {
                        return canonical;
                    }
                }
            }
            // `W_ModuleDictObject.mstrategy` is `dictmultiobject.py`
            // `"mstrategy?"`. `jtransform.py rewrite_op_getfield` emits
            // `record_quasiimmut_field` for the translated read; the generated
            // `fielddescrof(W_ModuleDictObject, "mstrategy")` must be the
            // canonical object so `state.rs quasi_immut_descr` recognises it
            // by index. `mutate_mstrategy` is the hidden OBJECTPTR
            // `rclass.py _setup_repr` adds for `mstrategy?`. The codewriter
            // names the owner by leaf or by module path. Bridge to the
            // pointer-sized `Type::Ref` descr before the generic parent
            // lookup mints a twin. Lookup is by name
            // (`descr.py get_field_descr(STRUCT, fieldname)`).
            if owner.as_str() == "W_ModuleDictObject"
                || owner.as_str().ends_with("::W_ModuleDictObject")
            {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_MODULE_DICT_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            // `function.py Function._immutable_fields_` `?` reads assemble
            // `record_quasiimmut_field` with this group's `mutate_<name>`
            // (`quasiimmut.py get_mutate_field_name`). Bridge by
            // `(STRUCT, fieldname)` so the hydrated Arc is the group row.
            // Flatten may store the display name (`Function.code`) with a
            // crate-qualified owner; `descr.py get_field_descr` keys the
            // STRUCT-local fieldname, so look up the leaf.
            if owner.as_str() == "PyCode" || owner.as_str().ends_with("::PyCode") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = PYCODE_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if owner.as_str() == "Function" || owner.as_str().ends_with("::Function") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = FUNCTION_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            // `typeobject.py W_TypeObject._immutable_fields_` `version_tag?` /
            // `w_name?` / `mro_w?[*]` assemble `record_quasiimmut_field` with
            // this group's `mutate_<name>` (`quasiimmut.py
            // get_mutate_field_name`). Bridge by `(STRUCT, fieldname)` so the
            // hydrated Arc is the group row, including the GC pointer slots
            // `type_object_custom_trace` walks.
            if owner.as_str() == "W_TypeObject" || owner.as_str().ends_with("::W_TypeObject") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_TYPE_OBJECT_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            // `mapdict.py` `AbstractAttribute.terminator` /
            // `Terminator.allow_unboxing?` /
            // `PlainAttribute.ever_mutated?` /
            // `UnboxedPlainAttribute.ever_mutated?` (inherited) /
            // `CachedAttributeHolder.attr?` / `typ?`. Owner match is
            // `mapdict::<Struct>` (the analyzer's `canonical_struct_name`
            // of the crate-stripped def-path), never the bare leaf
            // `Terminator` (`ullbc::Terminator`).
            if let Some(group) = mapdict_group_for_owner(owner.as_str()) {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = group
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if let Some(group) = d24_headerless_group_for_owner(owner.as_str()) {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = group
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if owner.as_str() == "W_Property" || owner.as_str().ends_with("::W_Property") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_PROPERTY_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if owner.as_str() == "StaticMethod" || owner.as_str().ends_with("::StaticMethod") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_STATICMETHOD_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if owner.as_str() == "ClassMethod" || owner.as_str().ends_with("::ClassMethod") {
                let leaf = field_key.rsplit('.').next().unwrap_or(field_key);
                if let Some(canonical) = W_CLASSMETHOD_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == leaf)
                {
                    let canonical = canonical.clone() as DescrRef;
                    if let Some(field) = canonical.as_field_descr() {
                        let nested_mutate = leaf.starts_with("mutate_") && *field_size == 2 * WORD;
                        if nested_mutate
                            || (field.field_size() == *field_size
                                && field.field_type() == *field_type)
                        {
                            return canonical;
                        }
                    }
                }
            }
            if owner.as_str() == "W_ListObject" {
                match name.as_str() {
                    // The `w_list_append` body's `match list.strategy` reads the
                    // header `strategy` field directly.  The codewriter resolves
                    // its offset but produces a `SimpleFieldDescr` with no
                    // `parent_descr` backreference, which the optimizer's
                    // `ensure_ptr_info_arg0` rejects.  Bridge it to the canonical
                    // group entry (correct offset + parent_descr).
                    "strategy" => return list_strategy_descr(),
                    "length" => return list_length_descr(),
                    "items" => return list_items_descr(),
                    _ => {}
                }
            }
            // list-append object-strategy capacity read: `list.obj_capacity` lowers
            // to getfield_gc_r(items) + getfield_gc_i(block.capacity). The
            // block's offset-0 GcArray length header IS the allocated
            // capacity (immutable for the block's lifetime).
            //
            // This must precede the generic parent-group lookup. Charon gives
            // `ItemsBlock.capacity` a real parent, whose local field index is
            // zero; rebuilding that group would therefore return a distinct
            // index-0 descriptor. Walker-native list promotion seeds the
            // capacity under the canonical descriptor's stable index, and
            // RPython has only one FieldDescr identity for this field.
            if owner.as_str() == "ItemsBlock" && name.as_str() == "capacity" {
                return items_block_capacity_descr();
            }
            if let Some(parent) = parent {
                let packed_row = parent.all_fielddescrs.iter().find(|spec| {
                    spec.offset == *offset
                        && (spec.field_key() == field_key
                            || packed_field_intern_key(spec) == field_key)
                });
                let row_key = packed_row
                    .map(|row| packed_field_struct_key(parent, row))
                    .unwrap_or(parent.type_id);
                if row_key != 0 {
                    // Before the lookup, not after it: a declared group that
                    // has not been forced yet leaves the slot empty, and the
                    // rebuild below would then fill it from the spec.
                    if parent.type_id != 0 {
                        force_declared_group(parent.type_id);
                    }
                    let key = majit_ir::descr::LLType::Struct(row_key);
                    let intern_key = packed_row.map(packed_field_intern_key).unwrap_or(field_key);
                    let cached = {
                        let gc = majit_ir::descr::gc_cache().lock();
                        // The first field of a STRUCT publishes every row under
                        // `BhFieldSpec::field_key`. A later row whose wire name
                        // strips to a different spelling still names that row.
                        gc._cache_field.get(&key).and_then(|inner| {
                            if let Some(fd) = inner.get(intern_key) {
                                return Some(fd.clone());
                            }
                            if let Some(fd) = inner.get(field_key) {
                                return Some(fd.clone());
                            }
                            packed_row.and_then(|spec| inner.get(spec.field_key()).cloned())
                        })
                    };
                    if let Some(fd) = cached {
                        return fd as DescrRef;
                    }
                    let group = simple_descr_group_from_bh_size(parent);
                    if let Some((pos, _)) =
                        parent.all_fielddescrs.iter().enumerate().find(|(_, spec)| {
                            spec.offset == *offset && spec.field_key() == field_key
                        })
                    {
                        // `pos` is the slot this reader will index; the descr's
                        // own `index_in_parent` (`descr.py:228`) is what every
                        // later consumer indexes by
                        // (`optimizeopt/info.rs force_box`).  They are two
                        // producers' answers to one question and nothing else
                        // compares them: the cache-hit return above and
                        // `get_field_descr`'s own `derive_index_in_parent` both
                        // resolve by NAME, so a stale rank is silently replaced
                        // rather than reported.  Count it where it is still
                        // visible.
                        majit_ir::descr::census_attached_index(pos, *index_in_parent);
                        if let Some(descr) = group.field_descrs.get(pos) {
                            return descr.clone() as DescrRef;
                        }
                    }
                }
            }
            // list-append codewriter descr-bridge: a codewriter-lowered body reads a
            // box payload (`W_IntObject.intval` / `W_BoolObject.intval` /
            // `W_FloatObject.floatval`) through the producer's struct-layout
            // `SimpleFieldDescr` (header modeled, `index_in_parent` = 2).  The
            // walker materializes those same boxes through the single-field
            // `W_*_DESCR_GROUP` (`index_in_parent` = 0).  Both address the same
            // offset, but the optimizer's virtual-field cache matches on descr
            // identity, so a sub-walk read with the producer descr misses the
            // virtual built with the group descr — the box is forced and the
            // field read folds to uninitialized storage.  Return the canonical
            // group entry so the read matches the box-creation descr and folds
            // to the carried unboxed value (the payload is genuinely immutable
            // post-construction, matching the group entry's flag).
            match (owner.as_str(), name.as_str()) {
                ("W_IntObject" | "pyre_object::intobject::W_IntObject", "intval") => {
                    return int_intval_descr();
                }
                ("W_BoolObject" | "pyre_object::boolobject::W_BoolObject", "intval") => {
                    return bool_intval_descr();
                }
                ("W_FloatObject" | "pyre_object::floatobject::W_FloatObject", "floatval") => {
                    return float_floatval_descr();
                }
                ("W_ComplexObject" | "pyre_object::complexobject::W_ComplexObject", "real") => {
                    return complex_real_descr();
                }
                ("W_ComplexObject" | "pyre_object::complexobject::W_ComplexObject", "imag") => {
                    return complex_imag_descr();
                }
                _ => {}
            }
            let full_name = if owner.is_empty() || name.contains('.') {
                name.clone()
            } else {
                format!("{owner}.{name}")
            };
            // RPython `descr.py FieldDescr.get_index()` returns
            // the value `heaptracker.get_fielddescr_index_in(STRUCT,
            // name)` recorded into `FieldDescr.index` at construction
            // time (`descr.py`).  Pyre's `BhDescr::Field` carries
            // that as `index_in_parent`; thread it through as
            // `BhFieldSpec.index` so the `parent` matching fallback
            // produces a `SimpleFieldDescr` whose `index()` matches the
            // upstream value rather than a `u32::MAX` sentinel.
            let mut field = majit_jitcode::jitcode::BhFieldSpec {
                // `index()` is the key the `HeapCache` files a field read
                // under, so it has to separate every field one object can be
                // read through.  A numbered field answers with its position;
                // an unnumbered one used to answer `0`, which is a position
                // too — the one held by the first own field of whatever struct
                // is read off that same object.  `PyObject.ob_type` carries no
                // number (the positional census skips the header words), so it
                // filed its read under slot 0 and `W_StringIO.buffer` — offset
                // 16, position 0 — hit that entry and was handed the type
                // pointer, whose `+24` word then reached `arraylen_gc` as an
                // array.  Number the unnumbered ones off the payload instead,
                // the scheme the runtime-minted field descrs already use: its
                // `FIELD_DESCR_TAG` is disjoint from the positional numbers,
                // and two fields of one object cannot share an offset.
                //
                // A fat-pointer part is numbered and still not that position:
                // `fielddescrof` copies the parent slot, then reads a different
                // word.  `heapcache_index_for_field_access` keeps the position
                // only when the slot describes the access.
                index: heapcache_index_for_field_access(
                    *index_in_parent,
                    parent.as_deref(),
                    name,
                    *offset,
                    *field_size,
                    *field_type,
                    *is_field_signed,
                ),
                field_key: field_key.to_string(),
                declaring_struct_key: 0,
                name: full_name,
                offset: *offset,
                field_size: *field_size,
                field_type: *field_type,
                field_flag: *field_flag,
                is_field_signed: *is_field_signed,
                is_immutable: *is_immutable,
                is_quasi_immutable: *is_quasi_immutable,
                index_in_parent: index_in_parent.unwrap_or(0),
                // A standalone `BhDescr::Field` carries no layout, so nothing
                // here declares and the name is what the rebuild reads.
                is_class_word: None,
                load_is_acquire: *load_is_acquire,
                store_is_release: *store_is_release,
            };
            if name
                .rsplit('.')
                .next()
                .unwrap_or(name)
                .starts_with("method_")
                && (owner == "{vtable}"
                    || owner.ends_with("::{vtable}")
                    || name.contains("{vtable}"))
            {
                field.is_immutable = true;
                field.field_type = Type::Int;
                field.field_flag = majit_ir::descr::ArrayFlag::Unsigned;
                field.is_field_signed = false;
            }
            // The claim itself goes beside the spec, unflattened.
            field_descr_from_bh_field(
                &field,
                parent.as_ref().map(std::sync::Arc::as_ref),
                *index_in_parent,
            )
        }
        BhDescr::Array {
            base_size,
            itemsize,
            len_offset,
            type_id,
            item_type,
            is_array_of_structs,
            is_item_signed,
            ei_index,
            array_type_id,
            interior_fields,
            load_is_acquire,
            is_gc_managed,
            ..
        } => {
            // Old serialized BhDescr values default `gc_type_id` to zero.
            // Resolve that legacy structural identity through the GC cache
            // before publishing a runtime descriptor, exactly as the
            // blackhole/materialization paths do.
            let resolved_gc_type_id = bh.resolve_gc_tid();
            let descr = if *is_array_of_structs {
                // Stamp the runtime collector tid into `_cache_array`
                // before the keyed factory cache-hits, so a
                // `DICTENTRYARRAY` `NEW_ARRAY_CLEAR` keeps
                // `i64_pyobject_entries_gc_type_id` rather than the
                // analyzer mint `init_array_descr` assigned.
                // `descr.py get_array_descr` / `cpu.arraydescrof(ARRAY)`.
                if let Some(atid) = array_type_id.as_deref() {
                    let _ = crate::state::runtime_gcarray_descr(atid, *type_id);
                }
                // `descr.py get_array_descr(gccache, ARRAY)`:
                // intern under the same `_cache_array` key the runtime
                // factory uses (`array_cache_key`): packed `type_id` if
                // non-zero, else `array_type_id`.  `type_id == 0` with
                // `array_type_id` Some still has ARRAY identity.
                make_struct_array_descr_full_keyed(
                    u32::MAX,
                    *base_size,
                    *itemsize,
                    *len_offset,
                    resolved_gc_type_id,
                    majit_ir::descr::array_cache_key(*type_id, array_type_id.as_deref(), 0),
                    *item_type,
                    interior_fields,
                    *is_gc_managed,
                )
            } else if let Some(runtime) = array_type_id
                .as_deref()
                .and_then(|atid| crate::state::runtime_gcarray_descr(atid, *type_id))
                .or_else(|| {
                    // `descr.py get_array_descr` cache hit: `type_id` is the
                    // `cache_key` the producer read off a published descr
                    // (`BhDescr::from_array_descr` carries no spelling).
                    (*type_id != 0)
                        .then(|| {
                            majit_ir::descr::gc_cache()
                                .lock()
                                ._cache_array
                                .get(&majit_ir::descr::LLType::Array(*type_id))
                                .cloned()
                        })
                        .flatten()
                })
            {
                // `cpu.arraydescrof(ARRAY)` is one descr per ARRAY: a list
                // backing block the runtime already describes keeps that
                // descr, with its GC tid, instead of a second one the heap
                // cache would treat as a different array.
                let ad = runtime
                    .as_array_descr()
                    .expect("runtime gcarray descr is an ArrayDescr");
                assert!(
                    ad.base_size() == *base_size && ad.item_size() == *itemsize,
                    "build-time layout of {array_type_id:?} disagrees with the runtime block: \
                     runtime base={} item={} bh base={} item={} type_id={type_id:#x}",
                    ad.base_size(),
                    ad.item_size(),
                    *base_size,
                    *itemsize,
                );
                if *type_id != 0 {
                    majit_ir::descr_registry::register_keyed_array(
                        majit_ir::descr::LLType::Array(*type_id),
                        runtime.clone(),
                    );
                }
                runtime
            } else {
                // `descr.py get_array_descr gccache._cache_array[ARRAY_OR_STRUCT]`
                // is keyed on lltype object identity; thread the
                // codewriter `array_type_id` across the BhDescr
                // boundary into the runtime `ArrayDescrKey` so two
                // BhDescr::Array entries that disagree only on the
                // Rust type spelling don't collapse to the same
                // registry slot (`set_ei_index` clobber).
                // `is_gc_managed` rides along: a header-less producer descr (`cpu.arraydescrof(rffi.CArray(T))`)
                // must not gain a `GUARD_GC_TYPE` at `ptr - GcHeader::SIZE`.
                get_or_create_array_descr_with_full_id(
                    *base_size,
                    *itemsize,
                    resolved_gc_type_id,
                    *item_type,
                    *is_item_signed,
                    *len_offset,
                    array_type_id.clone(),
                    *load_is_acquire,
                    *is_gc_managed,
                    *type_id,
                )
            };
            // `effectinfo.py compute_bitstrings` republish: the
            // codewriter-side `array_index` carried across the BhDescr
            // boundary lands on the runtime descr so heap.rs
            // `force_from_effectinfo` (`heap.py`) reads the
            // same bitstring slot the producer wrote.
            if *ei_index != u32::MAX {
                descr.set_ei_index(*ei_index);
            }
            descr
        }
        BhDescr::Size {
            size,
            type_id,
            vtable,
            owner,
            all_fielddescrs,
            is_gc_managed,
            ..
        } => {
            // Publish this module's group before the lookup. A `BhDescr`
            // that arrives first would keep a vtable captured in the
            // producing process and a field list with no `w_class` edge.
            force_declared_group(*type_id);
            // `descr.py get_size_descr` cache-hit semantics:
            // when the producer's `type_id` matches a runtime publish
            // (`build_object_descr_group_with_def_path` →
            // `register_keyed_size`), the published `Arc<PyreSizeDescr>`
            // is the canonical object identity for that STRUCT.  Return
            // it directly so analyzer side-tables, runtime allocations,
            // and BhDescr round-trip all share one `Arc<dyn Descr>` —
            // matching PyPy `cache[STRUCT]` per-tuple identity.  Falls
            // through to the legacy mint path on cache miss (transient
            // empty-field `bh_new` descrs from `pyre-jit/src/eval.rs`,
            // test fixtures, etc.).
            let mut mint_type_id = *type_id;
            if *type_id != 0 {
                let lookup = |key: u64| {
                    majit_ir::descr::gc_cache()
                        .lock()
                        ._cache_size
                        .get(&majit_ir::descr::LLType::Struct(key))
                        .cloned()
                };
                let agrees = |descr: &DescrRef| {
                    descr.as_size_descr().is_some_and(|sd| {
                        majit_ir::descr::size_descr_agrees_with_spec(sd, *size, *vtable as usize)
                    })
                };
                let incoming_offsets: Vec<usize> =
                    all_fielddescrs.iter().map(|field| field.offset).collect();
                let same_struct = |descr: &DescrRef| {
                    descr.as_size_descr().is_some_and(|sd| {
                        majit_ir::descr::size_descr_same_struct_layout(sd, *size, &incoming_offsets)
                    })
                };
                let cached_empty = |descr: &DescrRef| {
                    descr
                        .as_size_descr()
                        .is_some_and(|sd| sd.all_fielddescrs().is_empty())
                };
                if let Some(descr) = lookup(*type_id) {
                    if cached_empty(&descr) && !all_fielddescrs.is_empty() && agrees(&descr) {
                        // descr.py cache[STRUCT] identity. A fieldless shell
                        // is the SizeDescr `get_size_descr` minted before
                        // `heaptracker.all_fielddescrs` assigned the list onto
                        // it. Returning it here skips that assignment;
                        // `info.py _force_elements` then walks an empty
                        // `descr.get_all_fielddescrs()`. Fall through so
                        // `simple_descr_group_from_bh_size` →
                        // `register_keyed_size` publishes the BhDescr list
                        // onto the same Arc. A shell that disagrees on
                        // size or vtable-presence is a foreign STRUCT
                        // (`size_descr_agrees_with_spec`); do not assign
                        // this field list onto it.
                    } else if agrees(&descr) || (*vtable == 0 && same_struct(&descr)) {
                        // `descr.py get_size_descr` keys on STRUCT. A
                        // serialized `vtable == 0` is the same STRUCT as
                        // the published group (`bh_size_spec_from_callcontrol`
                        // does not intern a process-local typeptr), so
                        // NEW and SETFIELD share that one SizeDescr.
                        return descr;
                    } else if *vtable == 0 {
                        // The hash slot names a foreign STRUCT (`descr.py`
                        // `get_size_descr` is one SizeDescr per lltype
                        // object). A vtable-0 `new` recovers a distinct
                        // identity so `init_size_descr` can stamp a collector
                        // tid instead of the class's. A vtable-bearing
                        // incoming keeps this key (`effectinfo.py`).
                        let alt = majit_ir::descr::distinct_struct_cache_key(
                            *type_id,
                            *size,
                            *vtable as usize,
                        );
                        if let Some(descr) = lookup(alt)
                            && agrees(&descr)
                            && !(cached_empty(&descr) && !all_fielddescrs.is_empty())
                        {
                            return descr;
                        }
                        mint_type_id = alt;
                    }
                }
            }
            // RPython `descr.py get_size_descr` → `init_size_descr`
            // populates `SizeDescr.all_fielddescrs` (and the
            // `gc_fielddescrs` subset) from
            // `heaptracker.all_fielddescrs(STRUCT)` so consumers like
            // `info.py init_fields` (`ptr_info.rs`'s `init_fields`)
            // see the full struct field list off the descr without a
            // round-trip through the codewriter.  When the producer
            // shipped a non-empty `all_fielddescrs`, build the parent
            // `SimpleSizeDescr` via the cyclic `make_simple_descr_group_keyed`
            // path so `Arc<SimpleFieldDescr>` parents back-reference
            // the same `SimpleSizeDescr` (`descr.py` parent slot).
            // A Size with `type_id == 0` has no STRUCT identity and
            // takes the bare ctor.
            // An empty STRUCT with a cache key is the SizeDescr
            // `descr.py get_size_descr` caches, vtable or not:
            // `simple_descr_group_from_bh_size` publishes it so
            // `GcLLDescr_framework.init_size_descr` /
            // `TypeLayoutBuilder.get_type_id` can stamp the collector tid.
            let headerless = owner == HEADERLESS_SIZE_OWNER_MARKER;
            if all_fielddescrs.is_empty() && !headerless && *type_id == 0 {
                make_size_descr_with_type_and_vtable(*size, mint_type_id as u32, *vtable as usize)
            } else {
                let spec = majit_jitcode::jitcode::BhSizeSpec {
                    size: *size,
                    type_id: mint_type_id,
                    vtable: *vtable,
                    owner: owner.clone(),
                    is_gc_managed: *is_gc_managed,
                    headerless,
                    is_immutable: false,
                    all_fielddescrs: all_fielddescrs.clone(),
                };
                simple_descr_group_from_bh_size(&spec).size_descr.clone()
            }
        }
        BhDescr::InteriorField { array, field } => {
            // `descr.py InteriorFieldDescr(arraydescr, fielddescr)`:
            // recompose the array + field sub-descrs.  The nested
            // BhDescrs are always `BhDescr::Array` / `BhDescr::Field`
            // (`BhDescr::from_interior_field_descr`); a short stream is an
            // encoder bug surfaced here rather than silently mis-typed.
            let (
                base_size,
                itemsize,
                len_offset,
                type_id,
                ei_index,
                item_type,
                interior_fields,
                array_type_id,
                is_gc_managed,
            ) = match array.as_ref() {
                BhDescr::Array {
                    base_size,
                    itemsize,
                    len_offset,
                    type_id,
                    ei_index,
                    item_type,
                    interior_fields,
                    array_type_id,
                    is_gc_managed,
                    ..
                } => (
                    *base_size,
                    *itemsize,
                    *len_offset,
                    *type_id,
                    *ei_index,
                    *item_type,
                    interior_fields,
                    array_type_id,
                    *is_gc_managed,
                ),
                other => panic!(
                    "BhDescr::InteriorField array slot must be BhDescr::Array, got {other:?}"
                ),
            };
            // `descr.py` `get_interiorfield_descr` builds the interior
            // descr from `get_array_descr(gc_ll_descr, ARRAY)` — the SAME
            // cached arraydescr the `BhDescr::Array` arm restores.  Route the
            // outer struct array through the identical keyed factory so the
            // rebuilt `InteriorFieldDescr.arraydescr` shares the
            // `gc_cache._cache_array[LLType::Array(cache_key)]` identity rather
            // than a fresh local mint, and re-attaches `all_interiorfielddescrs`
            // (`descr.py`).  Key on `array_cache_key` so `type_id == 0` with
            // `array_type_id` Some still interned.  The u32 gc-tid slot is
            // ignored on the cache path (`init_array_descr` stamps the real
            // tid).  On a cache MISS the factory requests `ArrayFlag::Struct`,
            // so the minted arraydescr is FLAG_STRUCT; on a cache HIT the
            // existing slot is reused verbatim, so the resolved arraydescr is
            // re-checked against `descr.py`'s
            // `assert arraydescr.flag == FLAG_STRUCT` below.
            if let Some(atid) = array_type_id.as_deref() {
                let _ = crate::state::runtime_gcarray_descr(atid, type_id);
            }
            let array_slot_key =
                majit_ir::descr::array_cache_key(type_id, array_type_id.as_deref(), 0);
            let array_dyn = make_struct_array_descr_full_keyed(
                u32::MAX,
                base_size,
                itemsize,
                len_offset,
                array.resolve_gc_tid(),
                array_slot_key,
                item_type,
                interior_fields,
                is_gc_managed,
            );
            // The cache slot always holds a concrete `SimpleArrayDescr`
            // (analyzer / gc_cache / runtime mint).
            let array_descr: Arc<dyn majit_ir::descr::ArrayDescr> =
                match majit_ir::descr::try_downcast_arc::<majit_ir::descr::SimpleArrayDescr>(
                    array_dyn,
                ) {
                    Ok(simple) => simple,
                    Err(other) => panic!(
                        "BhDescr::InteriorField array resolved to an unknown ArrayDescr type: {other:?}"
                    ),
                };
            // `descr.py InteriorFieldDescr.__init__`:
            //   assert arraydescr.flag == FLAG_STRUCT
            // The factory requests `ArrayFlag::Struct` on a cache MISS, but a
            // cache HIT returns the existing `LLType::Array(cache_key)` slot
            // verbatim — which may be a non-struct array (a contaminated cache
            // key).  Reject those here rather than silently rebuilding the
            // InteriorFieldDescr around a non-struct array.
            assert!(
                array_descr.is_array_of_structs(),
                "BhDescr::InteriorField arraydescr must be FLAG_STRUCT (descr.py:389)"
            );
            // `effectinfo.py compute_bitstrings` republish, as the
            // `BhDescr::Array` arm does: the struct array is the descr the
            // frozen array bitstrings name.
            if ei_index != u32::MAX {
                array_descr.set_ei_index(ei_index);
            }
            let (offset, field_size, field_type, field_flag, index_in_parent, name, owner) =
                match field.as_ref() {
                    BhDescr::Field {
                        offset,
                        field_size,
                        field_type,
                        field_flag,
                        index_in_parent,
                        name,
                        owner,
                        ..
                    } => (
                        *offset,
                        *field_size,
                        *field_type,
                        *field_flag,
                        *index_in_parent,
                        name.clone(),
                        owner.clone(),
                    ),
                    other => panic!(
                        "BhDescr::InteriorField field slot must be BhDescr::Field, got {other:?}"
                    ),
                };
            // `descr.py get_interiorfield_descr` keys `(ARRAY, name,
            // arrayfieldname)` on the requested field name.
            // `BhDescr::from_field_descr` stores `FieldDescr.field_key()`
            // as `BhDescr::Field.name` with an empty owner; assembler
            // Field rows may still carry `owner` plus a `STRUCT.field`
            // display name. Strip exactly that owner prefix
            // (`bh_field_cache_key`) so a dotted leaf `key.__pos_0` and
            // a bare `f_hash` both match the codewriter member.
            let cache_name = bh_field_cache_key(&owner, &name).to_string();
            // `descr.py` `InteriorFieldDescr.get_index()` delegates to
            // `fielddescr.get_index()` (= `index_in_parent`), read back by
            // `info.py` getinteriorfield/setinteriorfield_virtual.
            let field_descr: Arc<dyn majit_ir::descr::FieldDescr> = Arc::new(
                majit_ir::descr::SimpleFieldDescr::new_with_name(
                    u32::MAX,
                    offset,
                    field_size,
                    field_type,
                    false,
                    field_flag,
                    name.clone(),
                    name,
                )
                .with_index_in_parent(index_in_parent.unwrap_or(0)),
            );
            // `descr.py get_interiorfield_descr` cache-or-mint keyed on
            // the resolved ARRAY's `_cache_array` identity, so the analyzer's
            // `cc.interiorfielddescrof`, the array's `all_interiorfielddescrs`,
            // and this restore share one `Arc` per `(ARRAY, name)` tuple — the
            // `make_struct_array_descr_full_keyed` interior loop above already
            // populated `_cache_interiorfield` (with the per-trace
            // `Descr::index()`) for a non-zero slot, so this hits and returns
            // that same descr.  A still-zero key is an invariant violation.
            get_or_mint_interior_field_descr(&array_descr, array_slot_key, cache_name, field_descr)
        }
        BhDescr::Call { calldescr } => make_call_descr_from_bh(calldescr),
        BhDescr::JitCode { jitcode_index, .. } => make_jitcode_descr(*jitcode_index),
        BhDescr::Switch { dict, .. } => Arc::new(PyreSwitchDescr::new(dict.clone())),
        BhDescr::VableField { index } => {
            crate::frame_layout::pyframe_static_field_descr(*index as u16)
        }
        BhDescr::VableArray { index } => {
            crate::frame_layout::pyframe_array_field_descr(*index as u16)
        }
    }
}

/// Look a serialized raw-set member back up in the process-global gccache.
///
/// **Lookup only — never mint.** `descr.py get_field_descr` is
/// cache-or-mint because upstream calls it from `heaptracker.all_fielddescrs
/// (STRUCT)`, which always has the whole `STRUCT` in hand and therefore mints
/// the parent `SizeDescr` with its complete `all_fielddescrs` list
/// (`descr.py init_size_descr`). A serialized member carries only its own
/// slot, so minting through it would publish a parent with an empty field
/// list, win `_cache_field` by first-write, and leave
/// `SizeDescr.all_fielddescrs` and `_cache_field` describing different
/// objects — breaking the positional invariant `heaptracker.py
/// get_fielddescr_index_in` establishes and `optimizeopt/info.rs force_box`
/// asserts.
///
/// Outcome of looking one serialized raw-set member back up.
#[derive(Clone)]
pub(crate) enum SetMemberLookup {
    /// The gccache holds the slot the analyzer minted through.
    Resolved(majit_ir::DescrRef),
    /// The *container* (`STRUCT` / `ARRAY`) is absent from this process's
    /// descr universe entirely, so the member is dropped from the raw set.
    ///
    /// **Upstream cannot reach this.** `cpu.*descrof` and `compute_bitstrings`
    /// share one gccache in one process, so `setup_descrs` (`descr.py`)
    /// snapshots the very cache the raw-set descrs were minted into and
    /// `effectinfo.py` only ever unions descrs that are already there.
    /// A member that fails to resolve is therefore not a legitimate projection
    /// but a divergence, and its count is a badness counter held at zero
    /// (`descr_set_absent` on the `[jit-stats]` line) — pyre's form of the bare
    /// `assert`s upstream states this class of condition with.
    ///
    /// Two exact-key publishes hold it at zero inside the `Once` in
    /// `jitcode_runtime::rehydrate_build_descr_raw_sets`: `make_descr_from_bh`
    /// forces the matching module-scope group before each opcode layout, and
    /// `publish_effect_info_descr_mint` does the same for slots only a raw set
    /// names. `descrs.bin` — upstream's `opcode_descrs`, not its `all_descrs`
    /// — does not carry the latter.
    ///
    /// The arm stays because the answer is still reachable in principle, and a
    /// dropped member is a real hazard when it is: "absent" is evaluated once,
    /// when the `BhCallDescr` is materialised
    /// (`jitcode_runtime.rs rehydrated_call_descr_ref`), so a container
    /// registered afterwards would leave that EI permanently claiming "not
    /// written" for a field the callee does write, and the heapcache would not
    /// invalidate a read across the call. [`stale_absent_containers`] re-asks
    /// the question at exit and gates that residue at zero too.
    AbsentContainer,
    /// The container IS published but not under this member's key.  A real
    /// runtime descr for the field may exist under a different spelling, so
    /// dropping the member would answer "not written" for a field that is;
    /// the caller must fall back to the wildcard instead.
    Ambiguous,
}

/// Look a serialized raw-set member back up in the process-global gccache.
///
/// **Lookup only — never mint.** `descr.py get_field_descr` is
/// cache-or-mint because upstream calls it from `heaptracker.all_fielddescrs
/// (STRUCT)`, which always has the whole `STRUCT` in hand and therefore mints
/// the parent `SizeDescr` with its complete `all_fielddescrs` list
/// (`descr.py init_size_descr`). A serialized member carries only its own
/// slot, so minting through it would publish a parent with an empty field
/// list, win `_cache_field` by first-write, and leave
/// `SizeDescr.all_fielddescrs` and `_cache_field` describing different
/// objects — breaking the positional invariant `heaptracker.py
/// get_fielddescr_index_in` establishes and `optimizeopt/info.rs force_box`
/// asserts.
/// Ledger of every serialized raw-set member that came back
/// [`SetMemberLookup::Ambiguous`] — its container *is* published in this
/// process's descr universe, just not under the key the analyzer minted
/// through.
///
/// `Ambiguous` is the two-spellings defect by construction: both sides named
/// the same container and disagreed on how to spell it.  Its consumer degrades
/// the whole `EffectInfo` to `EF_RANDOM_EFFECTS`, so every entry below is a
/// residual call that stopped invalidating precisely and became a whole-heap
/// barrier.  `AbsentContainer` is the other non-answer and is equally a
/// divergence rather than a projection — see [`SetMemberLookup`] — but it is
/// the *missing table* defect, not the *two spellings* one, so the two are
/// counted apart.
///
/// This is the gate for struct-identity work; a converged-field-descr count is
/// not.  A field-descr census only counts the descrs a particular run happens
/// to mint, so deleting a call site greens it without joining anything,
/// whereas the members here are fixed by `descrs.bin` and stay `Ambiguous`
/// until the two spellings actually collapse onto one key.
/// Fill the gccache slots that only an `EffectInfo` raw set names, from the
/// mint arguments the analyzer recorded at its own `get_*_descr` call.
///
/// This is the far half of `descr.py`'s mint-or-hit: `get_field_descr`
/// (`:218-239`), `get_array_descr` (`:348-378`) and `get_interiorfield_descr`
/// (`:404-437`) all *construct* on a cache miss, and upstream reaches every one
/// of these slots because `compute_bitstrings` (`effectinfo.py`) unions
/// descr objects out of the same gccache `setup_descrs` (`descr.py`) then
/// snapshots.  Pyre carries only the assembler's opcode table across the
/// build/runtime split (`pyjitpl.py setup_descrs(asm.descrs)`), so a descr
/// minted purely to fill a raw set — named by no opcode — arrives with nothing
/// to resolve against.
///
/// Each entry is published under **the member's own key**, never a key
/// re-derived from a struct name: the analyzer prefers a source-attached
/// identity token over `path_hash(canonical_struct_name(..))` when it has one,
/// so re-deriving would land on a different slot than the one the member
/// names.
///
/// Runs **last**, after both the runtime groups and the `make_descr_from_bh`
/// loop (`jitcode_runtime.rs rehydrate_build_descr_raw_sets`), and writes only
/// into slots those left empty.  Going first would pre-fill a slot the loop
/// then asks for, with the analyzer's `index_in_parent` numbering rather than
/// the established producer's — the two disagree on any `#[pyre_class]`
/// struct, by the two injected header words.  Publishing the leftovers keeps
/// the established answers untouched.
///
/// The slots left empty are the ones no opcode names, which is why
/// `descrs.bin` — RPython's `opcode_descrs`, not its `all_descrs` — does not
/// carry them.  Upstream has that population too: `effectinfo.py`
/// builds every raw set through `cpu.fielddescrof` / `arraydescrof` /
/// `interiorfielddescrof`, a cache-or-mint into the gccache that runs whether
/// or not any operation names the field, and `descr.py setup_descrs`
/// then snapshots that gccache into `all_descrs`.  So a raw-set-only descr
/// referenced by no trace op is normal, not a sign of a mis-keyed publish.
/// Publish one EffectInfo-only gccache slot and return the descriptor
/// `get_field_descr` / `get_array_descr` / `get_interiorfield_descr` stored.
///
/// The returned `Arc` is the stamp/mint table entry the frozen EffectInfo
/// raw sets index into; callers must not look the same member up again.
pub(crate) fn publish_effect_info_descr_mint(
    entry: &majit_ir::effectinfo::DescrMintEntry,
) -> Option<majit_ir::DescrRef> {
    use majit_ir::descr::LLType;
    use majit_ir::effectinfo::{DescrMintSpec, DescrSetMember};

    let descr = match (&entry.member, &entry.spec) {
        (
            DescrSetMember::Field {
                struct_id,
                field_name,
            },
            spec,
        ) => mint_field(LLType::Struct(*struct_id), field_name, spec)
            .map(|descr| descr as majit_ir::DescrRef),
        (DescrSetMember::Array { array_id }, spec) => mint_array(LLType::Array(*array_id), spec),
        (
            DescrSetMember::InteriorField { array_id, name },
            DescrMintSpec::InteriorField {
                array,
                field_struct_id,
                field_name,
                field,
            },
        ) => {
            let array_key = LLType::Array(*array_id);
            let array_descr = mint_array(array_key.clone(), array)
                .and_then(majit_ir::descr::descr_arc_as_array_descr)?;
            // `descr.py fielddescr = get_field_descr(gc_ll_descr,
            // REALARRAY.OF, name)` — the element struct's own slot, then
            // InteriorFieldDescr(arraydescr, fielddescr).
            let field_descr = mint_field(LLType::Struct(*field_struct_id), field_name, field)?;
            Some(majit_ir::descr::gc_cache().lock().get_interiorfield_descr(
                array_key,
                name.clone(),
                String::new(),
                array_descr,
                field_descr,
            ))
        }
        // A member paired with a spec of another shape cannot describe its
        // own slot; leaving it unpublished keeps it counted as absent
        // rather than filling the slot with the wrong layout.
        _ => None,
    }?;
    if entry.ei_index != u32::MAX {
        descr.set_ei_index(entry.ei_index);
    }
    Some(descr)
}

/// `descr.py:234-238` — bind the parent size descr, then mint the field.
fn mint_field(
    struct_key: majit_ir::descr::LLType,
    field_name: &str,
    spec: &majit_ir::effectinfo::DescrMintSpec,
) -> Option<std::sync::Arc<dyn majit_ir::descr::FieldDescr>> {
    let majit_ir::effectinfo::DescrMintSpec::Field {
        struct_size,
        offset,
        field_size,
        field_type,
        flag,
        is_immutable,
        is_quasi_immutable,
        index_in_parent,
    } = spec
    else {
        return None;
    };
    if matches!(field_name, "gil_ready" | "gil_disabled")
        && let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_gil_ready_struct(*struct_id)
    {
        if let Some(canonical) = GIL_READY_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
            && canonical.offset() == *offset
            && canonical.field_size() == *field_size
            && canonical.field_type() == *field_type
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if field_name == "version"
        && let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_module_dict_strategy_struct(*struct_id)
    {
        let canonical = &MODULE_DICT_STRATEGY_DESCR_GROUP.field_descrs[0];
        if *field_size == 8 && *field_type == Type::Ref {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if field_name == "mutate_version"
        && let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_module_dict_strategy_struct(*struct_id)
    {
        if let Some(canonical) = MODULE_DICT_STRATEGY_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == "mutate_version")
            && *field_size == canonical.field_size()
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_module_struct(*struct_id)
        && let Some(canonical) = W_MODULE_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
        && *field_size == canonical.field_size()
    {
        return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_w_module_dict_object_struct(*struct_id)
        && let Some(canonical) = W_MODULE_DICT_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
        && *field_size == canonical.field_size()
    {
        return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_w_type_object_struct(*struct_id)
    {
        if let Some(canonical) = W_TYPE_OBJECT_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
            && (*field_size == canonical.field_size() || *field_size == 2 * WORD)
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && let Some(group) = mapdict_group_for_struct_id(*struct_id)
    {
        if let Some(canonical) = group
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
            && (*field_size == canonical.field_size()
                || (field_name.starts_with("mutate_") && *field_size == 2 * WORD))
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && let Some(group) = d24_headerless_group_for_struct_id(*struct_id)
    {
        if let Some(canonical) = group
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
            && (*field_size == canonical.field_size()
                || (field_name.starts_with("mutate_") && *field_size == 2 * WORD))
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    if let majit_ir::descr::LLType::Struct(struct_id) = &struct_key
        && is_w_property_struct(*struct_id)
    {
        if let Some(canonical) = W_PROPERTY_DESCR_GROUP
            .field_descrs
            .iter()
            .find(|descr| descr.field_key() == field_name)
            && (*field_size == canonical.field_size()
                || (field_name.starts_with("mutate_") && *field_size == 2 * WORD))
        {
            return Some(canonical.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
        }
    }
    // PyPy's single GcCache sees the runtime declaration at the same
    // `cpu.fielddescrof` request that creates this slot. At pyre's AOT
    // boundary, restore that order for this exact STRUCT only: its declaration
    // carries the vtable and immutable-field ranks that the analyzer mint
    // cannot reconstruct. This is deliberately per-key, matching
    // `descr.py:get_field_descr`, rather than forcing unrelated LazyLocks.
    if let majit_ir::descr::LLType::Struct(cache_key) = &struct_key {
        force_declared_group(*cache_key);
    }
    let mut gc = majit_ir::descr::gc_cache().lock();
    // Only an empty slot is this function's business: an unresolvable member is
    // by definition one nothing has filled, and a filled slot already belongs
    // to whoever published it. `get_field_descr` would return that owner's
    // descr anyway (`descr.py`), so taking the hit through it changes
    // nothing except to offer a second opinion on the layout — and the two
    // producers do not agree on one field of it. `index_in_parent` here is the
    // analyzer's `field_pos`, which counts the header words at offsets 0 and 8
    // that `heaptracker.py all_fielddescrs` skips, so it reads two higher
    // than the runtime publish's for the same field.
    if let Some(existing) = gc
        ._cache_field
        .get(&struct_key)
        .and_then(|inner| inner.get(field_name))
    {
        return Some(existing.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>);
    }
    // `descr.py fielddescr.parent_descr = get_size_descr(gccache, STRUCT,
    // vtable)`; the analyzer has no vtable surface, so 0 — a runtime publish
    // that carries one wins the slot either way.
    let _parent = gc.get_size_descr_fieldless(
        struct_key.clone(),
        *struct_size,
        0,
        false,
        majit_ir::descr::FieldlessShell::HostGroupPending,
    );
    Some(gc.get_field_descr(
        struct_key,
        field_name,
        None,
        *offset,
        *field_size,
        *field_type,
        *is_immutable,
        *is_quasi_immutable,
        *flag,
        u32::MAX,
        false,
        // The analyzer's `field_pos`, always computed — see the note above on
        // its two-word header offset against the runtime publish's numbering.
        Some(*index_in_parent),
        false,
        false,
    ))
}

/// `descr.py:353-370` — mint the array descr, including its lendescr.
fn mint_array(
    array_key: majit_ir::descr::LLType,
    spec: &majit_ir::effectinfo::DescrMintSpec,
) -> Option<majit_ir::DescrRef> {
    let majit_ir::effectinfo::DescrMintSpec::Array {
        base_size,
        item_size,
        flag,
        item_type,
        nolength,
        length_offset,
        is_pure,
        concrete_type,
        is_gc,
    } = spec
    else {
        return None;
    };
    Some(majit_ir::descr::gc_cache().lock().get_array_descr(
        array_key,
        *base_size,
        *item_size,
        *flag,
        *item_type,
        *nolength,
        *length_offset,
        *is_pure,
        *concrete_type,
        *is_gc,
    ))
}

/// `ambiguous` empty alone is not enough to call the gate green: a member
/// whose container is not registered answers `AbsentContainer` instead, so a
/// run where `absent` dwarfs `resolved` has an empty `ambiguous` set
/// vacuously, because nothing was ever joined.  The ledger carries all three
/// outcomes so the denominator is visible next to the two failures.
#[derive(Default)]
pub struct SetMemberLedger {
    pub resolved: usize,
    /// Container keys no lookup could reach, by name.  Kept as a set rather
    /// than a count because a spelling miss hides here too: a container the
    /// runtime *did* publish, under a different key, is absent from both
    /// `_cache_field` and `_cache_size` at the analyzer's key and so reads
    /// exactly like a container this process never traced.
    pub absent: std::collections::BTreeSet<String>,
    pub ambiguous: std::collections::BTreeSet<String>,
    /// The dropped members themselves, so
    /// [`stale_absent_containers`] can ask the question again later.
    absent_members: Vec<majit_ir::effectinfo::DescrSetMember>,
}

static SET_MEMBER_LEDGER: LazyLock<Mutex<SetMemberLedger>> =
    LazyLock::new(|| Mutex::new(SetMemberLedger::default()));

fn set_member_label(m: &majit_ir::effectinfo::DescrSetMember) -> String {
    use majit_ir::effectinfo::DescrSetMember;
    match m {
        DescrSetMember::Field {
            struct_id,
            field_name,
        } => format!("Struct({struct_id:#018x}).{field_name}"),
        DescrSetMember::Array { array_id } => format!("Array({array_id:#018x})"),
        DescrSetMember::InteriorField { array_id, name } => {
            format!("Array({array_id:#018x}).{name}")
        }
    }
}

pub(crate) fn record_set_member_lookup(
    m: &majit_ir::effectinfo::DescrSetMember,
    out: &SetMemberLookup,
) {
    let mut ledger = SET_MEMBER_LEDGER.lock();
    match out {
        SetMemberLookup::Resolved(_) => ledger.resolved += 1,
        SetMemberLookup::AbsentContainer => {
            let label = set_member_label(m);
            if ledger.absent.insert(label) {
                ledger.absent_members.push(m.clone());
            }
        }
        SetMemberLookup::Ambiguous => {
            let label = set_member_label(m);
            ledger.ambiguous.insert(label);
        }
    }
}

/// Snapshot of the [`SET_MEMBER_LEDGER`].
pub fn set_member_ledger() -> SetMemberLedger {
    let ledger = SET_MEMBER_LEDGER.lock();
    SetMemberLedger {
        resolved: ledger.resolved,
        absent: ledger.absent.clone(),
        ambiguous: ledger.ambiguous.clone(),
        absent_members: Vec::new(),
    }
}

/// Re-ask the [`SetMemberLookup::AbsentContainer`] question against the
/// universe as it stands *now*, and return the members that have since become
/// reachable.
///
/// Every entry is a live instance of the gap documented on that variant: the
/// member was dropped from its raw set when the `BhCallDescr` was
/// materialised, the container was registered afterwards, and the frozen
/// `EffectInfo` still claims the callee does not touch it. Upstream cannot
/// reach this state — `effectinfo.py` builds its sets through
/// `cpu.fielddescrof` / `cpu.arraydescrof` in the same process that owns the
/// descr cache, so the container is always registered by construction.
///
/// An empty result is the evidence that the gap is not being hit; a non-empty
/// one names exactly which containers to publish eagerly next.
pub fn stale_absent_containers() -> Vec<String> {
    let members = SET_MEMBER_LEDGER.lock().absent_members.clone();
    members
        .iter()
        .filter(|m| !matches!(descr_from_set_member(m), SetMemberLookup::AbsentContainer))
        .map(set_member_label)
        .collect()
}

/// One struct's field map holds both spellings a field descriptor can carry:
/// the bare `field` and the `STRUCT.field` form `PyreFieldDescr` stores, which
/// `get_field_descr` composes, and a single map mixes them — `W_TupleObject`'s holds
/// `wrappeditems` and `hash` bare beside `PyObject.w_class`. Which one a field arrives under depends on the
/// producer that reached it first, so an analyzer member naming the field
/// bare cannot be resolved by exact match alone. `all_fielddescrs`'s
/// field-walk already joins the two forms this way.
///
/// A suffix hit still has to be unique. Two qualified keys can end in the
/// same field — an inherited name redeclared by a subclass — and that IS the
/// identity split the caller must not paper over, so it stays unresolved.
fn lookup_field_by_either_spelling<'m>(
    fields: &'m indexmap::IndexMap<String, std::sync::Arc<majit_ir::descr::SimpleFieldDescr>>,
    field_name: &str,
) -> Option<&'m std::sync::Arc<majit_ir::descr::SimpleFieldDescr>> {
    if let Some(fd) = fields.get(field_name) {
        return Some(fd);
    }
    let needle = format!(".{field_name}");
    // `register_keyed_field` is first-write. A later producer can store the
    // same bare name under another qualified key at a different offset; the
    // first descr whose own key is the bare name is the cached one.
    let mut exact = None;
    let mut suffix = None;
    let mut suffix_hits = 0usize;
    for (stored, fd) in fields {
        if fd.field_key() == field_name {
            exact.get_or_insert(fd);
        } else if stored.ends_with(&needle) {
            suffix_hits += 1;
            suffix.get_or_insert(fd);
        }
    }
    if exact.is_none() && suffix_hits > 1 {
        return None;
    }
    exact.or(suffix)
}

/// Two qualified keys ending in the same bare name. That is the identity
/// split [`lookup_field_by_either_spelling`] refuses to paper over.
fn field_map_spelling_splits(
    fields: &indexmap::IndexMap<String, std::sync::Arc<majit_ir::descr::SimpleFieldDescr>>,
    field_name: &str,
) -> bool {
    // A bare-key hit is resolvable above. This stays a split only when every
    // matching entry is a qualified spelling and those offsets disagree.
    if fields.values().any(|fd| fd.field_key() == field_name) {
        return false;
    }
    let needle = format!(".{field_name}");
    let mut offset = None;
    for (stored, fd) in fields {
        if stored == field_name || stored.ends_with(&needle) {
            match offset {
                None => offset = Some(fd.offset()),
                Some(prev) if prev != fd.offset() => return true,
                Some(_) => {}
            }
        }
    }
    false
}

/// `descr.py` `get_field_descr` returns the FieldDescr already stored on the
/// STRUCT. A borrowed layout publishes that object on the size and fills
/// `_cache_field` only on a later name lookup, so an EffectInfo member can
/// name `w_class` before that lookup. Adopt the existing arc. A second
/// FieldDescr would split the identity `heaptracker.py get_fielddescr_index_in`
/// indexes.
fn adopt_field_from_published_size(
    gc: &majit_ir::descr::GcCache,
    struct_key: &majit_ir::descr::LLType,
    field_name: &str,
) -> SetMemberLookup {
    let Some(size) = gc
        ._cache_size
        .get(struct_key)
        .and_then(|descr| descr.as_size_descr())
    else {
        return SetMemberLookup::AbsentContainer;
    };
    let needle = format!(".{field_name}");
    let mut exact: Option<std::sync::Arc<dyn majit_ir::descr::FieldDescr>> = None;
    let mut suffix: Option<std::sync::Arc<dyn majit_ir::descr::FieldDescr>> = None;
    let mut suffix_hits = 0usize;
    // `SizeDescr::class_word_field` reads `gc_fielddescrs` first. The
    // inherited `w_class` edge is published there and kept out of
    // `all_fielddescrs` (`with_extra_gc_fielddescr`).
    for field in size.gc_fielddescrs().iter().chain(size.all_fielddescrs()) {
        let key = field.field_key();
        let name = field.field_name();
        if key == field_name || name == field_name {
            exact.get_or_insert_with(|| field.clone());
        } else if key.ends_with(&needle) || name.ends_with(&needle) {
            suffix_hits += 1;
            suffix.get_or_insert_with(|| field.clone());
        }
    }
    let hit = if exact.is_none() && suffix_hits > 1 {
        None
    } else {
        exact.or(suffix)
    };
    match hit {
        Some(descr) => SetMemberLookup::Resolved(descr),
        None => SetMemberLookup::Ambiguous,
    }
}

/// STRUCT ids of the owner spellings a predicate below accepts.
/// `descr.py` `get_field_descr` keys on the STRUCT object itself; the
/// `path_hash` ids standing in for it are constant for the process.
fn struct_ids<const N: usize>(owners: [&str; N]) -> [u64; N] {
    owners.map(majit_ir::descr::path_hash)
}

/// The three spellings `make_descr_from_bh` and the descr pool use for
/// the shared `PyObject` header. `path_hash` is the `LLType::Struct` key.
fn is_shared_pyobject_header(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "pyobject::PyObject",
            "PyObject",
            "pyre_object::pyobject::PyObject",
        ])
    });
    IDS.contains(&struct_id)
}

/// Whether `struct_id` names `GilReadyState` under one of the owner spellings
/// `make_descr_from_bh` bridges.
fn is_gil_ready_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "GilReadyState",
            "gil_ready::GilReadyState",
            "pyre_object::gil_ready::GilReadyState",
        ])
    });
    IDS.contains(&struct_id)
}

/// Whether `struct_id` names `ModuleDictStrategy` under one of the owner
/// spellings `make_descr_from_bh` bridges.
fn is_module_dict_strategy_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "ModuleDictStrategy",
            "celldict::ModuleDictStrategy",
            "pyre_object::celldict::ModuleDictStrategy",
        ])
    });
    IDS.contains(&struct_id)
}

/// Whether `struct_id` names `module::Module` under one of the owner
/// spellings `make_descr_from_bh` bridges.
fn is_module_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> =
        LazyLock::new(|| struct_ids(["Module", "module::Module", "pyre_object::module::Module"]));
    IDS.contains(&struct_id)
}

/// Whether `struct_id` names `W_ModuleDictObject` under one of the owner
/// spellings `make_descr_from_bh` bridges.
fn is_w_module_dict_object_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "W_ModuleDictObject",
            "dictmultiobject::W_ModuleDictObject",
            "pyre_object::dictmultiobject::W_ModuleDictObject",
        ])
    });
    IDS.contains(&struct_id)
}

/// Whether `struct_id` names `W_TypeObject` under one of the owner
/// spellings `make_descr_from_bh` bridges.
fn is_w_type_object_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "W_TypeObject",
            "typeobject::W_TypeObject",
            "pyre_object::typeobject::W_TypeObject",
        ])
    });
    IDS.contains(&struct_id)
}

/// Analyzer `canonical_struct_name` of crate-stripped
/// `pyre_object::mapdict::<Struct>` is `mapdict::<Struct>`. Never the
/// bare leaf: `ullbc::Terminator` is a different STRUCT.
fn is_mapdict_abstract_attribute_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 4]> = LazyLock::new(|| {
        struct_ids([
            "mapdict::AbstractAttribute",
            "pyre_object::mapdict::AbstractAttribute",
            "objspace::std::mapdict::AbstractAttribute",
            "pyre_interpreter::objspace::std::mapdict::AbstractAttribute",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_mapdict_terminator_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 4]> = LazyLock::new(|| {
        struct_ids([
            "mapdict::Terminator",
            "pyre_object::mapdict::Terminator",
            "objspace::std::mapdict::Terminator",
            "pyre_interpreter::objspace::std::mapdict::Terminator",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_mapdict_plain_attribute_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 4]> = LazyLock::new(|| {
        struct_ids([
            "mapdict::PlainAttribute",
            "pyre_object::mapdict::PlainAttribute",
            "objspace::std::mapdict::PlainAttribute",
            "pyre_interpreter::objspace::std::mapdict::PlainAttribute",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_mapdict_unboxed_plain_attribute_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 4]> = LazyLock::new(|| {
        struct_ids([
            "mapdict::UnboxedPlainAttribute",
            "pyre_object::mapdict::UnboxedPlainAttribute",
            "objspace::std::mapdict::UnboxedPlainAttribute",
            "pyre_interpreter::objspace::std::mapdict::UnboxedPlainAttribute",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_mapdict_holder_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 4]> = LazyLock::new(|| {
        struct_ids([
            "mapdict::CachedAttributeHolder",
            "pyre_object::mapdict::CachedAttributeHolder",
            "objspace::std::mapdict::CachedAttributeHolder",
            "pyre_interpreter::objspace::std::mapdict::CachedAttributeHolder",
        ])
    });
    IDS.contains(&struct_id)
}

/// Analyzer `canonical_struct_name` of crate-stripped
/// `pyre_object::nestedscope::CellFamily` is `nestedscope::CellFamily`.
fn is_cell_family_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 2]> = LazyLock::new(|| {
        struct_ids([
            "nestedscope::CellFamily",
            "pyre_object::nestedscope::CellFamily",
        ])
    });
    IDS.contains(&struct_id)
}

/// Analyzer `canonical_struct_name` of crate-stripped
/// `pyre_interpreter::module::sys::vm::AuditHolder` is
/// `module::sys::vm::AuditHolder`.
fn is_audit_holder_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 5]> = LazyLock::new(|| {
        struct_ids([
            "module::sys::vm::AuditHolder",
            "pyre_interpreter::module::sys::vm::AuditHolder",
            "sys::vm::AuditHolder",
            "vm::AuditHolder",
            "AuditHolder",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_w_property_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "W_Property",
            "descriptor::W_Property",
            "pyre_object::descriptor::W_Property",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_staticmethod_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "StaticMethod",
            "function::StaticMethod",
            "pyre_object::function::StaticMethod",
        ])
    });
    IDS.contains(&struct_id)
}

fn is_classmethod_struct(struct_id: u64) -> bool {
    static IDS: LazyLock<[u64; 3]> = LazyLock::new(|| {
        struct_ids([
            "ClassMethod",
            "function::ClassMethod",
            "pyre_object::function::ClassMethod",
        ])
    });
    IDS.contains(&struct_id)
}

fn mapdict_group_for_owner(owner: &str) -> Option<&'static majit_ir::descr::SimpleDescrGroup> {
    if owner == "mapdict::AbstractAttribute" || owner.ends_with("::mapdict::AbstractAttribute") {
        Some(&*ABSTRACT_ATTRIBUTE_DESCR_GROUP)
    } else if owner == "mapdict::Terminator" || owner.ends_with("::mapdict::Terminator") {
        Some(&*TERMINATOR_DESCR_GROUP)
    } else if owner == "mapdict::UnboxedPlainAttribute"
        || owner.ends_with("::mapdict::UnboxedPlainAttribute")
    {
        Some(&*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP)
    } else if owner == "mapdict::PlainAttribute" || owner.ends_with("::mapdict::PlainAttribute") {
        Some(&*PLAIN_ATTRIBUTE_DESCR_GROUP)
    } else if owner == "mapdict::CachedAttributeHolder"
        || owner.ends_with("::mapdict::CachedAttributeHolder")
    {
        Some(&*HOLDER_DESCR_GROUP)
    } else {
        None
    }
}

fn mapdict_group_for_struct_id(
    struct_id: u64,
) -> Option<&'static majit_ir::descr::SimpleDescrGroup> {
    if is_mapdict_abstract_attribute_struct(struct_id) {
        Some(&*ABSTRACT_ATTRIBUTE_DESCR_GROUP)
    } else if is_mapdict_terminator_struct(struct_id) {
        Some(&*TERMINATOR_DESCR_GROUP)
    } else if is_mapdict_unboxed_plain_attribute_struct(struct_id) {
        Some(&*UNBOXED_PLAIN_ATTRIBUTE_DESCR_GROUP)
    } else if is_mapdict_plain_attribute_struct(struct_id) {
        Some(&*PLAIN_ATTRIBUTE_DESCR_GROUP)
    } else if is_mapdict_holder_struct(struct_id) {
        Some(&*HOLDER_DESCR_GROUP)
    } else {
        None
    }
}

fn d24_headerless_group_for_owner(
    owner: &str,
) -> Option<&'static majit_ir::descr::SimpleDescrGroup> {
    if owner == "nestedscope::CellFamily" || owner.ends_with("::nestedscope::CellFamily") {
        Some(&*CELL_FAMILY_DESCR_GROUP)
    } else if owner == "module::sys::vm::AuditHolder"
        || owner.ends_with("::module::sys::vm::AuditHolder")
        || owner == "AuditHolder"
        || owner.ends_with("::AuditHolder")
    {
        Some(&*AUDIT_HOLDER_DESCR_GROUP)
    } else if owner == "GilReadyState" || owner.ends_with("::GilReadyState") {
        Some(&*GIL_READY_DESCR_GROUP)
    } else {
        None
    }
}

fn d24_headerless_group_for_struct_id(
    struct_id: u64,
) -> Option<&'static majit_ir::descr::SimpleDescrGroup> {
    if is_cell_family_struct(struct_id) {
        Some(&*CELL_FAMILY_DESCR_GROUP)
    } else if is_audit_holder_struct(struct_id) {
        Some(&*AUDIT_HOLDER_DESCR_GROUP)
    } else if is_gil_ready_struct(struct_id) {
        Some(&*GIL_READY_DESCR_GROUP)
    } else {
        None
    }
}

pub(crate) fn descr_from_set_member(m: &majit_ir::effectinfo::DescrSetMember) -> SetMemberLookup {
    use majit_ir::descr::{LLType, gc_cache};

    match m {
        majit_ir::effectinfo::DescrSetMember::Field {
            struct_id,
            field_name,
            ..
        } => {
            // `GilReadyState.gil_ready` and `gil_disabled` live in a non-GC
            // static, so no `gc_cache` slot names their struct.  A residual
            // call that reads the word publishes it in its read set; resolve it to the one
            // quasi descr, as `make_descr_from_bh` does for the opcode.
            if is_gil_ready_struct(*struct_id)
                && let Some(descr) = gil_state_quasi_descr(field_name)
            {
                return SetMemberLookup::Resolved(descr);
            }
            if field_name.as_str() == "version" && is_module_dict_strategy_struct(*struct_id) {
                return SetMemberLookup::Resolved(module_dict_version_descr());
            }
            if field_name.as_str() == "mutate_version" && is_module_dict_strategy_struct(*struct_id)
            {
                return SetMemberLookup::Resolved(module_dict_mutate_version_descr());
            }
            if is_module_struct(*struct_id)
                && let Some(canonical) = W_MODULE_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if is_w_module_dict_object_struct(*struct_id)
                && let Some(canonical) = W_MODULE_DICT_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if is_w_type_object_struct(*struct_id)
                && let Some(canonical) = W_TYPE_OBJECT_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if let Some(group) = mapdict_group_for_struct_id(*struct_id)
                && let Some(canonical) = group
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if let Some(group) = d24_headerless_group_for_struct_id(*struct_id)
                && let Some(canonical) = group
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if is_w_property_struct(*struct_id)
                && let Some(canonical) = W_PROPERTY_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if is_staticmethod_struct(*struct_id)
                && let Some(canonical) = W_STATICMETHOD_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            if is_classmethod_struct(*struct_id)
                && let Some(canonical) = W_CLASSMETHOD_DESCR_GROUP
                    .field_descrs
                    .iter()
                    .find(|descr| descr.field_key() == field_name.as_str())
            {
                return SetMemberLookup::Resolved(canonical.clone() as DescrRef);
            }
            let struct_key = LLType::Struct(*struct_id);
            let mut gc = gc_cache().lock();
            if let Some(inner) = gc._cache_field.get(&struct_key)
                && let Some(fd) = lookup_field_by_either_spelling(inner, field_name)
            {
                return SetMemberLookup::Resolved(fd.clone() as majit_ir::DescrRef);
            }
            // The size's own field list, including a gc-only `w_class`,
            // is the object `descr.py` `get_field_descr` would return.
            // A split in the name map is only a defect when that list
            // does not already hold the member.
            let adopted = adopt_field_from_published_size(&gc, &struct_key, field_name);
            if matches!(adopted, SetMemberLookup::Resolved(_)) {
                return adopted;
            }
            // `make_descr_from_bh` returns `w_class_descr()` for the shared
            // `PyObject` header. The mint records that owner as
            // `pyobject::PyObject`, which the name bridge does not list, so
            // the size can be present while neither field list carries the
            // name. The stamp has to use the same descr the walker reads.
            // Pass the lock this function already holds:
            // `w_class_descr()` would take `gc_cache` again.
            if field_name == "w_class" && is_shared_pyobject_header(*struct_id) {
                let leaf = shared_pyobject_w_class_descr_in(&mut gc);
                return SetMemberLookup::Resolved(leaf as majit_ir::DescrRef);
            }
            if gc
                ._cache_field
                .get(&struct_key)
                .is_some_and(|inner| field_map_spelling_splits(inner, field_name))
            {
                return SetMemberLookup::Ambiguous;
            }
            adopted
        }
        majit_ir::effectinfo::DescrSetMember::Array { array_id, .. } => {
            match gc_cache()
                .lock()
                ._cache_array
                .get(&LLType::Array(*array_id))
            {
                Some(ad) => SetMemberLookup::Resolved(ad.clone()),
                None => SetMemberLookup::AbsentContainer,
            }
        }
        majit_ir::effectinfo::DescrSetMember::InteriorField { array_id, name, .. } => {
            let gc = gc_cache().lock();
            let array_key = LLType::Array(*array_id);
            match gc
                ._cache_interiorfield
                .get(&(array_key.clone(), name.clone(), String::new()))
            {
                Some(d) => SetMemberLookup::Resolved(d.clone()),
                None if !gc._cache_array.contains_key(&array_key) => {
                    SetMemberLookup::AbsentContainer
                }
                None => SetMemberLookup::Ambiguous,
            }
        }
    }
}

#[cfg(test)]
fn stamp_effect_info_descr(member: &majit_ir::effectinfo::DescrSetMember, ei_index: u32) {
    match descr_from_set_member(member) {
        SetMemberLookup::Resolved(descr) => descr.set_ei_index(ei_index),
        SetMemberLookup::AbsentContainer => {
            panic!("opcode-published EffectInfo member has no runtime container: {member:?}")
        }
        SetMemberLookup::Ambiguous => {
            panic!("opcode-published EffectInfo member is ambiguous at runtime: {member:?}")
        }
    }
}

/// Fill the six `_*_descrs_*` raw sets from `descr_set_keys`, canonicalising
/// exactly as `effectinfo.py frozenset_or_none` /
/// `canonicalize_descr_set`.
///
/// All six sets or none of them: `effectinfo.py` makes them `None`
/// **iff** the EI is `EF_RANDOM_EFFECTS`, and `compute_bitstrings`
/// (`effectinfo.py`) asserts that biconditional before deciding
/// whether to clear the bitstrings.  A half-populated EI would clear them
/// while `extraeffect` still claims concrete effects, and the next
/// `check_readonly_descr_field` would then read a `None` bitstring.
/// `effectinfo.py` wildcard: the shape to fall back to whenever the
/// concrete sets cannot be rebuilt faithfully.  Conservative in the sound
/// direction — `has_random_effects()` makes every heap consumer assume the
/// call touched everything.
///
/// Both raw-set families have to be cleared, not just the compacted one.
/// `EffectInfo::default()` seeds every `_*_descrs_*` with `Some(vec![])` and
/// serde skips them, so a deserialized EI arrives carrying empty concrete sets;
/// leaving those behind states "writes nothing" — the bottom of the lattice —
/// next to an `extraeffect` saying "writes everything".  Readers that consult
/// the raw set directly (`writes_field_descr_by_identity`, which
/// `OptHeap::force_from_effectinfo` uses before `compute_bitstrings` has run)
/// would take the unsound half, and `compute_bitstrings` asserts the
/// biconditional outright (`effectinfo.py`).
fn degrade_to_random_effects(ei: &mut majit_ir::EffectInfo) {
    ei.extraeffect = majit_ir::ExtraEffect::RandomEffects;
    // effectinfo.py:364-365 — the wildcard forces can_collect.
    ei.can_collect = true;
    // `call.py:284-286` states it outright: "random_effects implies
    // can_invalidate".  `effectinfo.py MOST_GENERAL` is built with
    // `can_invalidate=True`, and so is pyre's own `EffectInfo::MOST_GENERAL`.
    // Without this a degraded EI is a shape upstream cannot construct —
    // random effects with `check_can_invalidate()` still false — and
    // `check_can_invalidate` is read on a path `has_random_effects()` does not
    // cover (`heap.py:457-459`; `_seen_guard_not_invalidated` is otherwise only
    // reset in `__init__`, `heap.py:341`), so a quasi-immutable guard would
    // survive a call the wildcard says invalidates everything.
    ei.can_invalidate = true;
    ei._readonly_descrs_fields = None;
    ei._write_descrs_fields = None;
    ei._readonly_descrs_arrays = None;
    ei._write_descrs_arrays = None;
    ei._readonly_descrs_interiorfields = None;
    ei._write_descrs_interiorfields = None;
    ei.readonly_descrs_fields = None;
    ei.write_descrs_fields = None;
    ei.readonly_descrs_arrays = None;
    ei.write_descrs_arrays = None;
    ei.readonly_descrs_interiorfields = None;
    ei.write_descrs_interiorfields = None;
    ei.single_write_descr_array = None;
}

pub fn rehydrate_effect_info(ei: &mut majit_ir::EffectInfo) {
    use degrade_to_random_effects as degrade;

    // `descr_set_keys` is the build-process -> runtime-process wire channel
    // for the six raw sets skipped by serde.  Consume it here: after the
    // canonical DescrRefs below have been installed, retaining the member
    // names duplicates the live object graph and has no RPython counterpart.
    let Some(keys) = ei.descr_set_keys.take() else {
        // No serialized key channel.  For a build-time EI that means the
        // codewriter already emitted the `EF_RANDOM_EFFECTS` wildcard, so
        // the six raw sets are `None` and there is nothing to rebuild.  Any
        // other shape lost its sets somewhere the invariant above does not
        // cover; restore the wildcard rather than leave a concrete
        // `extraeffect` pointing at absent sets.
        if ei.extraeffect != majit_ir::ExtraEffect::RandomEffects {
            degrade(ei);
        }
        return;
    };
    let resolve = |members: &[majit_ir::effectinfo::DescrSetMember]| {
        let mut out = Vec::with_capacity(members.len());
        // Walk the WHOLE set even once it is known to be incomplete: the
        // ledger behind `record_set_member_lookup` is what
        // `descr_set_absent` / `descr_set_ambiguous` report, and those are
        // gated in `check.py`.  Returning at the first non-answer would stop
        // counting the rest of the set, so the gate's own numbers would shrink
        // with the defect they exist to measure — by an order-dependent
        // amount, which is worse than useless.
        let mut complete = true;
        for m in members {
            let looked_up = descr_from_set_member(m);
            record_set_member_lookup(m, &looked_up);
            match looked_up {
                SetMemberLookup::Resolved(d) => out.push(d),
                // `effectinfo.py compute_bitstrings` unions EVERY
                // member of every raw set; a member there is a live descr
                // object, so upstream has no third answer.  Both of pyre's
                // non-answers therefore mean the same thing — this set
                // cannot be completed — and the only sound reply is the
                // `EF_RANDOM_EFFECTS` wildcard.  Keeping a *concrete* set
                // with the member omitted is what breaks the contract
                // `optimizeopt/heap.rs force_from_effectinfo` relies on:
                // out-of-range `bitcheck` returns false (`bitstring.py`
                // parity), so the omission reads as "the callee does not
                // write this field" and the optimizer keeps a stale heap
                // cache entry across a call that does write it.
                //
                // Absence is not even stable — the descr universe keeps
                // growing after the raw sets freeze, so a container absent
                // at rehydrate time can arrive later while the omission
                // lives on.  Closing the serialized universe (the
                // build-time `DescrMintSpec` channel) is what makes this
                // arm unreachable rather than merely rare.
                SetMemberLookup::AbsentContainer | SetMemberLookup::Ambiguous => complete = false,
            }
        }
        complete.then(|| majit_ir::effectinfo::canonicalize_descr_set(out))
    };
    let resolved = (
        resolve(&keys.readonly_fields),
        resolve(&keys.write_fields),
        resolve(&keys.readonly_arrays),
        resolve(&keys.write_arrays),
        resolve(&keys.readonly_interiorfields),
        resolve(&keys.write_interiorfields),
    );
    let (
        Some(readonly_fields),
        Some(write_fields),
        Some(readonly_arrays),
        Some(write_arrays),
        Some(readonly_interiorfields),
        Some(write_interiorfields),
    ) = resolved
    else {
        degrade(ei);
        return;
    };
    ei._readonly_descrs_fields = Some(readonly_fields);
    ei._write_descrs_fields = Some(write_fields);
    ei._readonly_descrs_arrays = Some(readonly_arrays);
    // effectinfo.py:201-206 single_write_descr_array — also `serde(skip)`,
    // and read in production by `heap.rs force_from_effectinfo`, so it is
    // re-derived from the set that just came back rather than left `None`.
    ei.single_write_descr_array = match write_arrays.as_slice() {
        [only] => Some(only.clone()),
        _ => None,
    };
    ei._write_descrs_arrays = Some(write_arrays);
    ei._readonly_descrs_interiorfields = Some(readonly_interiorfields);
    ei._write_descrs_interiorfields = Some(write_interiorfields);
    ei.extradescrs = match keys.extradescrs.as_ref() {
        Some(members) => {
            let mut out = Vec::with_capacity(members.len());
            let mut complete = true;
            for m in members {
                let looked_up = descr_from_set_member(m);
                record_set_member_lookup(m, &looked_up);
                match looked_up {
                    SetMemberLookup::Resolved(d) => out.push(d),
                    SetMemberLookup::AbsentContainer | SetMemberLookup::Ambiguous => {
                        complete = false
                    }
                }
            }
            complete.then_some(out)
        }
        None => None,
    };
}

/// Restore `single_write_descr_array` from build-time slot indices into
/// the stamp-then-mint-then-lookup table filled by
/// `rehydrate_build_descr_raw_sets`.
///
/// `effectinfo.compute_bitstrings` already compacted the six frozensets
/// into bitstrings, and `GcCache.setup_descrs` already numbered the
/// descriptors. The structural spellings are not part of the translated
/// object (`effectinfo.py`); walking them again at run time was a
/// process-boundary artifact. The indices are that numbering.
pub fn prepare_frozen_effect_info_from_slots(
    ei: &mut majit_ir::EffectInfo,
    slots: Option<majit_ir::effectinfo::DescrSetSlots>,
    resolved: &[Option<majit_ir::DescrRef>],
) {
    use degrade_to_random_effects as degrade;

    ei.descr_set_keys.take();
    let Some(slots) = slots else {
        if ei.extraeffect != majit_ir::ExtraEffect::RandomEffects {
            degrade(ei);
        }
        return;
    };
    let slot_ok = |index: u32| {
        resolved
            .get(index as usize)
            .and_then(Option::as_ref)
            .is_some()
    };
    if !resolved.iter().all(Option::is_some) {
        let complete = slots
            .readonly_fields
            .iter()
            .chain(&slots.write_fields)
            .chain(&slots.readonly_arrays)
            .chain(&slots.write_arrays)
            .chain(&slots.readonly_interiorfields)
            .chain(&slots.write_interiorfields)
            .all(|&index| slot_ok(index));
        if !complete {
            degrade(ei);
            return;
        }
    }
    ei.single_write_descr_array = match slots.write_arrays.as_slice() {
        [only] => resolved.get(*only as usize).and_then(Clone::clone),
        _ => None,
    };
    ei.extradescrs = match slots.extradescrs.as_ref() {
        Some(indices) => {
            let mut out = Vec::with_capacity(indices.len());
            let mut complete = true;
            for &index in indices {
                match resolved.get(index as usize).and_then(Option::as_ref) {
                    Some(descr) => out.push(descr.clone()),
                    None => complete = false,
                }
            }
            complete.then_some(out)
        }
        None => None,
    };
}

/// `BhCallDescr` -> `CallDescr` adapter. RPython parity: codewriter
/// `Assembler.descrs` carries the same `CallDescr` instance the
/// metainterp pulls during op recording. pyre keeps the codewriter-side
/// call descr as serializable fields and rebuilds a `MetaCallDescr` on
/// demand here, preserving the per-call-site `EffectInfo`.
///
/// `arg_classes` is RPython `CallDescr.arg_classes`: one char per non-void
/// function argument. Uppercase `I/R/F` are assembler list markers and must not
/// appear here.
pub fn make_call_descr_from_bh(bh: &majit_jitcode::jitcode::BhCallDescr) -> DescrRef {
    let arg_types: Vec<Type> = bh
        .arg_classes
        .chars()
        .filter_map(|c| match c {
            'i' | 'S' => Some(Type::Int),
            'r' => Some(Type::Ref),
            'f' | 'L' => Some(Type::Float),
            _ => None,
        })
        .collect();
    let result_type = match bh.result_type {
        'i' | 'S' => Type::Int,
        'r' => Type::Ref,
        'f' | 'L' => Type::Float,
        _ => Type::Void,
    };
    if bh.void_word_abi {
        assert_eq!(
            result_type,
            Type::Void,
            "void-word ABI requires a void BhCallDescr result type",
        );
    }
    let result_size = if bh.void_word_abi { 8 } else { bh.result_size };
    if let Some(translated_id) = bh.translated_effect_info_id {
        majit_metainterp::make_call_descr_sized_with_translated_effect(
            &bh.arg_classes,
            &arg_types,
            result_type,
            // `descr.py get_result_type()` — the raw char, same as the
            // non-translated arm below.  Dropping it here would collapse `'S'`
            // onto `'i'` and `'L'` onto `'f'` for every descr that carries a
            // translated EffectInfo id.
            bh.result_type,
            bh.result_signed,
            result_size,
            bh.result_erased,
            translated_id,
        )
    } else {
        let effect = majit_ir::effectinfo::intern_effect_info(bh.extra_info.clone());
        majit_ir::descr::gc_cache()
            .lock()
            .get_call_descr_with_classes(
                &bh.arg_classes,
                arg_types,
                result_type,
                bh.result_type,
                bh.result_signed,
                result_size,
                bh.result_erased,
                effect,
            )
    }
}

/// descr.py InteriorFieldDescr for SETINTERIORFIELD_GC.
/// assert arraydescr.flag == FLAG_STRUCT.
/// llmodel.py bh_setinteriorfield_gc_i: bh_setinteriorfield_gc_{i,r,f} computes
/// offset = arraydescr.basesize + itemindex * itemsize + fielddescr.offset.
///
/// Test-only helper: `jitcode_dispatch/tests.rs` builds a descr pool
/// entry. Production restore goes through `make_descr_from_bh` /
/// `get_interiorfield_descr`.
#[cfg(test)]
pub fn make_interior_field_descr(
    array_descr_index: u32,
    base_size: usize,
    item_size: usize,
    field_offset: usize,
    field_size: usize,
    field_type: u8, // 0=ref, 1=int, 2=float
    field_descr_index: u32,
) -> DescrRef {
    use majit_ir::descr::{
        ArrayFlag, SimpleArrayDescr, SimpleFieldDescr, SimpleInteriorFieldDescr,
    };
    let tp = match field_type {
        0 => Type::Ref,
        2 => Type::Float,
        _ => Type::Int,
    };
    // descr.py: assert arraydescr.flag == FLAG_STRUCT
    let array_descr = Arc::new(SimpleArrayDescr::with_flag(
        array_descr_index,
        base_size,
        item_size,
        0,
        Type::Void,
        ArrayFlag::Struct,
    ));
    let field_descr = Arc::new(SimpleFieldDescr::new(
        field_descr_index,
        field_offset,
        field_size,
        tp,
        true, // immutable (struct fields in array-of-struct)
    ));
    Arc::new(SimpleInteriorFieldDescr::new(
        field_descr_index,
        array_descr,
        field_descr,
    ))
}

#[cfg(test)]
mod degrade_shape_tests {
    use super::*;

    /// `effectinfo.py:149-162` makes the six raw sets `None` **iff** the EI is
    /// `EF_RANDOM_EFFECTS`, and `compute_bitstrings` (`effectinfo.py`)
    /// asserts that biconditional.  Both degrade paths therefore have to clear
    /// the `_*_descrs_*` family as well as the compacted one — `serde(skip)`
    /// plus `EffectInfo::default()` means a deserialized EI arrives with
    /// `Some(vec![])` in all six, and an EI left holding those while
    /// `extraeffect` says random effects reads as "writes nothing" through
    /// `writes_field_descr_by_identity`, the unsound direction.
    #[test]
    fn both_degrade_paths_clear_the_raw_sets_too() {
        let _test_gil = crate::TestGilGuard::acquire();
        // A concrete classification with no key channel — the shape whose
        // sets cannot be rebuilt, so it must fall back to the wildcard.
        let mut ei = majit_ir::EffectInfo {
            extraeffect: majit_ir::ExtraEffect::CanRaise,
            descr_set_keys: None,
            ..majit_ir::EffectInfo::default()
        };
        // The premise: `default()` really does seed the raw sets, so
        // clearing them is not vacuous.
        assert!(
            ei._write_descrs_fields.is_some(),
            "rehydrate_effect_info: premise"
        );

        rehydrate_effect_info(&mut ei);

        assert_eq!(ei.extraeffect, majit_ir::ExtraEffect::RandomEffects);
        assert!(ei._readonly_descrs_fields.is_none());
        assert!(ei._write_descrs_fields.is_none());
        assert!(ei._readonly_descrs_arrays.is_none());
        assert!(ei._write_descrs_arrays.is_none());
        assert!(ei._readonly_descrs_interiorfields.is_none());
        assert!(ei._write_descrs_interiorfields.is_none());
        assert!(ei.write_descrs_fields.is_none());
        assert!(ei.single_write_descr_array.is_none());
        assert!(ei.can_collect);
        assert!(ei.can_invalidate);

        let mut ei = majit_ir::EffectInfo {
            extraeffect: majit_ir::ExtraEffect::CanRaise,
            descr_set_keys: None,
            ..majit_ir::EffectInfo::default()
        };
        prepare_frozen_effect_info_from_slots(&mut ei, None, &[]);
        assert_eq!(ei.extraeffect, majit_ir::ExtraEffect::RandomEffects);
        assert!(ei._write_descrs_fields.is_none());
        assert!(ei.can_invalidate);
    }
}

#[cfg(test)]
mod set_member_lookup_tests {
    use super::*;
    use majit_ir::effectinfo::DescrSetMember;

    /// Distinguishing the two non-resolving outcomes is the whole gate:
    /// `AbsentContainer` is the projection onto a universe that never named the
    /// container, `Ambiguous` is the container being named under a different
    /// key. Only the second is a defect, and it is the one `check.py` gates at
    /// zero.
    ///
    /// Both assertions turn on one key each, so they hold whatever else the
    /// process-global gccache already carries.
    #[test]
    fn an_unnamed_container_is_absent_and_a_named_one_missing_the_field_is_ambiguous() {
        let _test_gil = crate::TestGilGuard::acquire();
        let published = 0x7e57_0000_0000_0001u64;
        let never_named = 0x7e57_0000_0000_0002u64;

        majit_ir::descr::gc_cache().lock().register_keyed_size(
            majit_ir::descr::LLType::Struct(published),
            Arc::new(majit_ir::descr::SimpleSizeDescr::with_vtable(
                u32::MAX,
                32,
                0,
                0,
            )) as DescrRef,
        );

        let member = |struct_id| DescrSetMember::Field {
            struct_id,
            field_name: "no_such_field".to_string(),
        };
        assert!(matches!(
            descr_from_set_member(&member(never_named)),
            SetMemberLookup::AbsentContainer
        ));
        assert!(matches!(
            descr_from_set_member(&member(published)),
            SetMemberLookup::Ambiguous
        ));
    }

    /// `heaptracker.py all_fielddescrs` includes `hidden_operationerr`.
    /// Opcode Field parents carry the same STRUCT's full layout, so the
    /// frozen EffectInfo stamps that leaf even when no opcode names it.
    /// The declared group is the one `get_field_descr` cache for that
    /// `(STRUCT, fieldname)`.
    #[test]
    fn frame_debug_data_hidden_operationerr_resolves_to_one_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        std::sync::LazyLock::force(&FRAME_DEBUG_DATA_DESCR_GROUP);
        let struct_id = majit_ir::descr::path_hash("pyframe::FrameDebugData");
        let lookup = descr_from_set_member(&DescrSetMember::Field {
            struct_id,
            field_name: "hidden_operationerr".to_string(),
        });
        let SetMemberLookup::Resolved(descr) = lookup else {
            panic!("pyframe::FrameDebugData.hidden_operationerr did not resolve uniquely");
        };
        let field = descr.as_field_descr().expect("field descr");
        assert_eq!(
            field.offset(),
            std::mem::offset_of!(
                pyre_interpreter::pyframe::FrameDebugData,
                hidden_operationerr
            ),
        );
        assert_eq!(field.field_size(), std::mem::size_of::<usize>());
        assert_eq!(field.field_type(), Type::Ref);
    }

    #[test]
    fn frame_debug_data_alloc_size_descr_shares_headerless_fields() {
        let _test_gil = crate::TestGilGuard::acquire();
        std::sync::LazyLock::force(&FRAME_DEBUG_DATA_DESCR_GROUP);
        let group_fields = FRAME_DEBUG_DATA_DESCR_GROUP.size_descr.all_fielddescrs();
        let alloc = frame_debug_data_alloc_size_descr();
        let alloc_sd = alloc.as_size_descr().expect("headered alloc SizeDescr");
        assert!(!alloc_sd.headerless());
        assert_eq!(
            alloc_sd.type_id(),
            pyre_interpreter::pyframe::FRAME_DEBUG_DATA_GC_TYPE_ID
        );
        assert_eq!(
            alloc_sd.size(),
            pyre_interpreter::pyframe::FRAME_DEBUG_DATA_SIZE
        );
        assert_eq!(alloc_sd.vtable(), 0);
        assert_eq!(alloc.index(), FRAME_DEBUG_DATA_ALLOC_SIZE_INDEX);
        assert!(alloc_sd.is_gc_managed());
        // rewrite.rs handle_new: headerless() would take CallMallocNurseryHeaderless;
        // this descr is headered so the nursery path stamps type_id() == 98.
        assert!(!alloc_sd.headerless());
        let headerless_simple = majit_ir::descr::path_hash("FrameDebugData");
        let headerless_def = majit_ir::descr::path_hash("pyframe::FrameDebugData");
        assert_ne!(alloc_sd.cache_key(), 0);
        assert_ne!(alloc_sd.cache_key(), headerless_simple);
        assert_ne!(alloc_sd.cache_key(), headerless_def);
        {
            let cache = majit_ir::descr::gc_cache().lock();
            assert_eq!(
                cache.resolve_struct_tid(alloc_sd.cache_key()),
                Some(pyre_interpreter::pyframe::FRAME_DEBUG_DATA_GC_TYPE_ID)
            );
            let headerless = cache
                ._cache_size
                .get(&majit_ir::descr::LLType::Struct(headerless_def))
                .expect("headerless group still owns pyframe::FrameDebugData")
                .as_size_descr()
                .expect("size");
            assert!(headerless.headerless());
        }
        assert_eq!(alloc_sd.all_fielddescrs().len(), group_fields.len());
        for (alloc_field, group_field) in alloc_sd.all_fielddescrs().iter().zip(group_fields) {
            assert!(
                std::sync::Arc::ptr_eq(alloc_field, group_field),
                "alloc SizeDescr must share FieldDescr Arcs with the headerless group"
            );
        }
    }

    /// The EffectInfo member for the shared header is `pyobject::PyObject.w_class`.
    /// That spelling is not in the `make_descr_from_bh` name bridge, so the
    /// stamp answers with `w_class_descr` itself. `with_extra_gc_fielddescr`
    /// keeps the inherited header out of `all_fielddescrs`; EffectInfo still
    /// names that field `w_class`. A borrowed parent layout stores `w_class`
    /// on the size and `stamp_effect_info_descr` adopts that arc.
    #[test]
    fn w_class_is_the_shared_effectinfo_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        {
            // pyobject_header_w_class_is_the_shared_descr
            let struct_id = majit_ir::descr::path_hash("pyobject::PyObject");
            let found = descr_from_set_member(&DescrSetMember::Field {
                struct_id,
                field_name: "w_class".to_string(),
            });
            let SetMemberLookup::Resolved(descr) = found else {
                panic!("pyobject::PyObject.w_class did not resolve");
            };
            // Another test in this process may have published the header's
            // own layout into the process-global `gc_cache`; the lookup then
            // answers with that size's field. Both name the same word.
            let published = majit_ir::descr::gc_cache()
                .lock()
                ._cache_size
                .contains_key(&majit_ir::descr::LLType::Struct(struct_id));
            if !published {
                assert!(std::sync::Arc::ptr_eq(&descr, &w_class_descr()));
            }
            let canonical = w_class_descr();
            assert_eq!(
                descr.as_field_descr().map(|f| f.offset()),
                canonical.as_field_descr().map(|f| f.offset())
            );
        }
        {
            // a_gc_only_w_class_on_the_size_is_the_effectinfo_field
            let struct_id = 0x7e57_0000_0000_0004u64;
            let field: std::sync::Arc<dyn majit_ir::descr::FieldDescr> =
                std::sync::Arc::new(majit_ir::descr::SimpleFieldDescr::new_with_name(
                    0,
                    8,
                    8,
                    majit_ir::Type::Ref,
                    false,
                    majit_ir::ArrayFlag::Pointer,
                    "PyObject.w_class".to_string(),
                    "w_class",
                ));
            let size = majit_ir::descr::SimpleSizeDescr::with_vtable(u32::MAX, 32, 0, 0x1000)
                .with_extra_gc_fielddescr(field.clone());
            majit_ir::descr::gc_cache().lock().register_keyed_size(
                majit_ir::descr::LLType::Struct(struct_id),
                std::sync::Arc::new(size) as DescrRef,
            );
            let found = descr_from_set_member(&DescrSetMember::Field {
                struct_id,
                field_name: "w_class".to_string(),
            });
            let SetMemberLookup::Resolved(descr) = found else {
                panic!("gc-only w_class was not adopted");
            };
            assert!(std::sync::Arc::ptr_eq(
                &descr,
                &(field as majit_ir::DescrRef)
            ));
        }
        {
            // stamp_adopts_w_class_already_stored_on_the_size
            use majit_ir::descr::{ArrayFlag, LLType, SimpleFieldDescr, SimpleSizeDescr};
            use majit_ir::value::Type;

            // Distinct from `a_gc_only_w_class_on_the_size_is_the_effectinfo_field`:
            // both tests publish into the process-global `gc_cache`.
            let struct_id = 0x7e57_0000_0000_0005u64;
            let key = "Owner.w_class";
            let field = Arc::new(SimpleFieldDescr::new_with_name(
                0,
                8,
                8,
                Type::Ref,
                false,
                ArrayFlag::Struct,
                key.to_string(),
                key,
            ));
            let size = SimpleSizeDescr::with_vtable(u32::MAX, 16, 0, 0).with_all_fielddescrs(vec![
                field.clone() as std::sync::Arc<dyn majit_ir::descr::FieldDescr>,
            ]);
            // Do not insert a `_cache_field` row. That is the borrowed publish.
            majit_ir::descr::gc_cache().lock().register_keyed_size(
                LLType::Struct(struct_id),
                Arc::new(size) as majit_ir::DescrRef,
            );

            let member = DescrSetMember::Field {
                struct_id,
                field_name: "w_class".to_string(),
            };
            let SetMemberLookup::Resolved(descr) = descr_from_set_member(&member) else {
                panic!("w_class on the size must resolve without a name-cache row");
            };
            let resolved = descr
                .as_field_descr()
                .expect("a Field member resolves to a FieldDescr");
            assert_eq!(resolved.offset(), 8);
            assert_eq!(resolved.field_name(), key);

            stamp_effect_info_descr(&member, 7);
            // The atomic lives on the size's FieldDescr. A minted replacement
            // would leave this one at u32::MAX.
            assert_eq!(field.get_ei_index(), 7);
        }
    }

    /// The label is what `PYRE_DESCR_SPELLING_GATE` prints, and it has to name
    /// the container in the same hex form `descrs.bin` keys on so an entry can
    /// be grepped straight back to a producer.
    #[test]
    fn labels_carry_the_container_key_and_member_name() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(
            set_member_label(&DescrSetMember::Field {
                struct_id: 0xa3af111df5325ac5,
                field_name: "items".to_string(),
            }),
            "Struct(0xa3af111df5325ac5).items"
        );
        assert_eq!(
            set_member_label(&DescrSetMember::Array {
                array_id: 0x0000000000000010
            }),
            "Array(0x0000000000000010)"
        );
    }

    /// The point of carrying the mint arguments across the build/runtime split:
    /// a container this process would never otherwise name resolves anyway,
    /// because the publish takes the same `descr.py` miss branch the
    /// analyzer took. Without it the member reads `AbsentContainer` — which is
    /// the pre-state this asserts first, on the same key.
    #[test]
    fn publishing_the_recorded_mint_turns_an_absent_member_into_a_resolved_one() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::effectinfo::{DescrMintEntry, DescrMintSpec};

        let struct_id = 0x7e57_0000_0000_0003u64;
        let member = DescrSetMember::Field {
            struct_id,
            field_name: "carried".to_string(),
        };
        assert!(
            matches!(
                descr_from_set_member(&member),
                SetMemberLookup::AbsentContainer
            ),
            "nothing has named this container yet"
        );

        let _ = publish_effect_info_descr_mint(&DescrMintEntry {
            member: member.clone(),
            spec: DescrMintSpec::Field {
                struct_size: 24,
                offset: 16,
                field_size: 8,
                field_type: majit_ir::value::Type::Int,
                flag: majit_ir::descr::ArrayFlag::Signed,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 1,
            },
            ei_index: u32::MAX,
        });

        let SetMemberLookup::Resolved(descr) = descr_from_set_member(&member) else {
            panic!("the published slot must resolve");
        };
        let field = descr
            .as_field_descr()
            .expect("a Field member resolves to a FieldDescr");
        assert_eq!(field.offset(), 16);
        assert_eq!(field.field_size(), 8);
        assert_eq!(field.index_in_parent(), 1);
    }

    /// A `gil_ready` field on some other STRUCT must not stamp the
    /// process-global GIL descr's effect index.
    #[test]
    fn mint_gil_ready_on_another_struct_does_not_alias_the_quasi_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::effectinfo::{DescrMintEntry, DescrMintSpec};

        let canonical = gil_ready_descr();
        let before = canonical.get_ei_index();
        let struct_id = 0x7e57_0000_0000_0004u64;
        let _ = publish_effect_info_descr_mint(&DescrMintEntry {
            member: DescrSetMember::Field {
                struct_id,
                field_name: "gil_ready".to_string(),
            },
            spec: DescrMintSpec::Field {
                struct_size: 8,
                offset: 0,
                field_size: 8,
                field_type: majit_ir::value::Type::Int,
                flag: majit_ir::descr::ArrayFlag::Signed,
                is_immutable: false,
                is_quasi_immutable: false,
                index_in_parent: 0,
            },
            ei_index: 99,
        });
        assert_eq!(gil_ready_descr().get_ei_index(), before);
        let lookup = descr_from_set_member(&DescrSetMember::Field {
            struct_id,
            field_name: "gil_ready".to_string(),
        });
        let SetMemberLookup::Resolved(descr) = lookup else {
            panic!("the minted field must resolve");
        };
        assert!(
            !std::sync::Arc::ptr_eq(&descr, &canonical),
            "an unrelated gil_ready field must not be the GIL cell"
        );
        assert_eq!(descr.get_ei_index(), 99);
    }
}

/// The one `EffectInfo` every `jit_ll_strconcat` calldescr is minted with:
/// `rstr.py ll_strconcat` is `@jit.elidable` under `oopspec
/// 'stroruni.concat(s1, s2)'`.  The `callinfocollection` row
/// `resume.py concat_strings` reads and the calls the walker records have to
/// name the same descr, so both spell the effect through here.
pub fn ll_strconcat_effectinfo() -> majit_ir::EffectInfo {
    majit_ir::EffectInfo::const_new(
        majit_ir::ExtraEffect::ElidableOrMemoryError,
        majit_ir::OopSpecIndex::StrConcat,
    )
}

/// `rstr.py LLHelpers.ll_str_mul` is `@jit.elidable`; overflow is MemoryError.
pub fn ll_str_mul_effectinfo() -> majit_ir::EffectInfo {
    majit_ir::EffectInfo::const_new(
        majit_ir::ExtraEffect::ElidableOrMemoryError,
        majit_ir::OopSpecIndex::None,
    )
}
