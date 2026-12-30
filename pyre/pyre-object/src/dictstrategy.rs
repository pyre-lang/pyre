//! `rclass.OBJECT`, `MethodsPBCRepr.redispatch_call`, and `DictStrategy`.
//! Dict slots hold these instances directly; cache handles are native only.

#[repr(C)]
#[majit_macros::jit_immutable_fields("typeptr")]
pub struct DictStrategy {
    pub typeptr: *const DictStrategyVTable,
}

// `DictStrategy` instances are shared through `ObjSpace.fromcache`; their
// mutable state follows the interpreter's mutator-GIL and GC-root protocol.
unsafe impl Send for DictStrategy {}
unsafe impl Sync for DictStrategy {}

pub static DICT_STRATEGY_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// `DictStrategy`'s own class table, a subclass of `rclass.OBJECT`
/// (`rclass.InstanceRepr`). The class is abstract: no instance carries this
/// class word, so the table is the `super` prefix without method slots.
pub static DICT_STRATEGY_CLASS: crate::pyobject::PyType =
    crate::pyobject::new_pytype("DictStrategy");

impl crate::lltype::GcType for DictStrategy {
    fn type_id() -> u32 {
        DICT_STRATEGY_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = core::mem::size_of::<Self>();
}

/// `ClassRepr._setup_repr` builds `Struct('%s_vtable', ('super',
/// rbase.vtable_type), *llfields)` with the `immutable` and
/// `static_immutable` hints: every field is immutable, so
/// `jit_immutable_fields` lists every field.
///
/// `super_` is the root class table, so a strategy's class word is a
/// `PyType` address like every other class word (`cast_vtable_to_typeptr`).
/// Its `instantiate` stays null: a strategy has no app-level typedef and no
/// `w_class` slot. `build_gc` fills its subclass bounds once, before any
/// trace (`ClassRepr.fill_vtable_root`).
/// `gc_type_id` is the collector's `rtti` analog; only `build_gc` reads it.
#[expect(non_upper_case_globals, reason = "rclass getgcflavor marker")]
pub const _alloc_flavor_DictStrategyVTable: &str = "raw";

#[repr(C)]
#[majit_macros::jit_immutable_fields(
    "super_",
    "gc_type_id",
    "method_strategy_kind",
    "method_get_empty_storage",
    "method_getitem",
    "method_getitem_str",
    "method_getitem_str_hashed",
    "method_setitem",
    "method_setitem_str",
    "method_setitem_str_hashed",
    "method_delitem",
    "method_length",
    "method_length_of",
    "method_setdefault",
    "method_w_keys",
    "method_values",
    "method_items",
    "method_nth_key",
    "method_nth_value",
    "method_next_slot",
    "method_prev_slot",
    "method_pop",
    "method_popitem",
    "method_getiterreversed",
    "method_copy",
    "method_clear",
    "method_switch_to_object_strategy",
    "method_listview_bytes",
    "method_listview_ascii",
    "method_listview_int",
    "method_view_as_kwargs",
    "method_walk_gc_refs"
)]
pub struct DictStrategyVTable {
    pub super_: crate::pyobject::PyType,
    pub gc_type_id: fn() -> u32,
    pub method_strategy_kind: unsafe fn(&DictStrategy) -> crate::dictmultiobject::StrategyKind,
    pub method_get_empty_storage: unsafe fn(&DictStrategy) -> crate::gc_hook::GCREF,
    pub method_getitem:
        unsafe fn(&DictStrategy, crate::PyObjectRef, crate::PyObjectRef) -> crate::PyObjectRef,
    pub method_getitem_str: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        *mut crate::unicodeobject::Utf8Str,
    ) -> crate::PyObjectRef,
    pub method_getitem_str_hashed: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        *mut crate::unicodeobject::Utf8Str,
        i64,
    ) -> crate::PyObjectRef,
    pub method_setitem:
        unsafe fn(&DictStrategy, crate::PyObjectRef, crate::PyObjectRef, crate::PyObjectRef) -> (),
    pub method_setitem_str: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        *mut crate::unicodeobject::Utf8Str,
        crate::PyObjectRef,
    ) -> (),
    pub method_setitem_str_hashed: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        *mut crate::unicodeobject::Utf8Str,
        i64,
        crate::PyObjectRef,
    ) -> (),
    pub method_delitem: unsafe fn(&DictStrategy, crate::PyObjectRef, crate::PyObjectRef) -> bool,
    pub method_length: unsafe fn(&DictStrategy, crate::PyObjectRef) -> usize,
    pub method_length_of: unsafe fn(&DictStrategy, crate::gc_hook::GCREF) -> usize,
    pub method_setdefault: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        crate::PyObjectRef,
        crate::PyObjectRef,
    ) -> crate::PyObjectRef,
    pub method_w_keys: unsafe fn(&DictStrategy, crate::PyObjectRef) -> Vec<crate::PyObjectRef>,
    pub method_values: unsafe fn(&DictStrategy, crate::PyObjectRef) -> Vec<crate::PyObjectRef>,
    pub method_items: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
    ) -> Vec<(crate::PyObjectRef, crate::PyObjectRef)>,
    pub method_nth_key: unsafe fn(&DictStrategy, crate::PyObjectRef, usize) -> crate::PyObjectRef,
    pub method_nth_value: unsafe fn(&DictStrategy, crate::PyObjectRef, usize) -> crate::PyObjectRef,
    pub method_next_slot: unsafe fn(&DictStrategy, crate::PyObjectRef, usize) -> isize,
    pub method_prev_slot: unsafe fn(&DictStrategy, crate::PyObjectRef, usize) -> isize,
    pub method_pop: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
        crate::PyObjectRef,
        Option<crate::PyObjectRef>,
    )
        -> Result<crate::PyObjectRef, crate::dictmultiobject::DictPopError>,
    pub method_popitem: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
    ) -> Option<(crate::PyObjectRef, crate::PyObjectRef)>,
    pub method_getiterreversed: unsafe fn(
        &DictStrategy,
        crate::PyObjectRef,
    ) -> Vec<(crate::PyObjectRef, crate::PyObjectRef)>,
    pub method_copy: unsafe fn(&DictStrategy, crate::PyObjectRef) -> crate::PyObjectRef,
    pub method_clear: unsafe fn(&DictStrategy, crate::PyObjectRef) -> (),
    pub method_switch_to_object_strategy: unsafe fn(&DictStrategy, crate::PyObjectRef) -> bool,
    pub method_listview_bytes: unsafe fn(&DictStrategy, crate::PyObjectRef) -> Option<Vec<Vec<u8>>>,
    pub method_listview_ascii: unsafe fn(&DictStrategy, crate::PyObjectRef) -> Option<Vec<String>>,
    pub method_listview_int: unsafe fn(&DictStrategy, crate::PyObjectRef) -> Option<Vec<i64>>,
    pub method_view_as_kwargs:
        unsafe fn(
            &DictStrategy,
            crate::PyObjectRef,
        ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray),
    pub method_walk_gc_refs:
        unsafe fn(&DictStrategy, crate::PyObjectRef, &mut dyn FnMut(*mut crate::PyObjectRef)) -> (),
}

impl DictStrategy {
    pub const fn new(typeptr: &'static DictStrategyVTable) -> Self {
        Self { typeptr }
    }
    pub fn strategy_kind(&self) -> crate::dictmultiobject::StrategyKind {
        unsafe { ((*self.typeptr).method_strategy_kind)(self) }
    }
    pub fn get_empty_storage(&self) -> crate::gc_hook::GCREF {
        unsafe { ((*self.typeptr).method_get_empty_storage)(self) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::getitem`.
    pub unsafe fn getitem(
        &self,
        w_dict: crate::PyObjectRef,
        w_key: crate::PyObjectRef,
    ) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_getitem)(self, w_dict, w_key) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::getitem_str`.
    pub unsafe fn getitem_str(
        &self,
        w_dict: crate::PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
    ) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_getitem_str)(self, w_dict, key) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::getitem_str_hashed`.
    pub unsafe fn getitem_str_hashed(
        &self,
        w_dict: crate::PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
        hash: i64,
    ) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_getitem_str_hashed)(self, w_dict, key, hash) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::setitem`.
    pub unsafe fn setitem(
        &self,
        w_dict: crate::PyObjectRef,
        w_key: crate::PyObjectRef,
        w_value: crate::PyObjectRef,
    ) -> () {
        unsafe { ((*self.typeptr).method_setitem)(self, w_dict, w_key, w_value) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::setitem_str`.
    pub unsafe fn setitem_str(
        &self,
        w_dict: crate::PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
        w_value: crate::PyObjectRef,
    ) -> () {
        unsafe { ((*self.typeptr).method_setitem_str)(self, w_dict, key, w_value) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::setitem_str_hashed`.
    pub unsafe fn setitem_str_hashed(
        &self,
        w_dict: crate::PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
        hash: i64,
        w_value: crate::PyObjectRef,
    ) -> () {
        unsafe { ((*self.typeptr).method_setitem_str_hashed)(self, w_dict, key, hash, w_value) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::delitem`.
    pub unsafe fn delitem(&self, w_dict: crate::PyObjectRef, w_key: crate::PyObjectRef) -> bool {
        unsafe { ((*self.typeptr).method_delitem)(self, w_dict, w_key) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::length`.
    pub unsafe fn length(&self, w_dict: crate::PyObjectRef) -> usize {
        unsafe { ((*self.typeptr).method_length)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::length_of`.
    pub unsafe fn length_of(&self, dstorage: crate::gc_hook::GCREF) -> usize {
        unsafe { ((*self.typeptr).method_length_of)(self, dstorage) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::setdefault`.
    pub unsafe fn setdefault(
        &self,
        w_dict: crate::PyObjectRef,
        w_key: crate::PyObjectRef,
        w_value: crate::PyObjectRef,
    ) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_setdefault)(self, w_dict, w_key, w_value) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::w_keys`.
    pub unsafe fn w_keys(&self, w_dict: crate::PyObjectRef) -> Vec<crate::PyObjectRef> {
        unsafe { ((*self.typeptr).method_w_keys)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::values`.
    pub unsafe fn values(&self, w_dict: crate::PyObjectRef) -> Vec<crate::PyObjectRef> {
        unsafe { ((*self.typeptr).method_values)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::items`.
    pub unsafe fn items(
        &self,
        w_dict: crate::PyObjectRef,
    ) -> Vec<(crate::PyObjectRef, crate::PyObjectRef)> {
        unsafe { ((*self.typeptr).method_items)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::nth_key`.
    pub unsafe fn nth_key(&self, w_dict: crate::PyObjectRef, index: usize) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_nth_key)(self, w_dict, index) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::nth_value`.
    pub unsafe fn nth_value(&self, w_dict: crate::PyObjectRef, index: usize) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_nth_value)(self, w_dict, index) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::next_slot`.
    pub unsafe fn next_slot(&self, w_dict: crate::PyObjectRef, from: usize) -> isize {
        unsafe { ((*self.typeptr).method_next_slot)(self, w_dict, from) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::prev_slot`.
    pub unsafe fn prev_slot(&self, w_dict: crate::PyObjectRef, before: usize) -> isize {
        unsafe { ((*self.typeptr).method_prev_slot)(self, w_dict, before) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::pop`.
    pub unsafe fn pop(
        &self,
        w_dict: crate::PyObjectRef,
        w_key: crate::PyObjectRef,
        w_default: Option<crate::PyObjectRef>,
    ) -> Result<crate::PyObjectRef, crate::dictmultiobject::DictPopError> {
        unsafe { ((*self.typeptr).method_pop)(self, w_dict, w_key, w_default) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::popitem`.
    pub unsafe fn popitem(
        &self,
        w_dict: crate::PyObjectRef,
    ) -> Option<(crate::PyObjectRef, crate::PyObjectRef)> {
        unsafe { ((*self.typeptr).method_popitem)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::getiterreversed`.
    pub unsafe fn getiterreversed(
        &self,
        w_dict: crate::PyObjectRef,
    ) -> Vec<(crate::PyObjectRef, crate::PyObjectRef)> {
        unsafe { ((*self.typeptr).method_getiterreversed)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::copy`.
    pub unsafe fn copy(&self, w_dict: crate::PyObjectRef) -> crate::PyObjectRef {
        unsafe { ((*self.typeptr).method_copy)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::clear`.
    pub unsafe fn clear(&self, w_dict: crate::PyObjectRef) -> () {
        unsafe { ((*self.typeptr).method_clear)(self, w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::switch_to_object_strategy`.
    pub unsafe fn switch_to_object_strategy(&self, w_dict: crate::PyObjectRef) -> bool {
        unsafe { ((*self.typeptr).method_switch_to_object_strategy)(self, w_dict) }
    }
    pub fn listview_bytes(&self, _w_dict: crate::PyObjectRef) -> Option<Vec<Vec<u8>>> {
        unsafe { ((*self.typeptr).method_listview_bytes)(self, _w_dict) }
    }
    pub fn listview_ascii(&self, _w_dict: crate::PyObjectRef) -> Option<Vec<String>> {
        unsafe { ((*self.typeptr).method_listview_ascii)(self, _w_dict) }
    }
    pub fn listview_int(&self, _w_dict: crate::PyObjectRef) -> Option<Vec<i64>> {
        unsafe { ((*self.typeptr).method_listview_int)(self, _w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::view_as_kwargs`.
    pub unsafe fn view_as_kwargs(
        &self,
        _w_dict: crate::PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        unsafe { ((*self.typeptr).method_view_as_kwargs)(self, _w_dict) }
    }
    /// # Safety
    /// The instance and arguments satisfy `DictStrategyMethods::walk_gc_refs`.
    pub unsafe fn walk_gc_refs(
        &self,
        w_dict: crate::PyObjectRef,
        visitor: &mut dyn FnMut(*mut crate::PyObjectRef),
    ) -> () {
        unsafe { ((*self.typeptr).method_walk_gc_refs)(self, w_dict, visitor) }
    }
}

/// One concrete class table and `TypeLayoutBuilder.get_type_id` identity.
#[macro_export]
macro_rules! dict_strategy_class {
    ($module:ident, $ty:ident) => {
        pub mod $module {
            pub static TYPE_ID: $crate::lltype::TypeIdCell = $crate::lltype::TypeIdCell::auto();
            fn gc_type_id() -> u32 { TYPE_ID.get() }
            #[inline(never)]
            unsafe fn strategy_kind(strategy: &$crate::dictstrategy::DictStrategy) -> $crate::dictmultiobject::StrategyKind {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(strategy_kind)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::strategy_kind(&*(strategy as *const _ as *const super::$ty)) }
            }
            #[inline(never)]
            unsafe fn get_empty_storage(strategy: &$crate::dictstrategy::DictStrategy) -> $crate::gc_hook::GCREF {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(get_empty_storage)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::get_empty_storage(&*(strategy as *const _ as *const super::$ty)) }
            }
            #[inline(never)]
            unsafe fn getitem(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, w_key: $crate::PyObjectRef) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(getitem)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::getitem(&*(strategy as *const _ as *const super::$ty), w_dict, w_key) }
            }
            #[inline(never)]
            unsafe fn getitem_str(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, key: *mut $crate::unicodeobject::Utf8Str) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(getitem_str)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::getitem_str(&*(strategy as *const _ as *const super::$ty), w_dict, key) }
            }
            #[inline(never)]
            unsafe fn getitem_str_hashed(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, key: *mut $crate::unicodeobject::Utf8Str, hash: i64) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(getitem_str_hashed)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::getitem_str_hashed(&*(strategy as *const _ as *const super::$ty), w_dict, key, hash) }
            }
            #[inline(never)]
            unsafe fn setitem(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, w_key: $crate::PyObjectRef, w_value: $crate::PyObjectRef) -> () {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(setitem)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::setitem(&*(strategy as *const _ as *const super::$ty), w_dict, w_key, w_value) }
            }
            #[inline(never)]
            unsafe fn setitem_str(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, key: *mut $crate::unicodeobject::Utf8Str, w_value: $crate::PyObjectRef) -> () {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(setitem_str)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::setitem_str(&*(strategy as *const _ as *const super::$ty), w_dict, key, w_value) }
            }
            #[inline(never)]
            unsafe fn setitem_str_hashed(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, key: *mut $crate::unicodeobject::Utf8Str, hash: i64, w_value: $crate::PyObjectRef) -> () {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(setitem_str_hashed)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::setitem_str_hashed(&*(strategy as *const _ as *const super::$ty), w_dict, key, hash, w_value) }
            }
            #[inline(never)]
            unsafe fn delitem(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, w_key: $crate::PyObjectRef) -> bool {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(delitem)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::delitem(&*(strategy as *const _ as *const super::$ty), w_dict, w_key) }
            }
            #[inline(never)]
            unsafe fn length(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> usize {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(length)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::length(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn length_of(strategy: &$crate::dictstrategy::DictStrategy, dstorage: $crate::gc_hook::GCREF) -> usize {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(length_of)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::length_of(&*(strategy as *const _ as *const super::$ty), dstorage) }
            }
            #[inline(never)]
            unsafe fn setdefault(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, w_key: $crate::PyObjectRef, w_value: $crate::PyObjectRef) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(setdefault)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::setdefault(&*(strategy as *const _ as *const super::$ty), w_dict, w_key, w_value) }
            }
            #[inline(never)]
            unsafe fn w_keys(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> Vec<$crate::PyObjectRef> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(w_keys)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::w_keys(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn values(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> Vec<$crate::PyObjectRef> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(values)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::values(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn items(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> Vec<($crate::PyObjectRef, $crate::PyObjectRef)> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(items)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::items(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn nth_key(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, index: usize) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(nth_key)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::nth_key(&*(strategy as *const _ as *const super::$ty), w_dict, index) }
            }
            #[inline(never)]
            unsafe fn nth_value(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, index: usize) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(nth_value)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::nth_value(&*(strategy as *const _ as *const super::$ty), w_dict, index) }
            }
            #[inline(never)]
            unsafe fn next_slot(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, from: usize) -> isize {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(next_slot)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::next_slot(&*(strategy as *const _ as *const super::$ty), w_dict, from) }
            }
            #[inline(never)]
            unsafe fn prev_slot(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, before: usize) -> isize {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(prev_slot)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::prev_slot(&*(strategy as *const _ as *const super::$ty), w_dict, before) }
            }
            #[inline(never)]
            unsafe fn pop(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, w_key: $crate::PyObjectRef, w_default: Option<$crate::PyObjectRef>) -> Result<$crate::PyObjectRef, $crate::dictmultiobject::DictPopError> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(pop)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::pop(&*(strategy as *const _ as *const super::$ty), w_dict, w_key, w_default) }
            }
            #[inline(never)]
            unsafe fn popitem(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> Option<($crate::PyObjectRef, $crate::PyObjectRef)> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(popitem)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::popitem(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn getiterreversed(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> Vec<($crate::PyObjectRef, $crate::PyObjectRef)> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(getiterreversed)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::getiterreversed(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn copy(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> $crate::PyObjectRef {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(copy)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::copy(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn clear(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> () {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(clear)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::clear(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn switch_to_object_strategy(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef) -> bool {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(switch_to_object_strategy)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::switch_to_object_strategy(&*(strategy as *const _ as *const super::$ty), w_dict) }
            }
            #[inline(never)]
            unsafe fn listview_bytes(strategy: &$crate::dictstrategy::DictStrategy, _w_dict: $crate::PyObjectRef) -> Option<Vec<Vec<u8>>> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(listview_bytes)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::listview_bytes(&*(strategy as *const _ as *const super::$ty), _w_dict) }
            }
            #[inline(never)]
            unsafe fn listview_ascii(strategy: &$crate::dictstrategy::DictStrategy, _w_dict: $crate::PyObjectRef) -> Option<Vec<String>> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(listview_ascii)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::listview_ascii(&*(strategy as *const _ as *const super::$ty), _w_dict) }
            }
            #[inline(never)]
            unsafe fn listview_int(strategy: &$crate::dictstrategy::DictStrategy, _w_dict: $crate::PyObjectRef) -> Option<Vec<i64>> {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(listview_int)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::listview_int(&*(strategy as *const _ as *const super::$ty), _w_dict) }
            }
            #[inline(never)]
            unsafe fn view_as_kwargs(strategy: &$crate::dictstrategy::DictStrategy, _w_dict: $crate::PyObjectRef) -> (*mut $crate::FixedObjectArray, *mut $crate::FixedObjectArray) {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(view_as_kwargs)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::view_as_kwargs(&*(strategy as *const _ as *const super::$ty), _w_dict) }
            }
            /// Word-ABI residual of [`view_as_kwargs`]: one TupleRepr GCREF.
            ///
            /// The native pair is two words; `rtuple.py` `TupleRepr` is one.
            /// `NATIVE_ENTRY_SUFFIX` (`"$native"`) names the native function
            /// so `helper_fnaddr::word_entry` maps a field-loaded pointer here.
            #[inline(never)]
            unsafe extern "C" fn view_as_kwargs_word(strategy: i64, w_dict: i64) -> i64 {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(view_as_kwargs_word)));
                let (item0, item1) = unsafe {
                    view_as_kwargs(
                        &*(strategy as usize as *const $crate::dictstrategy::DictStrategy),
                        w_dict as usize as $crate::PyObjectRef,
                    )
                };
                $crate::lltype::residual_gc_ptr_pair_to_word(item0, item1)
            }
            #[inline(never)]
            unsafe fn walk_gc_refs(strategy: &$crate::dictstrategy::DictStrategy, w_dict: $crate::PyObjectRef, visitor: &mut dyn FnMut(*mut $crate::PyObjectRef)) -> () {
                majit_ir::icf_identity!(concat!(module_path!(), "::", stringify!(walk_gc_refs)));
                unsafe { <super::$ty as $crate::dictmultiobject::DictStrategyMethods>::walk_gc_refs(&*(strategy as *const _ as *const super::$ty), w_dict, visitor) }
            }
            fn visit_functions(visit: &mut dyn FnMut(&'static str, $crate::lltype::FnPtrFieldFunction)) {
                visit(concat!(module_path!(), "::strategy_kind"), $crate::lltype::FnPtrFieldFunction::of1(strategy_kind));
                visit(concat!(module_path!(), "::get_empty_storage"), $crate::lltype::FnPtrFieldFunction::of1(get_empty_storage));
                visit(concat!(module_path!(), "::getitem"), $crate::lltype::FnPtrFieldFunction::of3(getitem));
                visit(concat!(module_path!(), "::getitem_str"), $crate::lltype::FnPtrFieldFunction::of3(getitem_str));
                visit(concat!(module_path!(), "::getitem_str_hashed"), $crate::lltype::FnPtrFieldFunction::of4(getitem_str_hashed));
                visit(concat!(module_path!(), "::setitem"), $crate::lltype::FnPtrFieldFunction::of4(setitem));
                visit(concat!(module_path!(), "::setitem_str"), $crate::lltype::FnPtrFieldFunction::of4(setitem_str));
                visit(concat!(module_path!(), "::setitem_str_hashed"), $crate::lltype::FnPtrFieldFunction::of5(setitem_str_hashed));
                visit(concat!(module_path!(), "::delitem"), $crate::lltype::FnPtrFieldFunction::of3(delitem));
                visit(concat!(module_path!(), "::length"), $crate::lltype::FnPtrFieldFunction::of2(length));
                visit(concat!(module_path!(), "::length_of"), $crate::lltype::FnPtrFieldFunction::of2(length_of));
                visit(concat!(module_path!(), "::setdefault"), $crate::lltype::FnPtrFieldFunction::of4(setdefault));
                visit(concat!(module_path!(), "::w_keys"), $crate::lltype::FnPtrFieldFunction::of2(w_keys));
                visit(concat!(module_path!(), "::values"), $crate::lltype::FnPtrFieldFunction::of2(values));
                visit(concat!(module_path!(), "::items"), $crate::lltype::FnPtrFieldFunction::of2(items));
                visit(concat!(module_path!(), "::nth_key"), $crate::lltype::FnPtrFieldFunction::of3(nth_key));
                visit(concat!(module_path!(), "::nth_value"), $crate::lltype::FnPtrFieldFunction::of3(nth_value));
                visit(concat!(module_path!(), "::next_slot"), $crate::lltype::FnPtrFieldFunction::of3(next_slot));
                visit(concat!(module_path!(), "::prev_slot"), $crate::lltype::FnPtrFieldFunction::of3(prev_slot));
                visit(concat!(module_path!(), "::pop"), $crate::lltype::FnPtrFieldFunction::of4(pop));
                visit(concat!(module_path!(), "::popitem"), $crate::lltype::FnPtrFieldFunction::of2(popitem));
                visit(concat!(module_path!(), "::getiterreversed"), $crate::lltype::FnPtrFieldFunction::of2(getiterreversed));
                visit(concat!(module_path!(), "::copy"), $crate::lltype::FnPtrFieldFunction::of2(copy));
                visit(concat!(module_path!(), "::clear"), $crate::lltype::FnPtrFieldFunction::of2(clear));
                visit(concat!(module_path!(), "::switch_to_object_strategy"), $crate::lltype::FnPtrFieldFunction::of2(switch_to_object_strategy));
                visit(concat!(module_path!(), "::listview_bytes"), $crate::lltype::FnPtrFieldFunction::of2(listview_bytes));
                visit(concat!(module_path!(), "::listview_ascii"), $crate::lltype::FnPtrFieldFunction::of2(listview_ascii));
                visit(concat!(module_path!(), "::listview_int"), $crate::lltype::FnPtrFieldFunction::of2(listview_int));
                visit(concat!(module_path!(), "::view_as_kwargs"), $crate::lltype::FnPtrFieldFunction {
                    addr: view_as_kwargs_word as *const () as usize,
                    word_arguments: true,
                    word_result: true,
                });
                visit(concat!(module_path!(), "::view_as_kwargs", "$native"), $crate::lltype::FnPtrFieldFunction {
                    addr: view_as_kwargs as *const () as usize,
                    word_arguments: true,
                    word_result: true,
                });
                visit(concat!(module_path!(), "::walk_gc_refs"), $crate::lltype::FnPtrFieldFunction::of3(walk_gc_refs));
            }
            #[cfg(not(target_arch = "wasm32"))]
            #[::linkme::distributed_slice($crate::lltype::FNPTR_FIELD_FUNCTIONS)]
            static METHOD_FUNCTIONS: $crate::lltype::FnPtrFieldFunctions =
                $crate::lltype::FnPtrFieldFunctions { functions: visit_functions, constants: visit_constants, instance_repr };
            fn instance_repr() -> $crate::lltype::InstanceReprClass {
                $crate::lltype::InstanceReprClass {
                    struct_path: super::$ty::STRUCT_PATH,
                    vtable: &VTABLE.super_,
                    gc_type_id: &TYPE_ID,
                }
            }
            fn visit_constants(visit: &mut dyn FnMut(&'static str, usize)) {
                visit(concat!(module_path!(), "::VTABLE"), &VTABLE as *const _ as usize);
            }
            #[cfg(target_arch = "wasm32")]
            #[::ctor::ctor(unsafe)]
            fn register_functions() {
                $crate::lltype::register_fnptr_field_functions($crate::lltype::FnPtrFieldFunctions { functions: visit_functions, constants: visit_constants, instance_repr });
            }
            pub static VTABLE: $crate::dictstrategy::DictStrategyVTable = $crate::dictstrategy::DictStrategyVTable {
                super_: $crate::pyobject::new_pytype(stringify!($ty)),
                gc_type_id,
                method_strategy_kind: strategy_kind,
                method_get_empty_storage: get_empty_storage,
                method_getitem: getitem,
                method_getitem_str: getitem_str,
                method_getitem_str_hashed: getitem_str_hashed,
                method_setitem: setitem,
                method_setitem_str: setitem_str,
                method_setitem_str_hashed: setitem_str_hashed,
                method_delitem: delitem,
                method_length: length,
                method_length_of: length_of,
                method_setdefault: setdefault,
                method_w_keys: w_keys,
                method_values: values,
                method_items: items,
                method_nth_key: nth_key,
                method_nth_value: nth_value,
                method_next_slot: next_slot,
                method_prev_slot: prev_slot,
                method_pop: pop,
                method_popitem: popitem,
                method_getiterreversed: getiterreversed,
                method_copy: copy,
                method_clear: clear,
                method_switch_to_object_strategy: switch_to_object_strategy,
                method_listview_bytes: listview_bytes,
                method_listview_ascii: listview_ascii,
                method_listview_int: listview_int,
                method_view_as_kwargs: view_as_kwargs,
                method_walk_gc_refs: walk_gc_refs,
            };
        }
        impl $ty {
            const STRUCT_PATH: &'static str = concat!(module_path!(), "::", stringify!($ty));
        }
        impl $crate::lltype::GcType for $ty {
            fn type_id() -> u32 { $module::TYPE_ID.get() }
            const SIZE: usize = core::mem::size_of::<Self>();
        }
        impl std::ops::Deref for $ty {
            type Target = $crate::dictstrategy::DictStrategy;
            fn deref(&self) -> &Self::Target { &self.base }
        }
    };
}

/// `space.fromcache(StrategyCls)` allocates a real immortal class instance.
#[macro_export]
macro_rules! define_prebuilt_dict_strategy {
    ($cell:ident, $accessor:ident, $ty:ident, $class:ident) => {
        static $cell: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        pub fn $accessor() -> &'static $crate::dictstrategy::DictStrategy {
            let addr = *$cell.get_or_init(|| {
                let instance = $crate::lltype::malloc_typed_immortal($ty {
                    base: $crate::dictstrategy::DictStrategy::new(&$class::VTABLE).into(),
                });
                instance as usize
            });
            unsafe { &*(addr as *const $crate::dictstrategy::DictStrategy) }
        }
        impl $ty {
            /// `space.fromcache(Self)`.
            pub fn cached() -> &'static Self {
                // `InstanceRepr` first-field inheritance preserves the address.
                unsafe { &*($accessor() as *const _ as *const Self) }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::DictStrategyVTable;

    /// `ClassRepr._setup_repr` hints the whole class table `immutable` and
    /// `static_immutable`. The pattern has no `..`, so a new field does not compile
    /// until it is listed here, and then has to be declared.
    #[test]
    fn every_class_table_field_is_declared_immutable() {
        macro_rules! table_fields {
            ($($field:ident),* $(,)?) => {{
                fn _exhaustive(table: DictStrategyVTable) {
                    let DictStrategyVTable { $($field: _),* } = table;
                }
                [$(stringify!($field)),*]
            }};
        }
        let fields = table_fields![
            super_,
            gc_type_id,
            method_strategy_kind,
            method_get_empty_storage,
            method_getitem,
            method_getitem_str,
            method_getitem_str_hashed,
            method_setitem,
            method_setitem_str,
            method_setitem_str_hashed,
            method_delitem,
            method_length,
            method_length_of,
            method_setdefault,
            method_w_keys,
            method_values,
            method_items,
            method_nth_key,
            method_nth_value,
            method_next_slot,
            method_prev_slot,
            method_pop,
            method_popitem,
            method_getiterreversed,
            method_copy,
            method_clear,
            method_switch_to_object_strategy,
            method_listview_bytes,
            method_listview_ascii,
            method_listview_int,
            method_view_as_kwargs,
            method_walk_gc_refs,
        ];
        let declared: Vec<_> = DictStrategyVTable::__MAJIT_IMMUTABLE_FIELDS
            .split(',')
            .collect();
        assert_eq!(declared, fields);
        assert_eq!(
            super::_immutable_fields_DictStrategyVTable,
            DictStrategyVTable::__MAJIT_IMMUTABLE_FIELDS
        );
        // The bounds live in the root table and are declared there.
        for bound in ["subclassrange_min", "subclassrange_max"] {
            assert!(
                crate::pyobject::PyType::__MAJIT_IMMUTABLE_FIELDS
                    .split(',')
                    .any(|field| field == bound),
                "{bound}"
            );
        }
    }

    /// `ClassRepr.getvtable` cast to the root `CLASSTYPE`: the class word is
    /// a `PyType` address, and its null `instantiate` answers that a strategy
    /// has no app-level class.
    #[test]
    fn a_strategy_class_word_reads_as_a_root_class_table() {
        assert_eq!(core::mem::offset_of!(DictStrategyVTable, super_), 0);
        let mut paths = Vec::new();
        crate::lltype::for_each_instance_repr_class(|class| {
            assert!(!class.vtable.name.is_empty());
            assert!(crate::pyobject::get_instantiate(class.vtable).is_null());
            assert!(class.struct_path.ends_with(class.vtable.name));
            paths.push(class.struct_path);
        });
        paths.sort_unstable();
        assert_eq!(
            paths,
            [
                "pyre_object::celldict::ModuleDictStrategy",
                "pyre_object::dictmultiobject::BytesDictStrategy",
                "pyre_object::dictmultiobject::EmptyDictStrategy",
                "pyre_object::dictmultiobject::EmptyKwargsDictStrategy",
                "pyre_object::dictmultiobject::IntDictStrategy",
                "pyre_object::dictmultiobject::ObjectDictStrategy",
                "pyre_object::dictmultiobject::UnicodeDictStrategy",
                "pyre_object::identitydict::IdentityDictStrategy",
                "pyre_object::kwargsdict::KwargsDictStrategy",
            ]
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__dictstrategy.rs"
    ));
}
