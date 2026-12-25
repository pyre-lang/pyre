//! `rclass.OBJECT` and `dictmultiobject.DictStrategy`: the class word belongs
//! to the instance, and a stateful strategy promotes that same instance.

use majit_gc::GcType;

#[repr(C)]
#[majit_macros::jit_immutable_fields("typeptr")]
pub struct Strategy {
    pub typeptr: *const StrategyVTable,
}

impl GcType for Strategy {
    fn type_id() -> u32 {
        u32::MAX
    }
    const SIZE: usize = core::mem::size_of::<Self>();
}

#[repr(C)]
#[majit_macros::jit_immutable_fields("subclassrange_min", "subclassrange_max", "method_value")]
pub struct StrategyVTable {
    pub subclassrange_min: i64,
    pub subclassrange_max: i64,
    pub method_value: unsafe extern "C" fn(*const Strategy) -> i64,
}

#[repr(C)]
pub struct EmptyStrategy {
    pub base: Strategy,
}

impl GcType for EmptyStrategy {
    fn type_id() -> u32 {
        1
    }
    const SIZE: usize = core::mem::size_of::<Self>();
}

#[repr(C)]
pub struct StatefulStrategy {
    pub base: Strategy,
    pub value: i64,
}

impl GcType for StatefulStrategy {
    fn type_id() -> u32 {
        2
    }
    const SIZE: usize = core::mem::size_of::<Self>();
}

pub static EMPTY_VTABLE: StrategyVTable = StrategyVTable {
    subclassrange_min: 1,
    subclassrange_max: 2,
    method_value: empty_value,
};

pub static STATEFUL_VTABLE: StrategyVTable = StrategyVTable {
    subclassrange_min: 2,
    subclassrange_max: 3,
    method_value: stateful_value,
};

/// `MethodsPBCRepr.redispatch_call`: class field, method field, self argument.
///
/// # Safety
/// `strategy` points at a live instance with its class word initialized.
pub unsafe fn dispatch(strategy: *const Strategy) -> i64 {
    unsafe { ((*(*strategy).typeptr).method_value)(strategy) }
}

/// # Safety
/// `strategy` is an `EmptyStrategy` instance.
pub unsafe extern "C" fn empty_value(_strategy: *const Strategy) -> i64 {
    0
}

/// `celldict.ModuleDictStrategy.getdictvalue_no_unwrapping` promotes self.
///
/// # Safety
/// `strategy` is a live `StatefulStrategy` instance.
pub unsafe extern "C" fn stateful_value(strategy: *const Strategy) -> i64 {
    let strategy = majit_ir::jit::promote(strategy as *mut u8);
    unsafe { (*(strategy as *const StatefulStrategy)).value }
}
