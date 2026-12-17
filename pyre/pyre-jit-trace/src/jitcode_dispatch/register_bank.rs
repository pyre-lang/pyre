//! Storage for `pyjitpl.py MIFrame.registers_{i,r,f}`.
//!
//! A frame owns the list; execution and `MetaInterp.replace_box` share its
//! identity, not a captured mutable slice. Slot access returns values so a
//! caller cannot retain an exclusive slot borrow across a descendant call.
//! Construction follows `MIFrame.copy_constants`/frame setup: the full
//! register-and-constant list is seeded before publication. Its size stays
//! fixed during execution; Cell permits shared access to the actual slots.

use majit_ir::OpRef;
use std::cell::Cell;
use std::rc::Rc;

/// Value-only access used while the remaining typed banks are migrated.
pub trait RegisterValues {
    fn len(&self) -> usize;
    fn get_box(&self, index: usize) -> Option<OpRef>;
}

impl RegisterValues for [OpRef] {
    fn len(&self) -> usize {
        <[OpRef]>::len(self)
    }
    fn get_box(&self, index: usize) -> Option<OpRef> {
        self.get(index).copied()
    }
}

impl RegisterValues for Vec<OpRef> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn get_box(&self, index: usize) -> Option<OpRef> {
        self.as_slice().get(index).copied()
    }
}

impl<const N: usize> RegisterValues for [OpRef; N] {
    fn len(&self) -> usize {
        N
    }
    fn get_box(&self, index: usize) -> Option<OpRef> {
        self.as_slice().get(index).copied()
    }
}

#[derive(Clone, Default, Debug)]
pub struct RegisterBank(Option<Rc<[Cell<OpRef>]>>, usize);

#[cfg(test)]
struct RegisterBankArea {
    ptr: *const Cell<OpRef>,
    len: usize,
    owner: majit_metainterp::FrontendResrefOwner,
}

/// Extra-area payload: the box storage plus the MetaInterp that owns
/// `value_slots`. Captured when the area is published; the walker reads
/// this, never TLS (`shadow_stack::register_mutator_extra_area`).
#[cfg(test)]
pub(crate) struct FrontendBoxArea {
    pub storage: *const (),
    pub owner: majit_metainterp::FrontendResrefOwner,
}

#[cfg(test)]
impl FrontendBoxArea {
    pub(crate) fn new<T>(
        storage: *const T,
        owner: majit_metainterp::FrontendResrefOwner,
    ) -> Box<Self> {
        Box::new(Self {
            storage: storage.cast(),
            owner,
        })
    }
}

pub(crate) fn walk_frontend_box(
    op: &mut majit_ir::OpRef,
    owner: majit_metainterp::FrontendResrefOwner,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    op.walk_const_ptr_refs_mut(visitor);
    owner.forward(*op, visitor);
}

/// The translated stack root for MIFrame's register list. Publication owns
/// the same list as execution, not a pointer into a borrowed PyreSym.
#[cfg(test)]
pub(crate) struct RegisterBankRoot {
    // Retire the area before releasing its owner (field drop order).
    _area: Option<majit_gc::shadow_stack::MutatorExtraAreaGuard>,
    _payload: Option<Box<RegisterBankArea>>,
    _owner: RegisterBank,
}

#[cfg(test)]
unsafe fn walk_register_slots(data: *const (), visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    let area = unsafe { &*(data as *const RegisterBankArea) };
    let slots = unsafe { std::slice::from_raw_parts(area.ptr, area.len) };
    for slot in slots.iter() {
        let mut value = slot.get();
        // history.py `ConstPtr.value` is inline on the Box; `RefFrontendOp._resref`
        // is a field of that same Box in `MIFrame.registers_r`.
        walk_frontend_box(&mut value, area.owner, visitor);
        slot.set(value);
    }
}

impl RegisterValues for RegisterBank {
    fn len(&self) -> usize {
        self.len()
    }
    fn get_box(&self, index: usize) -> Option<OpRef> {
        self.get(index)
    }
}

impl RegisterBank {
    pub fn new(values: impl IntoIterator<Item = OpRef>) -> Self {
        let slots: Vec<_> = values.into_iter().map(Cell::new).collect();
        let num_regs = slots.len();
        Self::from_slots(slots, num_regs)
    }

    /// MIFrame.setup/copy_constants: only the prefix contains mutable
    /// registers; the suffix holds the JitCode's constants.
    pub fn with_constants(values: impl IntoIterator<Item = OpRef>, num_regs: usize) -> Self {
        Self::from_slots(values.into_iter().map(Cell::new).collect(), num_regs)
    }

    /// Allocate a bank of `total_len` slots initialized to `OpRef::NONE` in a
    /// single allocation, avoiding an intermediate `Vec<OpRef>` copy.
    pub fn alloc(total_len: usize, num_regs: usize) -> Self {
        assert!(num_regs <= total_len);
        if total_len == 0 {
            Self::default()
        } else {
            let mut uninit = Rc::<[Cell<OpRef>]>::new_uninit_slice(total_len);
            if let Some(slice) = Rc::get_mut(&mut uninit) {
                for slot in slice.iter_mut() {
                    slot.write(Cell::new(OpRef::NONE));
                }
            }
            // SAFETY: every element of the uniquely-owned slice was initialized above.
            let slots = unsafe { uninit.assume_init() };
            Self(Some(slots), num_regs)
        }
    }

    fn from_slots(slots: Vec<Cell<OpRef>>, num_regs: usize) -> Self {
        assert!(num_regs <= slots.len());
        // MIFrame.setup leaves registers_f=None when there are no registers
        // or constants. Do not allocate an empty shared bank for every call.
        if slots.is_empty() {
            Self::default()
        } else {
            Self(Some(Rc::from(slots)), num_regs)
        }
    }

    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |slots| slots.len())
    }

    /// Mutable prefix of `copy_constants` / `MIFrame.setup`. The suffix
    /// `[num_regs, len)` is `ConstClass(constants[i])` and is not a dest.
    pub fn num_regs(&self) -> usize {
        self.1
    }

    #[cfg(test)]
    pub(crate) fn root_with(
        &self,
        owner: majit_metainterp::FrontendResrefOwner,
    ) -> RegisterBankRoot {
        let payload = self.0.as_ref().map(|slots| {
            Box::new(RegisterBankArea {
                ptr: slots.as_ptr(),
                len: slots.len(),
                owner,
            })
        });
        let area = payload.as_ref().map(|payload| unsafe {
            // The Rc allocation is stable and the returned guard retains it.
            // The collector accesses only shared Cell slots, never a frame's
            // exclusive borrow or Rc's reference count. Registry walks run
            // synchronously on the owner or under foreign-mutator STW.
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_register_slots,
                std::ptr::from_ref(payload.as_ref()).cast(),
                "miframe_registers",
            )
        });
        RegisterBankRoot {
            _area: area,
            _payload: payload,
            _owner: self.clone(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `MIFrame.registers_*` is a GC field. Walk ConstPtr intern slots and
    /// `RefFrontendOp._resref` in place.
    pub(crate) fn walk_gc_roots(
        &self,
        owner: majit_metainterp::FrontendResrefOwner,
        visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
    ) {
        let Some(slots) = self.0.as_ref() else {
            return;
        };
        for slot in slots.iter() {
            let mut value = slot.get();
            walk_frontend_box(&mut value, owner, visitor);
            slot.set(value);
        }
    }

    pub fn get(&self, index: usize) -> Option<OpRef> {
        self.0.as_ref()?.get(index).map(Cell::get)
    }

    pub fn set(&self, index: usize, value: OpRef) {
        self.0.as_ref().expect("write to an empty register bank")[index].set(value);
    }

    pub fn to_vec(&self) -> Vec<OpRef> {
        self.0
            .iter()
            .flat_map(|slots| slots.iter().map(Cell::get))
            .collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = OpRef> + '_ {
        self.0.iter().flat_map(|slots| slots.iter().map(Cell::get))
    }

    pub fn replace_active_box(&self, old: OpRef, new: OpRef) {
        // pyjitpl.py MIFrame.replace_active_box_in_frame stops at num_regs,
        // not num_regs_and_consts: replacement must not rewrite constants.
        for slot in self.0.iter().flat_map(|slots| slots.iter()).take(self.1) {
            if slot.get() == old {
                slot.set(new);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_replacement_updates_live_aliases_but_preserves_constants() {
        let _test_gil = crate::TestGilGuard::acquire();
        // MIFrame.setup leaves absent register lists unallocated.
        let empty = RegisterBank::new([]);
        assert!(empty.0.is_none());
        // pyjitpl.py MIFrame.replace_active_box_in_frame: all three banks
        // replace every live alias, stopping before the constant suffix.
        for (old, new) in [
            (
                OpRef::const_ptr(majit_ir::GcRef(0x1000)),
                OpRef::input_arg_ref(0),
            ),
            (OpRef::const_int(7), OpRef::input_arg_int(0)),
            (OpRef::const_float(2.5), OpRef::input_arg_float(0)),
        ] {
            let owner = RegisterBank::with_constants([old, old, old], 2);
            let paused = owner.clone();
            owner.set(1, new);
            paused.replace_active_box(old, new);
            assert_eq!(owner.to_vec(), [new, new, old]);
            drop(owner);
            paused.replace_active_box(new, old);
            assert_eq!(paused.to_vec(), [old, old, old]);
            let constants_only = RegisterBank::with_constants([old], 0);
            constants_only.replace_active_box(old, new);
            assert_eq!(constants_only.to_vec(), [old]);
        }
    }
}
