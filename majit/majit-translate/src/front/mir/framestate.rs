//! Per-block local state and liveness (`rpython/flowspace/framestate.py`).

use std::rc::Rc;

use super::*;

pub(in crate::front::mir) use crate::front::repr_binding::{
    BindingKey, FieldInteriorDictKey, ParamBinding, ScalarAddressKind,
};

/// Field-only `InteriorPtrRepr` on a MIR binding (`rptr.py
/// InteriorPtrRepr.__init__`): the variable is the parent GC pointer
/// (`lowleveltype = parentptrtype`); `place` is the Field path
/// getattr/setattr use (`rtype_getattr` / `rtype_setattr`). `None` for an
/// inlined struct field (`FieldInteriorDictKey::container`): only a further
/// projection reads it.
/// `Rc` is shared among copies, overlays, and merges of one binding.
/// Not interned per key (unlike `RPythonTyper.getrepr`'s `reprs` cache);
/// equality is by `dict_key`.
#[derive(Clone)]
pub(in crate::front::mir) struct FieldInteriorRepr {
    pub(in crate::front::mir) dict_key: FieldInteriorDictKey,
    pub(in crate::front::mir) place: Option<Place>,
}

/// Sparse Repr column: missing = Unseen; otherwise the slot's Repr
/// (`InteriorPtrRepr` / a raw scalar address / a seen non-interior).
type InteriorColumn = Vec<(u32, SlotRepr)>;

/// Sparse tuple-cell provenance column (`SomeTuple.union`): missing = Empty
/// when `reprs_complete`, else Unseen (loop-header seed).
type TupleCellColumn = Vec<(u32, TupleCellProvenance)>;

/// Sparse [`BorrowReferent`] column: missing = `SelfWord` once
/// [`PackedFrameState::borrow_referents_seen`], else Unseen (loop-header
/// seed).
type BorrowReferentColumn = Vec<(u32, BorrowReferent)>;

/// What a local declared `&mut T` of a GC reference borrows. The local's own
/// word aliases the reference, so a call that replaces the reference has to
/// store it back to the borrowed place. The place is part of the frame state
/// and is merged where control flow joins (`FrameState.union`).
#[derive(Clone)]
pub(in crate::front::mir) enum BorrowReferent {
    /// The local's own word is all that is known: a call result.
    SelfWord,
    /// The local's word is a `MutRef` cell. The cell travels with the word.
    Cell,
    /// `r = &mut place`, followed to the borrowed place at that assignment.
    /// `locals` are the values the reassigned locals of `place` held there.
    /// A whole local has none: a store rebinds it.
    Place {
        place: Place,
        locals: Vec<CapturedLocal>,
    },
    /// Predecessors borrow different places. A read of the word is still
    /// right; a store has no one place to go to.
    Conflict,
}

/// A local of a borrowed place as it was at the borrow.
#[derive(Clone)]
pub(in crate::front::mir) struct CapturedLocal {
    pub(in crate::front::mir) local: usize,
    pub(in crate::front::mir) value: LocalValue,
    /// What `value` borrows. The local may borrow something else by the time
    /// the place is resolved.
    pub(in crate::front::mir) referent: Option<BorrowReferent>,
}

impl CapturedLocal {
    /// The same local, holding the same value borrowed from the same place.
    fn same(&self, other: &Self) -> bool {
        self.local == other.local
            && self.value.same_words(&other.value)
            && same_referent(self.referent.as_ref(), other.referent.as_ref())
    }
}

/// Both unset, or both the same referent.
pub(in crate::front::mir) fn same_referent(
    left: Option<&BorrowReferent>,
    right: Option<&BorrowReferent>,
) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.same(right),
        (None, None) => true,
        _ => false,
    }
}

impl BorrowReferent {
    /// The same place, resolved with the same Variables.
    pub(in crate::front::mir) fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::SelfWord, Self::SelfWord)
            | (Self::Cell, Self::Cell)
            | (Self::Conflict, Self::Conflict) => true,
            (
                Self::Place { place, locals },
                Self::Place {
                    place: other_place,
                    locals: other_locals,
                },
            ) => same_captured_place(place, locals, other_place, other_locals),
            _ => false,
        }
    }

    /// `Err` when one side holds a cell and the other a reference word: the
    /// merged slot would hold two different kinds of word.
    fn union(self, other: Self) -> Result<Self, ()> {
        if self.same(&other) {
            return Ok(self);
        }
        match (self, other) {
            (Self::Cell, _) | (_, Self::Cell) => Err(()),
            _ => Ok(Self::Conflict),
        }
    }
}

/// A loop-header slot whose borrow a back edge disagreed with. It is seeded
/// [`BorrowReferent::Conflict`] when the body is lowered again
/// (`flowcontext.py` `FlowContext.mergeblock` records the generalized block).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(in crate::front::mir) struct WidenedHeaderSlot {
    pub(in crate::front::mir) header: usize,
    pub(in crate::front::mir) slot: usize,
}

/// Why [`PackedFrameState::merge_borrow_referents_from`] refused a lowered
/// header: a cell against a reference word, or a place the body did not see.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::front::mir) enum HeaderBorrowMismatch {
    CellAndWord(usize),
    Changed(usize),
}

/// The same place, whose reassigned locals held the same values.
pub(in crate::front::mir) fn same_captured_place(
    place: &Place,
    locals: &[CapturedLocal],
    other_place: &Place,
    other_locals: &[CapturedLocal],
) -> bool {
    places_alias(place, other_place)
        && locals.len() == other_locals.len()
        && locals.iter().zip(other_locals).all(|(a, b)| a.same(b))
}

/// Packed Repr of one bound slot (`InteriorPtrRepr` on the Variable,
/// or a `cast_ptr_to_adr` / exposed-interior address riding the same
/// binding).
#[derive(Clone)]
pub(in crate::front::mir) enum SlotRepr {
    NonInterior,
    /// `s_ImpossibleValue` on this slot (`SomeImpossibleValue`).
    Impossible,
    Interior(Rc<FieldInteriorRepr>),
    ScalarAddress(ScalarAddressKind),
}

/// Join of two field-interior representations (`FrameState.union` of
/// the Variables' annotations; `convert_from_to` of unequal Reprs is
/// `NotImplemented`).
#[derive(Clone)]
pub(in crate::front::mir) enum InteriorMerge {
    /// No predecessor has contributed this slot yet (`PackedLocalRow`
    /// / a loop-header seed).
    Unseen,
    /// `s_ImpossibleValue`: a predecessor contributed bottom.
    Impossible,
    /// A predecessor contributed a non-interior binding.
    NonInterior,
    /// A predecessor contributed this field-only interior.
    Interior(Rc<FieldInteriorRepr>),
    /// A predecessor contributed a raw or exposed-interior scalar
    /// address (`cast_ptr_to_adr` / `InteriorPtrRepr`).
    ScalarAddress(ScalarAddressKind),
}

/// `pairtype(InteriorPtrRepr, InteriorPtrRepr).convert_from_to`: equal
/// Reprs keep the interior; interior vs non-interior or unequal Reprs
/// fail. Address vs non-address, and raw vs exposed-interior, are the
/// same refusal. First edge (`Unseen`) takes the incoming annotation.
pub(in crate::front::mir) fn merge_field_interior(
    acc: InteriorMerge,
    incoming: InteriorMerge,
) -> Result<InteriorMerge, ()> {
    match (acc, incoming) {
        (InteriorMerge::Unseen, other) | (other, InteriorMerge::Unseen) => Ok(other),
        (InteriorMerge::Impossible, other) | (other, InteriorMerge::Impossible) => Ok(other),
        (InteriorMerge::NonInterior, InteriorMerge::NonInterior) => Ok(InteriorMerge::NonInterior),
        (InteriorMerge::Interior(a), InteriorMerge::Interior(b)) if a.dict_key == b.dict_key => {
            Ok(InteriorMerge::Interior(a))
        }
        (InteriorMerge::ScalarAddress(a), InteriorMerge::ScalarAddress(b)) if a == b => {
            Ok(InteriorMerge::ScalarAddress(a))
        }
        _ => Err(()),
    }
}

/// `unionof(s_ImpossibleValue, s)` is `s`, but a `One` word in its place
/// would not union with an interior or scalar-address repr. A graph that
/// took such a union has to be re-lowered when the pending callee finishes
/// as `One` (that join is reflowed, `reflowfromposition`).
pub(in crate::front::mir) fn interior_union_absorbs_impossible(
    a: &InteriorMerge,
    b: &InteriorMerge,
) -> bool {
    fn is_absorbable(m: &InteriorMerge) -> bool {
        !matches!(
            m,
            InteriorMerge::Impossible | InteriorMerge::Unseen | InteriorMerge::NonInterior
        )
    }
    match (a, b) {
        (InteriorMerge::Impossible, other) | (other, InteriorMerge::Impossible) => {
            is_absorbable(other)
        }
        _ => false,
    }
}

fn merge_field_interior_noting(
    acc: InteriorMerge,
    incoming: InteriorMerge,
    absorbed: &std::cell::Cell<bool>,
) -> Result<InteriorMerge, ()> {
    if interior_union_absorbs_impossible(&acc, &incoming) {
        absorbed.set(true);
    }
    merge_field_interior(acc, incoming)
}

pub(in crate::front::mir) fn local_interior_merge(slot: Option<&LocalValue>) -> InteriorMerge {
    match slot {
        Some(LocalValue::FieldInterior(_, repr)) => InteriorMerge::Interior(repr.clone()),
        Some(LocalValue::ScalarAddress(_, kind)) => InteriorMerge::ScalarAddress(*kind),
        Some(LocalValue::Impossible(_)) => InteriorMerge::Impossible,
        Some(_) => InteriorMerge::NonInterior,
        None => InteriorMerge::Unseen,
    }
}

pub(in crate::front::mir) fn overlay_interiors(
    row: &mut [Option<LocalValue>],
    interiors: &InteriorColumn,
) {
    for (i, repr) in interiors {
        let idx = *i as usize;
        let Some(LocalValue::One(word)) = row.get(idx).cloned().flatten() else {
            continue;
        };
        match repr {
            SlotRepr::Interior(repr) => {
                row[idx] = Some(LocalValue::FieldInterior(word, repr.clone()));
            }
            SlotRepr::ScalarAddress(kind) => {
                row[idx] = Some(LocalValue::ScalarAddress(word, *kind));
            }
            SlotRepr::Impossible => {
                row[idx] = Some(LocalValue::Impossible(word));
            }
            SlotRepr::NonInterior => {}
        }
    }
}

fn snapshot_interiors(
    local_var: &[Option<LocalValue>],
    entries: &[Option<crate::flowspace::model::Variable>],
) -> InteriorColumn {
    local_var
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            if entries.get(i).cloned().flatten().is_none() {
                return None;
            }
            match slot {
                Some(LocalValue::FieldInterior(_, repr)) => {
                    Some((i as u32, SlotRepr::Interior(repr.clone())))
                }
                Some(LocalValue::ScalarAddress(_, kind)) => {
                    Some((i as u32, SlotRepr::ScalarAddress(*kind)))
                }
                Some(LocalValue::Impossible(_)) => Some((i as u32, SlotRepr::Impossible)),
                _ => None,
            }
        })
        .collect()
}

fn snapshot_tuple_cells(
    tuple_fields: &[Option<TupleCellProvenance>],
    entries: &[Option<crate::flowspace::model::Variable>],
) -> TupleCellColumn {
    tuple_fields
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            if entries.get(i).cloned().flatten().is_none() {
                return None;
            }
            slot.as_ref()
                .filter(|prov| !prov.is_empty())
                .map(|prov| (i as u32, prov.clone()))
        })
        .collect()
}

fn snapshot_borrow_referents(
    referents: &[Option<BorrowReferent>],
    entries: &[(u32, crate::flowspace::model::Variable)],
) -> BorrowReferentColumn {
    entries
        .iter()
        .filter_map(|(slot, _)| match referents.get(*slot as usize)?.as_ref()? {
            BorrowReferent::SelfWord => None,
            referent => Some((*slot, referent.clone())),
        })
        .collect()
}

fn interiors_insert(interiors: &mut InteriorColumn, slot: u32, repr: SlotRepr) {
    match interiors.binary_search_by_key(&slot, |(i, _)| *i) {
        Ok(at) => interiors[at].1 = repr,
        Err(at) => interiors.insert(at, (slot, repr)),
    }
}

fn interiors_remove(interiors: &mut InteriorColumn, slot: u32) {
    if let Ok(at) = interiors.binary_search_by_key(&slot, |(i, _)| *i) {
        interiors.remove(at);
    }
}

fn slot_merge_from(
    interiors: &InteriorColumn,
    slot: usize,
    absence: InteriorMerge,
) -> InteriorMerge {
    match interiors.binary_search_by_key(&(slot as u32), |(i, _)| *i) {
        Ok(at) => match &interiors[at].1 {
            SlotRepr::Interior(repr) => InteriorMerge::Interior(repr.clone()),
            SlotRepr::ScalarAddress(kind) => InteriorMerge::ScalarAddress(*kind),
            SlotRepr::Impossible => InteriorMerge::Impossible,
            SlotRepr::NonInterior => InteriorMerge::NonInterior,
        },
        Err(_) => absence,
    }
}

/// One block's slot-indexed `Option<Variable>` row, stored by bound slot.
///
/// Same reasoning as [`PackedFrameState`]: the row is sized by the body's
/// local count but holds a live-in handful, and one row per block makes
/// the table `blocks * locals`. Field-only `InteriorPtrRepr` rides the
/// same sparse row (`FrameState` carries the Variable; the Repr is that
/// Variable's annotation) so save / restore / merge stay one lifecycle.
#[derive(Clone, Default)]
pub(in crate::front::mir) struct PackedLocalRow {
    pub(in crate::front::mir) len: usize,
    pub(in crate::front::mir) bound: Vec<(u32, crate::flowspace::model::Variable)>,
    /// Sparse Repr column. Missing = [`InteriorMerge::Unseen`];
    /// otherwise [`SlotRepr`].
    pub(in crate::front::mir) interiors: InteriorColumn,
}

impl PackedLocalRow {
    /// Snapshot link words and the Repr annotation of each bound slot
    /// (`STORE_FAST` of a non-interior is seen-None).
    pub(in crate::front::mir) fn pack_bindings(row: &[Option<LocalValue>]) -> Self {
        let mut bound = Vec::with_capacity(row.iter().filter(|s| s.is_some()).count());
        let mut interiors = Vec::new();
        for (i, slot) in row.iter().enumerate() {
            let Some(value) = slot else {
                continue;
            };
            bound.push((i as u32, value.link_word()));
            match value {
                LocalValue::FieldInterior(_, repr) => {
                    interiors.push((i as u32, SlotRepr::Interior(repr.clone())));
                }
                LocalValue::ScalarAddress(_, kind) => {
                    interiors.push((i as u32, SlotRepr::ScalarAddress(*kind)));
                }
                LocalValue::Impossible(_) => {
                    interiors.push((i as u32, SlotRepr::Impossible));
                }
                _ => interiors.push((i as u32, SlotRepr::NonInterior)),
            }
        }
        Self {
            len: row.len(),
            bound,
            interiors,
        }
    }

    pub(in crate::front::mir) fn unpack(&self) -> Vec<Option<crate::flowspace::model::Variable>> {
        let mut row = vec![None; self.len];
        for (i, v) in &self.bound {
            row[*i as usize] = Some(v.clone());
        }
        row
    }

    pub(in crate::front::mir) fn set(
        &mut self,
        slot: usize,
        var: crate::flowspace::model::Variable,
    ) {
        match self.bound.binary_search_by_key(&(slot as u32), |(i, _)| *i) {
            Ok(at) => self.bound[at].1 = var,
            Err(at) => self.bound.insert(at, (slot as u32, var)),
        }
    }

    pub(in crate::front::mir) fn unset(&mut self, slot: usize) {
        if let Ok(at) = self.bound.binary_search_by_key(&(slot as u32), |(i, _)| *i) {
            self.bound.remove(at);
        }
        interiors_remove(&mut self.interiors, slot as u32);
    }

    pub(in crate::front::mir) fn slot_merge(&self, slot: usize) -> InteriorMerge {
        slot_merge_from(&self.interiors, slot, InteriorMerge::Unseen)
    }

    pub(in crate::front::mir) fn merge_interior(
        &mut self,
        slot: usize,
        incoming: InteriorMerge,
        absorbed: &std::cell::Cell<bool>,
    ) -> Result<(), ()> {
        let merged = merge_field_interior_noting(self.slot_merge(slot), incoming, absorbed)?;
        interiors_remove(&mut self.interiors, slot as u32);
        match merged {
            InteriorMerge::Unseen => {}
            InteriorMerge::Impossible => {
                interiors_insert(&mut self.interiors, slot as u32, SlotRepr::Impossible);
            }
            InteriorMerge::NonInterior => {
                interiors_insert(&mut self.interiors, slot as u32, SlotRepr::NonInterior);
            }
            InteriorMerge::Interior(repr) => {
                interiors_insert(&mut self.interiors, slot as u32, SlotRepr::Interior(repr));
            }
            InteriorMerge::ScalarAddress(kind) => {
                interiors_insert(
                    &mut self.interiors,
                    slot as u32,
                    SlotRepr::ScalarAddress(kind),
                );
            }
        }
        Ok(())
    }
}

/// One flowspace word, or the two words of a pair slice, held in the MIR
/// local itself. A slice iterator adds the index cursor beside the pair.
/// A field-only interior is the parent GC pointer plus its Repr
/// (`InteriorPtrRepr`; `STORE_FAST` of [`LocalValue::One`] replaces it).
/// A raw or exposed-interior scalar address is the address word
/// (`cast_ptr_to_adr` / `InteriorPtrRepr`); `STORE_FAST` of
/// [`LocalValue::One`] replaces it the same way.
#[derive(Clone)]
pub(in crate::front::mir) enum LocalValue {
    One(crate::flowspace::model::Variable),
    /// `s_ImpossibleValue`: a Call dest whose callee has not reached a
    /// return yet. The word exists so a provisional graph can lower;
    /// joins treat it as the identity of union.
    Impossible(crate::flowspace::model::Variable),
    /// Parent GC pointer with field-only `InteriorPtrRepr` offsets.
    /// `Rc` is shared among copies, overlays, and merges of one binding.
    /// Not interned per key (unlike `RPythonTyper.getrepr`'s `reprs` cache);
    /// equality is by `dict_key`.
    FieldInterior(crate::flowspace::model::Variable, Rc<FieldInteriorRepr>),
    /// Address of a primitive. The word is the address. Kind is the one
    /// stamped on the Call dest. An explicit `*p` loads the pointee
    /// (`InteriorPtrRepr.rtype_getattr`: `LoadThroughPtr` /
    /// `rewrite_op_raw_load`). A raw address still loads at a whole-local
    /// escape; an exposed interior passes the pointer word
    /// (`RETURN_VALUE` of the existing flow value).
    ScalarAddress(crate::flowspace::model::Variable, ScalarAddressKind),
    Pair(
        crate::flowspace::model::Variable,
        crate::flowspace::model::Variable,
        Option<crate::flowspace::model::Variable>,
        /// Repeat GC-array view start (`ListIteratorRepr`). `None` is 0
        /// (`RangeTo` / `RangeFull`).
        Option<crate::flowspace::model::Variable>,
    ),
    SliceIter {
        items: crate::flowspace::model::Variable,
        index: crate::flowspace::model::Variable,
    },
    /// The address word of a slice `get` / `first` / `last` option. The item
    /// kind is the MIR type of the local, read at the use.
    ItemAddr(crate::flowspace::model::Variable),
}

impl LocalValue {
    /// The single word of a [`LocalValue::One`]. A pair or a slice iterator
    /// is not one word.
    pub(in crate::front::mir) fn one(
        &self,
    ) -> Result<crate::flowspace::model::Variable, LowerError> {
        match self {
            LocalValue::One(var)
            | LocalValue::Impossible(var)
            | LocalValue::FieldInterior(var, _)
            | LocalValue::ScalarAddress(var, _)
            | LocalValue::ItemAddr(var) => Ok(var.clone()),
            // The cursor, never the item pointer.
            LocalValue::SliceIter { index, .. } => Ok(index.clone()),
            LocalValue::Pair(_, _, _, _) => Err(LowerError::Unsupported(
                "pair-slice local read as one word".to_string(),
            )),
        }
    }

    /// Both words of a pair slice. A slice iterator's words are its index
    /// cursor and its item pointer, the two words the shadow slot carries.
    pub(in crate::front::mir) fn pair(
        &self,
    ) -> Result<
        (
            crate::flowspace::model::Variable,
            crate::flowspace::model::Variable,
        ),
        LowerError,
    > {
        match self {
            LocalValue::Pair(ptr, len, _, _) => Ok((ptr.clone(), len.clone())),
            LocalValue::SliceIter { index, items, .. } => Ok((index.clone(), items.clone())),
            LocalValue::One(_)
            | LocalValue::Impossible(_)
            | LocalValue::FieldInterior(_, _)
            | LocalValue::ScalarAddress(_, _)
            | LocalValue::ItemAddr(_) => Err(LowerError::Unsupported(
                "one-word local read as a pair slice".to_string(),
            )),
        }
    }

    /// The word a block inputarg or link arg carries for this slot. The
    /// length of a pair, and the item pointer of a slice iterator, travel
    /// in the shadow slot.
    pub(in crate::front::mir) fn link_word(&self) -> crate::flowspace::model::Variable {
        match self {
            LocalValue::One(var)
            | LocalValue::Impossible(var)
            | LocalValue::FieldInterior(var, _)
            | LocalValue::ScalarAddress(var, _)
            | LocalValue::Pair(var, _, _, _)
            | LocalValue::ItemAddr(var) => var.clone(),
            LocalValue::SliceIter { index, .. } => index.clone(),
        }
    }

    /// Every word this slot holds. A bounds fork forwards each one.
    pub(in crate::front::mir) fn words(&self) -> Vec<crate::flowspace::model::Variable> {
        match self {
            LocalValue::One(var)
            | LocalValue::Impossible(var)
            | LocalValue::FieldInterior(var, _)
            | LocalValue::ScalarAddress(var, _)
            | LocalValue::ItemAddr(var) => {
                vec![var.clone()]
            }
            LocalValue::Pair(ptr, len, owner, start) => {
                let mut words = vec![ptr.clone(), len.clone()];
                if let Some(owner) = owner {
                    words.push(owner.clone());
                }
                if let Some(start) = start {
                    words.push(start.clone());
                }
                words
            }
            LocalValue::SliceIter { items, index } => vec![items.clone(), index.clone()],
        }
    }

    /// The same Repr over the same Variables.
    pub(in crate::front::mir) fn same_words(&self, other: &Self) -> bool {
        let same_repr = match (self, other) {
            // Two fields of one owner are the same word.
            (Self::FieldInterior(_, a), Self::FieldInterior(_, b)) => a.dict_key == b.dict_key,
            (Self::ScalarAddress(_, a), Self::ScalarAddress(_, b)) => a == b,
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        };
        same_repr
            && self
                .words()
                .iter()
                .map(crate::flowspace::model::Variable::id)
                .eq(other
                    .words()
                    .iter()
                    .map(crate::flowspace::model::Variable::id))
    }

    /// Replace words that `map` copied onto the in-bounds block.
    pub(in crate::front::mir) fn remap_words(
        &mut self,
        map: &std::collections::HashMap<u64, crate::flowspace::model::Variable>,
    ) {
        let map_word = |var: &mut crate::flowspace::model::Variable| {
            if let Some(copy) = map.get(&var.id()) {
                *var = copy.clone();
            }
        };
        match self {
            LocalValue::One(var)
            | LocalValue::Impossible(var)
            | LocalValue::FieldInterior(var, _)
            | LocalValue::ScalarAddress(var, _)
            | LocalValue::ItemAddr(var) => map_word(var),
            LocalValue::Pair(ptr, len, owner, start) => {
                map_word(ptr);
                map_word(len);
                if let Some(owner) = owner {
                    map_word(owner);
                }
                if let Some(start) = start {
                    map_word(start);
                }
            }
            LocalValue::SliceIter { items, index } => {
                map_word(items);
                map_word(index);
            }
        }
    }

    pub(in crate::front::mir) fn field_interior(&self) -> Option<&FieldInteriorRepr> {
        match self {
            LocalValue::FieldInterior(_, repr) => Some(repr.as_ref()),
            _ => None,
        }
    }

    pub(in crate::front::mir) fn is_scalar_address(&self) -> bool {
        matches!(self, LocalValue::ScalarAddress(_, _))
    }

    pub(in crate::front::mir) fn scalar_address_kind(&self) -> Option<ScalarAddressKind> {
        match self {
            LocalValue::ScalarAddress(_, kind) => Some(*kind),
            _ => None,
        }
    }
}

pub(in crate::front::mir) fn link_words_of(
    row: &[Option<LocalValue>],
) -> Vec<Option<crate::flowspace::model::Variable>> {
    row.iter()
        .map(|slot| slot.as_ref().map(LocalValue::link_word))
        .collect()
}

/// A [`FrameState`] held in a per-block table with its two slot-indexed
/// rows compressed to the slots that are actually bound.
///
/// `entries` / `locals_w` are sized by the body's local count and read
/// positionally, so a table holding one per block costs
/// `blocks * locals` cells.  On a large body that product dominates the
/// whole front end — `transform_graph_to_jitcode` has 15 335 MIR blocks
/// and 14 215 locals, yet averages ~33 bound slots per block, so the
/// dense rows are 0.2% occupied.  Packing keeps the same values and the
/// same row lengths; a row is rebuilt dense at each use, one at a time.
#[derive(Clone)]
pub(in crate::front::mir) struct PackedFrameState {
    /// The other `FrameState` fields, verbatim; its `entries` /
    /// `locals_w` are left empty and carried in the two sparse rows.
    pub(in crate::front::mir) rest: FrameState,
    pub(in crate::front::mir) entries_len: usize,
    pub(in crate::front::mir) entries: Vec<(u32, crate::flowspace::model::Variable)>,
    pub(in crate::front::mir) locals_w_len: usize,
    pub(in crate::front::mir) locals_w: Vec<(u32, crate::flowspace::model::Hlvalue)>,
    /// Field-only Repr annotation of each bound slot, packed with the
    /// Variables (`InteriorPtrRepr` on the Variable). Missing is
    /// [`InteriorMerge::NonInterior`] when [`Self::reprs_complete`],
    /// else [`InteriorMerge::Unseen`] (loop-header seed).
    pub(in crate::front::mir) interiors: InteriorColumn,
    /// Flow-carried `MutRef` cell provenance per bound tuple or
    /// tuple-borrow slot (`rpython/annotator/binaryop.py` `SomeTuple.union`).
    pub(in crate::front::mir) tuple_cells: TupleCellColumn,
    /// Flow-carried place each bound `&mut` GC local borrows.
    pub(in crate::front::mir) borrow_referents: BorrowReferentColumn,
    /// False for a loop-header seed no predecessor has merged into.
    pub(in crate::front::mir) borrow_referents_seen: bool,
    pub(in crate::front::mir) reprs_complete: bool,
}

/// True when every bound `locals_w` cell is `Variable` at the same slot
/// with the same id as `entries`. Unpack then leaves `locals_w` empty and
/// `FrameState::locals_w_view` rebuilds it from `entries`.
fn locals_w_matches_entries(
    entries: &[(u32, crate::flowspace::model::Variable)],
    locals_w: &[Option<crate::flowspace::model::Hlvalue>],
) -> bool {
    let mut packed = locals_w
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_ref().map(|v| (i as u32, v)));
    entries.iter().all(|(ei, ev)| {
        matches!(
            packed.next(),
            Some((li, lh))
                if *ei == li
                    && matches!(
                        lh,
                        crate::flowspace::model::Hlvalue::Variable(v) if v.id() == ev.id()
                    )
        )
    }) && packed.next().is_none()
}

impl PackedFrameState {
    fn pack_parts(
        mut fs: FrameState,
        interiors: InteriorColumn,
        tuple_cells: TupleCellColumn,
        reprs_complete: bool,
    ) -> Self {
        let entries_len = fs.entries.len();
        let locals_w_unpacked_len = fs.locals_w.len();
        let mut entries = Vec::with_capacity(fs.entries.iter().filter(|s| s.is_some()).count());
        for (i, v) in std::mem::take(&mut fs.entries).into_iter().enumerate() {
            if let Some(v) = v {
                entries.push((i as u32, v));
            }
        }
        let matches = locals_w_matches_entries(&entries, &fs.locals_w);
        let (locals_w, locals_w_len) = if matches {
            let _ = std::mem::take(&mut fs.locals_w);
            (Vec::new(), 0)
        } else {
            let mut packed = Vec::with_capacity(fs.locals_w.iter().filter(|s| s.is_some()).count());
            for (i, v) in std::mem::take(&mut fs.locals_w).into_iter().enumerate() {
                if let Some(v) = v {
                    packed.push((i as u32, v));
                }
            }
            (packed, locals_w_unpacked_len)
        };
        Self {
            rest: fs,
            entries_len,
            entries,
            locals_w_len,
            locals_w,
            interiors,
            tuple_cells,
            borrow_referents: Vec::new(),
            borrow_referents_seen: reprs_complete,
            reprs_complete,
        }
    }

    pub(in crate::front::mir) fn pack(fs: FrameState) -> Self {
        Self::pack_parts(fs, Vec::new(), Vec::new(), true)
    }

    /// Exit snapshot including flow-carried tuple cell provenance per slot.
    pub(in crate::front::mir) fn pack_exit_with_tuple_cells(
        fs: FrameState,
        local_var: &[Option<LocalValue>],
        tuple_fields: &[Option<TupleCellProvenance>],
    ) -> Self {
        let interiors = snapshot_interiors(local_var, &fs.entries);
        let tuple_cells = snapshot_tuple_cells(tuple_fields, &fs.entries);
        Self::pack_parts(fs, interiors, tuple_cells, true)
    }

    /// Add the place each still-defined `&mut` GC local borrows.
    pub(in crate::front::mir) fn with_borrow_referents(
        mut self,
        referents: &[Option<BorrowReferent>],
    ) -> Self {
        self.borrow_referents = snapshot_borrow_referents(referents, &self.entries);
        self
    }

    /// Loop-header seed: live-in Variables, Reprs still unseen.
    pub(in crate::front::mir) fn pack_seed(fs: FrameState) -> Self {
        Self::pack_parts(fs, Vec::new(), Vec::new(), false)
    }

    pub(in crate::front::mir) fn unpack(&self) -> FrameState {
        let mut fs = self.rest.clone();
        fs.entries = vec![None; self.entries_len];
        for (i, v) in &self.entries {
            fs.entries[*i as usize] = Some(v.clone());
        }
        fs.locals_w = vec![None; self.locals_w_len];
        for (i, v) in &self.locals_w {
            fs.locals_w[*i as usize] = Some(v.clone());
        }
        fs
    }

    #[inline]
    fn uses_locals_w(&self) -> bool {
        self.locals_w_len == self.entries_len
    }

    /// Invoke `f(slot, var)` for every bound local `Variable` in ascending slot order
    /// without unpacking dense `entries` / `locals_w` vectors.
    pub(in crate::front::mir) fn for_each_local_var(
        &self,
        mut f: impl FnMut(usize, &crate::flowspace::model::Variable),
    ) {
        if self.uses_locals_w() {
            for (slot, h) in &self.locals_w {
                if let crate::flowspace::model::Hlvalue::Variable(v) = h {
                    f(*slot as usize, v);
                }
            }
        } else {
            for (slot, v) in &self.entries {
                f(*slot as usize, v);
            }
        }
    }

    /// Sparse equivalent of [`FrameState::getvariables`], avoiding dense unpack.
    pub(in crate::front::mir) fn getvariables(&self) -> Vec<crate::flowspace::model::Variable> {
        use crate::flowspace::model::Hlvalue;
        let mut out = Vec::with_capacity(if self.uses_locals_w() {
            self.locals_w.len()
        } else {
            self.entries.len()
        });
        self.for_each_local_var(|_, v| out.push(v.clone()));
        for h in crate::flowspace::framestate::recursively_flatten(&self.rest.stack) {
            if let Hlvalue::Variable(v) = h {
                out.push(v);
            }
        }
        for h in crate::model::exc_args(&self.rest.last_exception).iter() {
            if let Hlvalue::Variable(v) = h {
                out.push(v.clone());
            }
        }
        out
    }

    /// Sparse equivalent of [`FrameState::try_getoutputargs`], avoiding dense unpack.
    pub(in crate::front::mir) fn try_getoutputargs(
        &self,
        target: &PackedFrameState,
    ) -> Option<Vec<crate::model::LinkArg>> {
        use crate::flowspace::model::Hlvalue;
        use crate::model::{LinkArg, exc_args, hlvalue_to_linkarg};

        let mut result: Vec<LinkArg> = Vec::with_capacity(if target.uses_locals_w() {
            target.locals_w.len()
        } else {
            target.entries.len()
        });
        let self_uses_w = self.uses_locals_w();
        let mut self_pos = 0usize;
        let mut missing = false;
        target.for_each_local_var(|slot, _| {
            if missing {
                return;
            }
            let slot_u32 = slot as u32;
            if self_uses_w {
                while self_pos < self.locals_w.len() && self.locals_w[self_pos].0 < slot_u32 {
                    self_pos += 1;
                }
                if let Some((s, w_self)) = self.locals_w.get(self_pos)
                    && *s == slot_u32
                {
                    result.push(hlvalue_to_linkarg(w_self));
                } else {
                    missing = true;
                }
            } else {
                while self_pos < self.entries.len() && self.entries[self_pos].0 < slot_u32 {
                    self_pos += 1;
                }
                if let Some((s, v_self)) = self.entries.get(self_pos)
                    && *s == slot_u32
                {
                    result.push(LinkArg::Value(v_self.clone()));
                } else {
                    missing = true;
                }
            }
        });
        if missing {
            return None;
        }
        let target_flat_stack =
            crate::flowspace::framestate::recursively_flatten(&target.rest.stack);
        let self_flat_stack = crate::flowspace::framestate::recursively_flatten(&self.rest.stack);
        for (i, w_target) in target_flat_stack.iter().enumerate() {
            if matches!(w_target, Hlvalue::Variable(_)) {
                let w_self = self_flat_stack.get(i)?;
                result.push(hlvalue_to_linkarg(w_self));
            }
        }
        let target_exc = exc_args(&target.rest.last_exception);
        let self_exc = exc_args(&self.rest.last_exception);
        for (w_target, w_self) in target_exc.iter().zip(self_exc.iter()) {
            if matches!(w_target, Hlvalue::Variable(_)) {
                result.push(hlvalue_to_linkarg(w_self));
            }
        }
        Some(result)
    }

    pub(in crate::front::mir) fn slot_merge(&self, slot: usize) -> InteriorMerge {
        let absence = if self.reprs_complete {
            InteriorMerge::NonInterior
        } else {
            InteriorMerge::Unseen
        };
        slot_merge_from(&self.interiors, slot, absence)
    }

    pub(in crate::front::mir) fn tuple_cell_merge(
        &self,
        slot: usize,
    ) -> Option<TupleCellProvenance> {
        match self
            .tuple_cells
            .binary_search_by_key(&(slot as u32), |(i, _)| *i)
        {
            Ok(at) => Some(self.tuple_cells[at].1.clone()),
            Err(_) => self.reprs_complete.then(TupleCellProvenance::empty),
        }
    }

    /// What `slot` borrows. `None` is an unseen loop-header slot.
    pub(in crate::front::mir) fn borrow_referent_merge(
        &self,
        slot: usize,
    ) -> Option<BorrowReferent> {
        match self
            .borrow_referents
            .binary_search_by_key(&(slot as u32), |(i, _)| *i)
        {
            Ok(at) => Some(self.borrow_referents[at].1.clone()),
            Err(_) => self
                .borrow_referents_seen
                .then_some(BorrowReferent::SelfWord),
        }
    }

    /// Copy the Repr column onto a `FrameState.copy` of this snapshot.
    pub(in crate::front::mir) fn with_copied_reprs(&self, copied: FrameState) -> Self {
        let mut packed = Self::pack_parts(
            copied,
            self.interiors.clone(),
            self.tuple_cells.clone(),
            true,
        );
        packed.borrow_referents = self.borrow_referents.clone();
        packed.reprs_complete = true;
        packed
    }

    /// Union Repr annotations (`FrameState.union` of the Variables'
    /// concretetypes). `Err(slot)` is `convert_from_to` `NotImplemented`.
    pub(in crate::front::mir) fn union_reprs_for_entries(
        &self,
        other: &Self,
        merged_entries: &[Option<crate::flowspace::model::Variable>],
        absorbed: &std::cell::Cell<bool>,
    ) -> Result<InteriorColumn, usize> {
        let mut out = Vec::new();
        for (slot, entry) in merged_entries.iter().enumerate() {
            if entry.is_none() {
                continue;
            }
            match merge_field_interior_noting(
                self.slot_merge(slot),
                other.slot_merge(slot),
                absorbed,
            ) {
                Ok(InteriorMerge::Unseen) => {}
                Ok(InteriorMerge::NonInterior) => {}
                Ok(InteriorMerge::Impossible) => out.push((slot as u32, SlotRepr::Impossible)),
                Ok(InteriorMerge::Interior(repr)) => {
                    out.push((slot as u32, SlotRepr::Interior(repr)))
                }
                Ok(InteriorMerge::ScalarAddress(kind)) => {
                    out.push((slot as u32, SlotRepr::ScalarAddress(kind)))
                }
                Err(()) => return Err(slot),
            }
        }
        Ok(out)
    }

    /// Merge `incoming` into a loop-header seed (absence is Unseen).
    /// Only slots present in the header's entry state are considered
    /// (`FrameState.union` kills undefined locals; same merged-entry
    /// filter as [`Self::union_reprs_for_entries`]).
    pub(in crate::front::mir) fn merge_reprs_from(
        &mut self,
        incoming: &Self,
        absorbed: &std::cell::Cell<bool>,
    ) -> Result<(), usize> {
        let mut out = Vec::new();
        for (slot, _) in &self.entries {
            let slot = *slot as usize;
            match merge_field_interior_noting(
                self.slot_merge(slot),
                incoming.slot_merge(slot),
                absorbed,
            ) {
                Ok(InteriorMerge::Unseen) => {}
                Ok(InteriorMerge::NonInterior) => {
                    if !self.reprs_complete {
                        out.push((slot as u32, SlotRepr::NonInterior));
                    }
                }
                Ok(InteriorMerge::Impossible) => out.push((slot as u32, SlotRepr::Impossible)),
                Ok(InteriorMerge::Interior(repr)) => {
                    out.push((slot as u32, SlotRepr::Interior(repr)))
                }
                Ok(InteriorMerge::ScalarAddress(kind)) => {
                    out.push((slot as u32, SlotRepr::ScalarAddress(kind)))
                }
                Err(()) => return Err(slot),
            }
        }
        self.interiors = out;
        Ok(())
    }

    /// Union tuple cell provenance (`FrameState.union` / `SomeTuple.union`).
    /// Conflicting plain-vs-cell or mismatched cell layouts return `Err((slot, left, right))`.
    pub(in crate::front::mir) fn union_tuple_cells_for_entries(
        &self,
        other: &Self,
        merged_entries: &[Option<crate::flowspace::model::Variable>],
    ) -> Result<TupleCellColumn, (usize, TupleCellProvenance, TupleCellProvenance)> {
        let mut out = Vec::new();
        for (slot, entry) in merged_entries.iter().enumerate() {
            if entry.is_none() {
                continue;
            }
            match (self.tuple_cell_merge(slot), other.tuple_cell_merge(slot)) {
                (Some(a), Some(b)) => {
                    let merged = a.union(b).map_err(|(a, b)| (slot, a, b))?;
                    if !merged.is_empty() {
                        out.push((slot as u32, merged));
                    }
                }
                (Some(a), None) | (None, Some(a)) => {
                    if !a.is_empty() {
                        out.push((slot as u32, a));
                    }
                }
                (None, None) => {}
            }
        }
        Ok(out)
    }

    /// Merge incoming tuple cell provenance into a loop-header seed (`None` is Unseen).
    /// `lowered` says the header's body was already lowered against the
    /// current column, so a predecessor that changes it is `Err`.
    pub(in crate::front::mir) fn merge_tuple_cells_from(
        &mut self,
        incoming: &Self,
        lowered: bool,
    ) -> Result<(), (usize, TupleCellProvenance, TupleCellProvenance)> {
        let mut out = Vec::new();
        for (slot, _) in &self.entries {
            let slot = *slot as usize;
            match (self.tuple_cell_merge(slot), incoming.tuple_cell_merge(slot)) {
                (None, Some(b)) => {
                    if !b.is_empty() || !self.reprs_complete {
                        out.push((slot as u32, b));
                    }
                }
                (Some(a), Some(b)) => {
                    let current = a.clone();
                    let merged = a.union(b.clone()).map_err(|(a, b)| (slot, a, b))?;
                    if lowered && merged != current {
                        return Err((slot, current, b));
                    }
                    if !merged.is_empty() || !self.reprs_complete {
                        out.push((slot as u32, merged));
                    }
                }
                (Some(a), None) => {
                    if !a.is_empty() || !self.reprs_complete {
                        out.push((slot as u32, a));
                    }
                }
                (None, None) => {}
            }
        }
        self.tuple_cells = out;
        Ok(())
    }

    /// Slots either side has a [`BorrowReferent`] entry for, ascending.
    fn borrow_referent_slots(&self, other: &Self) -> Vec<usize> {
        let mut slots: Vec<usize> = self
            .borrow_referents
            .iter()
            .chain(&other.borrow_referents)
            .map(|(slot, _)| *slot as usize)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        slots
    }

    /// Union of the borrowed places (`FrameState.union`). Two places become
    /// `Conflict`, which only a store declines. `Err(slot)` is a slot that
    /// is `live` in the target and holds a cell on one side only.
    pub(in crate::front::mir) fn union_borrow_referents_for_entries(
        &self,
        other: &Self,
        merged_entries: &[Option<crate::flowspace::model::Variable>],
        live: impl Fn(usize) -> bool,
    ) -> Result<BorrowReferentColumn, usize> {
        let mut out = Vec::new();
        for slot in self.borrow_referent_slots(other) {
            if merged_entries.get(slot).is_none_or(Option::is_none) {
                continue;
            }
            let merged = match (
                self.borrow_referent_merge(slot),
                other.borrow_referent_merge(slot),
            ) {
                (Some(a), Some(b)) => match a.union(b) {
                    Ok(merged) => merged,
                    Err(()) if live(slot) => return Err(slot),
                    Err(()) => BorrowReferent::Conflict,
                },
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => continue,
            };
            if !matches!(merged, BorrowReferent::SelfWord) {
                out.push((slot as u32, merged));
            }
        }
        Ok(out)
    }

    /// Merge `incoming` into a loop-header seed. `lowered` says the header's
    /// body was already lowered against the current column, so a predecessor
    /// that disagrees with it is `Err`. A cell against a reference word is
    /// [`HeaderBorrowMismatch::CellAndWord`]; a place the body did not see
    /// is [`HeaderBorrowMismatch::Changed`].
    pub(in crate::front::mir) fn merge_borrow_referents_from(
        &mut self,
        incoming: &Self,
        lowered: bool,
    ) -> Result<(), HeaderBorrowMismatch> {
        let mut out = Vec::new();
        for slot in self.borrow_referent_slots(incoming) {
            if self
                .entries
                .binary_search_by_key(&(slot as u32), |(i, _)| *i)
                .is_err()
            {
                continue;
            }
            let referent = incoming
                .borrow_referent_merge(slot)
                .unwrap_or(BorrowReferent::SelfWord);
            let merged = match self.borrow_referent_merge(slot) {
                Some(current) => {
                    let merged = current
                        .clone()
                        .union(referent)
                        .map_err(|()| HeaderBorrowMismatch::CellAndWord(slot))?;
                    if lowered && !merged.same(&current) {
                        return Err(HeaderBorrowMismatch::Changed(slot));
                    }
                    merged
                }
                None if lowered => return Err(HeaderBorrowMismatch::Changed(slot)),
                None => referent,
            };
            if !matches!(merged, BorrowReferent::SelfWord) {
                out.push((slot as u32, merged));
            }
        }
        self.borrow_referents = out;
        self.borrow_referents_seen = true;
        Ok(())
    }
}

/// Per-block uses of a borrowed local the MIR does not spell. A store
/// through `r = &mut a` rebinds `a`, so `a` is read wherever `r` is used.
///
/// `r` borrows `a` in a block when every path into it does; a block whose
/// predecessors borrow different places keeps none of them live.
pub(in crate::front::mir) fn compute_borrow_referent_extra_live(
    body: &Unstructured,
    llbc: &Llbc,
    borrow_locals: &bit_set::BitSet,
) -> Vec<Vec<usize>> {
    let n_blocks = body.body().len();
    let n_locals = body.locals.locals.len();
    let mut extra = vec![Vec::new(); n_blocks];
    if borrow_locals.is_empty() {
        return extra;
    }
    let forward = forward_reachable_mask(llbc, body);
    let mut used = vec![Vec::new(); n_blocks];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward[bb_idx] {
            continue;
        }
        let mut uses = LocalSet::new();
        let mut defs = LocalSet::new();
        for stmt in &bb.statements {
            if let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() {
                mark_rvalue_uses(rvalue, &mut uses, &defs, n_locals);
                mark_place_write(place, &mut uses, &mut defs, n_locals);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) {
            mark_call_uses(call, &mut uses, &defs, n_locals);
        }
        used[bb_idx] = uses
            .iter()
            .filter(|local| borrow_locals.contains(*local))
            .collect();
    }
    if used.iter().all(Vec::is_empty) {
        return extra;
    }

    // `(r, a)`, ascending by `r`.
    let lookup = |state: &[(usize, usize)], local: usize| {
        state
            .binary_search_by_key(&local, |(r, _)| *r)
            .ok()
            .map(|at| state[at].1)
    };
    let assign = |state: &mut Vec<(usize, usize)>, local: usize, referent: Option<usize>| match (
        state.binary_search_by_key(&local, |(r, _)| *r),
        referent,
    ) {
        (Ok(at), Some(referent)) => state[at].1 = referent,
        (Ok(at), None) => {
            state.remove(at);
        }
        (Err(at), Some(referent)) => state.insert(at, (local, referent)),
        (Err(_), None) => {}
    };
    let mut entry: Vec<Option<Vec<(usize, usize)>>> = vec![None; n_blocks];
    entry[0] = Some(Vec::new());
    let mut worklist = std::collections::VecDeque::from([0]);
    while let Some(bb_idx) = worklist.pop_front() {
        let Some(mut state) = entry[bb_idx].clone() else {
            continue;
        };
        let bb = &body.body()[bb_idx];
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if !borrow_locals.contains(dest) {
                continue;
            }
            let source = whole_local_copy_source(rvalue)
                .or_else(|| atomic_pure_reborrow_source(rvalue))
                .filter(|source| borrow_locals.contains(*source));
            let referent = match source {
                Some(source) => lookup(&state, source),
                None => borrowed_place_referent(rvalue)
                    .as_ref()
                    .filter(|place| !place_root_is_dereferenced(place))
                    .and_then(place_root_local),
            };
            assign(&mut state, dest, referent);
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
        {
            assign(&mut state, dest as usize, None);
        }
        for succ in block_normal_successors(llbc, body, bb_idx) {
            let changed = match entry[succ].as_mut() {
                None => {
                    entry[succ] = Some(state.clone());
                    true
                }
                Some(current) => {
                    let before = current.len();
                    current.retain(|(local, referent)| lookup(&state, *local) == Some(*referent));
                    current.len() != before
                }
            };
            if changed {
                worklist.push_back(succ);
            }
        }
    }
    for (bb_idx, locals) in used.into_iter().enumerate() {
        let Some(state) = entry[bb_idx].as_ref() else {
            continue;
        };
        extra[bb_idx].extend(locals.into_iter().filter_map(|local| lookup(state, local)));
    }
    extra
}

/// Per-block extra-live MIR locals for the deferred array-write base /
/// index of a workspace `index` / `index_mut` call.
///
/// `arr[i] = v` lowers to `_p = index_mut(_s, _i)` (recorded as an
/// `index_elem_alias`, [`Lowering::lower_call`]) followed — across the
/// call's own block split — by `*_p = v`, which
/// [`Lowering::emit_projection_write`] re-expresses as `ArrayWrite {
/// base: _s, index: _i, .. }`.  That `ArrayWrite` is a synthetic use of
/// `_s` / `_i` the MIR never spells, so plain liveness drops them before
/// the write block and the base reaches the rtyper as an undefined
/// operand.  Return, per block, the base/index locals of every such
/// `_p` deref-written in it, for [`compute_mir_liveness`] to mark live;
/// the backward fixpoint then threads them from their definition (which
/// dominates the `_p` use).
pub(in crate::front::mir) fn compute_index_write_extra_live(
    body: &Unstructured,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<Vec<usize>> {
    let mut index_call: std::collections::HashMap<usize, (Option<usize>, Option<usize>)> =
        std::collections::HashMap::new();
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let PlaceKind::Local(p) = call.dest.kind else {
            continue;
        };
        // The workspace `index_mut` call, `Vec<T>::index_mut`, and brick
        // 3's `*base.add(idx)` all defer their `*p = v` write to a later
        // block, where the base / index operands are no longer spelled (the
        // `ArrayWrite` is synthesised by `emit_projection_write`).  The Vec
        // arm must be gated on the identical escape guard the intercept
        // applies, so the two stay in lockstep — threading a live-set entry
        // for a write the intercept declined to lift would leave the base
        // undefined.
        let raw_alloc_flavor_structs = std::collections::HashSet::<String>::new();
        let is_deferred_write_producer = is_workspace_index_regular(reg, llbc)
            || (is_vec_index_mut_call(
                reg,
                call.args.get(1).and_then(operand_tyref),
                llbc,
                gc_struct_ids,
                &raw_alloc_flavor_structs,
                struct_fields,
            ) && index_mut_result_is_element(llbc, body, p as usize))
            || is_string_items_elem_ptr_add_parts(
                reg,
                call.args.len(),
                operand_local(call.args.first()),
                call.args.first().and_then(operand_tyref),
                p as usize,
                body,
                llbc,
            )
            || is_list_items_elem_ptr_add_parts(
                reg,
                call.args.len(),
                operand_local(call.args.first()),
                call.args.first().and_then(operand_tyref),
                p as usize,
                body,
                llbc,
            )
            || is_typed_items_elem_ptr_add_parts(
                reg,
                call.args.len(),
                operand_local(call.args.first()),
                call.args.first().and_then(operand_tyref),
                p as usize,
                body,
                llbc,
                struct_fields,
            );
        if !is_deferred_write_producer {
            continue;
        }
        index_call.insert(
            p as usize,
            (
                operand_local(call.args.first()),
                operand_local(call.args.get(1)),
            ),
        );
    }
    let mut extra = vec![Vec::new(); body.body().len()];
    if index_call.is_empty() {
        return extra;
    }
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if let Some(p) = deref_write_base_local(place)
                && let Some((base, idx)) = index_call.get(&p)
            {
                extra[bb_idx].extend(base.iter().copied());
                extra[bb_idx].extend(idx.iter().copied());
            }
        }
    }
    extra
}

/// Per-block extra-live MIR locals for a struct-field `ptr::add` or
/// `Vec::index_mut`.
///
/// `(*p.add(i)).field` and `storage[current].field` lower to
/// `getinteriorfield` (`rewrite_op_getinteriorfield`) whose base is the
/// GcArray / list header and whose index is `i`. The field block never
/// spells those operands, so plain liveness drops them before the use.
/// The header is the add base, `entries_item_ptr`'s argument,
/// `entry_ptr`'s receiver, or the Vec `index_mut` peels from `&mut
/// storage` — the same recovery the intercept records on the alias.
pub(in crate::front::mir) fn compute_interior_field_extra_live(
    body: &Unstructured,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<Vec<usize>> {
    let n_blocks = body.body().len();
    let n_locals = body.locals.locals.len();
    let forward_blocks = forward_reachable_mask(llbc, body);
    let empty_raw = std::collections::HashSet::<String>::new();
    // dest local → (header, index) for each `ptr::add` / `Vec::index_mut`
    // this pass rewrites. Indexed by MIR local so the use scan is one pass
    // over the body, not a (add × block) product (`graphanalyze.py` walks
    // each op once).
    let mut dest_of: Vec<Option<(usize, usize)>> = vec![None; n_locals];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let dest = dest as usize;
        if dest >= n_locals {
            continue;
        }
        let (header_local, index_local, alias_locals) = if let Some(traced) =
            struct_field_ptr_add_trace(
                reg,
                call.args.len(),
                operand_local(call.args.first()),
                call.args.first().and_then(operand_tyref),
                operand_local(call.args.get(1)),
                dest,
                body,
                llbc,
                tombstoned,
            ) {
            let header_local = match traced.header {
                TracedPtrAddHeader::EntriesItem { local } => local,
                TracedPtrAddHeader::EntryPtr { recv_local, .. } => recv_local,
            };
            (header_local, traced.index_local, traced.alias_locals)
        } else if let Some(traced) = struct_field_vec_index_trace(
            reg,
            call.args.len(),
            operand_local(call.args.first()),
            call.args.get(1).and_then(operand_tyref),
            operand_local(call.args.get(1)),
            dest,
            Some(&call.dest.ty),
            body,
            llbc,
            gc_struct_ids,
            &empty_raw,
            tombstoned,
            None,
        ) {
            (traced.header_local, traced.index_local, traced.alias_locals)
        } else {
            continue;
        };
        dest_of[dest] = Some((header_local, index_local));
        for alias in alias_locals {
            if alias < n_locals {
                dest_of[alias] = Some((header_local, index_local));
            }
        }
    }
    if dest_of.iter().all(Option::is_none) {
        return vec![Vec::new(); n_blocks];
    }
    let mut extra = vec![Vec::new(); n_blocks];
    let mut seen = bit_set::BitSet::new();
    for (use_idx, use_bb) in body.body().iter().enumerate() {
        if !forward_blocks[use_idx] {
            continue;
        }
        seen.make_empty();
        struct_field_value_dests_in_block(llbc, use_bb, &mut seen);
        for dest in seen.iter() {
            let Some((header, index)) = dest_of.get(dest).copied().flatten() else {
                continue;
            };
            extra[use_idx].push(header);
            extra[use_idx].push(index);
        }
    }
    extra
}

/// `StorageDead` of a window local is a use of that local so its GC owner
/// reaches the block as an inputarg (`rtype_keepalive_until_here`).
///
/// A scope exit on a path that never assigned the local, such as the `Err`
/// arm before the assignment, spells the same `StorageDead`. There is no
/// owner to keep alive there, and counting it would make the local live up
/// to the entry block, where it has no value.
pub(in crate::front::mir) fn window_owner_storage_dead_extra_live(
    llbc: &Llbc,
    body: &Unstructured,
    owner_shadow: &[Option<usize>],
) -> Vec<Vec<usize>> {
    let blocks = body.body();
    let mut extra = vec![Vec::new(); blocks.len()];
    let has_owner = |local: usize| owner_shadow.get(local).copied().flatten().is_some();
    if blocks.is_empty() || !owner_shadow.iter().any(Option::is_some) {
        return extra;
    }
    // `transfer` steps the locals that some path has assigned over one block
    // and reports each `StorageDead` of a local that still holds a value.
    let transfer = |bb_idx: usize, assigned: &mut LocalSet, dead: &mut dyn FnMut(usize)| {
        for stmt in &blocks[bb_idx].statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, _)) => {
                    if let Some(local) = place_root_local(place).filter(|&l| has_owner(l)) {
                        assigned.insert(local);
                    }
                }
                Ok(StmtKind::StorageDead(local)) => {
                    let local = *local as usize;
                    if assigned.contains(local) {
                        dead(local);
                        assigned.remove(local);
                    }
                }
                _ => {}
            }
        }
        if let Ok(TermKind::Call { call, .. }) = blocks[bb_idx].term_ref(llbc)
            && let Some(local) = place_root_local(&call.dest).filter(|&l| has_owner(l))
        {
            assigned.insert(local);
        }
    };
    let mut entry = empty_block_local_sets(blocks.len());
    for param in (1..=body.locals.arg_count as usize).filter(|&l| has_owner(l)) {
        entry[0].insert(param);
    }
    let mut reached = vec![false; blocks.len()];
    reached[0] = true;
    let mut worklist = vec![0usize];
    while let Some(bb_idx) = worklist.pop() {
        let mut assigned = entry[bb_idx].clone();
        transfer(bb_idx, &mut assigned, &mut |_| {});
        for succ in super::block_normal_successors(llbc, body, bb_idx) {
            let mut joined = entry[succ].clone();
            joined.union_with(&assigned);
            if !reached[succ] || joined != entry[succ] {
                reached[succ] = true;
                entry[succ] = joined;
                worklist.push(succ);
            }
        }
    }
    for (bb_idx, assigned) in entry.iter_mut().enumerate() {
        transfer(bb_idx, assigned, &mut |local| extra[bb_idx].push(local));
    }
    extra
}

pub(in crate::front::mir) fn compute_mir_liveness(
    llbc: &Llbc,
    body: &Unstructured,
    extra_live: &[Vec<usize>],
    glue_call_drops: &bit_set::BitSet,
    cell_locals: &bit_set::BitSet,
    gc_cell_locals: &bit_set::BitSet,
) -> Vec<LocalSet> {
    let n_blocks = body.body().len();
    let n_locals = body.locals.locals.len();
    // Same closure as whole-body scans: a panic-abort default still
    // contributes uses, and an `on_unwind` cleanup block does not.
    let forward = forward_reachable_mask(llbc, body);
    let mut uses = empty_block_local_sets(n_blocks);
    let mut defs = empty_block_local_sets(n_blocks);
    let mut succs = vec![Vec::<usize>::new(); n_blocks];
    let mut preds = vec![Vec::<usize>::new(); n_blocks];

    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(kind) = stmt.stmt_kind_ref() else {
                continue;
            };
            match kind {
                StmtKind::Assign(place, rvalue) => {
                    mark_rvalue_uses(rvalue, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                    mark_cell_or_place_write(
                        place,
                        &mut uses[bb_idx],
                        &mut defs[bb_idx],
                        n_locals,
                        cell_locals,
                    );
                }
                StmtKind::PlaceMention(place) => {
                    mark_place_use(place, &mut uses[bb_idx], &defs[bb_idx], n_locals)
                }
                StmtKind::Assert(assert) => {
                    mark_operand_use(&assert.cond, &mut uses[bb_idx], &defs[bb_idx], n_locals)
                }
                StmtKind::StorageLive(local) => {
                    let local = *local as usize;
                    if cell_locals.contains(local) && !gc_cell_locals.contains(local) {
                        mark_local_def(local, &mut defs[bb_idx], n_locals);
                    }
                }
                StmtKind::StorageDead(local) => {
                    let local = *local as usize;
                    if cell_locals.contains(local) && !gc_cell_locals.contains(local) {
                        mark_local_use(local, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                    }
                }
                StmtKind::Borrowck(_) | StmtKind::Unknown => {}
            }
        }
        let Ok(term) = bb.term_ref(llbc) else {
            continue;
        };
        match term {
            TermKind::Return => mark_local_use(0, &mut uses[bb_idx], &defs[bb_idx], n_locals),
            TermKind::Goto { target } => {
                push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *target, n_blocks)
            }
            TermKind::Switch { discr, targets } => {
                mark_operand_use(discr, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                match targets {
                    SwitchTargets::If(a, b) => {
                        push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *a, n_blocks);
                        push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *b, n_blocks);
                    }
                    SwitchTargets::SwitchInt(_, arms, default) => {
                        for (_, bb) in arms {
                            push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *bb, n_blocks);
                        }
                        push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *default, n_blocks);
                    }
                }
            }
            TermKind::Call { call, target, .. } => {
                mark_call_uses(call, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                mark_cell_or_place_write(
                    &call.dest,
                    &mut uses[bb_idx],
                    &mut defs[bb_idx],
                    n_locals,
                    cell_locals,
                );
                push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *target, n_blocks);
            }
            TermKind::Assert { assert, target, .. } => {
                mark_operand_use(&assert.cond, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *target, n_blocks);
            }
            TermKind::Drop { place, target, .. } => {
                // Glue calls read the dropped local; erased drops do not.
                if glue_call_drops.contains(bb_idx) {
                    mark_place_use(place, &mut uses[bb_idx], &defs[bb_idx], n_locals);
                }
                push_successor(&mut succs[bb_idx], &mut preds, bb_idx, *target, n_blocks)
            }
            TermKind::UnwindResume
            | TermKind::UnwindTerminate
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::UndefinedBehavior
            | TermKind::Unknown => {}
        }
    }

    // Synthetic deferred-array-write uses: the base/index of a
    // workspace index call feed an `ArrayWrite` the MIR never spells
    // (see `compute_index_write_extra_live`).  Mark them live-used in
    // the block that holds the `*p = v` write — unless that block also
    // defines them — so the backward fixpoint threads them in from
    // their definition, which dominates the `_p` use.
    for (bb_idx, locals) in extra_live.iter().enumerate().take(n_blocks) {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for &local_idx in locals {
            if local_idx < n_locals && !defs[bb_idx].contains(local_idx) {
                uses[bb_idx].insert(local_idx);
            }
        }
    }

    let mut live_in = empty_block_local_sets(n_blocks);
    let mut worklist: std::collections::VecDeque<usize> =
        (0..n_blocks).rev().filter(|&bb| forward[bb]).collect();
    let mut in_worklist = forward.clone();
    // One scratch row: `liveness.py` `compute_liveness` reuses the
    // bitvector it unions into. Cloning a fresh `BitSet` per worklist
    // pop is `O(blocks × locals × iterations)` retained churn.
    let mut new_in = LocalSet::new();
    while let Some(bb_idx) = worklist.pop_front() {
        in_worklist[bb_idx] = false;
        new_in.clear();
        for &succ in &succs[bb_idx] {
            new_in.union_with(&live_in[succ]);
        }
        new_in.difference_with(&defs[bb_idx]);
        new_in.union_with(&uses[bb_idx]);
        if new_in != live_in[bb_idx] {
            live_in[bb_idx].clone_from(&new_in);
            for &pred in &preds[bb_idx] {
                if !in_worklist[pred] {
                    worklist.push_back(pred);
                    in_worklist[pred] = true;
                }
            }
        }
    }

    live_in
}

pub(in crate::front::mir) fn push_successor(
    out: &mut Vec<usize>,
    preds: &mut [Vec<usize>],
    source: usize,
    target: u64,
    n_blocks: usize,
) {
    let target = target as usize;
    if target < n_blocks && !out.contains(&target) {
        out.push(target);
        preds[target].push(source);
    }
}

pub(in crate::front::mir) fn mark_call_uses(
    call: &CallPayload,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    if let CallFunc::Dynamic(op, _) = &call.func {
        mark_operand_use(op, uses, defs, n_locals);
    }
    for arg in &call.args {
        mark_operand_use(arg, uses, defs, n_locals);
    }
}

pub(in crate::front::mir) fn mark_rvalue_uses(
    rvalue: &Rvalue,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => mark_operand_use(op, uses, defs, n_locals),
        Rvalue::BinaryOp(_, lhs, rhs) => {
            mark_operand_use(lhs, uses, defs, n_locals);
            mark_operand_use(rhs, uses, defs, n_locals);
        }
        Rvalue::Ref { place, .. }
        | Rvalue::RawPtr { place, .. }
        | Rvalue::Len(place)
        | Rvalue::Discriminant(place) => mark_place_use(place, uses, defs, n_locals),
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                mark_operand_use(op, uses, defs, n_locals);
            }
        }
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
}

pub(in crate::front::mir) fn mark_operand_use(
    op: &Operand,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    match op {
        Operand::Copy(place) | Operand::Move(place) => mark_place_use(place, uses, defs, n_locals),
        Operand::Const(_) => {}
    }
}

pub(in crate::front::mir) fn mark_place_use(
    place: &Place,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    match &place.kind {
        PlaceKind::Local(i) => mark_local_use(*i as usize, uses, defs, n_locals),
        PlaceKind::Projection(inner, elem) => {
            mark_place_use(inner, uses, defs, n_locals);
            mark_projection_index_offset_use(elem, uses, defs, n_locals);
        }
        PlaceKind::Global { .. } | PlaceKind::Unknown => {}
    }
}

pub(in crate::front::mir) fn mark_cell_or_place_write(
    place: &Place,
    uses: &mut LocalSet,
    defs: &mut LocalSet,
    n_locals: usize,
    cell_locals: &bit_set::BitSet,
) {
    if let PlaceKind::Local(i) = &place.kind {
        let i = *i as usize;
        if cell_locals.contains(i) {
            mark_local_use(i, uses, defs, n_locals);
            return;
        }
    }
    mark_place_write(place, uses, defs, n_locals);
}

fn mark_place_write(place: &Place, uses: &mut LocalSet, defs: &mut LocalSet, n_locals: usize) {
    match &place.kind {
        PlaceKind::Local(i) => mark_local_def(*i as usize, defs, n_locals),
        PlaceKind::Projection(inner, elem) => {
            mark_place_use(inner, uses, defs, n_locals);
            mark_projection_index_offset_use(elem, uses, defs, n_locals);
        }
        PlaceKind::Global { .. } | PlaceKind::Unknown => {}
    }
}

/// A place whose projection chain contains an `Index { offset, .. }` or
/// an `Offset { bytes, .. }` reads that operand's local at lowering
/// time — `resolve_place` / `emit_projection_write` route `Index.offset`
/// through `index_offset_var` → `resolve_operand`, and
/// `resolve_offset_place` does the same for `Offset.bytes`.  The operand
/// lives in the projection element, not in `inner`, so the surrounding
/// `mark_place_use` / `mark_place_write` recursion (which descends only
/// into `inner`) would miss it.  Mark it as a use so a loop-carried
/// index or byte-count local receives a block inputarg and threads
/// across the back-edge, instead of failing loud as an uninitialised
/// local at the loop header.  `from_end` is ignored, matching
/// `index_offset_var`.  Upstream `_compute_liveness_must_continue`
/// marks every register argument alive.
pub(in crate::front::mir) fn mark_projection_index_offset_use(
    elem: &ProjectionElem,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    let ProjectionElem::Tagged(v) = elem else {
        return;
    };
    let obj = match v.as_object() {
        Some(m) => m,
        None => return,
    };
    let operand = obj
        .get("Index")
        .and_then(serde_json::Value::as_object)
        .and_then(|m| m.get("offset"))
        .or_else(|| {
            obj.get("Offset")
                .and_then(serde_json::Value::as_object)
                .and_then(|m| m.get("bytes"))
        });
    let Some(offset) = operand else {
        return;
    };
    if let Ok(op) = serde_json::from_value::<Operand>(offset.clone()) {
        mark_operand_use(&op, uses, defs, n_locals);
    }
}

pub(in crate::front::mir) fn mark_local_use(
    local_idx: usize,
    uses: &mut LocalSet,
    defs: &LocalSet,
    n_locals: usize,
) {
    if local_idx >= n_locals || defs.contains(local_idx) {
        return;
    }
    uses.insert(local_idx);
}

pub(in crate::front::mir) fn mark_local_def(
    local_idx: usize,
    defs: &mut LocalSet,
    n_locals: usize,
) {
    if local_idx < n_locals {
        defs.insert(local_idx);
    }
}

#[cfg(test)]
mod tests;
