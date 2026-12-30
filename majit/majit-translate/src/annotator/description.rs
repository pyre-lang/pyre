//! Descriptor classes for constant callables / classes / frozen PBCs.
//!
//! RPython upstream: `rpython/annotator/description.py` (637 LOC).
//!
//! Commit 1 ported the self-contained family structures
//! (`CallFamily`, `FrozenAttrFamily`, `ClassAttrFamily`,
//! `NoStandardGraph`). Commit 2 added the `Desc` base class and the
//! `FunctionDesc` data-shell (description.py). Commit 3
//! (this commit) adds `MethodDesc`, `FrozenDesc`, and
//! `MethodOfFrozenDesc` — description.py — completing the
//! description.py port surface. ClassDef references are carried via
//! opaque [`ClassDefKey`] handles for pointer-identity hashing on
//! the live `Rc<RefCell<super::classdesc::ClassDef>>` (the
//! `classdesc.py` port lives in [`super::classdesc`]).
//!
//! ## TODO: DescKey
//!
//! Upstream keys `CallFamily.descs`, `FrozenAttrFamily.descs`, and
//! `ClassAttrFamily.descs` on the `Desc` instance itself — Python
//! dict uses object identity by default for user classes. The Rust
//! port uses a [`DescKey`] newtype wrapping `usize` (the pointer
//! identity of the live `Rc<RefCell<Desc>>` variants behind
//! [`DescEntry`]). [`DescEntry::desc_key`] derives the key from
//! `Rc::as_ptr` per variant.

use indexmap::IndexMap;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::argument::{ArgErr, ArgumentsForTranslation};
use super::bookkeeper::{Bookkeeper, PositionKey};
use super::model::{
    AnnotatorError, SomeInstance, SomeObjectTrait, SomePBC, SomeValue, SomeValueTag,
    panic_payload_text, s_impossible_value, union,
};
use super::policy::Specializer;
use super::signature::ParamType;
use crate::flowspace::argument::{CallShape, Signature};
use crate::flowspace::model::{BlockKey, ConstValue, Constant, HostObject, host_getattr};
use crate::flowspace::pygraph::PyGraph;
use crate::parse::CallPath;
use crate::tool::algo::unionfind::SharedUnionFindInfo;

pub type GraphBuilder<'a> = Box<
    dyn FnOnce(
            &crate::translator::translator::TranslationContext,
            HostObject,
        ) -> Result<Rc<PyGraph>, AnnotatorError>
        + 'a,
>;

/// Opaque identity handle for a `Desc` instance.
///
/// Upstream uses Python object identity; the Rust port stores a
/// `usize` derived from `Rc::as_ptr(&desc)`. The live conversion
/// happens per-variant inside [`DescEntry::desc_key`] (see line ~553
/// for the per-variant `Rc::as_ptr` calls).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DescKey(pub(crate) usize);

impl DescKey {
    /// Turn a raw id into a [`DescKey`]. Test-only.
    #[cfg(test)]
    pub(crate) fn from_raw(id: usize) -> Self {
        DescKey(id)
    }
}

pub(crate) fn alloc_desc_key() -> DescKey {
    static NEXT_DESC_KEY: AtomicUsize = AtomicUsize::new(1);
    DescKey(NEXT_DESC_KEY.fetch_add(1, Ordering::Relaxed))
}

/// RPython `class NoStandardGraph(Exception)` (description.py).
///
/// "The function doesn't have a single standard non-specialized
/// graph."
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoStandardGraph(pub(crate) DescKey);

impl std::fmt::Display for NoStandardGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NoStandardGraph({:?})", self.0)
    }
}

impl std::error::Error for NoStandardGraph {}

/// Upstream `calltable_add_row` stores graph values keyed by
/// `desc.rowkey()` (description.py). `row.itervalues()` in
/// `FunctionReprBase.call` and `row.values()` in
/// `normalize_calltable_row_annotation` /
/// `normalize_calltable_row_signature` walk insertion order;
/// [`IndexMap`] is that Python dict.
pub type CallTableRow = IndexMap<DescKey, Rc<PyGraph>>;

/// Identity-based equality for two [`CallTableRow`]s. Upstream's
/// dict-`__eq__` falls back to per-pair equality on `FunctionGraph`
/// instances — which is object identity because the class has no
/// `__eq__` override.
fn row_eq(a: &CallTableRow, b: &CallTableRow) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (k, v) in a {
        match b.get(k) {
            Some(bv) => {
                if !Rc::ptr_eq(v, bv) {
                    return false;
                }
            }
            None => return false,
        }
    }
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum GraphCacheKey {
    None,
    Const(ConstValue),
    LowLevelType(crate::translator::rtyper::lltypesystem::lltype::LowLevelType),
    KnownType(super::model::KnownType),
    Desc { key: DescKey, name: String },
    KeyComp(crate::translator::rtyper::annlowlevel::KeyComp),
    String(String),
    Int(i64),
    Position(PositionKey),
    AccessDirect,
    SomeValueTag(SomeValueTag),
    Tuple(Vec<GraphCacheKey>),
}

impl From<&str> for GraphCacheKey {
    fn from(value: &str) -> Self {
        GraphCacheKey::String(value.to_string())
    }
}

impl From<String> for GraphCacheKey {
    fn from(value: String) -> Self {
        GraphCacheKey::String(value)
    }
}

impl GraphCacheKey {
    /// `specialize.py default_specialize` with no `*args`: the
    /// `(AccessDirect, None)` key `cachedgraph` stores.
    pub(crate) fn access_direct_none() -> Self {
        GraphCacheKey::Tuple(vec![GraphCacheKey::AccessDirect, GraphCacheKey::None])
    }

    /// `specialize.py default_specialize` / `getuniquenondirectgraph`:
    /// the `(AccessDirect, key)` cache key `cachedgraph` stores.
    pub(crate) fn is_access_direct(&self) -> bool {
        matches!(
            self,
            GraphCacheKey::Tuple(parts)
                if parts.len() == 2 && matches!(parts[0], GraphCacheKey::AccessDirect)
        )
    }
}

/// RPython `class CallFamily(object)` (description.py).
///
/// "A family of Desc objects that could be called from common call
/// sites. The call families are conceptually a partition of all
/// (callable) Desc objects, where the equivalence relation is the
/// transitive closure of `d1~d2 if d1 and d2 might be called at the
/// same call site`."
#[derive(Debug)]
pub struct CallFamily {
    /// RPython `self.descs = {desc: True}` (description.py:21).
    /// `IndexMap`: `update`/`absorb` fold these in iteration order and
    /// upstream is a Python dict (insertion order); a `HashMap` would
    /// seed the phi-merge union in a run-varying order.
    pub(crate) descs: IndexMap<DescKey, ()>,
    /// RPython `self.calltables = {}` (description.py).
    pub(crate) calltables: IndexMap<CallShape, Vec<CallTableRow>>,
    /// RPython `self.total_calltable_size = 0` (description.py).
    pub(crate) total_calltable_size: usize,
    /// RPython `CallFamily.normalized = False` class-level default
    /// (description.py).
    pub(crate) normalized: bool,
    /// RPython `CallFamily.modified = True` class-level default
    /// (description.py).
    pub(crate) modified: bool,
}

impl CallFamily {
    /// RPython `CallFamily.__init__(desc)` (description.py).
    pub(crate) fn new(desc: DescKey) -> Self {
        let mut descs = IndexMap::new();
        descs.insert(desc, ());
        CallFamily {
            descs,
            calltables: IndexMap::new(),
            total_calltable_size: 0,
            normalized: false,
            modified: true,
        }
    }

    /// RPython `CallFamily.update(other)` (description.py).
    ///
    /// `absorb = update` (description.py) is the UnionFind
    /// alias — Rust exposes [`Self::absorb`] as a thin delegator.
    pub fn update(&mut self, other: &CallFamily) {
        self.modified = true;
        self.normalized = self.normalized || other.normalized;
        for (k, v) in &other.descs {
            let _: () = *v;
            self.descs.insert(*k, ());
        }
        for (shape, table) in &other.calltables {
            for row in table {
                self.calltable_add_row(shape.clone(), row.clone());
            }
        }
    }

    /// RPython `CallFamily.absorb = update` (description.py) —
    /// UnionFind API entry point.
    pub fn absorb(&mut self, other: &CallFamily) {
        self.update(other);
    }

    /// RPython `CallFamily.calltable_lookup_row(callshape, row)`
    /// (description.py).
    ///
    /// Upstream raises `LookupError` on miss; Rust returns
    /// `Option<usize>` so the miss is lossless.
    ///
    /// Row equality uses pointer identity on
    /// `Rc<FunctionGraph>` values — upstream's dict-`==` is identity
    /// comparison on the graph objects since `FunctionGraph` is not
    /// `__eq__`-overridden.
    pub(crate) fn calltable_lookup_row(
        &self,
        callshape: &CallShape,
        row: &CallTableRow,
    ) -> Option<usize> {
        let table = self.calltables.get(callshape)?;
        table
            .iter()
            .position(|existing_row| row_eq(existing_row, row))
    }

    /// RPython `CallFamily.calltable_add_row(callshape, row)`
    /// (description.py).
    /// Returns whether the row was new; [`CallTableJournal`] removes only
    /// rows its own scope added.
    pub(crate) fn calltable_add_row(&mut self, callshape: CallShape, row: CallTableRow) -> bool {
        if self.calltable_lookup_row(&callshape, &row).is_some() {
            return false;
        }
        self.modified = true;
        let table = self.calltables.entry(callshape).or_default();
        table.push(row);
        self.total_calltable_size += 1;
        true
    }

    /// Undo of [`Self::calltable_add_row`]. Returns whether the row was
    /// present.
    fn calltable_remove_row(&mut self, callshape: &CallShape, row: &CallTableRow) -> bool {
        let Some(index) = self.calltable_lookup_row(callshape, row) else {
            return false;
        };
        let table = self
            .calltables
            .get_mut(callshape)
            .expect("calltable_lookup_row found the shape");
        table.remove(index);
        if table.is_empty() {
            self.calltables.shift_remove(callshape);
        }
        self.modified = true;
        self.total_calltable_size -= 1;
        true
    }

    /// RPython `CallFamily.find_row(bookkeeper, descs, args, op)`
    /// (description.py).
    pub(crate) fn find_row(
        &self,
        bookkeeper: &Rc<Bookkeeper>,
        descs: &[DescEntry],
        args: &ArgumentsForTranslation,
        op_key: Option<PositionKey>,
    ) -> Result<(CallShape, usize), AnnotatorError> {
        let shape = args.rawshape();
        let _guard = bookkeeper.at_position(None);
        let row = build_calltable_row(descs, args, op_key)?;
        let index = self.calltable_lookup_row(&shape, &row).ok_or_else(|| {
            AnnotatorError::new("LookupError: calltable row not found in CallFamily")
        })?;
        Ok((shape, index))
    }
}

/// One row a `consider_call_site` recorded.
struct ConsideredRow {
    /// `descs[0].rowkey()`; its union-find representative is the family
    /// that holds the row, also after later merges.
    head: DescKey,
    shape: CallShape,
    row: CallTableRow,
    /// `calltable_add_row` found no equal row.
    added: bool,
}

/// Calltable rows recorded while an added-blocks scope is active.
///
/// `Bookkeeper.compute_at_fixpoint` records a row after `pbc_call` has
/// unioned the row's graphs. When the scope is dropped uncommitted,
/// `ListItemJournal` splits the lists that union had merged, so the row
/// must go too: `normalize_calltable_row_annotation` would otherwise repeat
/// the union on the frozen annotator, where the readers of the widened list
/// cannot reflow. A family merge stays; a larger family is conservative.
///
/// A substitution mark cleared inside the scope is recorded for the same
/// reason: the drop takes the member's annotation back, and an unmarked
/// member without one would be named in every later row.
pub(crate) struct CallTableJournal {
    rows: Vec<ConsideredRow>,
    cleared_marks: Vec<Rc<RefCell<FunctionDesc>>>,
}

impl CallTableJournal {
    pub(crate) fn new() -> Self {
        CallTableJournal {
            rows: Vec::new(),
            cleared_marks: Vec::new(),
        }
    }

    fn note(&mut self, considered: ConsideredRow) {
        self.rows.push(considered);
    }

    /// `func` is about to lose [`FunctionDesc::fnptr_member_substituted`].
    pub(crate) fn note_cleared_mark(&mut self, func: &Rc<RefCell<FunctionDesc>>) {
        self.cleared_marks.push(Rc::clone(func));
    }

    /// A row a committed inner scope recorded stays when this scope rolls
    /// back. The blocks that scope annotated do not, so its cleared marks
    /// come back with this scope's own.
    pub(crate) fn keep_committed_helper(&mut self, helper: &CallTableJournal) {
        self.rows.retain(|outer| {
            !helper
                .rows
                .iter()
                .any(|inner| inner.shape == outer.shape && row_eq(&inner.row, &outer.row))
        });
        self.cleared_marks
            .extend(helper.cleared_marks.iter().cloned());
    }

    /// Take over the record of an inner scope that is part of this one.
    pub(crate) fn absorb(&mut self, inner: CallTableJournal) {
        self.rows.extend(inner.rows);
        self.cleared_marks.extend(inner.cleared_marks);
    }

    /// Set the cleared marks again and remove the rows this scope added.
    /// Returns the families that lost a row, so the caller drops their
    /// concrete calltables.
    pub(crate) fn rollback(&mut self, bookkeeper: &Bookkeeper) -> Vec<Rc<RefCell<CallFamily>>> {
        for func in std::mem::take(&mut self.cleared_marks) {
            if let Ok(func) = func.try_borrow() {
                func.mark_fnptr_member_substituted();
            }
        }
        let rows = std::mem::take(&mut self.rows);
        let mut shrunk: Vec<Rc<RefCell<CallFamily>>> = Vec::new();
        let Ok(mut families) = bookkeeper.pbc_maximal_call_families.try_borrow_mut() else {
            return shrunk;
        };
        for considered in rows.into_iter().rev().filter(|row| row.added) {
            let rep = families.find_rep(considered.head);
            let Some(family) = families.get(&rep).cloned() else {
                continue;
            };
            let removed = family.try_borrow_mut().is_ok_and(|mut family| {
                family.calltable_remove_row(&considered.shape, &considered.row)
            });
            if removed && !shrunk.iter().any(|seen| Rc::ptr_eq(seen, &family)) {
                shrunk.push(family);
            }
        }
        shrunk
    }
}

impl SharedUnionFindInfo for CallFamily {
    fn absorb_shared(this: &Rc<RefCell<Self>>, other: &Rc<RefCell<Self>>) {
        this.borrow_mut().absorb(&other.borrow());
    }
}

/// RPython `class FrozenAttrFamily(object)` (description.py).
#[derive(Debug)]
pub struct FrozenAttrFamily {
    /// RPython `self.descs = {desc: True}` (description.py:79).
    /// `IndexMap`: iteration order feeds `update`/`absorb`; upstream dict.
    pub(crate) descs: IndexMap<DescKey, ()>,
    /// RPython `self.read_locations = {}` (description.py:80).
    pub(crate) read_locations: IndexMap<super::bookkeeper::PositionKey, ()>,
    /// RPython `self.attrs = {}` (description.py).
    pub(crate) attrs: IndexMap<String, SomeValue>,
}

impl FrozenAttrFamily {
    /// RPython `FrozenAttrFamily.__init__(desc)` (description.py).
    pub(crate) fn new(desc: DescKey) -> Self {
        let mut descs = IndexMap::new();
        descs.insert(desc, ());
        FrozenAttrFamily {
            descs,
            read_locations: IndexMap::new(),
            attrs: IndexMap::new(),
        }
    }

    /// RPython `FrozenAttrFamily.update(other)` (description.py).
    pub fn update(&mut self, other: &FrozenAttrFamily) {
        for (k, v) in &other.descs {
            let _: () = *v;
            self.descs.insert(*k, ());
        }
        for (k, v) in &other.read_locations {
            let _: () = *v;
            self.read_locations.insert(k.clone(), ());
        }
        for (k, v) in &other.attrs {
            self.attrs.insert(k.clone(), v.clone());
        }
    }

    /// RPython `FrozenAttrFamily.absorb = update` (description.py).
    pub fn absorb(&mut self, other: &FrozenAttrFamily) {
        self.update(other);
    }

    /// RPython `FrozenAttrFamily.get_s_value(attrname)`
    /// (description.py).
    pub fn get_s_value(&self, attrname: &str) -> SomeValue {
        match self.attrs.get(attrname) {
            Some(v) => v.clone(),
            None => s_impossible_value(),
        }
    }

    /// RPython `FrozenAttrFamily.set_s_value(attrname, s_value)`
    /// (description.py).
    pub fn set_s_value(&mut self, attrname: impl Into<String>, s_value: SomeValue) {
        self.attrs.insert(attrname.into(), s_value);
    }
}

impl SharedUnionFindInfo for FrozenAttrFamily {
    fn absorb_shared(this: &Rc<RefCell<Self>>, other: &Rc<RefCell<Self>>) {
        this.borrow_mut().absorb(&other.borrow());
    }
}

/// RPython `class ClassAttrFamily(object)` (description.py).
///
/// "A family of ClassDesc objects that have common 'getattr' sites
/// for a given attribute name."
#[derive(Debug)]
pub struct ClassAttrFamily {
    /// RPython `self.descs = {desc: True}` (description.py:114).
    /// `IndexMap`: iteration order feeds `update`/`absorb` s_value union;
    /// upstream dict.
    pub(crate) descs: IndexMap<DescKey, ()>,
    /// RPython `self.read_locations = {}` (description.py:115).
    pub(crate) read_locations: IndexMap<super::bookkeeper::PositionKey, ()>,
    /// RPython `self.s_value = s_ImpossibleValue` (description.py).
    pub(crate) s_value: SomeValue,
    /// Upstream sets this dynamically in
    /// `rpython.rtyper.normalizecalls.merge_classpbc_getattr_into_classdef`
    /// (normalizecalls.py) — Python attaches it to the live family
    /// instance after computing the common base of `descs`. The Rust
    /// port stores it as a real field that defaults to `None` and is
    /// populated by [`crate::translator::rtyper::normalizecalls::
    /// merge_classpbc_getattr_into_classdef`]. Consumed by
    /// `ClassesPBCRepr.get_access_set` (rpbc.py) to look up the
    /// `ClassRepr` that hosts the shared vtable slot for `attrname`.
    pub(crate) commonbase: Option<std::rc::Rc<std::cell::RefCell<super::classdesc::ClassDef>>>,
}

impl ClassAttrFamily {
    /// RPython `ClassAttrFamily.__init__(desc)` (description.py).
    pub(crate) fn new(desc: DescKey) -> Self {
        let mut descs = IndexMap::new();
        descs.insert(desc, ());
        ClassAttrFamily {
            descs,
            read_locations: IndexMap::new(),
            s_value: s_impossible_value(),
            commonbase: None,
        }
    }

    /// RPython `ClassAttrFamily.update(other)` (description.py).
    ///
    /// Returns `Result<(), UnionError>` because the attribute `union`
    /// can fail (`UnionError` bubbles out of any pair-union branch).
    pub fn update(&mut self, other: &ClassAttrFamily) -> Result<(), super::model::UnionError> {
        for (k, v) in &other.descs {
            let _: () = *v;
            self.descs.insert(*k, ());
        }
        for (k, v) in &other.read_locations {
            let _: () = *v;
            self.read_locations.insert(k.clone(), ());
        }
        self.s_value = union(&self.s_value, &other.s_value)?;
        Ok(())
    }

    /// RPython `ClassAttrFamily.absorb = update` (description.py).
    pub fn absorb(&mut self, other: &ClassAttrFamily) -> Result<(), super::model::UnionError> {
        self.update(other)
    }

    /// RPython `ClassAttrFamily.get_s_value(attrname)`
    /// (description.py). `attrname` is carried explicitly by
    /// upstream for interface symmetry with `FrozenAttrFamily`, though
    /// it is ignored in favour of the single-attribute
    /// `self.s_value`.
    pub fn get_s_value(&self, _attrname: &str) -> SomeValue {
        self.s_value.clone()
    }

    /// RPython `ClassAttrFamily.set_s_value(attrname, s_value)`
    /// (description.py).
    pub fn set_s_value(&mut self, _attrname: &str, s_value: SomeValue) {
        self.s_value = s_value;
    }
}

impl SharedUnionFindInfo for ClassAttrFamily {
    fn absorb_shared(this: &Rc<RefCell<Self>>, other: &Rc<RefCell<Self>>) {
        // `absorb = update` (description.py). `update` propagates a
        // `UnionError`; `UnionFindInfo` has no Result channel, so we
        // swallow here — the error surfaces at the next
        // `get_s_value` / set_s_value consumer if the value becomes
        // malformed.
        let _ = this.borrow_mut().absorb(&other.borrow());
    }
}

// Desc + FunctionDesc (description.py).

/// RPython `class Desc(object)` (description.py).
///
/// Base class for every "description" the bookkeeper interns. Rust has
/// no single inheritance, so the subclass-specific state lives on
/// [`FunctionDesc`] / [`MethodDesc`] / [`FrozenDesc`] /
/// [`MethodOfFrozenDesc`] (commits 2-3) which each wrap a `Desc` via
/// composition. Upstream-facing methods `querycallfamily` /
/// `getcallfamily` / `mergecallfamilies` / `queryattrfamily` /
/// `bind_under` / `simplify_desc_set` live here because upstream
/// dispatches them on every `Desc` instance.
#[derive(Debug)]
pub struct Desc {
    /// Upstream identity key used by the bookkeeper's UnionFind
    /// tables. Python uses the Desc object itself; Rust assigns a
    /// stable key at construction time so `&self` methods can still
    /// address the same partition.
    pub(crate) identity: DescKey,
    /// RPython `self.bookkeeper` (description.py:136).
    pub bookkeeper: Rc<Bookkeeper>,
    /// RPython `self.pyobj` (description.py:138). `None` matches
    /// upstream's `pyobj=None` default.
    pub pyobj: Option<HostObject>,
    /// Interned host instance for `bookkeeper.py` `immutablevalue`
    /// user-instance arm (`ClassDef.see_instance` keys `Hashable(x)`).
    /// Empty dict; not a copy of the Desc `__dict__`.
    host_instance: OnceCell<HostObject>,
}

impl Desc {
    /// RPython `Desc.__init__(bookkeeper, pyobj=None)`
    /// (description.py).
    pub fn new(bookkeeper: Rc<Bookkeeper>, pyobj: Option<HostObject>) -> Self {
        Desc {
            identity: alloc_desc_key(),
            bookkeeper,
            pyobj,
            host_instance: OnceCell::new(),
        }
    }

    fn intern_host_instance(&self, class: HostObject) -> HostObject {
        self.host_instance
            .get_or_init(|| HostObject::new_instance(class, vec![]))
            .clone()
    }

    /// RPython `Desc.querycallfamily()` (description.py).
    ///
    pub fn querycallfamily(&self) -> Option<Rc<RefCell<CallFamily>>> {
        self.bookkeeper
            .pbc_maximal_call_families
            .borrow_mut()
            .get(&self.identity)
            .cloned()
    }

    /// RPython `Desc.getcallfamily()` (description.py).
    ///
    pub fn getcallfamily(&self) -> Result<Rc<RefCell<CallFamily>>, AnnotatorError> {
        let mut families = self.bookkeeper.pbc_maximal_call_families.borrow_mut();
        let rep = families.find_rep(self.identity);
        Ok(families
            .get(&rep)
            .cloned()
            .expect("UnionFind.find_rep() must materialize a CallFamily"))
    }

    /// RPython `Desc.mergecallfamilies(*others)` (description.py).
    ///
    pub fn mergecallfamilies(&self, others: &[&Desc]) -> Result<bool, AnnotatorError> {
        if others.is_empty() {
            return Ok(false);
        }
        let mut changed = false;
        let mut families = self.bookkeeper.pbc_maximal_call_families.borrow_mut();
        let mut rep = families.find_rep(self.identity);
        for desc in others {
            let (changed1, new_rep) = families.union(rep, desc.identity);
            changed |= changed1;
            rep = new_rep;
        }
        Ok(changed)
    }

    /// The tail the three `consider_call_site`s share (description.py):
    /// `family.calltable_add_row(shape, row)`, then
    /// `descs[0].mergecallfamilies(*descs[1:])`.
    ///
    /// `row` is empty when every member is
    /// [`FunctionDesc::fnptr_member_substituted`]; `normalize_calltable_row_*`
    /// needs a graph, so no row is recorded then. The merge does not depend
    /// on the row.
    fn record_call_site(
        &self,
        others: &[&Desc],
        shape: CallShape,
        row: CallTableRow,
    ) -> Result<(), AnnotatorError> {
        if !row.is_empty() {
            let family = self.getcallfamily()?;
            let added = family
                .borrow_mut()
                .calltable_add_row(shape.clone(), row.clone());
            if let Some(annotator) = self.bookkeeper.try_annotator()
                && let Some(journal) = annotator.calltable_journal.borrow_mut().as_mut()
            {
                journal.note(ConsideredRow {
                    head: self.identity,
                    shape,
                    row,
                    added,
                });
            }
        }
        self.mergecallfamilies(others)?;
        Ok(())
    }

    /// RPython `Desc.queryattrfamily()` (description.py).
    ///
    /// Base implementation returns `None` — upstream overrides on
    /// [`FrozenDesc`] / `ClassDesc` (commits 3+).
    pub fn queryattrfamily(&self) -> Option<()> {
        None
    }
}

/// RPython `Desc.simplify_desc_set(descs)` — `@staticmethod` base
/// (description.py). No-op; only [`MethodDesc::simplify_desc_set`]
/// overrides it. Dispatched polymorphically from
/// [`super::model::SomePBC::simplify`].
pub(crate) fn simplify_desc_set_default(
    _descs: &mut std::collections::BTreeMap<DescKey, DescEntry>,
) {
}

/// TODO: single-inheritance Desc hierarchy in Rust.
///
/// Upstream `rpython/annotator/description.py` + `classdesc.py` define
/// `FunctionDesc / MethodDesc / ClassDesc / FrozenDesc /
/// MethodOfFrozenDesc / MemoDesc` as subclasses of a common `Desc`
/// base. Python `isinstance(desc, FunctionDesc)` branches at every
/// bookkeeper callsite. The Rust port uses composition — each subclass
/// wraps [`Desc`] as a `base` field — so the common storage shape for
/// `bookkeeper.descs` needs a discriminated container. [`DescEntry`]
/// is that container: one variant per upstream subclass, each
/// variant holding `Rc<RefCell<SubclassDesc>>`. Identity (upstream
/// `desc is other_desc`) routes through [`DescEntry::desc_key`] which
/// returns the inner `Rc::as_ptr` identity.
///
/// Callsite mapping (upstream → Rust):
/// * `isinstance(desc, FunctionDesc)` →
///   `matches!(entry, DescEntry::Func(_))` (the `Func` variant holds
///   both a plain function and a memo desc)
/// * `desc.pycall(...)` → per-variant dispatch via `match entry { ... }`
/// * `bookkeeper.descs[pyobj] = result` →
///   `bookkeeper.descs.insert(pyobj, entry)`
#[derive(Clone, Debug)]
pub enum DescEntry {
    /// upstream `FunctionDesc` (description.py) and its subclass
    /// `MemoDesc` (description.py), unified into one variant.
    ///
    /// `isinstance(desc, FunctionDesc)` is true for both, so the two
    /// must never diverge at a use site. Folding them behind the opaque
    /// [`FuncDescEntry`] makes the wrapped `FunctionDesc` reachable only
    /// via [`FuncDescEntry::func`] (memo-aware): a single `Func` match
    /// arm covers both cases, so no consumer can branch on the plain
    /// function and silently skip a memo one. `getKind` keeps them
    /// distinct via [`FuncDescEntry::is_memo`] (model.py:560-566).
    Func(FuncDescEntry),
    /// upstream `MethodDesc` — description.py.
    Method(Rc<RefCell<MethodDesc>>),
    /// upstream `FrozenDesc` — description.py.
    Frozen(Rc<RefCell<FrozenDesc>>),
    /// upstream `MethodOfFrozenDesc` — description.py.
    MethodOfFrozen(Rc<RefCell<MethodOfFrozenDesc>>),
    /// upstream `ClassDesc` — classdesc.py. The full
    /// `__init__` body is ported at [`super::classdesc::ClassDesc::new`];
    /// [`super::classdesc::ClassDesc::new_shell`] is the test-only
    /// shell that skips mixin resolution and `add_source_attribute`.
    Class(Rc<RefCell<super::classdesc::ClassDesc>>),
}

/// The `FunctionDesc`-or-`MemoDesc` payload of [`DescEntry::Func`].
///
/// `MemoDesc(FunctionDesc)` is a one-method-override subclass upstream
/// (only `pycall` differs; description.py), and
/// `isinstance(desc, FunctionDesc)` is true for it. Modelling the pair
/// as one value with a private `inner` means the wrapped `FunctionDesc`
/// is reachable only through [`func`](Self::func), which yields the
/// memo's base for the memo case. A FunctionDesc-keyed path therefore
/// cannot match the plain case and forget the memo case — the defect
/// the rtyper repr / signature / call-family / lost-method paths
/// previously carried.
///
/// Encoding rationale — why one opaque variant, not two, a trait object,
/// or a memo flag on FunctionDesc. RPython tests the desc class two
/// different ways and the encoding must satisfy both:
///   * `getKind` keys on the exact `desc.__class__` (model.py) and
///     raises "mixing several kinds of PBCs" on a heterogeneous set
///     (model.py:564-565). MemoDesc must therefore stay a *distinct*
///     kind: a memo flag on FunctionDesc would make a Function+Memo PBC
///     pass the mix check it has to fail. `kind()` (→ `DescKind::Memo`)
///     is that exact-class projection.
///   * `rtyper_makerepr` dispatches on `issubclass(kind, FunctionDesc)`
///     (rpbc.py), true for MemoDesc. `func()` / `as_function()` are
///     that subtype view — both cases resolve to a FunctionDesc.
///
/// `consider_call_site` / `simplify_desc_set` are @staticmethods invoked
/// on the kind class, not the instance (model.py:574,578); the enum
/// `match` is that class-keyed dispatch. A `dyn Desc` trait object would
/// model instance-virtual dispatch (the wrong axis here), would still
/// need a kind discriminant to implement getKind, and would forfeit the
/// exhaustiveness the closed Desc set gets from an enum. Hence: keep the
/// enum, fold the two function kinds into one `Func` whose sole
/// FunctionDesc accessor `func()` is memo-aware, and carry the
/// exact-class split in `is_memo()` / `kind()`.
#[derive(Clone, Debug)]
pub struct FuncDescEntry {
    inner: FuncDescInner,
}

#[derive(Clone, Debug)]
enum FuncDescInner {
    /// a `FunctionDesc` whose specializer is not `memo`.
    Plain(Rc<RefCell<FunctionDesc>>),
    /// a `MemoDesc` (description.py) wrapping its base `FunctionDesc`.
    Memo(Rc<RefCell<MemoDesc>>),
}

impl FuncDescEntry {
    /// Wrap a plain `FunctionDesc`.
    pub(crate) fn plain(rc: Rc<RefCell<FunctionDesc>>) -> Self {
        FuncDescEntry {
            inner: FuncDescInner::Plain(rc),
        }
    }

    /// Wrap a `MemoDesc`.
    ///
    /// Upstream `MemoDesc(FunctionDesc)` (description.py) is one
    /// object with one identity. The Rust port decomposes it into this
    /// wrapper plus a *private* inner base `FunctionDesc` (minted only
    /// inside `newfuncdesc` and never registered on its own).  Both
    /// `desc_key()` and
    /// `rowkey()` now read that inner `base.identity`, so the PBC set,
    /// the methoddesc cache key, the call family and the call table all
    /// key on the FunctionDesc's single stable identity — matching
    /// upstream where the MemoDesc *is* the FunctionDesc (`rowkey()`
    /// returns `self`, description.py).  No slaving needed.
    pub(crate) fn memo(rc: Rc<RefCell<MemoDesc>>) -> Self {
        FuncDescEntry {
            inner: FuncDescInner::Memo(rc),
        }
    }

    /// The underlying `FunctionDesc` — the `isinstance(desc,
    /// FunctionDesc)` view. For a `MemoDesc` this is its wrapped base
    /// (description.py `MemoDesc(FunctionDesc)`).
    pub(crate) fn func(&self) -> Rc<RefCell<FunctionDesc>> {
        match &self.inner {
            FuncDescInner::Plain(rc) => rc.clone(),
            FuncDescInner::Memo(rc) => rc.borrow().base.clone(),
        }
    }

    /// `isinstance(desc, MemoDesc)` — true only for the memo subclass.
    pub(crate) fn is_memo(&self) -> bool {
        matches!(self.inner, FuncDescInner::Memo(_))
    }

    /// The `MemoDesc` when this is one, for memo-specific dispatch
    /// (`MemoDesc.pycall`).
    pub(crate) fn as_memo(&self) -> Option<Rc<RefCell<MemoDesc>>> {
        match &self.inner {
            FuncDescInner::Memo(rc) => Some(rc.clone()),
            FuncDescInner::Plain(_) => None,
        }
    }

    /// `type(desc)` projection. A memo desc is a distinct kind upstream
    /// (`getKind` keys on `desc.__class__`).
    pub(crate) fn kind(&self) -> super::model::DescKind {
        if self.is_memo() {
            super::model::DescKind::Memo
        } else {
            super::model::DescKind::Function
        }
    }

    /// `id(desc)` — the identity of the actual desc object (the
    /// `MemoDesc` itself for a memo, not its base).  Reads the stored
    /// monotonic `base.identity` rather than `Rc::as_ptr`, so the key —
    /// and the ordering of every table keyed on it — is reproducible.
    /// For a memo, `memo()` slaves the inner base's identity to the
    /// MemoDesc, so both views coincide on one stable id.
    pub(crate) fn desc_key(&self) -> DescKey {
        match &self.inner {
            FuncDescInner::Plain(rc) => rc.borrow().base.identity,
            FuncDescInner::Memo(rc) => rc.borrow().base.borrow().base.identity,
        }
    }

    /// `desc.pyobj` — the wrapped host function object.
    pub(crate) fn pyobj(&self) -> Option<HostObject> {
        match &self.inner {
            FuncDescInner::Plain(rc) => rc.borrow().base.pyobj.clone(),
            FuncDescInner::Memo(rc) => rc.borrow().base.borrow().base.pyobj.clone(),
        }
    }
}

impl DescEntry {
    /// Wrap a plain `FunctionDesc` as a [`DescEntry::Func`].
    pub(crate) fn function(rc: Rc<RefCell<FunctionDesc>>) -> Self {
        DescEntry::Func(FuncDescEntry::plain(rc))
    }

    /// Wrap a `MemoDesc` as a [`DescEntry::Func`].
    pub(crate) fn memo(rc: Rc<RefCell<MemoDesc>>) -> Self {
        DescEntry::Func(FuncDescEntry::memo(rc))
    }

    /// RPython `id(desc)` — identity handle.  Used as the dict key by
    /// `CallFamily.descs`, `FrozenAttrFamily.descs`,
    /// `ClassAttrFamily.descs`, and the `SomePBC.descriptions` set.
    /// Reads each desc's stored monotonic identity rather than
    /// `Rc::as_ptr`, so those tables order reproducibly across runs.
    pub(crate) fn desc_key(&self) -> DescKey {
        match self {
            DescEntry::Func(fe) => fe.desc_key(),
            DescEntry::Method(rc) => rc.borrow().base.identity,
            DescEntry::Frozen(rc) => rc.borrow().base.identity,
            DescEntry::MethodOfFrozen(rc) => rc.borrow().base.identity,
            DescEntry::Class(rc) => rc.borrow().identity,
        }
    }

    /// RPython `desc.pyobj` — the wrapped host object. FunctionDesc /
    /// FrozenDesc / ClassDesc all carry one. MethodDesc /
    /// MethodOfFrozenDesc return `None` (upstream `MethodDesc.pyobj is
    /// None`).
    pub(crate) fn pyobj(&self) -> Option<HostObject> {
        match self {
            DescEntry::Func(fe) => fe.pyobj(),
            DescEntry::Method(_) => None,
            DescEntry::Frozen(rc) => rc.borrow().base.pyobj.clone(),
            DescEntry::MethodOfFrozen(_) => None,
            DescEntry::Class(rc) => Some(rc.borrow().pyobj.clone()),
        }
    }

    /// Upstream `desc.pyobj` as a [`ConstValue`], the value
    /// `SomePBC.__init__` stores on `self.const` when the PBC has a
    /// single description (`model.py`). HostObject descs wrap
    /// [`Self::pyobj`]; a Repr frozen desc answers with the stored
    /// `ConstValue::Repr`.
    pub(crate) fn pyobj_const(&self) -> Option<ConstValue> {
        match self {
            DescEntry::Frozen(rc) => {
                let fd = rc.borrow();
                if let Some(value) = fd.const_value.clone() {
                    Some(value)
                } else {
                    fd.base.pyobj.clone().map(ConstValue::HostObject)
                }
            }
            _ => self.pyobj().map(ConstValue::HostObject),
        }
    }

    /// RPython `desc.knowntype` — the live Python type object each Desc
    /// subclass stores (`description.py` / `classdesc.py`).
    pub(crate) fn knowntype(&self) -> super::model::KnownType {
        match self {
            DescEntry::Func(_) => super::model::KnownType::FunctionType,
            DescEntry::Method(_) | DescEntry::MethodOfFrozen(_) => {
                super::model::KnownType::MethodType
            }
            DescEntry::Class(_) => super::model::KnownType::Type,
            // `FrozenDesc.knowntype = new_or_old_class(pyobj)` is the
            // frozen object's class; residual until that class is a
            // [`KnownType`] tag.
            DescEntry::Frozen(_) => super::model::KnownType::Other,
        }
    }

    /// RPython `type(desc)` classifier — maps enum variants back to
    /// the [`super::model::DescKind`] used by
    /// [`super::model::SomePBC::getKind`] (model.py).
    pub(crate) fn kind(&self) -> super::model::DescKind {
        match self {
            // upstream `getKind` keys on `desc.__class__`: a MemoDesc is
            // a distinct kind (mixing with FunctionDesc → "mixing several
            // kinds of PBCs"). `consider_call_site` / `simplify_desc_set`
            // are inherited from FunctionDesc, so a homogeneous memo PBC
            // routes through the Function path (see `SomePBC::simplify` /
            // `consider_call_site`).
            DescEntry::Func(fe) => fe.kind(),
            DescEntry::Method(_) => super::model::DescKind::Method,
            DescEntry::Class(_) => super::model::DescKind::Class,
            DescEntry::Frozen(_) => super::model::DescKind::Frozen,
            DescEntry::MethodOfFrozen(_) => super::model::DescKind::MethodOfFrozen,
        }
    }

    /// RPython `Desc.bind_under(classdef, name)` (description.py,
    /// 350-355, 447-449).
    ///
    /// Default: return self (Desc.bind_under on Frozen/Class/MethodOfFrozen).
    /// Function: delegate to `FunctionDesc.bind_under` → `MethodDesc`.
    /// Method: warn + re-bind via `funcdesc.bind_under`.
    pub(crate) fn bind_under(
        &self,
        classdef: &Rc<RefCell<super::classdesc::ClassDef>>,
        name: &str,
    ) -> DescEntry {
        match self {
            // MemoDesc inherits `FunctionDesc.bind_under`; passing the
            // whole `FuncDescEntry` keeps a memo's exact identity in the
            // resulting `MethodDesc.funcdesc` (upstream the bound `self`
            // is the MemoDesc, which is-a FunctionDesc).
            DescEntry::Func(fe) => DescEntry::Method(FunctionDesc::bind_under(fe, classdef, name)),
            DescEntry::Method(md) => DescEntry::Method(md.borrow().bind_under(classdef, name)),
            // upstream: `Desc.bind_under` default = `return self`.
            DescEntry::Frozen(_) | DescEntry::MethodOfFrozen(_) | DescEntry::Class(_) => {
                self.clone()
            }
        }
    }

    /// RPython `desc.s_read_attribute(name)` dispatch — mirrors the
    /// upstream polymorphism where `FrozenDesc` / `ClassDesc` define
    /// the method and the remaining subclasses leave it absent
    /// (upstream raises `AttributeError` at the Python level when
    /// reached). `pbc_getattr` (bookkeeper.py, 475) consumes the
    /// result directly so the contract here is:
    ///
    /// * `Frozen(fd)` → [`FrozenDesc::s_read_attribute`] (description.py)
    /// * `Class(cd)` → [`super::classdesc::ClassDesc::s_read_attribute`] (classdesc.py)
    /// * Function / Method / MethodOfFrozen → `AnnotatorError` matching
    ///   upstream's "no s_read_attribute on this Desc" AttributeError.
    pub(crate) fn s_read_attribute(
        &self,
        name: &str,
    ) -> Result<super::model::SomeValue, AnnotatorError> {
        match self {
            DescEntry::Frozen(rc) => rc.borrow().s_read_attribute(name),
            DescEntry::Class(rc) => super::classdesc::ClassDesc::s_read_attribute(rc, name),
            DescEntry::Func(_) | DescEntry::Method(_) | DescEntry::MethodOfFrozen(_) => {
                Err(AnnotatorError::new(format!(
                    "AttributeError: {:?} has no s_read_attribute (pbc_getattr of {:?})",
                    self.kind(),
                    name
                )))
            }
        }
    }

    /// RPython `desc.get_call_parameters(args_s)` polymorphism as used
    /// by `annrpython.py`. Upstream calls the method directly on the
    /// descriptor object; only `FunctionDesc` implements it, so reaching
    /// any other variant is the Python-level "missing attribute"
    /// condition rather than a Rust-specific type assertion.
    pub(crate) fn get_call_parameters(
        &self,
        args_s: Vec<super::model::SomeValue>,
    ) -> Result<(Rc<PyGraph>, Vec<Option<super::model::SomeValue>>), AnnotatorError> {
        match self {
            // MemoDesc inherits `get_call_parameters` from FunctionDesc;
            // `func()` is the base FunctionDesc for the memo case.
            DescEntry::Func(fe) => fe.func().borrow().get_call_parameters(args_s),
            DescEntry::Method(_)
            | DescEntry::Frozen(_)
            | DescEntry::MethodOfFrozen(_)
            | DescEntry::Class(_) => Err(AnnotatorError::new(format!(
                "AttributeError: {:?} has no get_call_parameters",
                self.kind()
            ))),
        }
    }

    /// RPython `desc.create_new_attribute(name, value)` polymorphism as
    /// used by `MemoTable.finish` (specialize.py). Both `FrozenDesc`
    /// (description.py) and `ClassDesc` (classdesc.py) define it;
    /// every other desc kind raising at the Python level is surfaced as
    /// an [`AnnotatorError`] (a memo argument set must be frozen PBCs or
    /// classes).
    pub(crate) fn create_new_attribute(
        &self,
        name: &str,
        value: ConstValue,
    ) -> Result<(), AnnotatorError> {
        match self {
            DescEntry::Frozen(rc) => rc.borrow().create_new_attribute(name, value),
            DescEntry::Class(rc) => rc.borrow_mut().create_new_attribute(name, value),
            _ => Err(AnnotatorError::new(format!(
                "{:?} has no create_new_attribute (memo arg must be a frozen PBC or a class)",
                self.kind()
            ))),
        }
    }

    /// The `isinstance(desc, FunctionDesc)` view: the underlying
    /// `FunctionDesc` for either a plain function or a memo (its base).
    /// Returns `None` for the non-function variants.
    pub(crate) fn as_function(&self) -> Option<Rc<RefCell<FunctionDesc>>> {
        match self {
            DescEntry::Func(fe) => Some(fe.func()),
            _ => None,
        }
    }

    /// The [`FuncDescEntry`] when this is a function/memo desc, for
    /// memo-aware dispatch (e.g. `is_memo()` / `as_memo()` /
    /// `MemoDesc.pycall`).
    pub(crate) fn as_func_entry(&self) -> Option<&FuncDescEntry> {
        match self {
            DescEntry::Func(fe) => Some(fe),
            _ => None,
        }
    }
    pub(crate) fn as_class(&self) -> Option<Rc<RefCell<super::classdesc::ClassDesc>>> {
        match self {
            DescEntry::Class(rc) => Some(rc.clone()),
            _ => None,
        }
    }
    pub(crate) fn as_frozen(&self) -> Option<Rc<RefCell<FrozenDesc>>> {
        match self {
            DescEntry::Frozen(rc) => Some(rc.clone()),
            _ => None,
        }
    }
    pub(crate) fn as_method(&self) -> Option<Rc<RefCell<MethodDesc>>> {
        match self {
            DescEntry::Method(rc) => Some(rc.clone()),
            _ => None,
        }
    }
    pub(crate) fn as_method_of_frozen(&self) -> Option<Rc<RefCell<MethodOfFrozenDesc>>> {
        match self {
            DescEntry::MethodOfFrozen(rc) => Some(rc.clone()),
            _ => None,
        }
    }

    /// Family-path leftover substituted this function member from the
    /// fn-pointer signature. Direct calls do not set the flag.
    /// A MethodDesc / MethodOfFrozenDesc follows its `funcdesc`.
    pub(crate) fn fnptr_member_substituted(&self) -> bool {
        match self {
            DescEntry::Func(fe) => fe.func().borrow().fnptr_member_substituted(),
            DescEntry::Method(rc) => {
                let fd = rc.borrow().funcdesc.func();
                fd.borrow().fnptr_member_substituted()
            }
            DescEntry::MethodOfFrozen(rc) => {
                let fd = rc.borrow().funcdesc.func();
                fd.borrow().fnptr_member_substituted()
            }
            DescEntry::Frozen(_) | DescEntry::Class(_) => false,
        }
    }

    /// The function, or a method's `funcdesc`, has a graph the annotator
    /// holds.
    fn has_annotated_graph(&self) -> bool {
        match self {
            DescEntry::Func(fe) => fe.func().borrow().has_annotated_graph(),
            DescEntry::Method(rc) => {
                let fd = rc.borrow().funcdesc.func();
                fd.borrow().has_annotated_graph()
            }
            DescEntry::MethodOfFrozen(rc) => {
                let fd = rc.borrow().funcdesc.func();
                fd.borrow().has_annotated_graph()
            }
            DescEntry::Frozen(_) | DescEntry::Class(_) => false,
        }
    }

    /// Upstream `desc.get_graph(args, op)` polymorphic dispatch used by
    /// `build_calltable_row` (description.py).
    pub(crate) fn get_graph(
        &self,
        args: &ArgumentsForTranslation,
        op_key: Option<PositionKey>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        match self {
            DescEntry::Func(fe) => fe.func().borrow().get_graph(args, op_key),
            DescEntry::Method(rc) => rc.borrow().get_graph(args, op_key),
            DescEntry::MethodOfFrozen(rc) => rc.borrow().get_graph(args, op_key),
            DescEntry::Frozen(_) | DescEntry::Class(_) => Err(AnnotatorError::new(format!(
                "{:?} has no get_graph() for build_calltable_row",
                self.kind()
            ))),
        }
    }

    /// Upstream `desc.rowkey()` polymorphic dispatch used by
    /// `build_calltable_row` (description.py).
    pub(crate) fn rowkey(&self) -> Result<DescKey, AnnotatorError> {
        match self {
            // rowkey is a FunctionDesc-level key by design: upstream
            // "call families and call tables ... always contain
            // FunctionDescs, not MethodDescs" (description.py), so
            // MethodDesc / MethodOfFrozenDesc rowkey() return their
            // funcdesc (description.py). For a plain function
            // rowkey is the FunctionDesc itself; for a memo it is the
            // MemoDesc (it *is* a FunctionDesc and inherits `rowkey()`
            // returns `self`, description.py). `func()` reads the
            // inner base, whose `identity` is slaved to the MemoDesc in
            // `FuncDescEntry::memo`, so this returns the MemoDesc identity
            // for a memo — the same identity `desc_key()` reports.
            DescEntry::Func(fe) => Ok(FunctionDesc::rowkey(&fe.func())),
            DescEntry::Method(rc) => Ok(rc.borrow().rowkey()),
            DescEntry::MethodOfFrozen(rc) => Ok(rc.borrow().rowkey()),
            DescEntry::Frozen(_) | DescEntry::Class(_) => Err(AnnotatorError::new(format!(
                "{:?} has no rowkey() for build_calltable_row",
                self.kind()
            ))),
        }
    }
}

/// Identity equality — two [`DescEntry`]s are equal iff they wrap the
/// same underlying `Rc`. Upstream `desc is other_desc`.
impl PartialEq for DescEntry {
    fn eq(&self, other: &Self) -> bool {
        self.desc_key() == other.desc_key()
    }
}

impl Eq for DescEntry {}

/// Process-wide intern of the Desc class objects used by
/// `bookkeeper.py` `immutablevalue` (`getuniqueclassdef(x.__class__)`).
/// One `HostObject::new_class` per upstream class, including the `Desc`
/// base and `MemoDesc`. Not in `HOST_ENV`; empty class dicts.
struct DescHostClasses {
    function: HostObject,
    memo: HostObject,
    method: HostObject,
    frozen: HostObject,
    method_of_frozen: HostObject,
    class_desc: HostObject,
}

static DESC_HOST_CLASSES: LazyLock<DescHostClasses> = LazyLock::new(|| {
    let desc = HostObject::new_class("rpython.annotator.description.Desc", vec![]);
    let function = HostObject::new_class(
        "rpython.annotator.description.FunctionDesc",
        vec![desc.clone()],
    );
    let memo = HostObject::new_class(
        "rpython.annotator.description.MemoDesc",
        vec![function.clone()],
    );
    let method = HostObject::new_class(
        "rpython.annotator.description.MethodDesc",
        vec![desc.clone()],
    );
    let frozen = HostObject::new_class(
        "rpython.annotator.description.FrozenDesc",
        vec![desc.clone()],
    );
    let method_of_frozen = HostObject::new_class(
        "rpython.annotator.description.MethodOfFrozenDesc",
        vec![desc.clone()],
    );
    let class_desc = HostObject::new_class("rpython.annotator.classdesc.ClassDesc", vec![desc]);
    DescHostClasses {
        function,
        memo,
        method,
        frozen,
        method_of_frozen,
        class_desc,
    }
});

/// Host class of this desc variant (`x.__class__` for
/// `bookkeeper.py` `immutablevalue`).
pub(crate) fn desc_host_class(entry: &DescEntry) -> HostObject {
    match entry {
        DescEntry::Func(fe) if fe.is_memo() => DESC_HOST_CLASSES.memo.clone(),
        DescEntry::Func(_) => DESC_HOST_CLASSES.function.clone(),
        DescEntry::Method(_) => DESC_HOST_CLASSES.method.clone(),
        DescEntry::Frozen(_) => DESC_HOST_CLASSES.frozen.clone(),
        DescEntry::MethodOfFrozen(_) => DESC_HOST_CLASSES.method_of_frozen.clone(),
        DescEntry::Class(_) => DESC_HOST_CLASSES.class_desc.clone(),
    }
}

/// Interned empty host instance of [`desc_host_class`] for
/// `ClassDef.see_instance` (`Hashable(x)` / Arc identity).
pub(crate) fn desc_as_host_instance(entry: &DescEntry) -> HostObject {
    let class = desc_host_class(entry);
    match entry {
        DescEntry::Func(fe) => fe.func().borrow().base.intern_host_instance(class),
        DescEntry::Method(rc) => rc.borrow().base.intern_host_instance(class),
        DescEntry::Frozen(rc) => rc.borrow().base.intern_host_instance(class),
        DescEntry::MethodOfFrozen(rc) => rc.borrow().base.intern_host_instance(class),
        DescEntry::Class(rc) => rc.borrow().intern_host_instance(class),
    }
}

/// One CallRegistry spelling recorded on a [`FunctionDesc`]:
/// `segments[skip..]` of a registered key. `skip` is 0 for the key as
/// registered and 1 for its crate-stripped spelling, so both views share
/// the key's storage.
#[derive(Clone, Debug)]
pub(crate) struct FuncobjKey {
    segments: Rc<CallPath>,
    skip: usize,
}

impl FuncobjKey {
    pub(crate) fn as_slice(&self) -> &[String] {
        &self.segments.segments[self.skip..]
    }

    /// CallPath of this recorded spelling (`bookkeeper.py
    /// Bookkeeper.getdesc` / `description.py FunctionDesc`).
    pub(crate) fn call_path(&self) -> crate::parse::CallPath {
        if self.skip == 0 {
            crate::parse::CallPath::clone(&self.segments)
        } else {
            self.segments.with_segments(self.as_slice().iter().cloned())
        }
    }

    /// Crate of this recorded FunDecl spelling (`bookkeeper.py
    /// Bookkeeper.getdesc`). `skip == 1` is the crate-prefixed identity
    /// `record_funcobj_key` stored; `skip == 0` carries a crate only
    /// when the registered path itself is crate-prefixed. The alias
    /// root `crate` is not a crate identity.
    pub(crate) fn crate_root(&self) -> Option<&str> {
        let segs = &self.segments.segments;
        if self.skip == 1 {
            let root = segs.first().map(String::as_str)?;
            return (root != "crate").then_some(root);
        }
        if segs.len() >= 2 {
            let root = segs[0].as_str();
            if root != "crate" && crate::local_crates::is_crate_alias_root(root) {
                return Some(root);
            }
        }
        None
    }

    /// Item path after the crate root of [`Self::crate_root`].
    pub(crate) fn item_after_crate(&self) -> Option<&[String]> {
        self.crate_root()?;
        Some(&self.segments.segments[1..])
    }
}

/// RPython `class FunctionDesc(Desc)` (description.py).
///
/// "The 'FunctionDesc' wraps a Python function or method." Fields
/// match upstream line-by-line. Graph-building / specialization /
/// pycall paths are wired to `RPythonAnnotator.recursivecall`.
#[derive(Debug)]
pub struct FunctionDesc {
    /// Embedded base-class state (description.py `super().__init__`).
    pub base: Desc,
    /// RPython `self.name` (description.py:196).
    pub name: String,
    /// RPython `self.signature` (description.py:197).
    pub signature: Signature,
    /// RPython `self.defaults` (description.py:198) — defaults to an
    /// empty tuple when upstream receives `None`. Stored as
    /// `Vec<Constant>` so `parse_arguments` can call `bookkeeper.
    /// immutablevalue` at use time (matching upstream's deferred
    /// conversion) and `getuniquegraph` can compare against
    /// `PyGraph.defaults` structurally (description.py).
    pub defaults: Vec<Constant>,
    /// RPython `self.specializer` (description.py:202).
    pub specializer: Option<Specializer>,
    /// RPython `self._cache` (description.py:203) — keyed by the
    /// specialization result. Holds only graphs a specializer requested
    /// through [`Self::cachedgraph`]. The lifted LLBC body / bodyless
    /// external is the code object in [`Self::source_graph`], not a cache
    /// entry (`FunctionDesc.getgraphs` / `translator.buildflowgraph`).
    ///
    /// Upstream keys entries with arbitrary Python values
    /// (specializer-dependent). The Rust port mirrors that shape with
    /// [`GraphCacheKey`], which preserves the tuple / `None` /
    /// descriptor / type distinctions used by `specialize.py`.
    /// Values are [`PyGraph`] because
    /// `buildgraph` / `translator.buildflowgraph` produces
    /// `PyGraph` instances; this is what lets `getuniquegraph`
    /// access `graph.signature` / `graph.defaults` for the
    /// description.py comparison.
    pub(crate) cache: RefCell<HashMap<GraphCacheKey, Rc<PyGraph>>>,
    /// Failure of the lift of [`Self::source_graph`]. RPython propagates a
    /// graph-construction error out of `cachedgraph -> buildgraph`; the
    /// lift runs outside `buildgraph`, so cache misses surface the recorded
    /// error here instead of falling through to `buildflowgraph`'s generic
    /// synthetic-function failure.
    pub(crate) lift_error: RefCell<Option<String>>,
    /// Code-object analogue of `translator.buildflowgraph`: a pending
    /// lift, the memoized [`PyGraph`] that lift produced
    /// (`FunctionDesc.buildgraph`), or a bodyless external
    /// (`register_external` / `SomeExternalFunction.call`) carrying its
    /// declared `s_result`. [`Self::source_template`] runs the pending
    /// lift; it never writes `_cache`.
    pub(crate) source_graph: RefCell<Option<SourceGraph>>,
    /// Upstream `self.pyobj._signature_` (description.py:294, :315).
    /// Carried on FunctionDesc rather than HostObject because
    /// `_signature_` is a function-level attribute.
    ///
    /// Stored as a tuple `(params, return)` matching
    /// upstream `_signature_ = ([ParamType], ParamType)`; the inner
    /// vector of [`ParamType`] is consumed by
    /// [`super::signature::enforce_signature_args`].
    pub(crate) annsignature: Option<Rc<AnnSignature>>,
    /// The `Sig` that the first `normalize_args` stores back in
    /// `self.pyobj._annenforceargs_`. Host functions are shared between
    /// threads and annotations are not, so the desc keeps it.
    enforceargs: std::cell::OnceCell<super::signature::Sig>,
    /// CallRegistry keys that name this desc: FunDecl identity and
    /// harvest aliases of the same funcobj (`bookkeeper.py
    /// Bookkeeper.getdesc` of the function object). Empty when the
    /// desc was built without a FunDecl (`FunctionDesc::new` fixtures,
    /// pure host-name stubs).
    pub(crate) funcobj_keys: Vec<FuncobjKey>,
    /// This desc was a harvested fn-pointer family member whose graph
    /// failed to lift or Phase-A annotate. A call through the family
    /// VALUE substitutes [`Self::fnptr_type_result`] and does not raise
    /// into the caller. Direct calls still fail (`cachedgraph`).
    fnptr_member_substituted: Cell<bool>,
    /// A call of this member through the family VALUE failed although
    /// another subject held its annotated graph. Calling it again gives
    /// the same failure, so the substitution is final.
    fnptr_substitution_final: Cell<bool>,
    /// Declared result of the fn-pointer TYPE (`FuncType.RESULT` →
    /// `lltype_to_annotation`). Stamped when the family is harvested: from
    /// the member's source graph (`stamp_fnptr_family_results`), else from
    /// `FunctionEntry.declared_funcptr_type`.
    fnptr_type_result: RefCell<Option<SomeValue>>,
    /// The member's own declared `FuncType`, from the same source.
    fnptr_declared_type: RefCell<Option<crate::translator::rtyper::lltypesystem::lltype::FuncType>>,
}

/// Upstream `_signature_` tuple (params_s, result_s) attached to
/// functions via `@signature(...)`. Stored as a named struct so it
/// can live behind a single `Option<Rc<_>>` field.
pub(crate) struct AnnSignature {
    /// Parameter type declarations — one [`ParamType`] per argument.
    pub params: Vec<ParamType>,
    /// Declared return type.
    pub result: ParamType,
}

impl std::fmt::Debug for AnnSignature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnnSignature")
            .field("params", &self.params.len())
            .field("result", &self.result)
            .finish()
    }
}

/// RPython `build_calltable_row(descs, args, op)` (description.py).
pub fn build_calltable_row(
    descs: &[DescEntry],
    args: &ArgumentsForTranslation,
    op_key: Option<PositionKey>,
) -> Result<CallTableRow, AnnotatorError> {
    let mut row = CallTableRow::new();
    for desc in descs {
        // A substituted member has no graph. The row keeps the others:
        // a family member without a row entry is a hole `LLCallTable.lookup`
        // and `FunctionsPBCRepr.convert_desc` (`rpbc.py`) already accept.
        // The mark dates from the first family call that could not annotate
        // the member; when another subject annotated it since, a call whose
        // only callee it is has that graph as its row.
        if desc.fnptr_member_substituted() && !(descs.len() == 1 && desc.has_annotated_graph()) {
            continue;
        }
        let graph = desc.get_graph(args, op_key.clone())?;
        row.insert(desc.rowkey()?, graph);
    }
    Ok(row)
}

impl FunctionDesc {
    /// RPython `FunctionDesc.__init__(bookkeeper, pyobj, name,
    /// signature, defaults, specializer=None)` (description.py).
    pub fn new(
        bookkeeper: Rc<Bookkeeper>,
        pyobj: Option<HostObject>,
        name: impl Into<String>,
        signature: Signature,
        defaults: Option<Vec<Constant>>,
        specializer: Option<Specializer>,
    ) -> Self {
        FunctionDesc {
            base: Desc::new(bookkeeper, pyobj),
            name: name.into(),
            signature,
            // upstream: `self.defaults = defaults if defaults is not None else ()`.
            defaults: defaults.unwrap_or_default(),
            specializer,
            cache: RefCell::new(HashMap::new()),
            lift_error: RefCell::new(None),
            source_graph: RefCell::new(None),
            annsignature: None,
            enforceargs: std::cell::OnceCell::new(),
            funcobj_keys: Vec::new(),
            fnptr_member_substituted: Cell::new(false),
            fnptr_substitution_final: Cell::new(false),
            fnptr_type_result: RefCell::new(None),
            fnptr_declared_type: RefCell::new(None),
        }
    }

    /// Record a CallRegistry spelling of this funcobj
    /// (`bookkeeper.py Bookkeeper.getdesc`). Identity selection for
    /// function-item constants reads these keys. Stores the registered
    /// path and the crate-stripped spelling
    /// [`crate::local_crates::call_registry_funcobj_spellings_eq`] accepts,
    /// the same set `fn_const_registered_host` and
    /// `CallRegistry::lookup` compare through.
    pub(crate) fn record_funcobj_key(&mut self, path: &Rc<CallPath>) {
        let segments = &path.segments;
        let stripped = crate::local_crates::strip_alias_crate_prefix(segments)
            .filter(|stripped| stripped.as_slice() != &segments[..]);
        if let Some(stripped) = &stripped {
            debug_assert_eq!(stripped.as_slice(), &segments[1..]);
        }
        let skips = [Some(0), stripped.map(|_| 1)];
        for skip in skips.into_iter().flatten() {
            let spelling = &segments[skip..];
            if !self.funcobj_keys.iter().any(|k| k.as_slice() == spelling) {
                self.funcobj_keys.push(FuncobjKey {
                    segments: Rc::clone(path),
                    skip,
                });
            }
        }
    }

    /// `dont_look_inside` (`_jit_look_inside_ = False`) or elidable
    /// (`_elidable_function_`) on this desc's funcobj. Same predicate
    /// `install_source_graph` uses when it installs a bodyless
    /// external as the source template.
    pub(crate) fn residualizes_as_signature_stub(&self) -> bool {
        self.base
            .pyobj
            .as_ref()
            .and_then(HostObject::user_function)
            .is_some_and(|func| {
                residualizes_as_signature_stub(
                    func._jit_look_inside_ == Some(false),
                    func._elidable_function_,
                )
            })
    }

    /// Declared result of a bodyless external (`register_external` /
    /// `SomeExternalFunction.call`). `Some(s)` iff the source-graph
    /// slot is [`SourceGraph::External`]. `cachedgraph` mints a fresh
    /// stub from this value.
    pub(crate) fn residual_signature_result(&self) -> Option<SomeValue> {
        match &*self.source_graph.borrow() {
            Some(SourceGraph::External { s_result, .. }) => Some(s_result.clone()),
            _ => None,
        }
    }

    /// True when this desc already holds a bodyless external
    /// (`SourceGraph::External`). `extregistry.py`
    /// `AutoRegisteringType._register` refuses a second registration
    /// of the same key; later users go through `extregistry.lookup`.
    pub(crate) fn has_external_registration(&self) -> bool {
        matches!(
            &*self.source_graph.borrow(),
            Some(SourceGraph::External { .. })
        )
    }

    /// RPython `FunctionDesc.getgraphs()` (description.py).
    ///
    /// Upstream reads `_cache` alone: it holds exactly the graphs a
    /// specializer requested (`FunctionDesc.cachedgraph`). The lifted
    /// body / bodyless external is the code object in
    /// [`Self::source_template`], not a cache entry.
    pub fn getgraphs(&self) -> Vec<Rc<PyGraph>> {
        self.cache.borrow().values().cloned().collect()
    }

    /// Install a pending lift of the lowered body
    /// (`translator.buildflowgraph` analogue).
    pub(crate) fn set_source_graph(&self, source: SourceGraph) {
        *self.source_graph.borrow_mut() = Some(source);
    }

    /// Install a built template in the code-object slot
    /// (`FunctionDesc.buildgraph` / `translator.buildflowgraph`). Does
    /// not write `_cache`.
    pub(crate) fn install_source_template(&self, pygraph: Rc<PyGraph>) {
        *self.source_graph.borrow_mut() = Some(SourceGraph::Built(pygraph));
    }

    /// Install a bodyless external (`register_external` /
    /// `SomeExternalFunction.call`) as the code-object slot. `s_result`
    /// is the declared result, the same shell the stub's return variable
    /// carries. Publishes `_signature_` through
    /// `publish_residual_result_signature`; does not overwrite an
    /// existing one. Does not write `_cache`.
    ///
    /// `extfunc.py` `register_external` mints one `s_result` per
    /// registration. `extregistry.py` `AutoRegisteringType._register`
    /// raises on a second registration of the same key
    /// (`duplicate extregistry entry`); later users go through
    /// `extregistry.lookup`.
    pub(crate) fn install_external_stub(&mut self, stub: Rc<PyGraph>, s_result: SomeValue) {
        assert!(
            !self.has_external_registration(),
            "duplicate extregistry entry {}",
            self.name
        );
        *self.source_graph.borrow_mut() = Some(SourceGraph::External {
            stub,
            s_result: s_result.clone(),
        });
        crate::translator::rtyper::call_registry::publish_residual_result_signature(self, s_result);
    }

    /// Peek at a built source template without running a pending lift.
    /// Used by identity lookups (`find_entry_with_cached_graph`) that
    /// must not force `translator.buildflowgraph`. A [`SourceGraph::External`]
    /// stub is a built template.
    pub(crate) fn built_source_template(&self) -> Option<Rc<PyGraph>> {
        match &*self.source_graph.borrow() {
            Some(SourceGraph::Built(pygraph)) => Some(pygraph.clone()),
            Some(SourceGraph::External { stub, .. }) => Some(stub.clone()),
            _ => None,
        }
    }

    /// The lifted LLBC body or bodyless external stub that plays the
    /// role of the code object `translator.buildflowgraph` reads
    /// (`FunctionDesc.buildgraph`). Runs a pending lift and memoizes
    /// the product in [`Self::source_graph`]; a lift failure records
    /// `lift_error` and leaves the pending code object in place so a
    /// later `cachedgraph` does not fall through to
    /// `buildflowgraph: missing code object`. Never writes `_cache`. A
    /// [`SourceGraph::External`] stub is a built template.
    pub(crate) fn source_template(&self) -> Option<Rc<PyGraph>> {
        match &*self.source_graph.borrow() {
            Some(SourceGraph::Built(pygraph)) => return Some(pygraph.clone()),
            Some(SourceGraph::External { stub, .. }) => return Some(stub.clone()),
            Some(SourceGraph::Pending(_)) => {}
            None => return None,
        }
        if self.lift_error.borrow().is_some() {
            return None;
        }
        let pending = match &*self.source_graph.borrow() {
            Some(SourceGraph::Pending(build)) => Rc::clone(build),
            _ => return None,
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pending()));
        match outcome {
            Ok(Ok(pygraph)) => {
                *self.source_graph.borrow_mut() = Some(SourceGraph::Built(pygraph.clone()));
                Some(pygraph)
            }
            Ok(Err(message)) => {
                self.record_source_lift_failure(message);
                None
            }
            Err(payload) => {
                let message = panic_payload_text(payload.as_ref())
                    .unwrap_or_else(|| "source lift panicked".to_string());
                self.record_source_lift_failure(message);
                None
            }
        }
    }

    /// Drop a pending lift whose graph nothing asked for. A built
    /// template or bodyless external stays: it is the code object
    /// (`translator.buildflowgraph` / `register_external`).
    pub(crate) fn release_source_graph(&self) {
        let mut slot = self.source_graph.borrow_mut();
        if matches!(&*slot, Some(SourceGraph::Pending(_))) {
            *slot = None;
        }
    }

    /// Record a lift failure to be observed at the same
    /// lazy `cachedgraph` use-site where upstream would run
    /// `buildgraph` and propagate the original construction error.
    pub(crate) fn record_lift_error(&self, message: String) {
        *self.lift_error.borrow_mut() = Some(message);
    }

    fn record_source_lift_failure(&self, message: String) {
        if let (Some(annotator), Some(pyobj)) =
            (self.base.bookkeeper.try_annotator(), &self.base.pyobj)
        {
            annotator
                .translator
                ._lift_errors
                .borrow_mut()
                .insert(pyobj.clone(), message.clone());
        }
        self.record_lift_error(message);
    }

    pub(crate) fn lift_error_message(&self) -> Option<String> {
        self.lift_error.borrow().clone()
    }

    /// A call through the fn-pointer family VALUE typed this member from
    /// the pointer signature, as `SomePtr.call` types a call on
    /// `Ptr(FuncType)` (`llannotation.py`). Upstream decides that per
    /// pointer value, `SomePBC` or `SomePtr`; a mark on one member of a
    /// `SomePBC` has no upstream counterpart. The target is that same
    /// family-level choice.
    pub(crate) fn fnptr_member_substituted(&self) -> bool {
        self.fnptr_member_substituted.get()
    }

    /// Some specialization's start block is in `RPythonAnnotator.annotated`.
    /// A failed subject takes its blocks out again.
    pub(crate) fn has_annotated_graph(&self) -> bool {
        let Some(annotator) = self.base.bookkeeper.try_annotator() else {
            return false;
        };
        let annotated = annotator.annotated.borrow();
        self.cache.borrow().values().any(|pygraph| {
            let start = BlockKey::of(&pygraph.graph.borrow().startblock);
            matches!(annotated.get(&start), Some(Some(_)))
        })
    }

    pub(crate) fn mark_fnptr_member_substituted(&self) {
        self.fnptr_member_substituted.set(true);
    }

    pub(crate) fn clear_fnptr_member_substituted(&self) {
        self.fnptr_member_substituted.set(false);
    }

    pub(crate) fn fnptr_substitution_final(&self) -> bool {
        self.fnptr_substitution_final.get()
    }

    pub(crate) fn make_fnptr_substitution_final(&self) {
        self.fnptr_substitution_final.set(true);
    }

    /// `lltype_to_annotation(FuncType.RESULT)` of the harvested fn-pointer
    /// type (`llannotation.py` `SomePtr.call`).
    pub(crate) fn set_fnptr_type_result(&self, s_result: SomeValue) {
        *self.fnptr_type_result.borrow_mut() = Some(s_result);
    }

    pub(crate) fn fnptr_signature_result(&self) -> SomeValue {
        self.fnptr_type_result
            .borrow()
            .clone()
            .unwrap_or_else(s_impossible_value)
    }

    pub(crate) fn has_fnptr_type_result(&self) -> bool {
        self.fnptr_type_result.borrow().is_some()
    }

    pub(crate) fn set_fnptr_declared_type(
        &self,
        functype: crate::translator::rtyper::lltypesystem::lltype::FuncType,
    ) {
        *self.fnptr_declared_type.borrow_mut() = Some(functype);
    }

    pub(crate) fn fnptr_declared_type(
        &self,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::FuncType> {
        self.fnptr_declared_type.borrow().clone()
    }

    /// RPython `FunctionDesc.rowkey()` (description.py).
    /// Returns self's identity — upstream `return self`.
    pub(crate) fn rowkey(self_rc: &Rc<RefCell<FunctionDesc>>) -> DescKey {
        self_rc.borrow().base.identity
    }

    fn key_to_cache_name(key: &str) -> String {
        let mut out = String::with_capacity(key.len());
        for ch in key.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        out
    }

    fn nameof_const(value: &ConstValue) -> String {
        match value {
            ConstValue::Int(i) => i.to_string(),
            ConstValue::UInt(i) => i.to_string(),
            ConstValue::Int128(i) => i.to_string(),
            ConstValue::UInt128(i) => i.to_string(),
            ConstValue::Long(i) => i.to_string(),
            ConstValue::RInt(c, i, _) => crate::rlib::rarithmetic::rint_value(*c, i).to_string(),
            ConstValue::Bool(b) => {
                if *b {
                    "True".to_string()
                } else {
                    "False".to_string()
                }
            }
            ConstValue::ByteStr(s) => String::from_utf8_lossy(s).into_owned(),
            ConstValue::UniStr(s) => s.clone(),
            ConstValue::HostObject(obj) => obj
                .qualname()
                .rsplit('.')
                .next()
                .unwrap_or(obj.qualname())
                .to_string(),
            other => format!("{other:?}"),
        }
    }

    pub(crate) fn nameof_desc(desc: &DescEntry) -> String {
        match desc {
            DescEntry::Func(fe) => fe.func().borrow().name.clone(),
            DescEntry::Method(rc) => rc.borrow().name.clone(),
            DescEntry::MethodOfFrozen(rc) => rc.borrow().funcdesc.func().borrow().name.clone(),
            DescEntry::Class(rc) => rc.borrow().name.clone(),
            DescEntry::Frozen(rc) => rc
                .borrow()
                .base
                .pyobj
                .as_ref()
                .map(|obj| {
                    obj.qualname()
                        .rsplit('.')
                        .next()
                        .unwrap_or(obj.qualname())
                        .to_string()
                })
                .unwrap_or_else(|| format!("{:?}", desc.desc_key())),
        }
    }

    fn nameof_cache_key(key: &GraphCacheKey) -> String {
        fn nameof_somevalue_tag(tag: SomeValueTag) -> &'static str {
            match tag {
                SomeValueTag::Impossible => "SomeImpossibleValue",
                SomeValueTag::Object => "SomeObject",
                SomeValueTag::Type => "SomeType",
                SomeValueTag::Float => "SomeFloat",
                SomeValueTag::SingleFloat => "SomeSingleFloat",
                SomeValueTag::LongFloat => "SomeLongFloat",
                SomeValueTag::Integer => "SomeInteger",
                SomeValueTag::Bool => "SomeBool",
                SomeValueTag::String => "SomeString",
                SomeValueTag::UnicodeString => "SomeUnicodeString",
                SomeValueTag::ByteArray => "SomeByteArray",
                SomeValueTag::Char => "SomeChar",
                SomeValueTag::UnicodeCodePoint => "SomeUnicodeCodePoint",
                SomeValueTag::List => "SomeList",
                SomeValueTag::Tuple => "SomeTuple",
                SomeValueTag::Dict => "SomeDict",
                SomeValueTag::Iterator => "SomeIterator",
                SomeValueTag::Instance => "SomeInstance",
                SomeValueTag::Exception => "SomeException",
                SomeValueTag::PBC => "SomePBC",
                SomeValueTag::None_ => "SomeNone",
                SomeValueTag::Property => "SomeProperty",
                SomeValueTag::Ptr => "SomePtr",
                SomeValueTag::InteriorPtr => "SomeInteriorPtr",
                SomeValueTag::Address => "SomeAddress",
                SomeValueTag::TypedAddressAccess => "SomeTypedAddressAccess",
                SomeValueTag::LLADTMeth => "SomeLLADTMeth",
                SomeValueTag::ExternalFunction => "SomeExternalFunction",
                SomeValueTag::Builtin => "SomeBuiltin",
                SomeValueTag::BuiltinMethod => "SomeBuiltinMethod",
                SomeValueTag::WeakRef => "SomeWeakRef",
                SomeValueTag::TypeOf => "SomeTypeOf",
                SomeValueTag::StringBuilder => "SomeStringBuilder",
                SomeValueTag::UnicodeBuilder => "SomeUnicodeBuilder",
                SomeValueTag::RustVec => "SomeRustVec",
            }
        }

        match key {
            GraphCacheKey::None => "None".to_string(),
            GraphCacheKey::Const(value) => Self::nameof_const(value),
            GraphCacheKey::LowLevelType(lltype) => lltype.short_name(),
            GraphCacheKey::KnownType(known_type) => known_type.to_string(),
            GraphCacheKey::Desc { name, .. } => name.clone(),
            GraphCacheKey::KeyComp(keycomp) => keycomp.to_string(),
            GraphCacheKey::String(value) => value.clone(),
            GraphCacheKey::Int(value) => value.to_string(),
            GraphCacheKey::Position(pk) => {
                format!(
                    "call_location_g{:x}_b{:x}_i{}",
                    pk.graph_id, pk.block_id, pk.op_index
                )
            }
            GraphCacheKey::AccessDirect => "AccessDirect".to_string(),
            GraphCacheKey::SomeValueTag(tag) => nameof_somevalue_tag(*tag).to_string(),
            GraphCacheKey::Tuple(items) => items
                .iter()
                .map(Self::nameof_cache_key)
                .collect::<Vec<_>>()
                .join("_"),
        }
    }

    pub(crate) fn append_cache_key(
        &self,
        key: GraphCacheKey,
        suffix: GraphCacheKey,
    ) -> Result<GraphCacheKey, AnnotatorError> {
        match (key, suffix) {
            (key, GraphCacheKey::None) => Ok(key),
            (GraphCacheKey::Tuple(mut left), GraphCacheKey::Tuple(right)) => {
                left.extend(right);
                Ok(GraphCacheKey::Tuple(left))
            }
            (GraphCacheKey::None, suffix) => Err(AnnotatorError::new(format!(
                "{}.maybe_star_args: cannot combine None cache key with {:?}",
                self.name, suffix
            ))),
            (left, right) => Err(AnnotatorError::new(format!(
                "{}.maybe_star_args: expected tuple cache keys, got {:?} and {:?}",
                self.name, left, right
            ))),
        }
    }

    /// RPython `FunctionDesc.cachedgraph(key, alt_name=None, builder=None)`
    /// (description.py).
    pub(crate) fn cachedgraph(
        &self,
        key: GraphCacheKey,
        alt_name: Option<&str>,
        builder: Option<GraphBuilder<'_>>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        if let Some(existing) = self.cache.borrow().get(&key) {
            // Append the requested graph to `translator.graphs`,
            // mirroring `translator.buildflowgraph`'s build-time append
            // (`self.graphs.append(graph)`). This is NOT a second append
            // site: the MISS path below either copies the source
            // template (`FunctionDesc.buildgraph`) or routes through
            // `buildgraph` -> `buildflowgraph`, which already appends.
            // Graphs that entered `_cache` without that miss (test
            // fixtures, a HIT after a session attaches) never passed
            // through `buildflowgraph`. The first HIT is the demand
            // point at which upstream's MISS -> build -> append fires,
            // so appending on first HIT is the faithful compensation;
            // the `Rc::ptr_eq` guard makes it fire once (upstream's
            // `_cache` build-once), matching `buildflowgraph`'s
            // walker-hit guard. The flowspace effect analyzers
            // (`canraise::RaiseAnalyzer` et al.) then resolve
            // `funcobj.graph` through `translator.graphs` (graphanalyze.rs)
            // instead of falling to `top_result()`. `try_annotator` is
            // `None` only for a bare `Bookkeeper` with no attached session
            // (the leaf-lift registry and test fixtures), so the prod lift
            // at `codewriter.rs` is a no-op here and the append fires once a
            // session is attached.
            self.remember_in_translator_graphs(existing);
            return Ok(existing.clone());
        }
        // The lifted LLBC body / bodyless external stub is the code
        // object (`FunctionDesc.buildgraph` / `translator.buildflowgraph`
        // / `register_external`). Upstream `cachedgraph` re-runs
        // `buildgraph` per key. There is no Python code object to
        // re-flow, so a miss with `builder is None` copies that
        // template (`copygraph`, or mint from
        // `SomeExternalFunction.call` `s_result` when the slot is
        // [`SourceGraph::External`]). `GraphCacheKey::None` is the
        // first `buildflowgraph`: insert the template `Rc` itself so
        // an external stub keeps its result annotation. Any other key
        // copies or mints. None enters `_cache` only when None is
        // requested.
        if builder.is_none()
            && let Some(template) = self.source_template()
        {
            let graph = if matches!(&key, GraphCacheKey::None) {
                template
            } else {
                let computed_alt_name = alt_name.map(str::to_string).or_else(|| {
                    let postfix = Self::key_to_cache_name(&Self::nameof_cache_key(&key));
                    Some(format!("{}__{}", self.name, postfix))
                });
                copy_or_mint_unique_graph(
                    &template,
                    computed_alt_name.as_deref().unwrap_or(self.name.as_str()),
                    self.signature.clone(),
                    self.residual_signature_result(),
                )
            };
            // An external function has one address and no graph of its own:
            // `ExternalFunctionRepr.get_funcptr` (`extfunc.py`) names the
            // pointer after the function for any argument types. Force that
            // name (`_llfnobjattrs_`, `lltype.py getfunctionptr`), so the
            // copy's own name does not hide the address.
            if self.has_external_registration()
                && let Some(template) = self.built_source_template()
                && !Rc::ptr_eq(&template, &graph)
            {
                let name = ConstValue::byte_str(template.graph.borrow().name.as_str());
                if let Some(func) = graph.graph.borrow_mut().func.as_mut() {
                    func._llfnobjattrs_.insert("_name".to_string(), name);
                }
            }
            self.cache.borrow_mut().insert(key, graph.clone());
            self.remember_in_translator_graphs(&graph);
            return Ok(graph);
        }
        if let Some(lift_err) = self.lift_error_message() {
            return Err(AnnotatorError::new(format!(
                "{}.cachedgraph: source lift failed (recorded \
                 lazy-failure error): {lift_err}",
                self.name,
            )));
        }
        let computed_alt_name = alt_name.map(str::to_string).or_else(|| {
            if matches!(&key, GraphCacheKey::None) {
                None
            } else {
                let postfix = Self::key_to_cache_name(&Self::nameof_cache_key(&key));
                Some(format!("{}__{}", self.name, postfix))
            }
        });
        let graph = self.buildgraph(computed_alt_name.as_deref(), builder)?;
        self.cache.borrow_mut().insert(key, graph.clone());
        Ok(graph)
    }

    fn remember_in_translator_graphs(&self, graph: &Rc<PyGraph>) {
        if let Some(annotator) = self.base.bookkeeper.try_annotator() {
            annotator.translator.remember_graph(&graph.graph);
        }
    }
}

/// Code-object analogue of `translator.buildflowgraph`
/// ([`FunctionDesc::source_graph`]): a pending lift, the memoized
/// [`PyGraph`] that lift produced (`FunctionDesc.buildgraph`), or a
/// bodyless external (`register_external` /
/// `SomeExternalFunction.call`) carrying its declared `s_result`.
pub(crate) enum SourceGraph {
    Pending(Rc<dyn Fn() -> Result<Rc<PyGraph>, String>>),
    Built(Rc<PyGraph>),
    External {
        stub: Rc<PyGraph>,
        s_result: SomeValue,
    },
}

impl SourceGraph {
    pub(crate) fn new(build: impl Fn() -> Result<Rc<PyGraph>, String> + 'static) -> Self {
        Self::Pending(Rc::new(build))
    }
}

impl std::fmt::Debug for SourceGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pending(_) => f.write_str("SourceGraph::Pending(..)"),
            Self::Built(_) => f.write_str("SourceGraph::Built(..)"),
            Self::External { .. } => f.write_str("SourceGraph::External { .. }"),
        }
    }
}

/// `dont_look_inside` (`_jit_look_inside_ = False`) or elidable
/// (`_elidable_function_`). `install_source_graph` residualizes the
/// unique graph into a bodyless external on this predicate.
pub(crate) fn residualizes_as_signature_stub(dont_look_inside: bool, elidable: bool) -> bool {
    dont_look_inside || elidable
}

/// Per-key residual of a bodyless external: mint from the desc's
/// declared `s_result` (`register_external` /
/// `SomeExternalFunction.call`) instead of `copygraph`. A lifted
/// body still `copygraph`.
pub(crate) fn copy_or_mint_unique_graph(
    template: &PyGraph,
    alt_name: &str,
    signature: crate::flowspace::argument::Signature,
    residual_result: Option<SomeValue>,
) -> Rc<PyGraph> {
    if let Some(s) = residual_result {
        // `ExtFuncEntry` / `ExternalFunctionRepr.rtype_simple_call`
        // (`extfunc.py`): the stub's return is the `direct_call` result.
        crate::translator::rtyper::cutover::build_stub_pygraph_for_somevalue_from_template(
            alt_name.to_string(),
            signature,
            s,
            template,
        )
    } else {
        clone_lifted_graph(template, Some(alt_name))
    }
}

/// Analogue of `translator.buildflowgraph` for a lifted LLBC body:
/// `copygraph` with a new name. `copyvar` keeps `concretetype` and
/// drops `annotation` so a look-inside body re-flows for a new
/// `cachedgraph` key.
pub(crate) fn clone_lifted_graph(template: &PyGraph, alt_name: Option<&str>) -> Rc<PyGraph> {
    let template_graph = template.graph.borrow();
    let mut copied =
        crate::flowspace::model::copygraph(&template_graph, false, &HashMap::new(), false);
    if let Some(name) = alt_name {
        copied.name = name.to_string();
    }
    let graph = Rc::new(RefCell::new(copied));
    // `copyvar` keeps `concretetype` and drops `annotation`. The
    // return link still carries `Constant(None)` (`flowcontext.py`
    // `Return`); rebind `s_None` (`llannotation.py`
    // `lltype_to_annotation(Void)`).
    crate::translator::rtyper::cutover::rebind_unit_return_from_constant_none(&graph);
    Rc::new(PyGraph {
        graph,
        func: template.func.clone(),
        signature: RefCell::new(template.signature.borrow().clone()),
        defaults: RefCell::new(template.defaults.borrow().clone()),
        access_directly: std::cell::Cell::new(template.access_directly.get()),
    })
}

/// Result of [`FunctionDesc::specialize`].
///
/// Upstream `specialize` returns either a `FunctionGraph` (the common
/// graph-producing specializers) or a `SomeXxx` annotation (the `memo`
/// specializer, specialize.py). Python lets the single method return
/// either; the typed Rust port makes the union explicit. `pycall` /
/// `get_graph` / `get_call_parameters` recover the graph via
/// [`SpecializeResult::expect_graph`] (their upstream `assert
/// isinstance(graph, FunctionGraph)`), while `MemoDesc::pycall` handles
/// both arms.
#[derive(Debug)]
pub enum SpecializeResult {
    /// A specialized flow graph (the `isinstance(result, FunctionGraph)`
    /// case).
    Graph(Rc<PyGraph>),
    /// An annotation returned directly by the specializer (`memo`).
    Annotation(Box<SomeValue>),
}

impl SpecializeResult {
    /// upstream `assert isinstance(result, FunctionGraph)` — recover the
    /// graph, erroring if the specializer returned an annotation.
    pub(crate) fn expect_graph(self) -> Result<Rc<PyGraph>, AnnotatorError> {
        match self {
            SpecializeResult::Graph(graph) => Ok(graph),
            SpecializeResult::Annotation(_) => Err(AnnotatorError::new(
                "specialize() returned an annotation where a FunctionGraph was expected",
            )),
        }
    }
}

impl FunctionDesc {
    /// RPython `FunctionDesc.parse_arguments(args, graph=None)`
    /// (description.py).
    ///
    /// Functional port. Defaults are walked through
    /// [`Bookkeeper::immutablevalue`]; `args.match_signature` does
    /// the positional / kwarg / default layout, matching upstream's
    /// `ArgErr → AnnotatorError` wrap.
    pub fn parse_arguments(
        &self,
        args: &ArgumentsForTranslation,
        graph: Option<&PyGraph>,
    ) -> Result<Vec<Option<SomeValue>>, AnnotatorError> {
        // upstream description.py — `if defaults:` walks each
        // Python value through `self.bookkeeper.immutablevalue(x)` at
        // parse time. `graph_defaults` overrides `self.defaults` when
        // the specializer built a `PyGraph` whose `__defaults__` tuple
        // diverged from the bare FunctionDesc's.
        let mut defs_s: Vec<SomeValue> = Vec::new();
        if let Some(graph) = graph {
            let signature = graph.signature.borrow();
            let graph_defaults = graph.defaults.borrow();
            for d in graph_defaults.as_deref().unwrap_or_default() {
                // upstream: `if x is NODEFAULT: defs_s.append(None)`.
                // NODEFAULT is not modelled as a dedicated sentinel; the
                // immutablevalue path returns `s_impossible_value` for the
                // placeholder Constant used to represent a missing default.
                let s = self.base.bookkeeper.immutablevalue(&d.value)?;
                defs_s.push(s);
            }
            return args
                .match_signature(&signature, Some(&defs_s))
                .map_err(|e: ArgErr| {
                    AnnotatorError::new(format!(
                        "signature mismatch: {}() {}",
                        self.name,
                        e.getmsg()
                    ))
                });
        }
        for d in self.defaults.as_slice() {
            // upstream: `if x is NODEFAULT: defs_s.append(None)`.
            // NODEFAULT is not modelled as a dedicated sentinel; the
            // immutablevalue path returns `s_impossible_value` for the
            // placeholder Constant used to represent a missing default.
            let s = self.base.bookkeeper.immutablevalue(&d.value)?;
            defs_s.push(s);
        }
        args.match_signature(&self.signature, Some(&defs_s))
            .map_err(|e: ArgErr| {
                AnnotatorError::new(format!(
                    "signature mismatch: {}() {}",
                    self.name,
                    e.getmsg()
                ))
            })
    }

    /// RPython `FunctionDesc.normalize_args(inputs_s)`
    /// (description.py).
    ///
    /// Honours `@enforceargs` and `@signature(...)` decorators carried
    /// via `self.pyobj._annenforceargs_` / [`Self::annsignature`]. Upstream
    /// raises on having both simultaneously; the Rust port returns
    /// `AnnotatorError` with the same message.
    ///
    /// Accepts `&mut [Option<SomeValue>]` to preserve the unbound-cell
    /// pass-through into `default_specialize` / `specialize_argvalue`.
    /// When neither decorator is set the body is a no-op and never
    /// touches a slot — matching upstream's "no enforceargs / no
    /// signature → return inputs_s unchanged" path.  When a decorator
    /// is present the body materialises a concrete buffer at that
    /// access point (panicking on `None` to mirror upstream's
    /// `inputs_s[i].knowntype` AttributeError surface).
    pub fn normalize_args(&self, inputs_s: &mut [Option<SomeValue>]) -> Result<(), AnnotatorError> {
        // `enforceargs = Sig(*enforceargs)`, kept for the next call.
        let enforceargs = self.enforceargs.get().or_else(|| {
            let types = self
                .base
                .pyobj
                .as_ref()?
                .user_function()?
                ._annenforceargs_
                .as_ref()?
                .truthy()?;
            Some(self.enforceargs.get_or_init(|| {
                let argtypes = types.iter().map(super::signature::EnforcedArg::argtype);
                super::signature::Sig::new(argtypes.collect())
            }))
        });
        let signature = self.annsignature.clone();
        if enforceargs.is_some() && signature.is_some() {
            return Err(AnnotatorError::new(format!(
                "{}: signature and enforceargs cannot both be used",
                self.name
            )));
        }
        if enforceargs.is_none() && signature.is_none() {
            // upstream: neither decorator present — `normalize_args`
            // body falls through without touching a single cell, so
            // unbound `None` slots travel intact into the specializer.
            return Ok(());
        }
        // From here a decorator will iterate the cells; an unannotated
        // slot would AttributeError on first access in upstream.
        // Materialise into a concrete buffer once so the existing
        // `&mut [SomeValue]` enforcer signatures stay clean.
        let mut concrete: Vec<SomeValue> = inputs_s
            .iter()
            .enumerate()
            .map(|(i, s)| {
                s.clone().ok_or_else(|| {
                    AnnotatorError::new(format!(
                        "{}.normalize_args: inputs_s[{i}] unannotated, but \
                         enforceargs/signature requires concrete cells",
                        self.name,
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(sig) = enforceargs {
            // `enforceargs(self, inputs_s)`.
            sig.call(&self.name, &self.base.bookkeeper, &mut concrete)
                .map_err(|e| -> AnnotatorError { e.into() })?;
        } else if let Some(sig) = signature {
            super::signature::enforce_signature_args(
                &self.name,
                &self.base.bookkeeper,
                &sig.params,
                &mut concrete,
            )
            .map_err(|e| -> AnnotatorError { e.into() })?;
        }
        for (slot, s) in inputs_s.iter_mut().zip(concrete) {
            *slot = Some(s);
        }
        Ok(())
    }

    /// Declare the argument types of a function whose source, not a
    /// decorator, names them. A decorated function keeps its own.
    pub(crate) fn declare_enforceargs(&self, sig: super::signature::Sig) {
        let decorated = self
            .base
            .pyobj
            .as_ref()
            .and_then(|pyobj| pyobj.user_function())
            .is_some_and(|func| func._annenforceargs_.is_some());
        if !decorated {
            let _ = self.enforceargs.set(sig);
        }
    }

    /// The types [`Self::declare_enforceargs`] recorded, if any.
    pub(crate) fn declared_enforceargs(&self) -> Option<super::signature::Sig> {
        self.enforceargs.get().cloned()
    }

    /// RPython `FunctionDesc.buildgraph(alt_name=None, builder=None)`
    /// (description.py).
    pub fn buildgraph(
        &self,
        alt_name: Option<&str>,
        builder: Option<GraphBuilder<'_>>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        let pyobj = self
            .base
            .pyobj
            .clone()
            .ok_or_else(|| AnnotatorError::new("FunctionDesc.buildgraph: missing pyobj"))?;
        let annotator = self.base.bookkeeper.annotator();
        let translator = &annotator.translator;
        let pygraph = match builder {
            Some(builder) => builder(translator, pyobj.clone())?,
            None => translator.buildflowgraph(pyobj, false).map_err(|err| {
                AnnotatorError::new(format!("FunctionDesc.buildgraph({}): {err}", self.name))
            })?,
        };
        if let Some(alt_name) = alt_name {
            pygraph.graph.borrow_mut().name = alt_name.to_string();
        }
        Ok(pygraph)
    }

    /// RPython `FunctionDesc.getuniquegraph()` (description.py).
    ///
    /// Three checks, in order:
    ///   1. `len(self._cache) != 1` → `NoStandardGraph`.
    ///   2. `graph.signature != self.signature or graph.defaults !=
    ///      self.defaults` (and not `relax_sig_check`) →
    ///      `NoStandardGraph`.
    ///   3. otherwise return the cached graph.
    ///
    /// `relax_sig_check` is a function-level attribute on upstream's
    /// Python function object that lowlevel annotator callers set to
    /// allow signature mismatches. The Rust `GraphFunc` carries this
    /// as an optional bool mirroring the same "attribute absent"
    /// default-to-False contract.
    pub fn getuniquegraph(&self) -> Result<Rc<PyGraph>, AnnotatorError> {
        // `FunctionDesc.getgraphs` / `getuniquegraph` read `_cache`
        // alone: requested graphs, not the code-object template.
        let cache = self.cache.borrow();
        if cache.len() != 1 {
            return Err(AnnotatorError::new(format!(
                "NoStandardGraph({})",
                self.name
            )));
        }
        let (_, graph) = cache.iter().next().unwrap();
        // upstream description.py:222-225 — structural signature /
        // defaults match. `PyGraph.signature` / `PyGraph.defaults`
        // reach these via the composed `FunctionGraph` base (see
        // `pygraph.rs`); `FunctionDesc.defaults` is `Vec<Constant>`
        // specifically so this comparison is a plain value-eq.
        let relax_sig_check = self
            .base
            .pyobj
            .as_ref()
            .and_then(|pyobj| pyobj.user_function())
            .and_then(|func| func.relax_sig_check)
            .unwrap_or(false);
        let graph_signature = graph.signature.borrow();
        let graph_defaults = graph.defaults.borrow();
        if (*graph_signature != self.signature || graph_defaults.as_ref() != Some(&self.defaults))
            && !relax_sig_check
        {
            return Err(AnnotatorError::new(format!(
                "NoStandardGraph({}): signature/defaults mismatch",
                self.name
            )));
        }
        Ok(graph.clone())
    }

    /// `FunctionDesc.cachedgraph((AccessDirect, None))` plus the
    /// `graph.access_directly = True` write `default_specialize` does
    /// after that lookup (`specialize.py`).
    ///
    /// Two-phase subjects for `{name}__AccessDirect_None` are annotated
    /// as independent roots, so no pycall drives `default_specialize`.
    /// Subject construction obtains the graph here (creating it on miss
    /// the way `cachedgraph` specialises a non-default key) and annotates
    /// that same `PyGraph`.
    pub(crate) fn record_access_directly_graph(&self) -> Result<Rc<PyGraph>, AnnotatorError> {
        let graph = self.cachedgraph(GraphCacheKey::access_direct_none(), None, None)?;
        graph.access_directly.set(true);
        Ok(graph)
    }

    /// Live `(AccessDirect, None)` cache entry, if `cachedgraph` has
    /// already built it. Does not lift a pending source graph: a miss
    /// means the annotator never specialized this desc as AccessDirect.
    pub(crate) fn cached_access_direct_none(&self) -> Option<Rc<PyGraph>> {
        self.cache
            .borrow()
            .get(&GraphCacheKey::access_direct_none())
            .cloned()
    }

    /// Bind `graph` as this desc's `(AccessDirect, None)` cachedgraph when
    /// that key is vacant, then return the live cache entry.
    ///
    /// A vacant key is the `cachedgraph` miss `default_specialize` would
    /// take; installing the already-lifted subject body is the native-source
    /// stand-in for `buildgraph` (`description.py FunctionDesc.cachedgraph`).
    /// An occupied key is a hit (`pycall` already specialized this desc);
    /// that entry stays the annotated graph.
    pub(crate) fn record_access_directly_graph_from(
        &self,
        graph: Rc<PyGraph>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        {
            let mut cache = self.cache.borrow_mut();
            cache
                .entry(GraphCacheKey::access_direct_none())
                .or_insert(graph);
        }
        self.record_access_directly_graph()
    }

    /// Live `None` cache entry, if `cachedgraph` has already built it.
    /// Does not lift a pending source graph: a miss means the annotator
    /// never specialized this desc as the default graph
    /// (`description.py FunctionDesc.cachedgraph`).
    pub(crate) fn cached_none_key(&self) -> Option<Rc<PyGraph>> {
        self.cache.borrow().get(&GraphCacheKey::None).cloned()
    }

    /// Bind `graph` as this desc's `None` cachedgraph when that key is
    /// vacant, then return the live cache entry.
    ///
    /// A vacant key is the `cachedgraph` miss `default_specialize` would
    /// take for a regular (non-AccessDirect) graph; installing the
    /// already-lifted subject body is the native-source stand-in for
    /// `buildgraph` (`description.py FunctionDesc.cachedgraph`). An
    /// occupied key is a hit (`pycall` already specialized this desc);
    /// that entry stays the annotated graph. `access_directly` stays
    /// false (`specialize.py default_specialize` without AccessDirect).
    pub(crate) fn record_none_key_graph_from(
        &self,
        graph: Rc<PyGraph>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        graph.access_directly.set(false);
        {
            let mut cache = self.cache.borrow_mut();
            cache.entry(GraphCacheKey::None).or_insert(graph);
        }
        self.cachedgraph(GraphCacheKey::None, None, None)
    }

    /// `specialize_argtype` cache key for one `args_s[i].knowntype`.
    /// Instance annotations keep `ClassDesc` identity for equality and
    /// `ClassDesc.name` for `cachedgraph` formatting (`description.py`).
    pub(crate) fn argtype_knowntype_key(s: &SomeValue) -> GraphCacheKey {
        if let SomeValue::Instance(inst) = s
            && let Some(classdef) = &inst.classdef
        {
            let classdesc = classdef.borrow().classdesc.clone();
            let classdesc = classdesc.borrow();
            return GraphCacheKey::Desc {
                key: classdesc.identity,
                name: classdesc.name.clone(),
            };
        }
        GraphCacheKey::KnownType(s.knowntype())
    }

    /// Whether this function's specializer is `memo`
    /// (specialize.py) — the `if specializer is memo` discriminant
    /// `newfuncdesc` (bookkeeper.py) uses to mint a `MemoDesc`
    /// rather than a plain `FunctionDesc`.
    pub fn is_memo(&self) -> bool {
        matches!(self.specializer.as_ref(), Some(Specializer::Memo))
    }

    /// RPython `FunctionDesc.specialize(inputcells, op=None)`
    /// (description.py).
    ///
    /// The optional `op_key` parameter threads the call-site position
    /// from the flow-space operation through the annotator driver. As
    /// in upstream `description.py`, a missing explicit
    /// `op_key` first reuses `bookkeeper.position_key` before
    /// dispatching to the specializer.
    pub(crate) fn specialize(
        &self,
        inputcells: &mut Vec<Option<SomeValue>>,
        op_key: Option<PositionKey>,
    ) -> Result<SpecializeResult, AnnotatorError> {
        let op_key = op_key.or_else(|| self.base.bookkeeper.current_position_key());
        // upstream description.py — `self.normalize_args(inputcells)`.
        // The Option layer is preserved into the specializer; only the
        // enforceargs / signature paths inside `normalize_args` need
        // concrete cells, and they materialise their own buffer there.
        self.normalize_args(inputcells)?;
        // upstream specialize.py — `memo` returns either the family's
        // dispatch FunctionGraph (once `finish` builds it) or an
        // annotation; it is already a `SpecializeResult`, so it bypasses
        // the graph-producing dispatch below. `MemoDesc::pycall` handles
        // both arms.
        if let Some(Specializer::Memo) = self.specializer.as_ref() {
            return super::specialize::memo(self, inputcells);
        }
        let graph = match self.specializer.as_ref().unwrap_or(&Specializer::Default) {
            Specializer::Default => super::specialize::default_specialize(self, inputcells),
            Specializer::Arg { parms } => {
                super::specialize::specialize_argvalue(self, inputcells, parms)
            }
            Specializer::ArgOrVar { parms } => {
                super::specialize::specialize_arg_or_var(self, inputcells, parms)
            }
            Specializer::Argtype { parms } => {
                if super::specialize::is_bodyless_argtype_stub(self) {
                    super::specialize::specialize_argtype_stub_result(self, inputcells, parms)
                } else {
                    super::specialize::specialize_argtype(self, inputcells, parms)
                }
            }
            Specializer::Arglistitemtype { parms } => {
                if parms.len() != 1 {
                    Err(AnnotatorError::new(
                        "specialize:arglistitemtype requires one index",
                    ))
                } else {
                    super::specialize::specialize_arglistitemtype(self, inputcells, parms[0])
                }
            }
            Specializer::CallLocation => {
                super::specialize::specialize_call_location(self, inputcells, op_key)
            }
            Specializer::Memo => unreachable!("memo handled above (specialize.py:275)"),
            Specializer::LowLevelDefault => {
                crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(None)
                    .default_specialize(self, inputcells)
                    .map_err(|e| AnnotatorError::new(e.to_string()))
            }
            Specializer::MixLevelDefault => {
                let rtyper = self
                    .base
                    .bookkeeper
                    .annotator()
                    .translator
                    .rtyper()
                    .ok_or_else(|| {
                        AnnotatorError::new(
                            "FunctionDesc.specialize: MixLevel specializer requires translator.rtyper",
                        )
                    })?;
                crate::translator::rtyper::annlowlevel::MixLevelAnnotatorPolicy {
                    ll: crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(Some(
                        &rtyper,
                    )),
                }
                .default_specialize(self, inputcells)
                .map_err(|e| AnnotatorError::new(e.to_string()))
            }
            Specializer::Ll { .. } => {
                crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(None)
                    .specialize_ll(self, inputcells)
                    .map_err(|e| AnnotatorError::new(e.to_string()))
            }
            Specializer::LlAndArg { parms } => {
                let argindices: Vec<usize> = parms
                    .iter()
                    .map(|parm| {
                        parm.parse().map_err(|_| {
                            AnnotatorError::new(format!(
                                "specialize:ll_and_arg expects integer indices, got {parm:?}"
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
                crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(None)
                    .specialize_ll_and_arg(self, inputcells, &argindices)
                    .map_err(|e| AnnotatorError::new(e.to_string()))
            }
            Specializer::ArgLltype { parms } => {
                let i: usize = parms
                    .first()
                    .ok_or_else(|| AnnotatorError::new("specialize:arglltype requires one index"))?
                    .parse()
                    .map_err(|_| {
                        AnnotatorError::new(format!(
                            "specialize:arglltype expects integer indices, got {parms:?}"
                        ))
                    })?;
                let rtyper = self
                    .base
                    .bookkeeper
                    .annotator()
                    .translator
                    .rtyper()
                    .ok_or_else(|| {
                        AnnotatorError::new(
                            "FunctionDesc.specialize: arglltype requires translator.rtyper",
                        )
                    })?;
                crate::translator::rtyper::annlowlevel::MixLevelAnnotatorPolicy {
                    ll: crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(Some(
                        &rtyper,
                    )),
                }
                .specialize_arglltype(self, inputcells, i)
                .map_err(|e| AnnotatorError::new(e.to_string()))
            }
            Specializer::GenConst { parms } => {
                let i: usize = parms
                    .first()
                    .ok_or_else(|| AnnotatorError::new("specialize:genconst requires one index"))?
                    .parse()
                    .map_err(|_| {
                        AnnotatorError::new(format!(
                            "specialize:genconst expects integer indices, got {parms:?}"
                        ))
                    })?;
                let rtyper = self
                    .base
                    .bookkeeper
                    .annotator()
                    .translator
                    .rtyper()
                    .ok_or_else(|| {
                        AnnotatorError::new(
                            "FunctionDesc.specialize: genconst requires translator.rtyper",
                        )
                    })?;
                crate::translator::rtyper::annlowlevel::MixLevelAnnotatorPolicy {
                    ll: crate::translator::rtyper::annlowlevel::LowLevelAnnotatorPolicy::new(Some(
                        &rtyper,
                    )),
                }
                .specialize_genconst(self, inputcells, i)
                .map_err(|e| AnnotatorError::new(e.to_string()))
            }
        }?;
        Ok(SpecializeResult::Graph(graph))
    }

    /// RPython `FunctionDesc.pycall(whence, args, s_previous_result, op=None)`
    /// (description.py).
    ///
    /// ```python
    /// def pycall(self, whence, args, s_previous_result, op=None):
    ///     inputcells = self.parse_arguments(args)
    ///     graph = self.specialize(inputcells, op)
    ///     assert isinstance(graph, FunctionGraph)
    ///     new_args = args.unmatch_signature(self.signature, inputcells)
    ///     inputcells = self.parse_arguments(new_args, graph)
    ///     annotator = self.bookkeeper.annotator
    ///     result = annotator.recursivecall(graph, whence, inputcells)
    ///     signature = getattr(self.pyobj, '_signature_', None)
    ///     if signature:
    ///         sigresult = enforce_signature_return(self, signature[1], result)
    ///         if sigresult is not None:
    ///             annotator.addpendingblock(graph, graph.returnblock, [sigresult])
    ///             result = sigresult
    ///     result = unionof(result, s_previous_result)
    ///     return result
    /// ```
    pub(crate) fn pycall(
        &self,
        whence: Option<(
            crate::flowspace::model::GraphRef,
            crate::flowspace::model::BlockRef,
            usize,
        )>,
        args: &ArgumentsForTranslation,
        s_previous_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        // A `@specialize.memo` function is upstream a `MemoDesc`
        // (subclass of `FunctionDesc`) whose `pycall` is overridden. Rust
        // has no inheritance and `MethodDesc`/`MethodOfFrozenDesc` reach
        // the underlying `FunctionDesc` (via `as_function`), so the
        // override is selected here by the same `specializer is memo`
        // discriminant `newfuncdesc` uses — every call path that lands on
        // a memo `FunctionDesc` dispatches to `MemoDesc.pycall`'s body.
        if self.is_memo() {
            return self.pycall_memo(args, s_previous_result, op_key);
        }
        // upstream: `inputcells = self.parse_arguments(args)`.
        // Option-aware inputcells thread directly through specialize /
        // unmatch_signature / recursivecall, matching `description.py`
        // pycall's "pass inputcells through" propagation.
        let mut inputcells = self.parse_arguments(args, None)?;
        // upstream: `graph = self.specialize(inputcells, op)`.
        // upstream: `assert isinstance(graph, FunctionGraph)`.
        let graph = self
            .specialize(&mut inputcells, op_key.clone())?
            .expect_graph()?;

        // upstream: `new_args = args.unmatch_signature(self.signature, inputcells)`.
        let new_args = args
            .unmatch_signature(&self.signature, &inputcells)
            .map_err(|e| {
                AnnotatorError::new(format!("{}.unmatch_signature: {}", self.name, e.getmsg()))
            })?;
        // upstream: `inputcells = self.parse_arguments(new_args, graph)`.
        let inputcells = self.parse_arguments(&new_args, Some(graph.as_ref()))?;

        // upstream: `annotator = self.bookkeeper.annotator`.
        let annotator = self.base.bookkeeper.annotator();

        // upstream: `result = annotator.recursivecall(graph, whence, inputcells)`.
        let mut result = annotator.recursivecall(&graph.graph, whence, &inputcells);

        // upstream: `signature = getattr(self.pyobj, '_signature_', None)`
        //   `if signature: sigresult = enforce_signature_return(...)`.
        // A residual stub's `annsignature.result` is `_signature_[1]`
        // (`publish_residual_result_signature`). The stub shell may
        // infer `s_ImpossibleValue`; Impossible is contained by every
        // annotation, so the check passes and the returnblock is
        // seeded with the declared result.
        if let Some(annsig) = &self.annsignature {
            let sigresult = super::signature::enforce_signature_return(
                &self.name,
                &self.base.bookkeeper,
                &annsig.result,
                &result,
            )?;
            // upstream: `if sigresult is not None:`.
            if let Some(sigresult) = sigresult {
                // upstream: `annotator.addpendingblock(graph, graph.returnblock, [sigresult])`.
                let returnblock = graph.graph.borrow().returnblock.clone();
                annotator.addpendingblock(&graph.graph, &returnblock, &[Some(sigresult.clone())]);
                result = sigresult;
            }
        }

        // upstream: `result = unionof(result, s_previous_result)`.
        super::model::unionof([&result, s_previous_result])
            .map_err(|e| AnnotatorError::new(format!("{}.pycall unionof: {}", self.name, e)))
    }

    /// RPython `MemoDesc.pycall(whence, args, s_previous_result, op=None)`
    /// (description.py).
    ///
    /// ```python
    /// def pycall(self, whence, args, s_previous_result, op=None):
    ///     inputcells = self.parse_arguments(args)
    ///     s_result = self.specialize(inputcells, op)
    ///     if isinstance(s_result, FunctionGraph):
    ///         s_result = s_result.getreturnvar().annotation
    ///         if s_result is None:
    ///             s_result = s_ImpossibleValue
    ///     s_result = unionof(s_result, s_previous_result)
    ///     return s_result
    /// ```
    ///
    /// The `memo` specializer returns the annotation directly
    /// ([`SpecializeResult::Annotation`]); the graph-producing arm
    /// recovers the return-var annotation as upstream does. Reached from
    /// [`Self::pycall`] when `is_memo()` and from [`MemoDesc::pycall`].
    fn pycall_memo(
        &self,
        args: &ArgumentsForTranslation,
        s_previous_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        use super::model::s_impossible_value;
        // upstream: `inputcells = self.parse_arguments(args)`.
        let mut inputcells = self.parse_arguments(args, None)?;
        // upstream: `s_result = self.specialize(inputcells, op)`.
        let s_result = match self.specialize(&mut inputcells, op_key)? {
            // upstream: `if isinstance(s_result, FunctionGraph): s_result
            //              = s_result.getreturnvar().annotation; if
            //              s_result is None: s_result = s_ImpossibleValue`.
            SpecializeResult::Graph(graph) => {
                let returnvar = graph.graph.borrow().getreturnvar();
                match &returnvar {
                    crate::flowspace::model::Hlvalue::Variable(v) => v
                        .annotation
                        .borrow()
                        .as_ref()
                        .map(|rc| (**rc).clone())
                        .unwrap_or_else(s_impossible_value),
                    _ => s_impossible_value(),
                }
            }
            // `memo` returns the union-of-results annotation directly.
            SpecializeResult::Annotation(s) => *s,
        };
        // upstream: `s_result = unionof(s_result, s_previous_result)`.
        // `description.py` `MemoDesc.pycall` keeps `s_result`.
        super::model::unionof([&s_result, s_previous_result])
            .map_err(|e| AnnotatorError::new(format!("MemoDesc.pycall unionof: {}", e)))
    }

    /// RPython `FunctionDesc.get_graph(args, op)` (description.py).
    pub(crate) fn get_graph(
        &self,
        args: &ArgumentsForTranslation,
        op_key: Option<PositionKey>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        let mut inputs_s = self.parse_arguments(args, None)?;
        self.specialize(&mut inputs_s, op_key)?.expect_graph()
    }

    /// RPython `FunctionDesc.get_call_parameters(args_s)`
    /// (description.py).
    ///
    /// ```python
    /// def get_call_parameters(self, args_s):
    ///     args = simple_args(args_s)
    ///     inputcells = self.parse_arguments(args)
    ///     graph = self.specialize(inputcells)
    ///     assert isinstance(graph, FunctionGraph)
    ///     # recreate the args object because inputcells may have been
    ///     # changed
    ///     new_args = args.unmatch_signature(self.signature, inputcells)
    ///     inputcells = self.parse_arguments(new_args, graph)
    ///     signature = getattr(self.pyobj, '_signature_', None)
    ///     if signature:
    ///         s_result = finish_type(signature[1], self.bookkeeper, self.pyobj)
    ///         if s_result is not None:
    ///             self.bookkeeper.annotator.addpendingblock(
    ///                 graph, graph.returnblock, [s_result])
    ///     return graph, inputcells
    /// ```
    ///
    /// Driver-entry variant of [`Self::pycall`]: prepares
    /// `(graph, inputcells)` for the caller to feed into
    /// `addpendinggraph`, pre-seeding the return block from
    /// `_signature_` when present. Does not invoke `recursivecall` — the
    /// caller (annrpython.build_types) takes ownership of completing
    /// the analysis via `build_graph_types`.
    pub fn get_call_parameters(
        &self,
        args_s: Vec<SomeValue>,
    ) -> Result<(Rc<PyGraph>, Vec<Option<SomeValue>>), AnnotatorError> {
        // upstream: `args = simple_args(args_s)`.
        let args = super::argument::simple_args(args_s);
        // upstream: `inputcells = self.parse_arguments(args)`.
        let mut inputcells = self.parse_arguments(&args, None)?;
        // upstream: `graph = self.specialize(inputcells)`.
        // upstream: `assert isinstance(graph, FunctionGraph)`.
        let graph = self.specialize(&mut inputcells, None)?.expect_graph()?;

        // upstream: `new_args = args.unmatch_signature(self.signature, inputcells)`.
        let new_args = args
            .unmatch_signature(&self.signature, &inputcells)
            .map_err(|e| {
                AnnotatorError::new(format!(
                    "{}.get_call_parameters unmatch_signature: {}",
                    self.name,
                    e.getmsg()
                ))
            })?;
        // upstream: `inputcells = self.parse_arguments(new_args, graph)`.
        let inputcells = self.parse_arguments(&new_args, Some(graph.as_ref()))?;

        // upstream: `signature = getattr(self.pyobj, '_signature_', None)`
        //   `if signature: s_result = finish_type(signature[1], ...)`.
        if let Some(annsig) = &self.annsignature {
            let s_result =
                super::signature::finish_type(&annsig.result, &self.base.bookkeeper, &self.name)
                    .map_err(|e| -> AnnotatorError { e.into() })?;
            // upstream: `if s_result is not None:`.
            if let Some(s_result) = s_result {
                // upstream: `self.bookkeeper.annotator.addpendingblock(
                //     graph, graph.returnblock, [s_result])`.
                let annotator = self.base.bookkeeper.annotator();
                let returnblock = graph.graph.borrow().returnblock.clone();
                annotator.addpendingblock(&graph.graph, &returnblock, &[Some(s_result)]);
            }
        }

        // upstream: `return graph, inputcells`.
        Ok((graph, inputcells))
    }

    /// RPython `FunctionDesc.bind_under(classdef, name)`
    /// (description.py).
    ///
    /// ```python
    /// def bind_under(self, classdef, name):
    ///     # XXX static methods
    ///     return self.bookkeeper.getmethoddesc(self,
    ///                                          classdef,   # originclassdef,
    ///                                          None,       # selfclassdef
    ///                                          name)
    /// ```
    pub(crate) fn bind_under(
        funcdesc: &FuncDescEntry,
        originclassdef: &Rc<RefCell<super::classdesc::ClassDef>>,
        name: &str,
    ) -> Rc<RefCell<MethodDesc>> {
        let bk = funcdesc.func().borrow().base.bookkeeper.clone();
        // upstream defaults: `selfclassdef=None`, `flags={}`. Passing the
        // `FuncDescEntry` keeps a memo's exact identity in the resulting
        // `MethodDesc.funcdesc` (upstream `self` is the MemoDesc itself).
        bk.getmethoddesc(
            funcdesc,
            ClassDefKey::from_classdef(originclassdef),
            None,
            name,
            std::collections::BTreeMap::new(),
        )
    }

    /// RPython `FunctionDesc.consider_call_site(descs, args, s_result, op)`
    /// (description.py).
    ///
    pub(crate) fn consider_call_site(
        descs: &[Rc<RefCell<FunctionDesc>>],
        args: &ArgumentsForTranslation,
        _s_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<(), AnnotatorError> {
        if descs.is_empty() {
            return Ok(());
        }
        let shape = args.rawshape();
        let desc_entries: Vec<DescEntry> = descs.iter().cloned().map(DescEntry::function).collect();
        let row = build_calltable_row(&desc_entries, args, op_key)?;
        let borrowed: Vec<_> = descs.iter().skip(1).map(|d| d.borrow()).collect();
        let others: Vec<&Desc> = borrowed.iter().map(|d| &d.base).collect();
        descs[0].borrow().base.record_call_site(&others, shape, row)
    }

    /// RPython `FunctionDesc.get_s_signatures(shape)`
    /// (description.py).
    ///
    /// ```python
    /// def get_s_signatures(self, shape):
    ///     family = self.getcallfamily()
    ///     table = family.calltables.get(shape)
    ///     if table is None:
    ///         return []
    ///     else:
    ///         graph_seen = {}
    ///         s_sigs = []
    ///         binding = self.bookkeeper.annotator.binding
    ///         def enlist(graph):
    ///             if graph in graph_seen: return
    ///             graph_seen[graph] = True
    ///             s_sig = ([binding(v) for v in graph.getargs()],
    ///                      binding(graph.getreturnvar()))
    ///             if s_sig in s_sigs: return
    ///             s_sigs.append(s_sig)
    ///         for row in table:
    ///             for graph in row.itervalues():
    ///                 enlist(graph)
    ///         return s_sigs
    /// ```
    pub fn get_s_signatures(
        &self,
        shape: &CallShape,
    ) -> Result<Vec<(Vec<SomeValue>, SomeValue)>, AnnotatorError> {
        let family = self.base.getcallfamily()?;
        // upstream: `table = family.calltables.get(shape)`.
        let rows: Vec<CallTableRow> = {
            let family_ref = family.borrow();
            match family_ref.calltables.get(shape) {
                Some(table) => table.clone(),
                None => return Ok(Vec::new()),
            }
        };

        // upstream: `binding = self.bookkeeper.annotator.binding`.
        let annotator = self.base.bookkeeper.annotator();

        // upstream: `graph_seen = {}; s_sigs = []`.
        // Graph identity dedup via `Rc::as_ptr` on Rc<RefCell<FunctionGraph>>.
        let mut graph_seen: std::collections::HashSet<
            *const std::cell::RefCell<crate::flowspace::model::FunctionGraph>,
        > = std::collections::HashSet::new();
        let mut s_sigs: Vec<(Vec<SomeValue>, SomeValue)> = Vec::new();

        // upstream: `for row in table: for graph in row.itervalues(): enlist(graph)`.
        for row in &rows {
            for pygraph in row.values() {
                let graph_ref = &pygraph.graph;
                let key = Rc::as_ptr(graph_ref);
                // upstream: `if graph in graph_seen: return`.
                if !graph_seen.insert(key) {
                    continue;
                }
                // upstream: `s_sig = ([binding(v) for v in graph.getargs()],
                //                     binding(graph.getreturnvar()))`.
                let (args_hl, returnvar) = {
                    let g = graph_ref.borrow();
                    (g.getargs(), g.getreturnvar())
                };
                let mut args_s: Vec<SomeValue> = Vec::with_capacity(args_hl.len());
                for v in &args_hl {
                    args_s.push(annotator.binding(v));
                }
                let return_s = annotator.binding(&returnvar);
                let s_sig = (args_s, return_s);
                // upstream: `if s_sig in s_sigs: return`.
                if !s_sigs.iter().any(|existing| existing == &s_sig) {
                    s_sigs.push(s_sig);
                }
            }
        }
        Ok(s_sigs)
    }
}

/// RPython `class MemoDesc(FunctionDesc)` (description.py).
///
/// Overrides `pycall` to project the specialized graph's return
/// annotation directly instead of driving a fresh `recursivecall`.
/// Rust has no inheritance: the "is-a FunctionDesc" relation is modelled
/// by wrapping the shared `Rc<RefCell<FunctionDesc>>` so every
/// non-`pycall` operation ([`DescEntry`] dispatch: `desc_key`, `pyobj`,
/// `rowkey`, `get_graph`, `as_function`, …) delegates to the same
/// FunctionDesc identity the plain-`Function` path would carry.
#[derive(Debug)]
pub struct MemoDesc {
    pub base: Rc<RefCell<FunctionDesc>>,
}

impl MemoDesc {
    pub fn new(base: Rc<RefCell<FunctionDesc>>) -> Self {
        MemoDesc { base }
    }

    /// RPython `MemoDesc.pycall(whence, args, s_previous_result, op=None)`
    /// (description.py).
    ///
    /// ```python
    /// def pycall(self, whence, args, s_previous_result, op=None):
    ///     inputcells = self.parse_arguments(args)
    ///     s_result = self.specialize(inputcells, op)
    ///     if isinstance(s_result, FunctionGraph):
    ///         s_result = s_result.getreturnvar().annotation
    ///         if s_result is None:
    ///             s_result = s_ImpossibleValue
    ///     s_result = unionof(s_result, s_previous_result)
    ///     return s_result
    /// ```
    ///
    /// The `memo` specializer returns the annotation directly
    /// ([`SpecializeResult::Annotation`]); the graph-producing arm
    /// recovers the return-var annotation as upstream does. Delegates to
    /// the wrapped FunctionDesc, whose `pycall` routes memo specializers
    /// to [`FunctionDesc::pycall_memo`] — the same body every other call
    /// path (`MethodDesc`/`MethodOfFrozenDesc`) reaches.
    pub(crate) fn pycall(
        &self,
        whence: Option<(
            crate::flowspace::model::GraphRef,
            crate::flowspace::model::BlockRef,
            usize,
        )>,
        args: &ArgumentsForTranslation,
        s_previous_result: &SomeValue,
        op_key: Option<super::bookkeeper::PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        self.base
            .borrow()
            .pycall(whence, args, s_previous_result, op_key)
    }
}

// MethodDesc + FrozenDesc + MethodOfFrozenDesc (description.py).

/// Opaque handle for `ClassDef` references used by
/// [`MethodDesc::originclassdef`] / `selfclassdef`. Upstream carries
/// a live `ClassDef` object; Rust uses a pointer-identity handle so
/// the same `Rc<RefCell<super::classdesc::ClassDef>>` value hashes
/// stably across borrows. The classdesc registry itself is ported
/// in [`super::classdesc`] — see [`Self::from_classdef`] for the
/// `Rc::as_ptr` conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ClassDefKey(pub usize);

impl ClassDefKey {
    pub(crate) fn from_raw(id: usize) -> Self {
        ClassDefKey(id)
    }

    pub(crate) fn from_classdef(classdef: &Rc<RefCell<super::classdesc::ClassDef>>) -> Self {
        ClassDefKey(Rc::as_ptr(classdef) as usize)
    }
}

/// RPython `class MethodDesc(Desc)` (description.py).
#[derive(Debug)]
pub struct MethodDesc {
    pub base: Desc,
    /// RPython `self.funcdesc` (description.py:413).
    ///
    /// Held as a [`FuncDescEntry`] so a memo method preserves the exact
    /// `MemoDesc` identity (upstream `MethodDesc.funcdesc` *is* the
    /// `MemoDesc`, which is-a `FunctionDesc`). Unwrapping to the base
    /// `FunctionDesc` here would split the memo's identity from the one
    /// the PBC set / call table carry.
    pub(crate) funcdesc: FuncDescEntry,
    /// RPython `self.originclassdef` (description.py:414).
    pub(crate) originclassdef: ClassDefKey,
    /// RPython `self.selfclassdef` (description.py:415). `None` for
    /// unbound method descriptions.
    pub(crate) selfclassdef: Option<ClassDefKey>,
    /// RPython `self.name` (description.py:416).
    pub name: String,
    /// RPython `self.flags = flags` (description.py) — upstream
    /// default is `{}`; Rust mirrors with an empty BTreeMap for
    /// stable iteration order.
    pub flags: std::collections::BTreeMap<String, bool>,
}

impl MethodDesc {
    /// RPython `MethodDesc.__init__(bookkeeper, funcdesc,
    /// originclassdef, selfclassdef, name, flags={})`
    /// (description.py).
    pub(crate) fn new(
        bookkeeper: Rc<Bookkeeper>,
        funcdesc: FuncDescEntry,
        originclassdef: ClassDefKey,
        selfclassdef: Option<ClassDefKey>,
        name: impl Into<String>,
        flags: std::collections::BTreeMap<String, bool>,
    ) -> Self {
        MethodDesc {
            base: Desc::new(bookkeeper, None),
            funcdesc,
            originclassdef,
            selfclassdef,
            name: name.into(),
            flags,
        }
    }

    /// RPython `MethodDesc.getuniquegraph()` (description.py).
    pub fn getuniquegraph(&self) -> Result<Rc<PyGraph>, AnnotatorError> {
        self.funcdesc.func().borrow().getuniquegraph()
    }

    /// RPython `MethodDesc.func_args(args)` (description.py).
    ///
    /// ```python
    /// def func_args(self, args):
    ///     from rpython.annotator.model import SomeInstance
    ///     if self.selfclassdef is None:
    ///         raise AnnotatorError("calling %r" % (self,))
    ///     s_instance = SomeInstance(self.selfclassdef, flags=self.flags)
    ///     return args.prepend(s_instance)
    /// ```
    ///
    /// The Rust port stores `selfclassdef` as a `ClassDefKey` (pointer
    /// identity) rather than a live `Rc<RefCell<ClassDef>>` to avoid
    /// reference cycles in the descriptor graph. The `lookup_classdef`
    /// indirection retrieves the live handle at call time — semantically
    /// equivalent to Python dereferencing `self.selfclassdef`.
    pub fn func_args(
        &self,
        args: &ArgumentsForTranslation,
    ) -> Result<ArgumentsForTranslation, AnnotatorError> {
        // upstream: `if self.selfclassdef is None: raise AnnotatorError(...)`.
        let Some(selfclassdef) = self.selfclassdef else {
            return Err(AnnotatorError::new(format!(
                "calling unbound MethodDesc {:?}",
                self.name
            )));
        };
        let classdef = self
            .base
            .bookkeeper
            .lookup_classdef(selfclassdef)
            .ok_or_else(|| {
                AnnotatorError::new(format!(
                    "MethodDesc.func_args: unknown ClassDefKey {:?}",
                    selfclassdef
                ))
            })?;
        // upstream: `s_instance = SomeInstance(self.selfclassdef, flags=self.flags)`.
        let s_instance =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, self.flags.clone()));
        // upstream: `return args.prepend(s_instance)`.
        Ok(args.prepend(s_instance))
    }

    /// RPython `MethodDesc.pycall(whence, args, s_previous_result, op)`
    /// (description.py).
    ///
    /// ```python
    /// def pycall(self, whence, args, s_previous_result, op=None):
    ///     return self.funcdesc.pycall(whence, self.func_args(args),
    ///                                 s_previous_result, op)
    /// ```
    pub(crate) fn pycall(
        &self,
        whence: Option<(
            crate::flowspace::model::GraphRef,
            crate::flowspace::model::BlockRef,
            usize,
        )>,
        args: &ArgumentsForTranslation,
        s_previous_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        let func_args = self.func_args(args)?;
        self.funcdesc
            .func()
            .borrow()
            .pycall(whence, &func_args, s_previous_result, op_key)
    }

    /// RPython `MethodDesc.get_graph(args, op)` (description.py).
    pub(crate) fn get_graph(
        &self,
        args: &ArgumentsForTranslation,
        op_key: Option<PositionKey>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        let func_args = self.func_args(args)?;
        self.funcdesc.func().borrow().get_graph(&func_args, op_key)
    }

    /// RPython `MethodDesc.bind_under(classdef, name)` (description.py).
    ///
    /// ```python
    /// def bind_under(self, classdef, name):
    ///     self.bookkeeper.warning("rebinding an already bound %r" % (self,))
    ///     return self.funcdesc.bind_under(classdef, name)
    /// ```
    pub(crate) fn bind_under(
        &self,
        classdef: &Rc<RefCell<super::classdesc::ClassDef>>,
        name: &str,
    ) -> Rc<RefCell<MethodDesc>> {
        // upstream: `self.bookkeeper.warning("rebinding an already bound %r" % (self,))`.
        self.base
            .bookkeeper
            .warning(format!("rebinding an already bound MethodDesc {:?}", self));
        FunctionDesc::bind_under(&self.funcdesc, classdef, name)
    }

    /// RPython `MethodDesc.bind_self(newselfclassdef, flags={})`
    /// (description.py).
    pub(crate) fn bind_self(
        &self,
        newselfclassdef: ClassDefKey,
        flags: std::collections::BTreeMap<String, bool>,
    ) -> Result<Rc<RefCell<MethodDesc>>, AnnotatorError> {
        Ok(self.base.bookkeeper.getmethoddesc(
            &self.funcdesc,
            self.originclassdef,
            Some(newselfclassdef),
            &self.name,
            flags,
        ))
    }

    /// RPython `MethodDesc.rowkey()` (description.py).
    ///
    /// "we are computing call families and call tables that always
    /// contain FunctionDescs, not MethodDescs. The present method
    /// returns the FunctionDesc to use as a key in that family."
    ///
    /// `funcdesc` is the whole `FuncDescEntry` (a memo keeps its MemoDesc
    /// identity); `func().base.identity` is slaved to that wrapper in
    /// `FuncDescEntry::memo`, so a bound memo method's rowkey is the
    /// MemoDesc identity, exactly as upstream `return self.funcdesc`.
    pub(crate) fn rowkey(&self) -> DescKey {
        self.funcdesc.func().borrow().base.identity
    }

    /// RPython `MethodDesc.consider_call_site(descs, args, s_result, op)`
    /// (description.py).
    ///
    /// ```python
    /// @staticmethod
    /// def consider_call_site(descs, args, s_result, op):
    ///     cnt, keys, star = rawshape(args)
    ///     shape = cnt + 1, keys, star  # account for the extra 'self'
    ///     row = build_calltable_row(descs, args, op)
    ///     family = descs[0].getcallfamily()
    ///     family.calltable_add_row(shape, row)
    ///     descs[0].mergecallfamilies(*descs[1:])
    /// ```
    ///
    /// Structural mirror of [`FunctionDesc::consider_call_site`] with
    /// `shape.shape_cnt += 1` for the implicit `self` argument that
    /// `MethodDesc.get_graph` prepends via `func_args`.
    pub(crate) fn consider_call_site(
        descs: &[Rc<RefCell<MethodDesc>>],
        args: &ArgumentsForTranslation,
        _s_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<(), AnnotatorError> {
        if descs.is_empty() {
            return Ok(());
        }
        // `Desc.getcallfamily()` keys the partition on `self.rowkey()`,
        // and `MethodDesc.rowkey()` returns the funcdesc (description.py:
        // 467-471). The base `getcallfamily`/`mergecallfamilies` here key
        // on `Desc.identity`, so route them through each MethodDesc's
        // funcdesc — whose `identity` is exactly that rowkey. This keeps
        // the partition keyed by funcdesc identity, matching both the
        // calltable rows (`build_calltable_row` keys by `desc.rowkey()`)
        // and the rtyper-side retrieval (`funcdesc.getcallfamily()`).
        let head_funcdesc = descs[0].borrow().funcdesc.func();
        let mut shape = args.rawshape();
        shape.shape_cnt += 1;
        let desc_entries: Vec<DescEntry> = descs.iter().cloned().map(DescEntry::Method).collect();
        let row = build_calltable_row(&desc_entries, args, op_key)?;
        let other_funcdescs: Vec<Rc<RefCell<FunctionDesc>>> = descs
            .iter()
            .skip(1)
            .map(|d| d.borrow().funcdesc.func())
            .collect();
        let borrowed: Vec<_> = other_funcdescs.iter().map(|d| d.borrow()).collect();
        let others: Vec<&Desc> = borrowed.iter().map(|d| &d.base).collect();
        head_funcdesc
            .borrow()
            .base
            .record_call_site(&others, shape, row)
    }

    /// RPython `MethodDesc.simplify_desc_set(descs)` (description.py).
    pub(crate) fn simplify_desc_set(descs: &mut std::collections::BTreeMap<DescKey, DescEntry>) {
        let mut lst: Vec<Rc<RefCell<MethodDesc>>> = descs
            .values()
            .filter_map(|entry| entry.as_method())
            .collect();
        if lst.len() <= 1 {
            return;
        }

        // description.py:486-504 — keep only the intersection of all flags.
        let mut commonflags = lst[0].borrow().flags.clone();
        commonflags.retain(|key, value| {
            lst[1..]
                .iter()
                .all(|desc| desc.borrow().flags.get(key) == Some(value))
        });

        let mut replacements: Vec<(DescKey, DescEntry)> = Vec::new();
        for desc in &lst {
            let borrowed = desc.borrow();
            if borrowed.flags != commonflags {
                let newdesc = borrowed.base.bookkeeper.getmethoddesc(
                    &borrowed.funcdesc,
                    borrowed.originclassdef,
                    borrowed.selfclassdef,
                    &borrowed.name,
                    commonflags.clone(),
                );
                replacements.push((borrowed.base.identity, DescEntry::Method(newdesc)));
            }
        }
        for (old_key, new_entry) in replacements {
            descs.remove(&old_key);
            descs.insert(new_entry.desc_key(), new_entry);
        }

        // description.py:505-519 — remove methods shadowed by a more
        // general selfclassdef on the same func/origin/name triple.
        lst = descs
            .values()
            .filter_map(|entry| entry.as_method())
            .collect();
        #[expect(
            clippy::type_complexity,
            reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
        )]
        let mut groups: HashMap<
            (DescKey, ClassDefKey, String),
            Vec<Rc<RefCell<MethodDesc>>>,
        > = HashMap::new();
        for desc in &lst {
            let borrowed = desc.borrow();
            if borrowed.selfclassdef.is_none() {
                continue;
            }
            groups
                .entry((
                    borrowed.funcdesc.desc_key(),
                    borrowed.originclassdef,
                    borrowed.name.clone(),
                ))
                .or_default()
                .push(desc.clone());
        }
        for group in groups.values() {
            if group.len() <= 1 {
                continue;
            }
            let mut remove: Vec<DescKey> = Vec::new();
            for desc1 in group {
                let borrowed1 = desc1.borrow();
                let Some(cdef1) = borrowed1.selfclassdef else {
                    continue;
                };
                for desc2 in group {
                    let borrowed2 = desc2.borrow();
                    let Some(cdef2) = borrowed2.selfclassdef else {
                        continue;
                    };
                    if cdef1 == cdef2 {
                        continue;
                    }
                    let Some(classdef1) = borrowed1.base.bookkeeper.lookup_classdef(cdef1) else {
                        continue;
                    };
                    let Some(classdef2) = borrowed2.base.bookkeeper.lookup_classdef(cdef2) else {
                        continue;
                    };
                    if classdef1.borrow().issubclass(&classdef2) {
                        remove.push(borrowed1.base.identity);
                        break;
                    }
                }
            }
            for key in remove {
                descs.remove(&key);
            }
        }
    }
}

/// RPython helper `new_or_old_class(c)` (description.py).
///
/// Upstream returns `c.__class__` when available, and `type(c)`
/// otherwise. The HostObject carrier exposes the same query via
/// [`HostObject::class_of`], with `Opaque` remaining the only
/// unresolved case because its runtime type is intentionally hidden
/// from the Rust port.
pub fn new_or_old_class(pyobj: &HostObject) -> Option<HostObject> {
    pyobj.class_of()
}

/// RPython `read_attribute` callback type for [`FrozenDesc`]
/// (description.py `lambda attr: getattr(pyobj, attr)`). Returns
/// `Ok(value)` for a present attribute, `Err(HostGetAttrError::Missing)`
/// for upstream's `AttributeError`, and
/// `Err(HostGetAttrError::Unsupported)` for every other host-side
/// failure (upstream's non-AttributeError exceptions propagate instead
/// of being swallowed). Kept as a boxed `Fn` so subclasses / test
/// harnesses can wire in custom attribute sources the way upstream
/// allows the caller to pass `read_attribute=...` into
/// `FrozenDesc.__init__`.
pub(crate) type FrozenReadAttr =
    Box<dyn Fn(&str) -> Result<ConstValue, crate::flowspace::model::HostGetAttrError>>;

/// RPython `class FrozenDesc(Desc)` (description.py).
pub struct FrozenDesc {
    pub base: Desc,
    /// RPython `self.attrcache = {}` (description.py).
    pub attrcache: RefCell<HashMap<String, ConstValue>>,
    /// RPython `self.knowntype = new_or_old_class(pyobj)` (description.py).
    pub knowntype: Option<HostObject>,
    /// Upstream `FrozenDesc.pyobj` when the frozen object is not a
    /// HostObject (`ConstValue::Repr`). HostObject frozen PBCs keep
    /// `base.pyobj`.
    const_value: Option<ConstValue>,
    /// RPython `self._read_attribute` (description.py:533-534) — the
    /// caller-supplied attribute-source closure, or the
    /// `lambda attr: getattr(pyobj, attr)` default when none is
    /// provided. Defaults to [`FrozenDesc::default_read_attribute`]
    /// which reads through `HostObject::module_get` for modules.
    _read_attribute: FrozenReadAttr,
}

impl std::fmt::Debug for FrozenDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrozenDesc")
            .field("base", &self.base)
            .field("attrcache", &self.attrcache)
            .field("knowntype", &self.knowntype)
            .field("const_value", &self.const_value)
            .field("_read_attribute", &"<closure>")
            .finish()
    }
}

impl FrozenDesc {
    /// RPython `FrozenDesc.__init__(bookkeeper, pyobj,
    /// read_attribute=None)` (description.py).
    ///
    /// With `read_attribute = None`, upstream installs the default
    /// `lambda attr: getattr(pyobj, attr)`. The Rust port supplies
    /// [`Self::default_read_attribute`] — a host-level `getattr`
    /// mirror for the HostObject kinds currently modelled.
    pub fn new(bookkeeper: Rc<Bookkeeper>, pyobj: HostObject) -> Result<Self, AnnotatorError> {
        let callback = Self::default_read_attribute(pyobj.clone());
        Self::new_with_read_attribute(bookkeeper, pyobj, callback)
    }

    /// RPython `FrozenDesc.__init__(..., read_attribute=callback)` —
    /// the non-default branch (description.py). Callers that
    /// need a custom attribute source hand a closure in directly;
    /// matches upstream's factory pattern.
    pub fn new_with_read_attribute(
        bookkeeper: Rc<Bookkeeper>,
        pyobj: HostObject,
        read_attribute: FrozenReadAttr,
    ) -> Result<Self, AnnotatorError> {
        // upstream assert: `assert bool(pyobj), "__nonzero__ unsupported on frozen PBC %r"`.
        // Rust's HostObject has no __nonzero__ semantic; we accept any HostObject.
        let knowntype = new_or_old_class(&pyobj);
        Ok(FrozenDesc {
            base: Desc::new(bookkeeper, Some(pyobj)),
            attrcache: RefCell::new(HashMap::new()),
            knowntype,
            const_value: None,
            _read_attribute: read_attribute,
        })
    }

    /// A frozen description for a non-HostObject prebuilt constant.
    /// `const_value` is upstream `FrozenDesc.pyobj`, the object the default
    /// `lambda attr: getattr(pyobj, attr)` reads.
    pub fn prebuilt(bookkeeper: Rc<Bookkeeper>, const_value: ConstValue) -> Self {
        let pyobj = const_value.clone();
        FrozenDesc {
            base: Desc::new(bookkeeper, None),
            attrcache: RefCell::new(HashMap::new()),
            knowntype: None,
            const_value: Some(const_value),
            _read_attribute: Box::new(move |attr: &str| {
                match crate::flowspace::model::const_runtime_getattr(&pyobj, attr) {
                    Ok(Some(value)) => Ok(value),
                    _ => Err(crate::flowspace::model::HostGetAttrError::Missing),
                }
            }),
        }
    }

    /// Default `read_attribute` closure — Rust equivalent of upstream
    /// `lambda attr: getattr(pyobj, attr)` (description.py).
    ///
    /// The Rust port routes through [`crate::flowspace::model::host_getattr`].
    /// Upstream's lambda raises `AttributeError` when the name is
    /// absent and re-raises every other host exception untouched; the
    /// Rust callback mirrors that contract by returning
    /// `HostGetAttrError::Missing` / `HostGetAttrError::Unsupported`
    /// verbatim rather than collapsing both to "attribute missing".
    pub fn default_read_attribute(pyobj: HostObject) -> FrozenReadAttr {
        Box::new(move |attr: &str| host_getattr(&pyobj, attr))
    }

    /// RPython `FrozenDesc.has_attribute(attr)` (description.py).
    ///
    /// Upstream wraps `self._read_attribute(attr)` in
    /// `try: ... except AttributeError: return False`; every other
    /// exception escapes. The Rust port mirrors that: `Missing` maps
    /// to `Ok(false)`, `Unsupported` (and any other host-side failure)
    /// escapes as an `AnnotatorError`.
    pub fn has_attribute(&self, attr: &str) -> Result<bool, AnnotatorError> {
        if self.attrcache.borrow().contains_key(attr) {
            return Ok(true);
        }
        match self.read_attribute_raw(attr) {
            Ok(_) => Ok(true),
            Err(crate::flowspace::model::HostGetAttrError::Missing) => Ok(false),
            Err(crate::flowspace::model::HostGetAttrError::Unsupported) => {
                Err(AnnotatorError::new(format!(
                    "FrozenDesc.has_attribute({attr:?}): host getattr is unsupported",
                )))
            }
        }
    }

    /// RPython `FrozenDesc.warn_missing_attribute(attr)` (description.py).
    pub fn warn_missing_attribute(&self, attr: &str) -> Result<bool, AnnotatorError> {
        Ok(!self.has_attribute(attr)? && !attr.starts_with('$'))
    }

    /// Internal helper — reads an attribute through the stored
    /// `_read_attribute` closure. `Err(Missing)` means upstream's
    /// `AttributeError`; `Err(Unsupported)` means a non-AttributeError
    /// host failure the caller must surface. When the caller supplied
    /// a custom callback, this dispatches to it, matching
    /// `FrozenDesc._read_attribute(attr)` in description.py /
    /// 557 / 570.
    fn read_attribute_raw(
        &self,
        attr: &str,
    ) -> Result<ConstValue, crate::flowspace::model::HostGetAttrError> {
        let _position = self.base.bookkeeper.at_position(None);
        (self._read_attribute)(attr)
    }

    /// RPython `FrozenDesc.read_attribute(attr)` (description.py).
    ///
    /// Upstream `read_attribute` propagates `AttributeError` (caller's
    /// `s_read_attribute` then re-catches into `s_ImpossibleValue`)
    /// and re-raises every other exception. The Rust port distinguishes
    /// the two errors in the returned message so downstream callers can
    /// decide whether to fall through (Missing) or bail (Unsupported).
    pub fn read_attribute(&self, attr: &str) -> Result<ConstValue, AnnotatorError> {
        if let Some(v) = self.attrcache.borrow().get(attr) {
            return Ok(v.clone());
        }
        match self.read_attribute_raw(attr) {
            Ok(v) => {
                self.attrcache
                    .borrow_mut()
                    .insert(attr.to_string(), v.clone());
                Ok(v)
            }
            Err(crate::flowspace::model::HostGetAttrError::Missing) => Err(AnnotatorError::new(
                format!("AttributeError: frozen desc has no attribute {attr:?}"),
            )),
            Err(crate::flowspace::model::HostGetAttrError::Unsupported) => {
                Err(AnnotatorError::new(format!(
                    "FrozenDesc.read_attribute({attr:?}): host getattr is unsupported",
                )))
            }
        }
    }

    /// RPython `FrozenDesc.s_read_attribute(attr)` (description.py).
    ///
    /// Upstream catches only `AttributeError`; other exceptions
    /// escape. The Rust port mirrors that split: `Missing` collapses
    /// to `s_ImpossibleValue`, `Unsupported` (and any other
    /// host-side failure) propagates as an `AnnotatorError`.
    pub fn s_read_attribute(&self, attr: &str) -> Result<SomeValue, AnnotatorError> {
        if let Some(v) = self.attrcache.borrow().get(attr) {
            return self.base.bookkeeper.immutablevalue(v);
        }
        match self.read_attribute_raw(attr) {
            Ok(v) => {
                self.attrcache
                    .borrow_mut()
                    .insert(attr.to_string(), v.clone());
                self.base.bookkeeper.immutablevalue(&v)
            }
            Err(crate::flowspace::model::HostGetAttrError::Missing) => Ok(s_impossible_value()),
            Err(crate::flowspace::model::HostGetAttrError::Unsupported) => {
                Err(AnnotatorError::new(format!(
                    "FrozenDesc.s_read_attribute({attr:?}): host getattr is unsupported",
                )))
            }
        }
    }

    /// RPython `FrozenDesc.create_new_attribute(name, value)`
    /// (description.py).
    pub fn create_new_attribute(
        &self,
        name: impl Into<String>,
        value: ConstValue,
    ) -> Result<(), AnnotatorError> {
        let name = name.into();
        if self.read_attribute(&name).is_ok() {
            return Err(AnnotatorError::new(format!("name clash: {name:?}")));
        }
        self.attrcache.borrow_mut().insert(name, value);
        Ok(())
    }

    /// RPython `FrozenDesc.getattrfamily(attrname=None)`
    /// (description.py).
    ///
    pub fn getattrfamily(&self) -> Result<Rc<RefCell<FrozenAttrFamily>>, AnnotatorError> {
        let mut families = self.base.bookkeeper.frozenpbc_attr_families.borrow_mut();
        let rep = families.find_rep(self.base.identity);
        Ok(families
            .get(&rep)
            .cloned()
            .expect("UnionFind.find_rep() must materialize a FrozenAttrFamily"))
    }

    /// RPython `FrozenDesc.queryattrfamily(attrname=None)` (description.py).
    pub fn queryattrfamily(&self) -> Option<Rc<RefCell<FrozenAttrFamily>>> {
        self.base
            .bookkeeper
            .frozenpbc_attr_families
            .borrow_mut()
            .get(&self.base.identity)
            .cloned()
    }

    /// RPython `FrozenDesc.mergeattrfamilies(others, attrname=None)`
    /// (description.py).
    pub fn mergeattrfamilies(&self, others: &[&FrozenDesc]) -> Result<bool, AnnotatorError> {
        if others.is_empty() {
            return Ok(false);
        }
        let mut changed = false;
        let mut families = self.base.bookkeeper.frozenpbc_attr_families.borrow_mut();
        let mut rep = families.find_rep(self.base.identity);
        for desc in others {
            let (changed1, new_rep) = families.union(rep, desc.base.identity);
            changed |= changed1;
            rep = new_rep;
        }
        Ok(changed)
    }
}

/// RPython `class MethodOfFrozenDesc(Desc)` (description.py).
#[derive(Debug)]
pub struct MethodOfFrozenDesc {
    pub base: Desc,
    /// RPython `self.funcdesc` (description.py:606). Held as a
    /// [`FuncDescEntry`] for the same memo-identity reason as
    /// [`MethodDesc::funcdesc`].
    pub(crate) funcdesc: FuncDescEntry,
    pub frozendesc: Rc<RefCell<FrozenDesc>>,
}

impl MethodOfFrozenDesc {
    /// RPython `MethodOfFrozenDesc.__init__(bookkeeper, funcdesc,
    /// frozendesc)` (description.py).
    pub(crate) fn new(
        bookkeeper: Rc<Bookkeeper>,
        funcdesc: FuncDescEntry,
        frozendesc: Rc<RefCell<FrozenDesc>>,
    ) -> Self {
        MethodOfFrozenDesc {
            base: Desc::new(bookkeeper, None),
            funcdesc,
            frozendesc,
        }
    }

    /// RPython `MethodOfFrozenDesc.func_args(args)` (description.py):
    ///
    /// ```python
    /// def func_args(self, args):
    ///     from rpython.annotator.model import SomePBC
    ///     s_self = SomePBC([self.frozendesc])
    ///     return args.prepend(s_self)
    /// ```
    ///
    pub fn func_args(
        &self,
        args: &ArgumentsForTranslation,
    ) -> Result<ArgumentsForTranslation, AnnotatorError> {
        // upstream: `s_self = SomePBC([self.frozendesc]);
        //            return args.prepend(s_self)`.
        let s_self = SomePBC::new(vec![DescEntry::Frozen(self.frozendesc.clone())], false);
        Ok(args.prepend(SomeValue::PBC(s_self)))
    }

    /// RPython `MethodOfFrozenDesc.pycall(whence, args,
    /// s_previous_result, op)` (description.py).
    ///
    /// ```python
    /// def pycall(self, whence, args, s_previous_result, op=None):
    ///     return self.funcdesc.pycall(whence, self.func_args(args),
    ///                                 s_previous_result, op)
    /// ```
    pub(crate) fn pycall(
        &self,
        whence: Option<(
            crate::flowspace::model::GraphRef,
            crate::flowspace::model::BlockRef,
            usize,
        )>,
        args: &ArgumentsForTranslation,
        s_previous_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        let func_args = self.func_args(args)?;
        self.funcdesc
            .func()
            .borrow()
            .pycall(whence, &func_args, s_previous_result, op_key)
    }

    /// RPython `MethodOfFrozenDesc.get_graph(args, op)` (description.py).
    pub(crate) fn get_graph(
        &self,
        args: &ArgumentsForTranslation,
        op_key: Option<PositionKey>,
    ) -> Result<Rc<PyGraph>, AnnotatorError> {
        let func_args = self.func_args(args)?;
        self.funcdesc.func().borrow().get_graph(&func_args, op_key)
    }

    /// RPython `MethodOfFrozenDesc.rowkey()` (description.py).
    pub(crate) fn rowkey(&self) -> DescKey {
        self.funcdesc.func().borrow().base.identity
    }

    /// RPython `MethodOfFrozenDesc.consider_call_site(descs, args,
    /// s_result, op)` (description.py).
    ///
    /// Identical structure to [`MethodDesc::consider_call_site`] —
    /// `shape.shape_cnt += 1` for the bound frozen instance that
    /// `func_args` prepends via `SomePBC([self.frozendesc])`.
    pub(crate) fn consider_call_site(
        descs: &[Rc<RefCell<MethodOfFrozenDesc>>],
        args: &ArgumentsForTranslation,
        _s_result: &SomeValue,
        op_key: Option<PositionKey>,
    ) -> Result<(), AnnotatorError> {
        if descs.is_empty() {
            return Ok(());
        }
        // Route through the funcdesc so the call family is keyed by
        // `rowkey()` (the funcdesc) rather than the methoddesc's own
        // identity — see `MethodDesc::consider_call_site` for the
        // rationale (description.py, :636-637).
        let head_funcdesc = descs[0].borrow().funcdesc.func();
        let mut shape = args.rawshape();
        shape.shape_cnt += 1;
        let desc_entries: Vec<DescEntry> = descs
            .iter()
            .cloned()
            .map(DescEntry::MethodOfFrozen)
            .collect();
        let row = build_calltable_row(&desc_entries, args, op_key)?;
        let other_funcdescs: Vec<Rc<RefCell<FunctionDesc>>> = descs
            .iter()
            .skip(1)
            .map(|d| d.borrow().funcdesc.func())
            .collect();
        let borrowed: Vec<_> = other_funcdescs.iter().map(|d| d.borrow()).collect();
        let others: Vec<&Desc> = borrowed.iter().map(|d| &d.base).collect();
        head_funcdesc
            .borrow()
            .base
            .record_call_site(&others, shape, row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::classdesc::ClassDef;
    use crate::annotator::listdef::ListDef;
    use crate::annotator::model::{
        SomeDict, SomeException, SomeInstance, SomeInteger, SomeIterator, SomeList, SomePBC,
        SomePtr, SomeString, SomeTuple, SomeValue,
    };
    use crate::annotator::signature::TypeMarker;
    use crate::flowspace::argument::CallShape;
    use crate::flowspace::model::Hlvalue;
    use rustpython_compiler::{Mode, compile as rp_compile};
    use rustpython_compiler_core::bytecode::ConstantData;

    fn desc_key(id: usize) -> DescKey {
        DescKey::from_raw(id)
    }

    fn simple_shape() -> CallShape {
        CallShape {
            shape_cnt: 0,
            shape_keys: Vec::new(),
            shape_star: false,
        }
    }

    #[test]
    fn call_family_initial_state() {
        let cf = CallFamily::new(desc_key(1));
        assert!(cf.descs.contains_key(&desc_key(1)));
        assert!(cf.modified);
        assert!(!cf.normalized);
        assert_eq!(cf.total_calltable_size, 0);
    }

    #[test]
    fn call_family_update_merges_descs_and_calltables() {
        let mut cf1 = CallFamily::new(desc_key(1));
        let mut cf2 = CallFamily::new(desc_key(2));
        cf2.calltable_add_row(simple_shape(), CallTableRow::new());
        cf1.update(&cf2);
        assert!(cf1.descs.contains_key(&desc_key(1)));
        assert!(cf1.descs.contains_key(&desc_key(2)));
        assert_eq!(cf1.total_calltable_size, 1);
    }

    #[test]
    fn call_family_calltable_dedup() {
        let mut cf = CallFamily::new(desc_key(1));
        cf.calltable_add_row(simple_shape(), CallTableRow::new());
        cf.calltable_add_row(simple_shape(), CallTableRow::new());
        // Same row — add should dedup.
        assert_eq!(cf.total_calltable_size, 1);
        assert_eq!(
            cf.calltable_lookup_row(&simple_shape(), &CallTableRow::new()),
            Some(0)
        );
    }

    #[test]
    fn call_family_calltable_lookup_miss() {
        let cf = CallFamily::new(desc_key(1));
        assert!(
            cf.calltable_lookup_row(&simple_shape(), &CallTableRow::new())
                .is_none()
        );
    }

    #[test]
    fn call_family_absorb_alias() {
        let mut a = CallFamily::new(desc_key(1));
        let b = CallFamily::new(desc_key(2));
        a.absorb(&b);
        assert!(a.descs.contains_key(&desc_key(2)));
    }

    #[test]
    fn frozen_attr_family_tracks_attrs() {
        let mut faf = FrozenAttrFamily::new(desc_key(1));
        faf.set_s_value("x", SomeValue::Integer(SomeInteger::default()));
        assert!(matches!(faf.get_s_value("x"), SomeValue::Integer(_)));
        assert!(matches!(faf.get_s_value("y"), SomeValue::Impossible));
    }

    #[test]
    fn frozen_attr_family_update_merges() {
        let mut a = FrozenAttrFamily::new(desc_key(1));
        let mut b = FrozenAttrFamily::new(desc_key(2));
        a.set_s_value("x", SomeValue::Integer(SomeInteger::default()));
        b.set_s_value("y", SomeValue::String(SomeString::default()));
        a.update(&b);
        assert!(matches!(a.get_s_value("x"), SomeValue::Integer(_)));
        assert!(matches!(a.get_s_value("y"), SomeValue::String(_)));
        assert!(a.descs.contains_key(&desc_key(2)));
    }

    #[test]
    fn class_attr_family_tracks_single_attr() {
        let mut caf = ClassAttrFamily::new(desc_key(1));
        caf.set_s_value("x", SomeValue::Integer(SomeInteger::default()));
        // `attrname` is ignored by upstream — same s_value regardless.
        assert!(matches!(caf.get_s_value("x"), SomeValue::Integer(_)));
        assert!(matches!(caf.get_s_value("y"), SomeValue::Integer(_)));
    }

    #[test]
    fn class_attr_family_update_unions_s_value() {
        // Use compatible integer types to stay within the pair-union
        // subset.
        let mut a = ClassAttrFamily::new(desc_key(1));
        let mut b = ClassAttrFamily::new(desc_key(2));
        a.set_s_value("x", SomeValue::Integer(SomeInteger::new(true, false)));
        b.set_s_value("x", SomeValue::Integer(SomeInteger::new(false, false)));
        a.update(&b).unwrap();
        // Widened to signed.
        if let SomeValue::Integer(si) = &a.s_value {
            assert!(!si.nonneg);
        } else {
            panic!("expected SomeInteger s_value after union");
        }
    }

    /// `ClassAttrFamily.commonbase` defaults to `None` until populated
    /// by `merge_classpbc_getattr_into_classdef` (normalizecalls.py).
    /// `update`/`absorb` propagate descs / s_value but never touch
    /// `commonbase` — upstream attaches it post-hoc on the live family
    /// instance rather than during merging.
    #[test]
    fn class_attr_family_commonbase_default_none_and_unchanged_by_update() {
        let mut a = ClassAttrFamily::new(desc_key(1));
        let b = ClassAttrFamily::new(desc_key(2));
        assert!(a.commonbase.is_none(), "default commonbase must be None");
        a.update(&b).unwrap();
        assert!(a.commonbase.is_none(), "update must not touch commonbase");
    }

    // Desc + FunctionDesc (commit 2)

    fn bk() -> Rc<Bookkeeper> {
        Rc::new(Bookkeeper::new())
    }

    fn ann_bk() -> (
        Rc<crate::annotator::annrpython::RPythonAnnotator>,
        Rc<Bookkeeper>,
    ) {
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        (ann, bk)
    }

    fn int_sig(names: &[&str]) -> Signature {
        Signature::new(names.iter().map(|s| s.to_string()).collect(), None, None)
    }

    fn compiled_graph_func(
        src: &str,
        defaults: Vec<Constant>,
    ) -> crate::flowspace::model::GraphFunc {
        let code = rp_compile(src, Mode::Exec, "<test>", Default::default())
            .expect("compile should succeed");
        let inner = code
            .constants
            .iter()
            .find_map(|c| match c {
                ConstantData::Code { code } => Some(&**code),
                _ => None,
            })
            .expect("function body should be a code constant");
        crate::flowspace::model::GraphFunc::from_host_code(
            crate::flowspace::bytecode::HostCode::from_code(inner),
            Constant::new(ConstValue::Dict(Default::default())),
            defaults,
        )
    }

    #[test]
    fn desc_getcallfamily_materializes_unionfind_entry() {
        let desc = Desc::new(bk(), None);
        assert!(desc.querycallfamily().is_none());
        let family = desc.getcallfamily().expect("callfamily must be created");
        assert!(family.borrow().descs.contains_key(&desc.identity));
        assert!(desc.querycallfamily().is_some());
    }

    #[test]
    fn function_desc_cachedgraph_derives_alt_name_from_key() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f():\n    return 1\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            None,
        );
        let graph = fd
            .cachedgraph(
                GraphCacheKey::String("arg-or var".to_string()),
                None,
                Some(Box::new(|_translator, _func| {
                    Ok(make_pygraph(
                        Signature::new(Vec::new(), None, None),
                        Some(Vec::new()),
                    ))
                })),
            )
            .expect("builder graph");

        assert_eq!(graph.graph.borrow().name, "f__arg_or_var");
    }

    #[test]
    fn function_desc_cachedgraph_surfaces_recorded_lift_error() {
        let fd = FunctionDesc::new(bk(), None, "bad_leaf", int_sig(&[]), None, None);
        fd.record_lift_error("producer failed before pygraph lift".to_string());

        let err = fd
            .cachedgraph(
                GraphCacheKey::None,
                None,
                Some(Box::new(|_translator, _func| {
                    panic!("cachedgraph must not call buildgraph after recorded lift error")
                })),
            )
            .expect_err("recorded pyre lift error must surface at cachedgraph");

        let msg = err.msg.expect("AnnotatorError should carry message");
        assert!(msg.contains("bad_leaf.cachedgraph: source lift failed"));
        assert!(msg.contains("producer failed before pygraph lift"));
    }

    /// `translator.buildflowgraph` keeps `func.__code__` when construction
    /// raises. A pending lift that panics must leave the code-object slot
    /// in place so `cachedgraph` reports that construction error instead of
    /// `missing code object`.
    #[test]
    fn source_template_keeps_pending_when_lift_panics() {
        let fd = FunctionDesc::new(bk(), None, "callee", int_sig(&[]), None, None);
        fd.set_source_graph(SourceGraph::new(|| {
            panic!("raising operation result cannot flow into exception link")
        }));
        assert!(fd.source_template().is_none());
        assert!(
            matches!(&*fd.source_graph.borrow(), Some(SourceGraph::Pending(_))),
            "FunctionDesc.buildgraph must keep the code object when the lift panics"
        );
        let err = fd
            .cachedgraph(GraphCacheKey::None, None, None)
            .expect_err("panicking lift must not fall through to missing code object");
        let msg = err.msg.expect("AnnotatorError should carry message");
        assert!(msg.contains("callee.cachedgraph: source lift failed"));
        assert!(msg.contains("raising operation result cannot flow into exception link"));
        assert!(!msg.contains("missing code object"));
        assert!(
            matches!(&*fd.source_graph.borrow(), Some(SourceGraph::Pending(_))),
            "cachedgraph must leave the pending code object in place"
        );
    }

    #[test]
    fn cachedgraph_clones_the_prefilled_lifted_template_per_key() {
        let fd = FunctionDesc::new(bk(), None, "isconstant", int_sig(&["value"]), None, None);
        let template = make_pygraph(int_sig(&["value"]), Some(Vec::new()));
        fd.install_source_template(template.clone());

        let first = fd
            .cachedgraph(
                GraphCacheKey::Position(PositionKey::new(1, 2, 3)),
                None,
                None,
            )
            .expect("clone of lifted template");
        let second = fd
            .cachedgraph(
                GraphCacheKey::Position(PositionKey::new(1, 2, 4)),
                None,
                None,
            )
            .expect("second clone");

        assert!(!Rc::ptr_eq(&first, &template));
        assert!(!Rc::ptr_eq(&first, &second));
        assert_eq!(
            first.graph.borrow().name,
            "isconstant__call_location_g1_b2_i3"
        );
        assert_eq!(fd.cache.borrow().len(), 2);
        assert!(
            !fd.cache.borrow().contains_key(&GraphCacheKey::None),
            "specialized keys must not insert the unrequested None template"
        );
    }

    #[test]
    fn cachedgraph_specialized_key_only_does_not_cache_none() {
        let fd = FunctionDesc::new(bk(), None, "isconstant", int_sig(&["value"]), None, None);
        let template = make_pygraph(int_sig(&["value"]), Some(Vec::new()));
        fd.install_source_template(template);
        let graph = fd
            .cachedgraph(
                GraphCacheKey::Position(PositionKey::new(1, 2, 3)),
                None,
                None,
            )
            .expect("specialized graph");
        assert!(
            !fd.cache.borrow().contains_key(&GraphCacheKey::None),
            "AccessDirect / Position keys must not insert GraphCacheKey::None"
        );
        let graphs = fd.getgraphs();
        assert_eq!(graphs.len(), 1);
        assert!(Rc::ptr_eq(&graphs[0], &graph));
    }

    #[test]
    fn getuniquegraph_one_specialized_key_with_template_is_unique() {
        let fd = FunctionDesc::new(bk(), None, "f", int_sig(&["x"]), None, None);
        let template = make_pygraph(int_sig(&["x"]), Some(Vec::new()));
        fd.install_source_template(template);
        let graph = fd
            .cachedgraph(
                GraphCacheKey::Position(PositionKey::new(1, 2, 3)),
                None,
                None,
            )
            .expect("specialized graph");
        assert_eq!(fd.cache.borrow().len(), 1);
        let unique = fd.getuniquegraph().expect("one requested graph is unique");
        assert!(Rc::ptr_eq(&unique, &graph));
    }

    #[test]
    fn cachedgraph_none_key_installs_the_template_itself() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };

        let mut host_func =
            GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "stub",
            int_sig(&["x"]),
            None,
            None,
        );
        let startblock = Block::shared(vec![Hlvalue::Variable(Variable::named("x"))]);
        let func = GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new("stub", startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("__unsafe_stub_result");
        let s_result = SomeValue::Integer(SomeInteger::default());
        *return_var.annotation.borrow_mut() = Some(Rc::new(s_result.clone()));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let stub = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_external_stub(stub.clone(), s_result);

        let none = fd
            .cachedgraph(GraphCacheKey::None, None, None)
            .expect("first buildflowgraph of a signature stub");
        assert!(
            Rc::ptr_eq(&none, &stub),
            "cachedgraph(None) inserts the template Rc itself"
        );
        let link_ann = {
            let g = none.graph.borrow();
            let start = g.startblock.borrow();
            let link = start.exits[0].borrow();
            match &link.args[0] {
                Some(Hlvalue::Variable(v)) => v.annotation.borrow().clone(),
                _ => None,
            }
        };
        assert!(
            matches!(link_ann.as_deref(), Some(SomeValue::Integer(_))),
            "signature stub None graph keeps its result annotation, got {link_ann:?}"
        );
    }

    #[test]
    fn getuniquenondirectgraph_access_direct_only_desc_has_no_regular_graph() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template);
        fd.record_access_directly_graph()
            .expect("AccessDirect cache clone");
        assert!(
            !fd.cache.borrow().contains_key(&GraphCacheKey::None),
            "AccessDirect-only desc must not insert unrequested None"
        );
        let err = super::super::specialize::getuniquenondirectgraph(&fd)
            .expect_err("AD-only desc has no regular graph");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("expected one non-direct graph, got 0")
        );
    }

    /// `specialize_argtype` `cachedgraph` mints a fresh residual stub
    /// from the desc's External `s_result` (`register_external` /
    /// `SomeExternalFunction.call`). `copygraph` copyvar would drop
    /// that annotation; a bodyless external has no body to re-flow, so
    /// the declared result stays.
    #[test]
    fn cachedgraph_keeps_signature_stub_return_annotation_per_key() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };

        let mut host_func = GraphFunc::new(
            "alloc_box",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "alloc_box",
            int_sig(&["value"]),
            None,
            None,
        );
        let startblock = Block::shared(vec![Hlvalue::Variable(Variable::named("value"))]);
        let func = GraphFunc::new(
            "alloc_box",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        let mut graph_inner = FunctionGraph::new("alloc_box", startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("__unsafe_stub_result");
        let s_result = SomeValue::Integer(SomeInteger::default());
        *return_var.annotation.borrow_mut() = Some(std::rc::Rc::new(s_result.clone()));
        let link = std::rc::Rc::new(std::cell::RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let stub = std::rc::Rc::new(PyGraph {
            graph: std::rc::Rc::new(std::cell::RefCell::new(graph_inner)),
            func,
            signature: std::cell::RefCell::new(int_sig(&["value"])),
            defaults: std::cell::RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_external_stub(stub.clone(), s_result);
        {
            let g = stub.graph.borrow();
            if let Hlvalue::Variable(v) = &g.startblock.borrow().inputargs[0] {
                *v.annotation.borrow_mut() =
                    Some(std::rc::Rc::new(SomeValue::Integer(SomeInteger::default())));
            }
        }

        let cloned = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("GcBox".into())]),
                None,
                None,
            )
            .expect("clone of residual signature stub");
        let link_ann = {
            let g = cloned.graph.borrow();
            let start = g.startblock.borrow();
            let link = start.exits[0].borrow();
            match &link.args[0] {
                Some(Hlvalue::Variable(v)) => v.annotation.borrow().clone(),
                _ => None,
            }
        };
        assert!(
            matches!(link_ann.as_deref(), Some(SomeValue::Integer(_))),
            "per-key stub keeps the External `s_result`, got {link_ann:?}"
        );
        crate::flowspace::model::checkgraph(&cloned.graph.borrow());
        let input_ann = {
            let g = cloned.graph.borrow();
            match &g.startblock.borrow().inputargs[0] {
                Hlvalue::Variable(v) => v.annotation.borrow().clone(),
                _ => None,
            }
        };
        assert!(
            input_ann.is_none(),
            "specialize_argtype copy re-binds inputs, got {input_ann:?}"
        );
    }

    /// Look-inside `fn id(x) -> x`: `copyvar` drops the unique graph's
    /// annotation so a later `cachedgraph` key re-flows instead of
    /// inheriting `SomeInteger` on input and the return link.
    #[test]
    fn cachedgraph_identity_graph_does_not_leak_unique_annotation_into_later_keys() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };

        let host_func = GraphFunc::new("id", Constant::new(ConstValue::Dict(Default::default())));
        let fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "id",
            int_sig(&["x"]),
            None,
            None,
        );
        let x = Variable::named("x");
        *x.annotation.borrow_mut() = Some(Rc::new(SomeValue::Integer(SomeInteger::default())));
        let startblock = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let func = GraphFunc::new("id", Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new("id", startblock.clone());
        graph_inner.func = Some(func.clone());
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(x)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let identity = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_source_template(identity);

        let input_and_link = |graph: &PyGraph| {
            let g = graph.graph.borrow();
            let start = g.startblock.borrow();
            let input = match &start.inputargs[0] {
                Hlvalue::Variable(v) => v.annotation.borrow().clone(),
                _ => None,
            };
            let link = match &start.exits[0].borrow().args[0] {
                Some(Hlvalue::Variable(v)) => v.annotation.borrow().clone(),
                _ => None,
            };
            (input, link)
        };

        for key in [
            GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
            GraphCacheKey::Tuple(vec![GraphCacheKey::String("str".into())]),
        ] {
            let copied = fd
                .cachedgraph(key, None, None)
                .expect("clone of look-inside identity graph");
            let (input_ann, link_ann) = input_and_link(&copied);
            assert!(
                input_ann.is_none() && link_ann.is_none(),
                "look-inside identity copy must not inherit unique SomeInteger, \
                 input={input_ann:?} link={link_ann:?}"
            );
        }
    }

    /// A `dont_look_inside` desc whose unique graph is a lifted body
    /// (ops, no `_signature_`) keeps those ops on a later `cachedgraph`
    /// key. Minting from an annotated startblock exit would drop the body.
    #[test]
    fn cachedgraph_dont_look_inside_lifted_body_keeps_operations_per_key() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, SpaceOperation, Variable,
        };

        let mut host_func =
            GraphFunc::new("body", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "body",
            int_sig(&["x"]),
            None,
            None,
        );
        assert!(fd.annsignature.is_none());
        let x = Variable::named("x");
        let startblock = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let func = GraphFunc::new("body", Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new("body", startblock.clone());
        graph_inner.func = Some(func.clone());
        let tmp = Variable::named("t");
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(x.clone()), Hlvalue::Variable(x.clone())],
            Hlvalue::Variable(tmp.clone()),
        ));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(tmp)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let body = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_source_template(body);

        let copied = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
                None,
                None,
            )
            .expect("clone of lifted body");
        let ops = copied.graph.borrow().startblock.borrow().operations.len();
        assert!(
            ops >= 1,
            "later key must keep the lifted body's operations, got {ops}"
        );
        crate::flowspace::model::checkgraph(&copied.graph.borrow());
    }

    /// A lifted body with ops, `_signature_` set, and
    /// `_jit_look_inside_ = False` still `copygraph`s: bodyless-ness is
    /// the External slot (`register_external` /
    /// `SomeExternalFunction.call`), not the JIT hint or `_signature_`.
    #[test]
    fn cachedgraph_lifted_body_with_signature_and_hint_keeps_operations() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, SpaceOperation, Variable,
        };

        let mut host_func =
            GraphFunc::new("body", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "body",
            int_sig(&["x"]),
            None,
            None,
        );
        fd.annsignature = Some(Rc::new(AnnSignature {
            params: vec![ParamType::Marker(TypeMarker::AnyType)],
            result: ParamType::Annotation(Box::new(SomeValue::Integer(SomeInteger::default()))),
        }));
        let x = Variable::named("x");
        let startblock = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let func = GraphFunc::new("body", Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new("body", startblock.clone());
        graph_inner.func = Some(func.clone());
        let tmp = Variable::named("t");
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(x.clone()), Hlvalue::Variable(x.clone())],
            Hlvalue::Variable(tmp.clone()),
        ));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(tmp)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let body = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_source_template(body);
        assert!(fd.residual_signature_result().is_none());

        let copied = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
                None,
                None,
            )
            .expect("clone of lifted body");
        let ops = copied.graph.borrow().startblock.borrow().operations.len();
        assert!(
            ops >= 1,
            "later key must keep the lifted body's operations, got {ops}"
        );
        crate::flowspace::model::checkgraph(&copied.graph.borrow());
    }

    fn canraise_startblock_pygraph() -> Rc<PyGraph> {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Link, SpaceOperation, Variable,
            c_last_exception,
        };

        let startblock = Block::shared(vec![]);
        let func = GraphFunc::new(
            "canraise",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        let mut graph_inner = FunctionGraph::new("canraise", startblock.clone());
        graph_inner.func = Some(func.clone());
        let op_result = Hlvalue::Variable(Variable::named("res"));
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "call",
            vec![],
            op_result.clone(),
        ));
        startblock.borrow_mut().exitswitch = Some(Hlvalue::Constant(c_last_exception()));
        let normal = Rc::new(RefCell::new(Link::new(
            vec![op_result],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        let last_exception = Hlvalue::Variable(Variable::named("last_exception"));
        let last_exc_value = Hlvalue::Variable(Variable::named("last_exc_value"));
        let exceptional = Rc::new(RefCell::new(Link::new(
            vec![last_exception.clone(), last_exc_value.clone()],
            Some(graph_inner.exceptblock.clone()),
            Some(Hlvalue::Constant(Constant::new(ConstValue::builtin(
                "Exception",
            )))),
        )));
        exceptional
            .borrow_mut()
            .extravars(Some(last_exception), Some(last_exc_value));
        startblock.closeblock(vec![normal, exceptional]);
        Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&[])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        })
    }

    /// Copied canraise startblocks keep the raising op last: no post-hoc
    /// `same_as` is inserted, so `Block.raising_op` stays `operations[-1]`
    /// and `checkgraph` accepts the copy.
    #[test]
    fn copied_canraise_startblock_keeps_raising_op_last_and_passes_checkgraph() {
        let graph = canraise_startblock_pygraph();
        let copied = copy_or_mint_unique_graph(&graph, "canraise_copy", int_sig(&[]), None);
        crate::flowspace::model::checkgraph(&copied.graph.borrow());
        let start = copied.graph.borrow().startblock.clone();
        let b = start.borrow();
        let opnames: Vec<&str> = b.operations.iter().map(|op| op.opname.as_str()).collect();
        assert!(
            opnames.iter().all(|name| *name != "same_as"),
            "copied canraise startblock must not add same_as, got {opnames:?}"
        );
        assert_eq!(
            b.operations.last().map(|op| op.opname.as_str()),
            Some("call")
        );
        assert!(b.canraise());
        assert_eq!(b.raising_op().map(|op| op.opname.as_str()), Some("call"));
    }

    /// The per-key stub's return annotation is the External slot's
    /// `s_result` (`register_external` / `SomeExternalFunction.call`),
    /// even when a startblock exit carries a different annotation.
    #[test]
    fn cachedgraph_signature_stub_result_comes_from_annsignature() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };

        let mut host_func =
            GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "stub",
            int_sig(&["x"]),
            None,
            None,
        );
        let startblock = Block::shared(vec![Hlvalue::Variable(Variable::named("x"))]);
        let func = GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new("stub", startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("__unsafe_stub_result");
        *return_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Bool(
            crate::annotator::model::SomeBool::new(),
        )));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let stub = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        fd.install_external_stub(stub, SomeValue::Integer(SomeInteger::default()));

        let minted = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
                None,
                None,
            )
            .expect("minted signature stub");
        let link_ann = {
            let g = minted.graph.borrow();
            let start = g.startblock.borrow();
            let link = start.exits[0].borrow();
            match &link.args[0] {
                Some(Hlvalue::Variable(v)) => v.annotation.borrow().clone(),
                _ => None,
            }
        };
        assert!(
            matches!(link_ann.as_deref(), Some(SomeValue::Integer(_))),
            "per-key stub result is the External SomeInteger, got {link_ann:?}"
        );
    }

    /// A first `install_external_stub` of a `SomeList` publishes that
    /// `ListDef` as `_signature_[1]` (`listdef.py` `same_as`). A second
    /// install of the same key panics (`extregistry.py`
    /// `AutoRegisteringType._register`).
    #[test]
    fn install_external_stub_keeps_published_list_signature_identity() {
        use super::super::signature::enforce_signature_return;
        use crate::flowspace::model::{ConstValue, Constant, GraphFunc, HostObject};

        let mut host_func =
            GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "alloc_frame_locals_array_nursery",
            int_sig(&["n"]),
            None,
            None,
        );
        let item = SomeValue::Integer(SomeInteger::default());
        let first = SomeValue::List(SomeList::new(ListDef::new(
            None,
            item.clone(),
            false,
            false,
        )));
        let second = SomeValue::List(SomeList::new(ListDef::new(None, item, false, false)));
        assert!(
            !first.contains(&second),
            "distinct ListDefs must not contain each other"
        );
        fd.install_external_stub(make_pygraph(int_sig(&["n"]), Some(Vec::new())), first);
        let kept = fd
            .residual_signature_result()
            .expect("External s_result after the first install");
        let annsig = fd.annsignature.as_ref().expect("published _signature_");
        enforce_signature_return(
            "alloc_frame_locals_array_nursery",
            &bk(),
            &annsig.result,
            &kept,
        )
        .expect("published ListDef must contain the stub result");
    }

    /// A minted per-key stub keeps the template's func id, defaults and
    /// `access_directly`.
    #[test]
    fn cachedgraph_minted_stub_keeps_template_func_defaults_and_access_directly() {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };

        let mut host_func =
            GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "stub",
            int_sig(&["x"]),
            None,
            None,
        );
        let startblock = Block::shared(vec![Hlvalue::Variable(Variable::named("x"))]);
        let func = GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        let template_func_id = func.id;
        let mut graph_inner = FunctionGraph::new("stub", startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("__unsafe_stub_result");
        let s_result = SomeValue::Integer(SomeInteger::default());
        *return_var.annotation.borrow_mut() = Some(Rc::new(s_result.clone()));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        let stub = Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(graph_inner)),
            func,
            signature: RefCell::new(int_sig(&["x"])),
            defaults: RefCell::new(Some(vec![Constant::new(ConstValue::Int(7))])),
            access_directly: std::cell::Cell::new(true),
        });
        fd.install_external_stub(stub, s_result);

        let minted = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
                None,
                None,
            )
            .expect("minted signature stub");
        assert_eq!(minted.func.id, template_func_id);
        assert_eq!(
            minted
                .defaults
                .borrow()
                .as_ref()
                .map(|defaults| defaults.iter().map(|c| c.value.clone()).collect::<Vec<_>>()),
            Some(vec![ConstValue::Int(7)])
        );
        assert!(minted.access_directly.get());
    }

    /// A minted bodyless-external stub is well-formed when built
    /// (`extfunc.py` `ExternalFunctionRepr.rtype_simple_call`
    /// `direct_call`). `checkgraph` accepts it without a post-hoc
    /// `same_as` definition (`flowspace/model.py` `checkgraph`).
    #[test]
    fn cachedgraph_minted_bodyless_external_stub_passes_checkgraph() {
        use crate::flowspace::model::{GraphFunc, Hlvalue};

        let mut host_func =
            GraphFunc::new("stub", Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let mut fd = FunctionDesc::new(
            bk(),
            Some(HostObject::new_user_function(host_func)),
            "stub",
            int_sig(&["x"]),
            None,
            None,
        );
        let s_result = SomeValue::Integer(SomeInteger::default());
        let template = crate::translator::rtyper::cutover::build_stub_pygraph_for_somevalue(
            "stub".to_string(),
            int_sig(&["x"]),
            s_result.clone(),
        );
        fd.install_external_stub(template, s_result);

        let minted = fd
            .cachedgraph(
                GraphCacheKey::Tuple(vec![GraphCacheKey::String("i32".into())]),
                None,
                None,
            )
            .expect("minted signature stub");
        crate::flowspace::model::checkgraph(&minted.graph.borrow());
        let start = minted.graph.borrow().startblock.clone();
        let start = start.borrow();
        assert_eq!(
            start.operations.len(),
            1,
            "stub body is one direct_call, got {:?}",
            start
                .operations
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(start.operations[0].opname, "direct_call");
        assert!(
            start.operations.iter().all(|op| op.opname != "same_as"),
            "no post-hoc same_as"
        );
        let link = start.exits[0].borrow();
        assert_eq!(
            start.operations[0].result,
            *link.args[0]
                .as_ref()
                .expect("stub Link carries the defined result"),
            "link arg is the direct_call result"
        );
        match &start.operations[0].result {
            Hlvalue::Variable(v) => assert!(
                v.annotation.borrow().is_some(),
                "direct_call result carries s_result"
            ),
            other => panic!("direct_call result must be a Variable, got {other:?}"),
        }
    }

    #[test]
    fn record_access_directly_graph_inserts_the_access_direct_cache_key() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template.clone());

        let graph = fd
            .record_access_directly_graph()
            .expect("AccessDirect cache clone");
        assert!(graph.access_directly.get());
        assert!(!Rc::ptr_eq(&graph, &template));
        assert!(
            fd.cache
                .borrow()
                .keys()
                .any(GraphCacheKey::is_access_direct)
        );
        let again = fd
            .record_access_directly_graph()
            .expect("AccessDirect cache hit");
        assert!(Rc::ptr_eq(&graph, &again));
        let cached = fd
            .cached_access_direct_none()
            .expect("AccessDirect cache entry");
        assert!(Rc::ptr_eq(&graph, &cached));
    }

    #[test]
    fn record_access_directly_graph_from_installs_the_provided_graph() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template.clone());
        let provided = make_pygraph(int_sig(&["self"]), Some(Vec::new()));

        let graph = fd
            .record_access_directly_graph_from(provided.clone())
            .expect("AccessDirect cache install");
        assert!(Rc::ptr_eq(&graph, &provided));
        assert!(graph.access_directly.get());
        assert!(!Rc::ptr_eq(&graph, &template));
    }

    #[test]
    fn record_access_directly_graph_from_keeps_an_existing_cache_graph() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template.clone());
        let first = fd
            .record_access_directly_graph()
            .expect("AccessDirect cache clone");
        let other = make_pygraph(int_sig(&["self"]), Some(Vec::new()));

        let graph = fd
            .record_access_directly_graph_from(other.clone())
            .expect("AccessDirect cache hit");
        assert!(Rc::ptr_eq(&graph, &first));
        assert!(!Rc::ptr_eq(&graph, &other));
    }

    #[test]
    fn record_none_key_graph_from_installs_the_provided_graph() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template.clone());
        let provided = make_pygraph(int_sig(&["self"]), Some(Vec::new()));

        let graph = fd
            .record_none_key_graph_from(provided.clone())
            .expect("None-key cache install");
        assert!(Rc::ptr_eq(&graph, &provided));
        assert!(!graph.access_directly.get());
        assert!(!Rc::ptr_eq(&graph, &template));
        let cached = fd.cached_none_key().expect("None-key cache entry");
        assert!(Rc::ptr_eq(&graph, &cached));
    }

    #[test]
    fn record_none_key_graph_from_keeps_an_existing_cache_graph() {
        let fd = FunctionDesc::new(bk(), None, "pop", int_sig(&["self"]), None, None);
        let template = make_pygraph(int_sig(&["self"]), Some(Vec::new()));
        fd.install_source_template(template.clone());
        let first = fd
            .cachedgraph(GraphCacheKey::None, None, None)
            .expect("None-key template install");
        let other = make_pygraph(int_sig(&["self"]), Some(Vec::new()));

        let graph = fd
            .record_none_key_graph_from(other.clone())
            .expect("None-key cache hit");
        assert!(Rc::ptr_eq(&graph, &first));
        assert!(!Rc::ptr_eq(&graph, &other));
    }

    #[test]
    fn specialize_argtype_uses_known_type_name_in_cache_key() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::Argtype { parms: vec![0] }),
        );
        let mut inputcells = vec![Some(SomeValue::Integer(SomeInteger::default()))];
        let graph = fd
            .specialize(&mut inputcells, None)
            .expect("argtype specialization")
            .expect_graph()
            .unwrap();

        assert_eq!(graph.graph.borrow().name, "f__int");
    }

    #[test]
    fn specialize_argtype_keys_each_listed_index() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x, y):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::Argtype { parms: vec![0, 1] }),
        );
        let mut inputcells = vec![
            Some(SomeValue::Integer(SomeInteger::default())),
            Some(SomeValue::Bool(super::super::model::SomeBool::new())),
        ];
        let graph = fd
            .specialize(&mut inputcells, None)
            .expect("argtype specialization")
            .expect_graph()
            .unwrap();

        assert_eq!(graph.graph.borrow().name, "f__int_bool");
    }

    fn argtype_desc(bk: Rc<Bookkeeper>, name: &str) -> FunctionDesc {
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        FunctionDesc::new(
            bk,
            Some(host),
            name,
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::Argtype { parms: vec![0] }),
        )
    }

    #[test]
    fn specialize_argtype_keys_list_tuple_dict_knowntype_not_shape() {
        // `specialize_argtype` keys `args_s[i].knowntype` (`list` /
        // `tuple` / `OrderedDict` after `SomeDict = SomeOrderedDict`),
        // so two lists of different items share a graph.
        let (_ann, bk) = ann_bk();
        let fd = argtype_desc(bk, "g");
        let list_int = SomeValue::List(SomeList::new(ListDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            false,
            false,
        )));
        let list_str = SomeValue::List(SomeList::new(ListDef::new(
            None,
            SomeValue::String(SomeString::default()),
            false,
            false,
        )));
        let g_int = fd
            .specialize(&mut vec![Some(list_int)], None)
            .expect("list int")
            .expect_graph()
            .unwrap();
        let g_str = fd
            .specialize(&mut vec![Some(list_str)], None)
            .expect("list str")
            .expect_graph()
            .unwrap();
        assert!(Rc::ptr_eq(&g_int, &g_str));
        assert_eq!(g_int.graph.borrow().name, "g__list");

        let tuple_int = SomeValue::Tuple(SomeTuple::new(vec![SomeValue::Integer(
            SomeInteger::default(),
        )]));
        let tuple_pair = SomeValue::Tuple(SomeTuple::new(vec![
            SomeValue::Integer(SomeInteger::default()),
            SomeValue::String(SomeString::default()),
        ]));
        let t1 = fd
            .specialize(&mut vec![Some(tuple_int)], None)
            .expect("tuple int")
            .expect_graph()
            .unwrap();
        let t2 = fd
            .specialize(&mut vec![Some(tuple_pair)], None)
            .expect("tuple pair")
            .expect_graph()
            .unwrap();
        assert!(Rc::ptr_eq(&t1, &t2));
        assert_eq!(t1.graph.borrow().name, "g__tuple");

        let dict_a = SomeValue::Dict(SomeDict::new(crate::annotator::dictdef::DictDef::new(
            None,
            SomeValue::String(SomeString::default()),
            SomeValue::Integer(SomeInteger::default()),
            false,
            false,
            false,
        )));
        let dict_b = SomeValue::Dict(SomeDict::new(crate::annotator::dictdef::DictDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            SomeValue::String(SomeString::default()),
            false,
            false,
            false,
        )));
        let d1 = fd
            .specialize(&mut vec![Some(dict_a)], None)
            .expect("dict a")
            .expect_graph()
            .unwrap();
        let d2 = fd
            .specialize(&mut vec![Some(dict_b)], None)
            .expect("dict b")
            .expect_graph()
            .unwrap();
        assert!(Rc::ptr_eq(&d1, &d2));
        assert_eq!(d1.graph.borrow().name, "g__OrderedDict");
    }

    #[test]
    fn specialize_argtype_instance_keys_classdef() {
        let (_ann, bk) = ann_bk();
        let fd = argtype_desc(bk, "h");
        let class_a = ClassDef::new_standalone("pkg.A", None);
        let class_b = ClassDef::new_standalone("pkg.B", None);
        let inst_a = SomeValue::Instance(SomeInstance::new(
            Some(class_a.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let inst_a2 = SomeValue::Instance(SomeInstance::new(
            Some(class_a),
            false,
            std::collections::BTreeMap::new(),
        ));
        let inst_b = SomeValue::Instance(SomeInstance::new(
            Some(class_b),
            false,
            std::collections::BTreeMap::new(),
        ));
        let g_a = fd
            .specialize(&mut vec![Some(inst_a)], None)
            .expect("inst a")
            .expect_graph()
            .unwrap();
        let g_a2 = fd
            .specialize(&mut vec![Some(inst_a2)], None)
            .expect("inst a2")
            .expect_graph()
            .unwrap();
        let g_b = fd
            .specialize(&mut vec![Some(inst_b)], None)
            .expect("inst b")
            .expect_graph()
            .unwrap();
        assert!(Rc::ptr_eq(&g_a, &g_a2));
        assert!(!Rc::ptr_eq(&g_a, &g_b));
        // `FunctionDesc.cachedgraph` formats a `ClassDesc` through `.name`
        // (`description.py`); `pkg.A` becomes `pkg_A`.
        assert_eq!(g_a.graph.borrow().name, "h__pkg_A");
        assert_eq!(g_b.graph.borrow().name, "h__pkg_B");
    }

    #[test]
    fn specialize_argtype_dont_look_inside_splits_instance_and_tuple() {
        // `_annspecialcase_ = specialize:argtype(0)` reaches
        // `FunctionDesc.specialize` / `pycall` when
        // `_jit_look_inside_ = False` (`description.py
        // FunctionDesc.specialize`, `annrpython.py pycall`).
        // `policy.py look_inside_graph` residualizes later.
        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def alloc(value):\n    return value\n", Vec::new());
        func.annspecialcase = Some("specialize:argtype(0)".to_string());
        func._jit_look_inside_ = Some(false);
        let signature = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let desc = bk
            .newfuncdesc_with_signature(&host, signature.clone())
            .expect("newfuncdesc");
        let fd = desc.as_function().expect("FunctionDesc");
        assert!(
            matches!(
                fd.borrow().specializer.as_ref(),
                Some(Specializer::Argtype { parms }) if parms == &[0]
            ),
            "Bookkeeper.newfuncdesc must install specialize:argtype"
        );
        fd.borrow_mut().install_external_stub(
            dont_look_inside_stub("alloc", signature),
            SomeValue::Impossible,
        );

        let inst = SomeValue::Instance(SomeInstance::new(
            Some(ClassDef::new_standalone("rordereddict::RDict", None)),
            false,
            std::collections::BTreeMap::new(),
        ));
        let tuple = SomeValue::Tuple(SomeTuple::new(vec![SomeValue::Integer(
            SomeInteger::default(),
        )]));
        fd.borrow()
            .pycall(
                None,
                &ArgumentsForTranslation::new(vec![Some(inst.clone())], None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("instance pycall");
        fd.borrow()
            .pycall(
                None,
                &ArgumentsForTranslation::new(vec![Some(tuple.clone())], None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("tuple pycall");
        let g_inst = fd
            .borrow()
            .specialize(&mut vec![Some(inst)], None)
            .expect("instance specialize")
            .expect_graph()
            .unwrap();
        let g_tuple = fd
            .borrow()
            .specialize(&mut vec![Some(tuple)], None)
            .expect("tuple specialize")
            .expect_graph()
            .unwrap();
        assert!(!Rc::ptr_eq(&g_inst, &g_tuple));
    }

    #[test]
    fn specialize_ll_dont_look_inside_splits_list_and_instance() {
        // `rgc.py` `ll_arraycopy` `_annspecialcase_ = specialize:ll`
        // (`objectmodel.py` `specialize.ll`, `annlowlevel.py`
        // `lowlevelspecialize`). `annotation_to_lltype` has no
        // SomeList / SomeInstance case, so the cache key is the
        // annotation class (`SomeValueTag`). List and Instance must
        // not share a unique graph: `mergeinputargs` refuses
        // List ∪ Instance. `_jit_look_inside_ = False` still reaches
        // `FunctionDesc.specialize` (`description.py`);
        // `policy.py look_inside_graph` residualizes later.
        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func(
            "def arraycopy(source, dest, source_start, dest_start, length):\n    return None\n",
            Vec::new(),
        );
        func.annspecialcase = Some("specialize:ll".to_string());
        func._jit_look_inside_ = Some(false);
        let signature = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let desc = bk
            .newfuncdesc_with_signature(&host, signature.clone())
            .expect("newfuncdesc");
        let fd = desc.as_function().expect("FunctionDesc");
        assert!(
            matches!(
                fd.borrow().specializer.as_ref(),
                Some(Specializer::Ll { .. })
            ),
            "Bookkeeper.newfuncdesc must install specialize:ll"
        );
        fd.borrow_mut().install_external_stub(
            dont_look_inside_stub("arraycopy", signature),
            SomeValue::Impossible,
        );

        let list = SomeValue::List(SomeList::new(ListDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            false,
            false,
        )));
        let inst = SomeValue::Instance(SomeInstance::new(
            Some(ClassDef::new_standalone("pyobject::PyObject", None)),
            false,
            std::collections::BTreeMap::new(),
        ));
        let signed = SomeValue::Integer(SomeInteger::default());
        let list_args = vec![
            Some(list.clone()),
            Some(list.clone()),
            Some(signed.clone()),
            Some(signed.clone()),
            Some(signed.clone()),
        ];
        let inst_args = vec![
            Some(inst.clone()),
            Some(inst.clone()),
            Some(signed.clone()),
            Some(signed.clone()),
            Some(signed.clone()),
        ];
        fd.borrow()
            .pycall(
                None,
                &ArgumentsForTranslation::new(list_args.clone(), None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("list pycall");
        fd.borrow()
            .pycall(
                None,
                &ArgumentsForTranslation::new(inst_args.clone(), None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("instance pycall");
        let g_list = fd
            .borrow()
            .specialize(&mut list_args.clone(), None)
            .expect("list specialize")
            .expect_graph()
            .unwrap();
        let g_inst = fd
            .borrow()
            .specialize(&mut inst_args.clone(), None)
            .expect("instance specialize")
            .expect_graph()
            .unwrap();
        assert!(!Rc::ptr_eq(&g_list, &g_inst));
    }

    #[test]
    fn default_specialize_splits_distinct_pointer_lltypes() {
        // `annlowlevel.py` `LowLevelAnnotatorPolicy.lowlevelspecialize`
        // (`specialize:ll` / `specialize__ll`) keys `cachedgraph` on
        // `annotation_to_lltype(s_obj)` for every pointer argument.
        // `objectmodel.py` `specialize.ll`. Two leftover Ptr types must
        // not share a unique graph: `mergeinputargs` refuses
        // `_ptr ∪ _ptr` (`llannotation.py`
        // `pairtype(SomePtr, SomeObject).union`).
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func(
            "def replace_slot(slot, value):\n    return None\n",
            Vec::new(),
        );
        func.annspecialcase = Some("specialize:ll".to_string());
        func._jit_look_inside_ = Some(false);
        let signature = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let desc = bk
            .newfuncdesc_with_signature(&host, signature.clone())
            .expect("newfuncdesc");
        let fd = desc.as_function().expect("FunctionDesc");
        assert!(
            matches!(
                fd.borrow().specializer.as_ref(),
                Some(Specializer::Ll { .. })
            ),
            "Bookkeeper.newfuncdesc must install specialize:ll"
        );
        fd.borrow_mut().install_external_stub(
            dont_look_inside_stub("replace_slot", signature),
            SomeValue::Impossible,
        );

        let ptr_of = |ll: &LowLevelType| match ll {
            LowLevelType::Ptr(p) => (**p).clone(),
            other => panic!("expected Ptr, got {other:?}"),
        };
        let s_gcref = SomeValue::Ptr(SomePtr::new(ptr_of(&GCREF)));
        let s_object = SomeValue::Ptr(SomePtr::new(ptr_of(&OBJECTPTR)));

        let gcref_args = vec![Some(s_gcref.clone()), Some(s_gcref.clone())];
        let object_args = vec![Some(s_object.clone()), Some(s_object.clone())];
        let g_gcref = fd
            .borrow()
            .specialize(&mut gcref_args.clone(), None)
            .expect("gcref specialize")
            .expect_graph()
            .unwrap();
        let g_object = fd
            .borrow()
            .specialize(&mut object_args.clone(), None)
            .expect("object specialize")
            .expect_graph()
            .unwrap();
        let g_gcref_again = fd
            .borrow()
            .specialize(&mut gcref_args.clone(), None)
            .expect("gcref again")
            .expect_graph()
            .unwrap();
        assert!(
            !Rc::ptr_eq(&g_gcref, &g_object),
            "distinct leftover Ptr types must not share a cached graph"
        );
        assert!(
            Rc::ptr_eq(&g_gcref, &g_gcref_again),
            "the same leftover Ptr type reuses the cached graph"
        );
        assert_eq!(fd.borrow().cache.borrow().len(), 2);

        let s_interior = SomeValue::InteriorPtr(
            crate::translator::rtyper::llannotation::SomeInteriorPtr::new(
                crate::translator::rtyper::lltypesystem::lltype::InteriorPtr {
                    PARENTTYPE: Box::new(LowLevelType::Array(Box::new(
                        crate::translator::rtyper::lltypesystem::lltype::Array::gc(
                            LowLevelType::Struct(Box::new(
                                crate::translator::rtyper::lltypesystem::lltype::Struct::new(
                                    "Entry",
                                    vec![("value".into(), (*OBJECTPTR).clone())],
                                ),
                            )),
                        ),
                    ))),
                    TO: Box::new((*OBJECTPTR).clone()),
                    offsets: vec![
                        crate::translator::rtyper::lltypesystem::lltype::InteriorOffset::Index(0),
                        crate::translator::rtyper::lltypesystem::lltype::InteriorOffset::Field(
                            "value".into(),
                        ),
                    ],
                },
            ),
        );
        let interior_args = vec![Some(s_interior.clone()), Some(s_object.clone())];
        let g_interior = fd
            .borrow()
            .specialize(&mut interior_args.clone(), None)
            .expect("interior specialize")
            .expect_graph()
            .unwrap();
        assert!(
            !Rc::ptr_eq(&g_interior, &g_gcref) && !Rc::ptr_eq(&g_interior, &g_object),
            "SomeInteriorPtr leftover must not share a cached graph with SomePtr"
        );
    }

    #[test]
    fn default_specialize_does_not_split_on_pointer_lltypes() {
        // `specialize.py` `default_specialize` keys only
        // `flatten_star_args` + `access_directly`. Distinct leftover
        // Ptr types share the unkeyed graph. Pointer lltype keys belong
        // to `annlowlevel.py` `LowLevelAnnotatorPolicy.lowlevelspecialize`
        // (`specialize:ll`).
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func(
            "def replace_slot(slot, value):\n    return None\n",
            Vec::new(),
        );
        let signature = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let desc = bk
            .newfuncdesc_with_signature(&host, signature.clone())
            .expect("newfuncdesc");
        let fd = desc.as_function().expect("FunctionDesc");
        assert!(
            matches!(
                fd.borrow().specializer.as_ref(),
                Some(Specializer::Default) | None
            ),
            "Bookkeeper.newfuncdesc without annspecialcase is Default"
        );
        // Built template, not `SourceGraph::External`. A generic
        // instantiation is a distinct FunctionDesc (`spec_leaf` /
        // `FunctionDesc.cachedgraph`), not a `cachedgraph` key on one desc.
        fd.borrow()
            .install_source_template(dont_look_inside_stub("replace_slot", signature));

        let ptr_of = |ll: &LowLevelType| match ll {
            LowLevelType::Ptr(p) => (**p).clone(),
            other => panic!("expected Ptr, got {other:?}"),
        };
        let s_gcref = SomeValue::Ptr(SomePtr::new(ptr_of(&GCREF)));
        let s_object = SomeValue::Ptr(SomePtr::new(ptr_of(&OBJECTPTR)));
        let s_int = SomeValue::Integer(SomeInteger::default());

        let gcref_args = vec![Some(s_gcref.clone()), Some(s_gcref.clone())];
        let object_args = vec![Some(s_object.clone()), Some(s_object.clone())];
        let g_gcref = fd
            .borrow()
            .specialize(&mut gcref_args.clone(), None)
            .expect("gcref specialize")
            .expect_graph()
            .unwrap();
        let g_object = fd
            .borrow()
            .specialize(&mut object_args.clone(), None)
            .expect("object specialize")
            .expect_graph()
            .unwrap();
        assert!(
            Rc::ptr_eq(&g_gcref, &g_object),
            "plain default_specialize must not split on pointer lltypes"
        );
        assert_eq!(fd.borrow().cache.borrow().len(), 1);

        let int_func = compiled_graph_func("def add1(a, b):\n    return None\n", Vec::new());
        let int_sig = int_func.code.as_ref().unwrap().signature.clone();
        let int_host = HostObject::new_user_function(int_func);
        let int_desc = bk
            .newfuncdesc_with_signature(&int_host, int_sig.clone())
            .expect("int newfuncdesc");
        let int_fd = int_desc.as_function().expect("FunctionDesc");
        int_fd
            .borrow()
            .install_source_template(dont_look_inside_stub("add1", int_sig));
        let int_args = vec![Some(s_int.clone()), Some(s_int.clone())];
        let g_int = int_fd
            .borrow()
            .specialize(&mut int_args.clone(), None)
            .expect("int specialize")
            .expect_graph()
            .unwrap();
        let g_int_again = int_fd
            .borrow()
            .specialize(&mut int_args.clone(), None)
            .expect("int again")
            .expect_graph()
            .unwrap();
        assert!(
            Rc::ptr_eq(&g_int, &g_int_again),
            "integer-only default_specialize keeps the unkeyed cache"
        );
        assert_eq!(int_fd.borrow().cache.borrow().len(), 1);
    }

    #[test]
    fn default_specialize_external_stub_splits_list_item_types() {
        // Bodyless generic residual (`register_external` /
        // `SomeExternalFunction.call`): each substitution is its own
        // FunctionDesc named with `spec_leaf` (`FunctionDesc.cachedgraph`).
        // Two `pycall`s with `SomeList` of distinct item types annotate
        // on distinct graphs; one desc would `mergeinputargs`
        // `ListItem.merge` (`listdef.py`).
        let (_ann, bk) = ann_bk();
        let declared = SomeValue::Integer(SomeInteger::default());
        let fd_str = residual_function_desc(
            bk.clone(),
            "find_item__spec_str_aaaaaaaaaaaaaaaa",
            "iter",
            declared.clone(),
        );
        let fd_inst = residual_function_desc(
            bk,
            "find_item__spec_Entry_bbbbbbbbbbbbbbbb",
            "iter",
            declared,
        );

        let list_str = SomeValue::List(SomeList::new(ListDef::new(
            None,
            SomeValue::String(SomeString::default()),
            false,
            false,
        )));
        let list_inst = SomeValue::List(SomeList::new(ListDef::new(
            None,
            SomeValue::Instance(SomeInstance::new(
                Some(ClassDef::new_standalone("mod::Entry", None)),
                false,
                std::collections::BTreeMap::new(),
            )),
            false,
            false,
        )));
        fd_str
            .pycall(
                None,
                &ArgumentsForTranslation::new(vec![Some(list_str.clone())], None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("list-of-str pycall");
        fd_inst
            .pycall(
                None,
                &ArgumentsForTranslation::new(vec![Some(list_inst.clone())], None, None),
                &SomeValue::Impossible,
                None,
            )
            .expect("list-of-instance pycall");
        let g_str = fd_str
            .specialize(&mut vec![Some(list_str.clone())], None)
            .expect("list-of-str specialize")
            .expect_graph()
            .unwrap();
        let g_inst = fd_inst
            .specialize(&mut vec![Some(list_inst)], None)
            .expect("list-of-instance specialize")
            .expect_graph()
            .unwrap();
        let g_str_again = fd_str
            .specialize(&mut vec![Some(list_str)], None)
            .expect("list-of-str again")
            .expect_graph()
            .unwrap();
        assert!(
            !Rc::ptr_eq(&g_str, &g_inst),
            "list item types must not share a cached stub graph"
        );
        assert!(
            Rc::ptr_eq(&g_str, &g_str_again),
            "the same list item type reuses the cached stub graph"
        );
        assert_eq!(fd_str.cache.borrow().len(), 1);
        assert_eq!(fd_inst.cache.borrow().len(), 1);
    }

    /// A bodyless external (`register_external` /
    /// `SomeExternalFunction.call`) per substitution (`spec_leaf` /
    /// `FunctionDesc.cachedgraph`) mints a stub copy that must pass
    /// `checkgraph` (`flowspace/model.py`): startblock link args are
    /// operation results. Leftover Ptr types are not a `cachedgraph` key
    /// (`specialize.py` `default_specialize`).
    #[test]
    fn default_specialize_pointer_keyed_stub_passes_checkgraph() {
        use crate::flowspace::model::checkgraph;
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let (_ann, bk) = ann_bk();
        let declared = SomeValue::Integer(SomeInteger::default());
        let fd_gcref = residual_function_desc(
            bk.clone(),
            "replace_slot__spec_GCREF_aaaaaaaaaaaaaaaa",
            "slot",
            declared.clone(),
        );
        let fd_object = residual_function_desc(
            bk,
            "replace_slot__spec_object_bbbbbbbbbbbbbbbb",
            "slot",
            declared,
        );
        let ptr_of = |ll: &LowLevelType| match ll {
            LowLevelType::Ptr(p) => (**p).clone(),
            other => panic!("expected Ptr, got {other:?}"),
        };
        let s_gcref = SomeValue::Ptr(SomePtr::new(ptr_of(&GCREF)));
        let s_object = SomeValue::Ptr(SomePtr::new(ptr_of(&OBJECTPTR)));
        let g_gcref = fd_gcref
            .specialize(&mut vec![Some(s_gcref)], None)
            .expect("gcref specialize")
            .expect_graph()
            .unwrap();
        let g_object = fd_object
            .specialize(&mut vec![Some(s_object)], None)
            .expect("object specialize")
            .expect_graph()
            .unwrap();
        assert!(
            !Rc::ptr_eq(&g_gcref, &g_object),
            "per-substitution FunctionDescs must not share a stub graph"
        );
        let g_gcref_copy = fd_gcref
            .cachedgraph(GraphCacheKey::from("copy"), None, None)
            .expect("gcref stub copy");
        let g_object_copy = fd_object
            .cachedgraph(GraphCacheKey::from("copy"), None, None)
            .expect("object stub copy");
        checkgraph(&g_gcref_copy.graph.borrow());
        checkgraph(&g_object_copy.graph.borrow());
        let start_defines_link = |graph: &PyGraph| {
            let g = graph.graph.borrow();
            let start = g.startblock.borrow();
            let link_var = match start.exits[0].borrow().args[0].as_ref() {
                Some(crate::flowspace::model::Hlvalue::Variable(v)) => v.clone(),
                other => panic!("stub link arg is a Variable, got {other:?}"),
            };
            start.operations.iter().any(|op| {
                matches!(
                    &op.result,
                    crate::flowspace::model::Hlvalue::Variable(v) if v == &link_var
                )
            })
        };
        assert!(
            start_defines_link(&g_gcref_copy) && start_defines_link(&g_object_copy),
            "stub copy startblock defines the return link arg as an operation result"
        );
    }

    /// Signature-only `dont_look_inside` stub: startblock inputargs
    /// match the formals, closed onto a returnblock whose result is
    /// `SomeImpossibleValue` (`ExtRegistryEntry.compute_result_annotation`).
    fn dont_look_inside_stub(name: &str, sig: Signature) -> Rc<PyGraph> {
        use crate::flowspace::model::{
            Block, BlockRefExt, FunctionGraph, GraphFunc, Hlvalue, Link, Variable,
        };
        let inputargs: Vec<Hlvalue> = sig
            .argnames
            .iter()
            .map(|n| Hlvalue::Variable(Variable::named(n)))
            .collect();
        let startblock = Block::shared(inputargs);
        let func = GraphFunc::new(name, Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new(name, startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("result");
        *return_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Impossible));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        Rc::new(PyGraph {
            graph: graph_inner.into_ref(),
            func,
            signature: RefCell::new(sig),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        })
    }

    fn residual_function_desc(
        bk: Rc<Bookkeeper>,
        name: &str,
        arg: &str,
        s_result: SomeValue,
    ) -> FunctionDesc {
        use crate::flowspace::model::GraphFunc;
        let mut host_func =
            GraphFunc::new(name, Constant::new(ConstValue::Dict(Default::default())));
        host_func._jit_look_inside_ = Some(false);
        let sig = int_sig(&[arg]);
        let mut fd = FunctionDesc::new(
            bk,
            Some(HostObject::new_user_function(host_func)),
            name,
            sig.clone(),
            None,
            None,
        );
        fd.install_external_stub(dont_look_inside_stub(name, sig), s_result);
        fd
    }

    /// Residual stub with a declared Signed result: `pycall` walks
    /// `recursivecall` then `_signature_` `enforce_signature_return`
    /// (`description.py` `FunctionDesc.pycall`). The stub shell infers
    /// Impossible, which every annotation contains, so the returnblock
    /// is seeded with SomeInteger.
    #[test]
    fn residual_stub_pycall_annotates_returnblock_declared_signed() {
        use crate::flowspace::model::Hlvalue;
        let (_ann, bk) = ann_bk();
        let declared = SomeValue::Integer(SomeInteger::default());
        let fd = residual_function_desc(bk, "ll_os_open", "path", declared);
        let result = fd
            .pycall(
                None,
                &ArgumentsForTranslation::new(
                    vec![Some(SomeValue::Integer(SomeInteger::default()))],
                    None,
                    None,
                ),
                &SomeValue::Impossible,
                None,
            )
            .expect("residual pycall");
        assert!(
            matches!(result, SomeValue::Integer(_)),
            "pycall result is SomeInteger, got {result:?}"
        );
        let graph = fd
            .cachedgraph(GraphCacheKey::None, None, None)
            .expect("residual stub");
        let g = graph.graph.borrow();
        match &g.returnblock.borrow().inputargs[0] {
            Hlvalue::Variable(v) => {
                let ann = v.annotation.borrow();
                assert!(
                    matches!(ann.as_deref(), Some(SomeValue::Integer(_))),
                    "returnblock arg is SomeInteger, got {ann:?}"
                );
            }
            other => panic!("expected Variable, got {other:?}"),
        }
    }

    /// `extregistry.py` `AutoRegisteringType._register` raises
    /// `duplicate extregistry entry` on a second registration of the
    /// same key.
    #[test]
    #[should_panic(expected = "duplicate extregistry entry")]
    fn install_external_stub_second_registration_panics() {
        let (_ann, bk) = ann_bk();
        let integer = SomeValue::Integer(SomeInteger::default());
        let mut fd = residual_function_desc(bk, "dup", "n", integer.clone());
        fd.install_external_stub(dont_look_inside_stub("dup", int_sig(&["n"])), integer);
    }

    /// A list-returning residual registered once: two `pycall`s return
    /// the published listdef (`listdef.py` `ListDef.same_as`).
    #[test]
    fn residual_stub_list_return_two_pycalls_share_published_listdef() {
        let (_ann, bk) = ann_bk();
        let declared = SomeValue::List(SomeList::new(ListDef::new(
            Some(bk.clone()),
            SomeValue::Integer(SomeInteger::default()),
            true,
            true,
        )));
        let fd = residual_function_desc(bk, "alloc_box", "n", declared.clone());
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::default()))],
            None,
            None,
        );
        let first = fd
            .pycall(None, &args, &SomeValue::Impossible, None)
            .expect("first pycall of a list-returning residual");
        let second = fd
            .pycall(None, &args, &SomeValue::Impossible, None)
            .expect("second pycall of a list-returning residual");
        match (&declared, &first, &second) {
            (SomeValue::List(d), SomeValue::List(a), SomeValue::List(b)) => {
                assert!(
                    d.listdef.same_as(&a.listdef),
                    "first pycall must return the published listdef"
                );
                assert!(
                    d.listdef.same_as(&b.listdef),
                    "second pycall must return the published listdef"
                );
            }
            _ => panic!(
                "list-returning residual pycall must stay a list, got {first:?} / {second:?}"
            ),
        }
    }

    #[test]
    fn specialize_argtype_keeps_iterator_exception_function_pbc_keys_distinct() {
        // `SomeIterator.knowntype = type(iter([]))`, `SomeException`
        // inherits `object`, `FunctionDesc.knowntype = types.FunctionType`
        // (`model.py` / `description.py`). Mapping all three to
        // `KnownType::Other` reused one cached graph.
        let (_ann, bk) = ann_bk();
        let fd = argtype_desc(bk.clone(), "k");
        let iterator = SomeValue::Iterator(SomeIterator::new(
            SomeValue::Integer(SomeInteger::default()),
            vec![],
        ));
        let exception = SomeValue::Exception(SomeException::new(vec![ClassDef::new_standalone(
            "ValueError",
            None,
        )]));
        let callee_func = compiled_graph_func("def callee():\n    return 1\n", Vec::new());
        let callee_host = HostObject::new_user_function(callee_func.clone());
        let callee = Rc::new(RefCell::new(FunctionDesc::new(
            bk,
            Some(callee_host),
            "callee",
            callee_func.code.as_ref().unwrap().signature.clone(),
            Some(callee_func.defaults.clone()),
            None,
        )));
        let function_pbc = SomeValue::PBC(SomePBC::new(vec![DescEntry::function(callee)], false));
        let g_iter = fd
            .specialize(&mut vec![Some(iterator)], None)
            .expect("iterator")
            .expect_graph()
            .unwrap();
        let g_exc = fd
            .specialize(&mut vec![Some(exception)], None)
            .expect("exception")
            .expect_graph()
            .unwrap();
        let g_fn = fd
            .specialize(&mut vec![Some(function_pbc)], None)
            .expect("function pbc")
            .expect_graph()
            .unwrap();
        assert_eq!(g_iter.graph.borrow().name, "k__list_iterator");
        assert_eq!(g_exc.graph.borrow().name, "k__object");
        assert_eq!(g_fn.graph.borrow().name, "k__function");
        assert!(!Rc::ptr_eq(&g_iter, &g_exc));
        assert!(!Rc::ptr_eq(&g_iter, &g_fn));
        assert!(!Rc::ptr_eq(&g_exc, &g_fn));
    }

    #[test]
    fn specialize_argtype_recursive_list_does_not_diverge() {
        // A self-referential list annotation used to recurse forever in
        // `storage_box_payload_key`. `specialize_argtype` keys `knowntype`
        // (`list`) only.
        let (_ann, bk) = ann_bk();
        let fd = argtype_desc(bk, "rec");
        let listdef = ListDef::new(None, SomeValue::Impossible, false, false);
        {
            let li = listdef.listitem_rc();
            li.borrow_mut().s_value = SomeValue::List(SomeList::new(listdef.clone()));
        }
        let recursive = SomeValue::List(SomeList::new(listdef));
        let graph = fd
            .specialize(&mut vec![Some(recursive)], None)
            .expect("recursive list")
            .expect_graph()
            .unwrap();
        assert_eq!(graph.graph.borrow().name, "rec__list");
    }

    /// Build a memo-specialised FunctionDesc whose `host_call` maps a
    /// bool argument to an int, then drive `specialize` and assert it
    /// returns the union-of-results annotation (specialize.py).
    #[test]
    fn specialize_memo_returns_union_of_host_call_results() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        // memo invokes the host call, not the flow graph: true -> 10,
        // false -> 20.
        func.host_call = Some(HostCall(Arc::new(|args: &[ConstValue]| {
            match args.first() {
                Some(ConstValue::Bool(true)) => Ok(ConstValue::Int(10)),
                Some(ConstValue::Bool(false)) => Ok(ConstValue::Int(20)),
                other => Err(format!("unexpected memo arg: {other:?}")),
            }
        })));
        let sig = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(bk, Some(host), "f", sig, None, Some(Specializer::Memo));

        // unknown bool -> all_values = [False, True] -> two host calls.
        let mut inputcells = vec![Some(SomeValue::Bool(super::super::model::SomeBool::new()))];
        let result = fd
            .specialize(&mut inputcells, None)
            .expect("memo specialization");
        match result {
            SpecializeResult::Annotation(s) => {
                // union of constant 10 and constant 20 -> non-constant int.
                assert!(matches!(*s, SomeValue::Integer(_)), "got {s:?}");
                assert!(
                    !s.is_constant(),
                    "two distinct results should not be constant"
                );
            }
            SpecializeResult::Graph(_) => panic!("memo must return an annotation"),
        }
    }

    /// A memo function with no `host_call` hook cannot be evaluated at
    /// annotation time and must report it (specialize.py — the
    /// `func is None` analogue).
    #[test]
    fn specialize_memo_without_host_call_errors() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        let sig = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(bk, Some(host), "f", sig, None, Some(Specializer::Memo));

        let mut inputcells = vec![Some(SomeValue::Bool(super::super::model::SomeBool::new()))];
        let err = fd
            .specialize(&mut inputcells, None)
            .expect_err("missing host_call must error");
        assert!(err.to_string().contains("no host_call hook"), "got {}", err);
    }

    /// A host call that fails for one possible argument surfaces as an
    /// [`AnnotatorError`] through the family's latch — no pre-flight, the
    /// factory's single call latches the error (specialize.py:287-290).
    #[test]
    fn specialize_memo_surfaces_host_call_error() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        func.host_call = Some(HostCall(Arc::new(|args: &[ConstValue]| {
            match args.first() {
                Some(ConstValue::Bool(false)) => Ok(ConstValue::Int(20)),
                // the True combination raises in the memo function.
                _ => Err("memo body raised".to_string()),
            }
        })));
        let sig = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let fd = FunctionDesc::new(bk, Some(host), "f", sig, None, Some(Specializer::Memo));

        let mut inputcells = vec![Some(SomeValue::Bool(super::super::model::SomeBool::new()))];
        let err = fd
            .specialize(&mut inputcells, None)
            .expect_err("host-call failure must surface");
        assert!(
            err.to_string().contains("host call for")
                && err.to_string().contains("memo body raised"),
            "got {err}"
        );
    }

    /// `getdesc` of a `@specialize.memo` function returns a
    /// [`DescEntry::Memo`] (upstream `newfuncdesc` `if specializer is
    /// memo`), and its `pycall` projects the union-of-results annotation
    /// — the path a plain `FunctionDesc::pycall` would break on with
    /// `expect_graph()` (specialize.py, description.py).
    #[test]
    fn getdesc_routes_memo_function_to_memodesc_pycall() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        // mark the function `@specialize.memo` so `newfuncdesc`'s policy
        // lookup yields `Specializer::Memo`.
        func.annspecialcase = Some("specialize:memo".to_string());
        func.host_call = Some(HostCall(Arc::new(|args: &[ConstValue]| {
            match args.first() {
                Some(ConstValue::Bool(true)) => Ok(ConstValue::Int(10)),
                Some(ConstValue::Bool(false)) => Ok(ConstValue::Int(20)),
                other => Err(format!("unexpected memo arg: {other:?}")),
            }
        })));
        let host = HostObject::new_user_function(func);

        let entry = bk.getdesc(&host).expect("getdesc");
        assert!(
            matches!(&entry, DescEntry::Func(fe) if fe.is_memo()),
            "memo function must route to a memo Func entry, got {:?}",
            entry.kind()
        );
        // isinstance(desc, FunctionDesc) is true for MemoDesc.
        assert!(matches!(entry, DescEntry::Func(_)));
        assert!(entry.as_function().is_some());

        let Some(md) = entry.as_func_entry().and_then(|fe| fe.as_memo()) else {
            unreachable!()
        };
        // unknown bool arg -> all_values = [False, True] -> union(20, 10).
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Bool(super::super::model::SomeBool::new()))],
            None,
            None,
        );
        let s = md
            .borrow()
            .pycall(None, &args, &SomeValue::Impossible, None)
            .expect("memo pycall projects union annotation");
        assert!(matches!(s, SomeValue::Integer(_)), "got {s:?}");
        assert!(
            !s.is_constant(),
            "two distinct results must not be constant"
        );
    }

    /// `description.py` `MemoDesc.pycall` keeps `s_result`. A memo
    /// whose declared return is a plain instance stays a plain instance.
    #[test]
    fn pycall_memo_plain_instance_is_not_result_wrapped() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (_ann, bk) = ann_bk();
        let class = bk.intern_class_by_qualname("Q2MemoInst");
        let inst = HostObject::new_instance(class, Vec::new());
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        func.annspecialcase = Some("specialize:memo".to_string());
        func.host_call = Some(HostCall(Arc::new(move |_args: &[ConstValue]| {
            Ok(ConstValue::HostObject(inst.clone()))
        })));
        let host = HostObject::new_user_function(func);
        let entry = bk.getdesc(&host).expect("getdesc");
        let mut s_true = super::super::model::SomeBool::new();
        s_true.base.const_box = Some(Constant::new(ConstValue::Bool(true)));
        let args = ArgumentsForTranslation::new(vec![Some(SomeValue::Bool(s_true))], None, None);
        let s = entry
            .as_func_entry()
            .and_then(|fe| fe.as_memo())
            .expect("memo")
            .borrow()
            .pycall(None, &args, &SomeValue::Impossible, None)
            .expect("memo pycall");
        match &s {
            SomeValue::Instance(inst) => {
                let name = inst.classdef.as_ref().map(|cd| cd.borrow().name.clone());
                assert!(
                    name.as_deref() == Some("Q2MemoInst"),
                    "plain-instance memo must keep s_result, got {name:?}"
                );
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    /// A failed subject that finished a memo table takes the dispatch
    /// graph's annotations with it. The next call reads the table's values
    /// and schedules the graph again.
    #[test]
    fn memo_table_finished_by_a_failed_subject_is_finished_again() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        func.annspecialcase = Some("specialize:memo".to_string());
        func.host_call = Some(HostCall(Arc::new(|_args: &[ConstValue]| {
            Ok(ConstValue::Int(7))
        })));
        let entry = bk
            .getdesc(&HostObject::new_user_function(func))
            .expect("getdesc");
        let memo = entry
            .as_func_entry()
            .and_then(|fe| fe.as_memo())
            .expect("memo");
        let mut s_true = super::super::model::SomeBool::new();
        s_true.base.const_box = Some(Constant::new(ConstValue::Bool(true)));
        let args = ArgumentsForTranslation::new(vec![Some(SomeValue::Bool(s_true))], None, None);
        let call_and_complete = || {
            let s = memo
                .borrow()
                .pycall(None, &args, &SomeValue::Impossible, None)
                .expect("memo pycall");
            ann.complete_pending_blocks_and_specializations()
                .expect("finish and annotate the dispatch graph");
            assert!(matches!(s, SomeValue::Integer(_)), "got {s:?}");
        };

        let failed = ann.enter_subject_scope();
        call_and_complete();
        drop(failed);
        call_and_complete();
        // The table is finished; the call reads the graph's return variable.
        call_and_complete();
    }

    /// Two plain functions whose standard graphs are already built.
    fn two_graph_descs(bk: &Rc<Bookkeeper>) -> [Rc<RefCell<FunctionDesc>>; 2] {
        ["first", "second"].map(|name| {
            let fd = Rc::new(RefCell::new(FunctionDesc::new(
                bk.clone(),
                None,
                name,
                Signature::new(vec!["x".to_string()], None, None),
                None,
                None,
            )));
            fd.borrow().cache.borrow_mut().insert(
                GraphCacheKey::None,
                crate::translator::rtyper::rpbc::tests::make_pygraph(name),
            );
            fd
        })
    }

    fn calltable_size(fd: &Rc<RefCell<FunctionDesc>>) -> usize {
        let family = fd.borrow().base.getcallfamily().expect("call family");
        let family = family.borrow();
        let rows: usize = family.calltables.values().map(Vec::len).sum();
        assert_eq!(rows, family.total_calltable_size);
        rows
    }

    fn one_int_arg() -> ArgumentsForTranslation {
        ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::default()))],
            None,
            None,
        )
    }

    /// The list unions behind a row are undone with a failed subject, so
    /// the row is undone too. The families stay merged.
    #[test]
    fn uncommitted_scope_removes_the_calltable_rows_it_added() {
        let (ann, bk) = ann_bk();
        let descs = two_graph_descs(&bk);
        let args = one_int_arg();
        FunctionDesc::consider_call_site(&descs[..1], &args, &SomeValue::Impossible, None)
            .expect("row outside a scope");
        {
            let _failed = ann.enter_added_blocks_scope();
            // An equal row is already recorded; the scope did not add it.
            FunctionDesc::consider_call_site(&descs[..1], &args, &SomeValue::Impossible, None)
                .expect("known row");
            FunctionDesc::consider_call_site(&descs, &args, &SomeValue::Impossible, None)
                .expect("new row");
            assert_eq!(calltable_size(&descs[1]), 2);
        }
        assert_eq!(calltable_size(&descs[0]), 1);
        let family = descs[1].borrow().base.getcallfamily().expect("call family");
        assert!(
            family
                .borrow()
                .descs
                .contains_key(&descs[0].borrow().base.identity)
        );
    }

    /// The mark of a failed family call does not take a later annotated
    /// graph out of the row of a call that has no other callee.
    #[test]
    fn a_sole_callee_annotated_after_its_substitution_has_a_row() {
        let (ann, bk) = ann_bk();
        let descs = two_graph_descs(&bk);
        let args = one_int_arg();
        let consider = |callees: &[Rc<RefCell<FunctionDesc>>]| {
            FunctionDesc::consider_call_site(callees, &args, &SomeValue::Impossible, None)
                .expect("consider_call_site")
        };
        descs[1].borrow().mark_fnptr_member_substituted();
        consider(&descs[1..]);
        assert_eq!(calltable_size(&descs[1]), 0, "no annotated graph yet");

        let graph = descs[1].borrow().cache.borrow()[&GraphCacheKey::None]
            .graph
            .clone();
        let start = BlockKey::of(&graph.borrow().startblock);
        ann.annotated.borrow_mut().insert(start, Some(graph));
        consider(&descs[1..]);
        assert_eq!(calltable_size(&descs[1]), 1);

        consider(&descs);
        let family = descs[0].borrow().base.getcallfamily().expect("call family");
        let family = family.borrow();
        let rows: Vec<_> = family.calltables.values().flatten().collect();
        let second = descs[1].borrow().base.identity;
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter().all(|row| row.len() == 1),
            "the shared call keeps the member as a hole"
        );
        assert_eq!(
            rows.iter().filter(|row| row.contains_key(&second)).count(),
            1
        );
    }

    #[test]
    fn committed_scope_keeps_its_calltable_rows_when_the_outer_scope_fails() {
        let (ann, bk) = ann_bk();
        let descs = two_graph_descs(&bk);
        let args = one_int_arg();
        {
            let _failed = ann.enter_added_blocks_scope();
            FunctionDesc::consider_call_site(&descs, &args, &SomeValue::Impossible, None)
                .expect("outer row");
            let helper = ann.enter_added_blocks_scope();
            FunctionDesc::consider_call_site(&descs, &args, &SomeValue::Impossible, None)
                .expect("the helper depends on the same row");
            FunctionDesc::consider_call_site(&descs[1..], &args, &SomeValue::Impossible, None)
                .expect("helper row");
            helper.commit();
        }
        assert_eq!(calltable_size(&descs[0]), 2);
    }

    /// `build_calltable_row` asserts `isinstance(graph, FunctionGraph)`
    /// (`description.py`). `memo()` returns an annotation until
    /// `MemoTable.finish` (`specialize.py`) synthesises the dispatch
    /// graph; `AnnotatorPolicy.no_more_blocks_to_annotate` is what
    /// drains `pending_specializations`.
    #[test]
    fn consider_call_site_of_memo_needs_pending_specialization_finish() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let (ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        func.annspecialcase = Some("specialize:memo".to_string());
        func.host_call = Some(HostCall(Arc::new(|args: &[ConstValue]| {
            match args.first() {
                Some(ConstValue::Bool(true)) => Ok(ConstValue::Int(10)),
                other => Err(format!("unexpected memo arg: {other:?}")),
            }
        })));
        let host = HostObject::new_user_function(func);
        let entry = bk.getdesc(&host).expect("getdesc");
        let fd = entry.as_function().expect("function");
        let mut s_true = super::super::model::SomeBool::new();
        s_true.base.const_box = Some(Constant::new(ConstValue::Bool(true)));
        let args = ArgumentsForTranslation::new(vec![Some(SomeValue::Bool(s_true))], None, None);
        entry
            .as_func_entry()
            .and_then(|fe| fe.as_memo())
            .expect("memo")
            .borrow()
            .pycall(None, &args, &SomeValue::Impossible, None)
            .expect("memo pycall");
        assert!(
            !ann.bookkeeper.pending_specializations.borrow().is_empty(),
            "MemoTable.register_finish must queue finish"
        );
        let err =
            FunctionDesc::consider_call_site(&[fd.clone()], &args, &SomeValue::Impossible, None)
                .expect_err("get_graph must reject the annotation until finish");
        assert!(
            err.to_string()
                .contains("annotation where a FunctionGraph was expected"),
            "got {err}"
        );
        ann.policy
            .borrow()
            .no_more_blocks_to_annotate(&ann)
            .expect("MemoTable.finish");
        FunctionDesc::consider_call_site(&[fd], &args, &SomeValue::Impossible, None)
            .expect("finish synthesises the dispatch graph for get_graph");
    }

    /// A plain function and a memo desc are the one [`DescEntry::Func`]
    /// variant: `isinstance(desc, FunctionDesc)` holds for both, so the
    /// underlying FunctionDesc is reachable through `as_function()` /
    /// `FuncDescEntry::func()` for either, while `kind()` keeps them
    /// distinct (`getKind` keys on `desc.__class__`). There is no
    /// `DescEntry::Function`-only variant a FunctionDesc-keyed path could
    /// match while silently skipping the memo case.
    #[test]
    fn func_desc_entry_unifies_plain_and_memo() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return 0\n", Vec::new());
        let sig = func.code.as_ref().unwrap().signature.clone();
        let host = HostObject::new_user_function(func);
        let fd = std::rc::Rc::new(std::cell::RefCell::new(FunctionDesc::new(
            bk,
            Some(host),
            "f",
            sig,
            None,
            None,
        )));

        let plain = DescEntry::function(fd.clone());
        assert!(matches!(plain, DescEntry::Func(_)));
        assert_eq!(plain.kind(), super::super::model::DescKind::Function);
        assert!(!plain.as_func_entry().unwrap().is_memo());
        assert!(std::rc::Rc::ptr_eq(&plain.as_function().unwrap(), &fd));

        let memo = DescEntry::memo(std::rc::Rc::new(std::cell::RefCell::new(MemoDesc::new(
            fd.clone(),
        ))));
        // isinstance(desc, FunctionDesc) is true for the memo subclass.
        assert!(matches!(memo, DescEntry::Func(_)));
        assert_eq!(memo.kind(), super::super::model::DescKind::Memo);
        assert!(memo.as_func_entry().unwrap().is_memo());
        assert!(memo.as_func_entry().unwrap().as_memo().is_some());
        // as_function() yields the memo's wrapped base FunctionDesc.
        assert!(std::rc::Rc::ptr_eq(&memo.as_function().unwrap(), &fd));
    }

    /// Build a PyGraph with a given signature/defaults for the
    /// getuniquegraph tests. Full `PyGraph::new` requires a HostCode;
    /// we construct the same shape manually so the test stays scoped
    /// to the FunctionDesc / PyGraph field comparison upstream runs.
    fn make_pygraph(sig: Signature, defaults: Option<Vec<Constant>>) -> Rc<PyGraph> {
        use crate::flowspace::model::{FunctionGraph, GraphFunc};
        let empty_globals = Constant::new(ConstValue::Dict(Default::default()));
        let func = GraphFunc::new("f", empty_globals);
        // Synthetic startblock — getuniquegraph doesn't traverse it.
        let startblock = crate::flowspace::model::Block::shared(vec![]);
        let graph = FunctionGraph::new("f", startblock);
        Rc::new(PyGraph {
            graph: Rc::new(std::cell::RefCell::new(graph)),
            func,
            signature: std::cell::RefCell::new(sig),
            defaults: std::cell::RefCell::new(defaults),
            access_directly: std::cell::Cell::new(false),
        })
    }

    #[test]
    fn call_table_row_values_follow_insertion_order() {
        // `rpbc.py` `FunctionReprBase.call` takes `row.itervalues().next()`;
        // `normalizecalls.py` `normalize_calltable_row_annotation` unions
        // columns in `row.values()` order.
        let sig = int_sig(&["x"]);
        let first = make_pygraph(sig.clone(), None);
        let second = make_pygraph(sig, None);
        let mut row = CallTableRow::new();
        row.insert(desc_key(10), first.clone());
        row.insert(desc_key(1), second.clone());
        let mut values = row.values();
        assert!(Rc::ptr_eq(values.next().unwrap(), &first));
        assert!(Rc::ptr_eq(values.next().unwrap(), &second));
    }

    #[test]
    fn function_desc_getuniquegraph_returns_single_cached_graph() {
        // upstream description.py getuniquegraph — a cache of exactly one
        // graph whose signature/defaults match returns that graph.
        let sig = int_sig(&["x"]);
        let fd = FunctionDesc::new(bk(), None, "f", sig.clone(), None, None);
        let graph = make_pygraph(sig, Some(Vec::new()));
        fd.cache
            .borrow_mut()
            .insert(GraphCacheKey::String("key".to_string()), graph.clone());
        let g = fd.getuniquegraph().expect("single matching graph");
        assert!(Rc::ptr_eq(&g, &graph));
    }

    #[test]
    fn function_desc_getuniquegraph_errors_on_signature_mismatch() {
        // upstream description.py:222-225 — `graph.signature !=
        // self.signature` raises NoStandardGraph. Requires both
        // `FunctionDesc.defaults: Vec<Constant>` and a `PyGraph`-typed
        // cache to be structurally comparable.
        let fd = FunctionDesc::new(bk(), None, "f", int_sig(&["x"]), None, None);
        let diverging_sig = int_sig(&["x", "y"]);
        fd.cache.borrow_mut().insert(
            GraphCacheKey::String("key".to_string()),
            make_pygraph(diverging_sig, Some(Vec::new())),
        );
        let err = fd.getuniquegraph().unwrap_err();
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("signature/defaults mismatch")
        );
    }

    #[test]
    fn function_desc_getuniquegraph_errors_on_defaults_mismatch() {
        let sig = int_sig(&["x"]);
        // FunctionDesc declares no defaults; graph claims `defaults =
        // (10,)`. Upstream description.py flags this.
        let fd = FunctionDesc::new(bk(), None, "f", sig.clone(), None, None);
        fd.cache.borrow_mut().insert(
            GraphCacheKey::String("key".to_string()),
            make_pygraph(sig, Some(vec![Constant::new(ConstValue::Int(10))])),
        );
        let err = fd.getuniquegraph().unwrap_err();
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("signature/defaults mismatch")
        );
    }

    #[test]
    fn function_desc_getuniquegraph_errors_on_graph_defaults_none() {
        let sig = int_sig(&["x"]);
        let fd = FunctionDesc::new(bk(), None, "f", sig.clone(), None, None);
        fd.cache.borrow_mut().insert(
            GraphCacheKey::String("key".to_string()),
            make_pygraph(sig, None),
        );
        let err = fd.getuniquegraph().unwrap_err();
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("signature/defaults mismatch")
        );
    }

    #[test]
    fn function_desc_getuniquegraph_allows_mismatch_when_relax_sig_check() {
        let mut func = crate::flowspace::model::GraphFunc::new(
            "f",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func.relax_sig_check = Some(true);
        let pyobj = HostObject::new_user_function(func);
        let fd = FunctionDesc::new(bk(), Some(pyobj), "f", int_sig(&["x"]), None, None);
        let diverging_sig = int_sig(&["x", "y"]);
        let graph = make_pygraph(diverging_sig, Some(Vec::new()));
        fd.cache
            .borrow_mut()
            .insert(GraphCacheKey::String("key".to_string()), graph.clone());
        let got = fd
            .getuniquegraph()
            .expect("relax_sig_check must bypass signature/default mismatch");
        assert!(Rc::ptr_eq(&got, &graph));
    }

    #[test]
    fn function_desc_parse_arguments_respects_defaults() {
        // def f(a, b=10): ...   called with f(1)
        let bk = bk();
        let fd = FunctionDesc::new(
            bk,
            None,
            "f",
            int_sig(&["a", "b"]),
            // upstream's `defaults = (10,)` as a raw Python value; the
            // parse_arguments path walks each item through
            // `bookkeeper.immutablevalue` at call time.
            Some(vec![Constant::new(ConstValue::Int(10))]),
            None,
        );
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::new(true, false)))],
            None,
            None,
        );
        let inputs = fd.parse_arguments(&args, None).unwrap();
        assert_eq!(inputs.len(), 2);
    }

    #[test]
    fn function_desc_parse_arguments_errors_on_signature_mismatch() {
        let bk = bk();
        let fd = FunctionDesc::new(bk, None, "f", int_sig(&["a"]), None, None);
        // Call with two args where signature expects one, no vararg.
        let args = ArgumentsForTranslation::new(
            vec![
                Some(SomeValue::Integer(SomeInteger::new(true, false))),
                Some(SomeValue::Integer(SomeInteger::new(true, false))),
            ],
            None,
            None,
        );
        let err = fd.parse_arguments(&args, None).unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("signature mismatch"));
    }

    #[test]
    fn function_desc_parse_arguments_with_graph_defaults_none_does_not_fallback() {
        let sig = Signature::new(vec!["a".into()], Some("rest".into()), None);
        let fd = FunctionDesc::new(
            bk(),
            None,
            "f",
            sig,
            Some(vec![Constant::new(ConstValue::Int(10))]),
            None,
        );
        let graph = make_pygraph(
            Signature::new(vec!["a".into(), ".star0".into()], None, None),
            None,
        );
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::new(true, false)))],
            None,
            None,
        );
        let err = fd.parse_arguments(&args, Some(graph.as_ref())).unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("signature mismatch"));
    }

    #[test]
    fn function_desc_buildgraph_surfaces_flow_error_from_objspace() {
        use crate::flowspace::bytecode::HostCode;
        use crate::flowspace::objspace::CoFlags;

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let mut func = crate::flowspace::model::GraphFunc::new(
            "f",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func.code = Some(Box::new(HostCode {
            id: HostCode::fresh_identity(),
            co_name: "f".to_string(),
            co_filename: "<test>".to_string(),
            co_firstlineno: 1,
            co_nlocals: 0,
            co_argcount: 0,
            co_stacksize: 0,
            co_flags: CoFlags::NEWLOCALS.bits(),
            co_code: rustpython_compiler_core::bytecode::CodeUnits::from(Vec::new()),
            co_varnames: Vec::new(),
            co_freevars: Vec::new(),
            co_cellvars: Vec::new(),
            consts: Vec::new(),
            names: Vec::new(),
            co_lnotab: Vec::new(),
            exceptiontable: Vec::new().into_boxed_slice(),
            signature: Signature::new(Vec::new(), None, None),
        }));
        let host = HostObject::new_user_function(func);
        let fd = FunctionDesc::new(
            ann.bookkeeper.clone(),
            Some(host),
            "f",
            int_sig(&[]),
            None,
            None,
        );
        let err = fd.buildgraph(None, None).unwrap_err();
        // An empty `co_code` indicates a metadata-only carrier (the MIR
        // front-end registered a host whose body it could not lower) or
        // a synthetic test fixture as in this case.
        // `translator.buildflowgraph` fails loud at this boundary rather
        // than handing the carrier to upstream `build_flow`, which
        // previously surfaced the much-deeper `BytecodeCorruption` from
        // parsing the empty stream.
        let msg = err.msg.unwrap_or_default();
        assert!(
            msg.contains("`HostCode.co_code` is empty"),
            "expected fail-loud guard message, got {msg:?}",
        );
    }

    #[test]
    fn flatten_star_args_identity_for_plain_signature() {
        let fd = FunctionDesc::new(bk(), None, "f", int_sig(&["a", "b"]), None, None);
        let args = vec![
            Some(SomeValue::Integer(SomeInteger::default())),
            Some(SomeValue::Integer(SomeInteger::default())),
        ];
        let (out, key, builder) =
            super::super::specialize::flatten_star_args(&fd, &args).expect("identity path");
        assert!(matches!(key, GraphCacheKey::None));
        assert!(builder.is_none());
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn flatten_star_args_rejects_kwargs() {
        let sig = Signature::new(vec!["a".into()], None, Some("kw".into()));
        let fd = FunctionDesc::new(bk(), None, "f", sig, None, None);
        let args = vec![
            Some(SomeValue::Integer(SomeInteger::default())),
            Some(SomeValue::Integer(SomeInteger::default())),
        ];
        let err = match super::super::specialize::flatten_star_args(&fd, &args) {
            Ok(_) => panic!("expected flatten_star_args to fail"),
            Err(err) => err,
        };
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("** arguments are not supported")
        );
    }

    #[test]
    fn flatten_star_args_expands_tuple_for_vararg() {
        use super::super::model::SomeTuple;
        let sig = Signature::new(vec!["a".into()], Some("rest".into()), None);
        let fd = FunctionDesc::new(bk(), None, "f", sig, None, None);
        let args = vec![
            Some(SomeValue::Integer(SomeInteger::default())),
            Some(SomeValue::Tuple(SomeTuple::new(vec![
                SomeValue::Integer(SomeInteger::default()),
                SomeValue::Integer(SomeInteger::default()),
            ]))),
        ];
        let (out, key, builder) =
            super::super::specialize::flatten_star_args(&fd, &args).expect("vararg path");
        assert_eq!(out.len(), 3, "a + 2 flattened star args");
        assert_eq!(
            key,
            GraphCacheKey::Tuple(vec![
                GraphCacheKey::String("star".to_string()),
                GraphCacheKey::Int(2),
            ])
        );
        assert!(builder.is_some());
    }

    #[test]
    fn default_specialize_rewrites_access_directly_in_place_when_jit_disabled() {
        let (_ann, bk) = ann_bk();
        let mut func = compiled_graph_func("def f(a):\n    return a\n", Vec::new());
        func._jit_look_inside_ = Some(false);
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            None,
        );
        let mut flags = std::collections::BTreeMap::new();
        flags.insert("access_directly".into(), true);
        let mut inputcells = vec![Some(SomeValue::Instance(SomeInstance::new(
            None, false, flags,
        )))];

        let graph = fd
            .specialize(&mut inputcells, None)
            .unwrap()
            .expect_graph()
            .unwrap();

        assert!(!graph.access_directly.get());
        assert!(fd.cached_access_direct_none().is_none());
        assert!(
            !fd.cache
                .borrow()
                .keys()
                .any(GraphCacheKey::is_access_direct)
        );
        match &inputcells[0] {
            Some(SomeValue::Instance(inst)) => {
                assert!(!inst.flags.contains_key("access_directly"))
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    #[test]
    fn default_specialize_vararg_builder_updates_signature_defaults_and_entry_block() {
        use super::super::model::SomeTuple;

        let (_ann, bk) = ann_bk();
        let defaults = vec![Constant::new(ConstValue::Int(1))];
        let func = compiled_graph_func("def f(a=1, *rest):\n    return a\n", defaults.clone());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(defaults),
            None,
        );
        let mut inputcells = vec![
            Some(SomeValue::Integer(SomeInteger::default())),
            Some(SomeValue::Tuple(SomeTuple::new(vec![
                SomeValue::Integer(SomeInteger::default()),
                SomeValue::Integer(SomeInteger::default()),
            ]))),
        ];

        let graph = fd
            .specialize(&mut inputcells, None)
            .unwrap()
            .expect_graph()
            .unwrap();

        assert_eq!(
            inputcells.len(),
            2,
            "caller inputcells must stay unflattened"
        );
        assert_eq!(
            graph.signature.borrow().argnames,
            vec!["a".to_string(), ".star0".to_string(), ".star1".to_string()]
        );
        assert!(graph.signature.borrow().varargname.is_none());
        assert!(graph.signature.borrow().kwargname.is_none());
        assert!(graph.defaults.borrow().is_none());
        let startblock = graph.graph.borrow().startblock.clone();
        assert_eq!(startblock.borrow().inputargs.len(), 3);
        assert!(startblock.borrow().exits[0].borrow().prevblock.is_some());
    }

    #[test]
    fn specialize_arg_or_var_uses_constant_value_key() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::ArgOrVar { parms: vec![0] }),
        );
        let mut s_int = SomeInteger::default();
        s_int.base.const_box = Some(Constant::new(ConstValue::Int(42)));
        let mut inputcells = vec![Some(SomeValue::Integer(s_int))];

        let graph = fd
            .specialize(&mut inputcells, None)
            .expect("arg_or_var graph")
            .expect_graph()
            .unwrap();

        assert_eq!(graph.graph.borrow().name, "f__42");
    }

    #[test]
    fn specialize_arg_accepts_single_desc_pbc() {
        let (_ann, bk) = ann_bk();
        let callee_func = compiled_graph_func("def callee():\n    return 1\n", Vec::new());
        let callee_host = HostObject::new_user_function(callee_func.clone());
        let callee = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(callee_host),
            "callee",
            callee_func.code.as_ref().unwrap().signature.clone(),
            Some(callee_func.defaults.clone()),
            None,
        )));
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::Arg { parms: vec![0] }),
        );
        let pbc = SomePBC::new(vec![DescEntry::function(callee)], false);
        let mut inputcells = vec![Some(SomeValue::PBC(pbc))];

        let graph = fd
            .specialize(&mut inputcells, None)
            .expect("arg graph")
            .expect_graph()
            .expect("arg graph");

        assert_eq!(graph.graph.borrow().name, "f__callee");
    }

    #[test]
    fn specialize_arg_constant_function_keys_by_const() {
        // `specialize_argvalue`: a constant single-function PBC
        // (`SomePBC` sets `const = desc.pyobj`) keys by `s.const`, not
        // the description.
        let (_ann, bk) = ann_bk();
        let callee_func = compiled_graph_func("def callee():\n    return 1\n", Vec::new());
        let callee_host = HostObject::new_user_function(callee_func.clone());
        let callee = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(callee_host.clone()),
            "callee",
            callee_func.code.as_ref().unwrap().signature.clone(),
            Some(callee_func.defaults.clone()),
            None,
        )));
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk,
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::Arg { parms: vec![0] }),
        );
        let pbc = SomePBC::new(vec![DescEntry::function(callee)], false);
        let mut inputcells = vec![Some(SomeValue::PBC(pbc))];

        fd.specialize(&mut inputcells, None)
            .expect("arg graph")
            .expect_graph()
            .expect("arg graph");

        let cache = fd.cache.borrow();
        assert_eq!(cache.len(), 1);
        let key = cache.keys().next().expect("cached graph key");
        assert_eq!(
            key,
            &GraphCacheKey::Tuple(vec![GraphCacheKey::Const(ConstValue::HostObject(
                callee_host
            ))])
        );
    }

    #[test]
    fn memo_desc_pycall_without_pyobj_errors_cleanly() {
        // MemoDesc shares FunctionDesc's specialize path; no pyobj
        // surfaces the same buildgraph error via specialize →
        // cachedgraph → buildgraph.
        let fd = FunctionDesc::new(bk(), None, "f", int_sig(&[]), None, None);
        let md = MemoDesc::new(Rc::new(RefCell::new(fd)));
        let args = ArgumentsForTranslation::new(vec![], None, None);
        let err = md
            .pycall(None, &args, &SomeValue::Impossible, None)
            .unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("missing pyobj"));
    }

    #[test]
    fn function_desc_normalize_args_rejects_both_enforceargs_and_signature() {
        let bk = bk();
        let source =
            crate::tool::sourcetools::SourceModule::new("f", "f.py", "def f(a):\n    return a\n");
        let func = source.def("f", |func| {
            func._annenforceargs_ = Some(vec![ConstValue::None.into()].into());
        });
        let mut fd = FunctionDesc::new(bk.clone(), Some(func), "f", int_sig(&["a"]), None, None);
        fd.annsignature = Some(Rc::new(AnnSignature {
            params: Vec::new(),
            result: ParamType::Marker(super::super::signature::TypeMarker::AnyType),
        }));
        let mut inputs = vec![Some(SomeValue::Integer(SomeInteger::default()))];
        let err = fd.normalize_args(&mut inputs).unwrap_err();
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("signature and enforceargs")
        );

        // Every call returns the one annotation object of the function.
        let func = source.def("f", |func| {
            let s_list = || {
                let listdef = ListDef::new(None, SomeValue::Impossible, false, false);
                super::super::signature::AnnotationSpec::Already(Rc::new(SomeValue::List(
                    SomeList::new(listdef),
                )))
            };
            let spec = super::super::signature::EnforcedArg::Spec(std::sync::Arc::new(s_list));
            func._annenforceargs_ = Some(vec![spec].into());
        });
        let fd = FunctionDesc::new(bk, Some(func), "f", int_sig(&["a"]), None, None);
        let normalized = || {
            let mut inputs = vec![Some(SomeValue::Impossible)];
            fd.normalize_args(&mut inputs).unwrap();
            let Some(SomeValue::List(s_list)) = inputs.remove(0) else {
                panic!("a list annotation");
            };
            s_list.listdef
        };
        assert!(normalized().same_as(&normalized()));

        // `if enforceargs:` is false for `()` and true for `Sig()`, which
        // takes no argument.
        use super::super::signature::EnforceArgs;
        for (enforceargs, accepted) in [
            (EnforceArgs::Types(vec![]), true),
            (EnforceArgs::Sig(vec![]), false),
        ] {
            let func = source.def("f", |func| func._annenforceargs_ = Some(enforceargs));
            let fd = FunctionDesc::new(self::bk(), Some(func), "f", int_sig(&["a"]), None, None);
            let mut inputs = vec![Some(SomeValue::Impossible)];
            assert_eq!(fd.normalize_args(&mut inputs).is_ok(), accepted);
        }
    }

    // MethodDesc + FrozenDesc + MethodOfFrozenDesc (commit 3)

    fn wrap_fd(bk: &Rc<Bookkeeper>, name: &str) -> Rc<RefCell<FunctionDesc>> {
        Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            name,
            int_sig(&["self"]),
            None,
            None,
        )))
    }

    /// Wrap a plain `FunctionDesc` Rc as the [`FuncDescEntry`] that
    /// `MethodDesc`/`MethodOfFrozenDesc`/`getmethoddesc` now take.
    fn fde(fd: &Rc<RefCell<FunctionDesc>>) -> FuncDescEntry {
        FuncDescEntry::plain(fd.clone())
    }

    /// A bound memo method keeps the exact `MemoDesc` identity upstream's
    /// `MethodDesc.funcdesc` carries (the MemoDesc *is* the bound `self`):
    /// `funcdesc` stays a memo, and its `desc_key()` equals the one the
    /// memo's own `DescEntry` reports — so the PBC set, the method-desc
    /// cache key and the bound method all reference one identity.
    #[test]
    fn method_desc_preserves_memo_identity_of_funcdesc() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let memo_entry = FuncDescEntry::memo(Rc::new(RefCell::new(MemoDesc::new(fd))));
        let md = MethodDesc::new(
            bk,
            memo_entry.clone(),
            ClassDefKey::from_raw(1),
            Some(ClassDefKey::from_raw(2)),
            "m",
            std::collections::BTreeMap::new(),
        );
        // point 2: `funcdesc` is the MemoDesc, not its unwrapped base.
        assert!(md.funcdesc.is_memo());
        // point 1: one identity shared with the memo's own DescEntry.
        assert_eq!(md.funcdesc.desc_key(), memo_entry.desc_key());
        assert_eq!(
            DescEntry::Func(md.funcdesc.clone()).desc_key(),
            DescEntry::Func(memo_entry).desc_key()
        );
    }

    #[test]
    fn method_desc_rowkey_returns_funcdesc_identity() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let md = MethodDesc::new(
            bk,
            fde(&fd),
            ClassDefKey::from_raw(1),
            None,
            "m",
            std::collections::BTreeMap::new(),
        );
        assert_eq!(md.rowkey(), FunctionDesc::rowkey(&fd));
    }

    /// Upstream a `MemoDesc` *is* a `FunctionDesc`: `rowkey()` returns
    /// `self` (description.py) and `getcallfamily()` keys on it. The
    /// Rust wrapper slaves the inner base's `identity` to the MemoDesc
    /// (`FuncDescEntry::memo`), so the rowkey / call-family key
    /// (`base.identity`) coincides with the wrapper identity
    /// (`desc_key()`) — one identity, as upstream.
    #[test]
    fn memo_funcdesc_rowkey_and_callfamily_key_on_the_wrapper() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let memo = FuncDescEntry::memo(Rc::new(RefCell::new(MemoDesc::new(fd))));
        // rowkey() (FunctionDesc::rowkey reads base.identity) == wrapper.
        assert_eq!(FunctionDesc::rowkey(&memo.func()), memo.desc_key());
        // getcallfamily()/querycallfamily() key on base.identity, now the
        // wrapper identity — so the family is reachable by the MemoDesc.
        assert_eq!(memo.func().borrow().base.identity, memo.desc_key());
        // A bound memo method's rowkey is the MemoDesc identity too.
        let md = MethodDesc::new(
            bk,
            memo.clone(),
            ClassDefKey::from_raw(1),
            None,
            "m",
            std::collections::BTreeMap::new(),
        );
        assert_eq!(md.rowkey(), memo.desc_key());
    }

    #[test]
    fn method_desc_func_args_errors_when_unbound() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let md = MethodDesc::new(
            bk,
            fde(&fd),
            ClassDefKey::from_raw(1),
            None,
            "m",
            std::collections::BTreeMap::new(),
        );
        let args = ArgumentsForTranslation::new(vec![], None, None);
        let err = md.func_args(&args).unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("unbound MethodDesc"));
    }

    #[test]
    fn method_desc_func_args_prepends_someinstance_when_bound() {
        let bk = bk();
        let classdef = crate::annotator::classdesc::ClassDef::new_standalone("pkg.C", None);
        bk.register_classdef(classdef.clone());
        let fd = wrap_fd(&bk, "m");
        let md = MethodDesc::new(
            bk,
            fde(&fd),
            ClassDefKey::from_raw(1),
            Some(ClassDefKey::from_classdef(&classdef)),
            "m",
            std::collections::BTreeMap::new(),
        );
        let args = ArgumentsForTranslation::new(vec![], None, None);
        let out = md.func_args(&args).expect("bound method args");
        assert!(matches!(out.arguments_w[0], Some(SomeValue::Instance(_))));
    }

    #[test]
    fn method_desc_simplify_desc_set_intersects_flags_and_drops_shadowed_subclass() {
        let bk = bk();
        let base = crate::annotator::classdesc::ClassDef::new_standalone("pkg.Base", None);
        let child = crate::annotator::classdesc::ClassDef::new_standalone("pkg.Child", Some(&base));
        bk.register_classdef(base.clone());
        bk.register_classdef(child.clone());
        let fd = wrap_fd(&bk, "m");
        let origin = ClassDefKey::from_classdef(&base);

        let mut base_flags = std::collections::BTreeMap::new();
        base_flags.insert("access_directly".into(), true);
        let mut child_flags = base_flags.clone();
        child_flags.insert("fresh_malloc".into(), true);

        let base_md = bk.getmethoddesc(
            &fde(&fd),
            origin,
            Some(ClassDefKey::from_classdef(&base)),
            "m",
            base_flags.clone(),
        );
        let child_md = bk.getmethoddesc(
            &fde(&fd),
            origin,
            Some(ClassDefKey::from_classdef(&child)),
            "m",
            child_flags,
        );

        let mut descs = std::collections::BTreeMap::new();
        let base_key = base_md.borrow().base.identity;
        let child_key = child_md.borrow().base.identity;
        descs.insert(base_key, DescEntry::Method(base_md));
        descs.insert(child_key, DescEntry::Method(child_md));

        MethodDesc::simplify_desc_set(&mut descs);

        assert_eq!(descs.len(), 1);
        let remaining = descs
            .values()
            .next()
            .unwrap()
            .as_method()
            .expect("remaining desc must be MethodDesc");
        let borrowed = remaining.borrow();
        assert_eq!(
            borrowed.selfclassdef,
            Some(ClassDefKey::from_classdef(&base))
        );
        assert_eq!(borrowed.flags, base_flags);
    }

    #[test]
    fn frozen_desc_new_accepts_module_host_object() {
        let bk = bk();
        let pyobj = HostObject::new_module("os");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        assert!(fd.attrcache.borrow().is_empty());
        assert_eq!(
            fd.knowntype.as_ref().map(HostObject::qualname),
            Some("module")
        );
    }

    #[test]
    fn new_or_old_class_maps_host_kinds_to_host_types() {
        let cls = HostObject::new_class("C", vec![]);
        assert_eq!(
            new_or_old_class(&cls).as_ref().map(HostObject::qualname),
            Some("type")
        );

        let inst = HostObject::new_instance(cls.clone(), vec![]);
        assert_eq!(
            new_or_old_class(&inst).as_ref().map(HostObject::qualname),
            Some("C")
        );

        let func = HostObject::new_user_function(crate::flowspace::model::GraphFunc::new(
            "f",
            Constant::new(ConstValue::Dict(Default::default())),
        ));
        assert_eq!(
            new_or_old_class(&func).as_ref().map(HostObject::qualname),
            Some("function")
        );

        let prop = HostObject::new_property("p", None, None, None);
        assert_eq!(
            new_or_old_class(&prop).as_ref().map(HostObject::qualname),
            Some("property")
        );
    }

    #[test]
    fn frozen_desc_reads_module_attribute_through_module_get() {
        let bk = bk();
        let pyobj = HostObject::new_module("os");
        let sentinel = HostObject::new_class("Sentinel", vec![]);
        pyobj.module_set("x", sentinel);
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        let v = fd.read_attribute("x").unwrap();
        assert!(matches!(v, ConstValue::HostObject(_)));
        assert!(fd.has_attribute("x").unwrap());
    }

    #[test]
    fn frozen_desc_missing_attribute_errors() {
        let bk = bk();
        let pyobj = HostObject::new_module("os");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        assert!(!fd.has_attribute("missing").unwrap());
        let err = fd.read_attribute("missing").unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("AttributeError"));
    }

    #[test]
    fn frozen_desc_warn_missing_skips_dollar_prefix() {
        let bk = bk();
        let pyobj = HostObject::new_module("os");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        assert!(fd.warn_missing_attribute("x").unwrap());
        assert!(!fd.warn_missing_attribute("$memofield_x").unwrap());
    }

    #[test]
    fn frozen_desc_s_read_attribute_returns_impossible_on_miss() {
        let bk = bk();
        let pyobj = HostObject::new_module("os");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        let s = fd.s_read_attribute("missing").unwrap();
        assert!(matches!(s, SomeValue::Impossible));
    }

    #[test]
    fn frozen_desc_default_read_checks_instance_dict_before_mro() {
        use crate::flowspace::model::ConstValue;
        let bk = bk();
        // class C: a = 1
        let class_c = HostObject::new_class("C", vec![]);
        class_c.class_set("a", ConstValue::Int(1));
        // instance = C()
        let inst = HostObject::new_instance(class_c.clone(), vec![]);
        // Per-instance shadow: inst.a = 2
        inst.instance_set("a", ConstValue::Int(2)).unwrap();
        // Instance-only attribute: inst.b = 3
        inst.instance_set("b", ConstValue::Int(3)).unwrap();

        let fd = FrozenDesc::new(bk, inst).unwrap();
        // Instance dict shadows class MRO.
        let a = fd.read_attribute("a").unwrap();
        assert!(matches!(a, ConstValue::Int(2)));
        // Instance-only attribute.
        let b = fd.read_attribute("b").unwrap();
        assert!(matches!(b, ConstValue::Int(3)));
        // Attribute only on class MRO: class_set on class, not
        // instance, still reachable.
        class_c.class_set("c", ConstValue::Int(10));
        // Bypass attrcache by creating a fresh FrozenDesc.
        let inst2 = HostObject::new_instance(class_c.clone(), vec![]);
        let fd2 = FrozenDesc::new(bk2(), inst2).unwrap();
        let c = fd2.read_attribute("c").unwrap();
        assert!(matches!(c, ConstValue::Int(10)));
    }

    fn bk2() -> Rc<Bookkeeper> {
        Rc::new(Bookkeeper::new())
    }

    #[test]
    fn frozen_desc_create_new_attribute_and_read() {
        let bk = bk();
        let pyobj = HostObject::new_module("mod");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        fd.create_new_attribute("k", ConstValue::Int(42)).unwrap();
        assert!(matches!(
            fd.read_attribute("k").unwrap(),
            ConstValue::Int(42)
        ));
    }

    #[test]
    fn frozen_desc_create_new_attribute_rejects_name_clash() {
        let bk = bk();
        let pyobj = HostObject::new_module("mod");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        fd.create_new_attribute("k", ConstValue::Int(1)).unwrap();
        let err = fd
            .create_new_attribute("k", ConstValue::Int(2))
            .unwrap_err();
        assert!(err.msg.unwrap_or_default().contains("name clash"));
    }

    #[test]
    fn frozen_desc_custom_read_attribute_callback_is_invoked() {
        // upstream description.py __init__ — when the caller passes a
        // `read_attribute` closure, it becomes the attribute source
        // (bypassing the default `getattr(pyobj, attr)`). The Rust
        // port exposes this via `new_with_read_attribute`. Verify the
        // custom callback is what `read_attribute` consults, and that
        // the attrcache memoises its result (description.py).
        let bk = bk();
        let pyobj = HostObject::new_module("mod");
        let calls = Rc::new(std::cell::Cell::new(0usize));
        let callback: FrozenReadAttr = {
            let calls = calls.clone();
            Box::new(
                move |attr: &str| -> Result<ConstValue, crate::flowspace::model::HostGetAttrError> {
                    calls.set(calls.get() + 1);
                    match attr {
                        "x" => Ok(ConstValue::Int(42)),
                        _ => Err(crate::flowspace::model::HostGetAttrError::Missing),
                    }
                },
            )
        };
        let fd = FrozenDesc::new_with_read_attribute(bk, pyobj, callback).unwrap();
        // First read hits the callback.
        assert!(matches!(
            fd.read_attribute("x").unwrap(),
            ConstValue::Int(42)
        ));
        assert_eq!(calls.get(), 1);
        // Second read is served from attrcache — callback count stays 1.
        assert!(matches!(
            fd.read_attribute("x").unwrap(),
            ConstValue::Int(42)
        ));
        assert_eq!(calls.get(), 1);
        // Missing attribute surfaces as AttributeError-equivalent and
        // does route to the callback (not cached).
        assert!(fd.read_attribute("missing").is_err());
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn frozen_desc_default_reader_walks_class_mro() {
        // upstream description.py:534 — default reader is
        // `lambda attr: getattr(pyobj, attr)`. `getattr(cls, name)` on
        // a class walks `__mro__` after checking `cls.__dict__`, so an
        // attribute defined only on a base must still resolve when the
        // FrozenDesc wraps the subclass.
        let bk = bk();
        let base = HostObject::new_class("Base", vec![]);
        base.class_set("CONST", ConstValue::Int(99));
        let sub = HostObject::new_class("Sub", vec![base]);
        let fd = FrozenDesc::new(bk, sub).unwrap();
        let v = fd.read_attribute("CONST").unwrap();
        assert!(matches!(v, ConstValue::Int(99)));
    }

    #[test]
    fn frozen_desc_default_reader_unwraps_staticmethod() {
        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func =
            HostObject::new_user_function(crate::flowspace::model::GraphFunc::new("f", globals));
        let cls = HostObject::new_class("Cls", vec![]);
        cls.class_set(
            "f",
            ConstValue::HostObject(HostObject::new_staticmethod("Cls.f", func.clone())),
        );

        let fd = FrozenDesc::new(bk, cls).unwrap();
        let v = fd.read_attribute("f").unwrap();
        assert_eq!(v, ConstValue::HostObject(func));
    }

    #[test]
    fn frozen_desc_default_reader_routes_instance_through_class() {
        // upstream default reader: `getattr(instance, name)` falls
        // through to the class hierarchy when the instance has no
        // per-object dict. Rust HostObject::Instance models no per-
        // instance dict, so the class-hierarchy lookup is the
        // authoritative path.
        let bk = bk();
        let cls = HostObject::new_class("Cls", vec![]);
        cls.class_set("TAG", ConstValue::byte_str("tag"));
        let instance = HostObject::new_instance(cls, vec![]);
        let fd = FrozenDesc::new(bk, instance).unwrap();
        let v = fd.read_attribute("TAG").unwrap();
        assert!(v.string_eq("tag"));
    }

    #[test]
    fn frozen_desc_default_reader_unwraps_instance_staticmethod() {
        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func =
            HostObject::new_user_function(crate::flowspace::model::GraphFunc::new("f", globals));
        let cls = HostObject::new_class("Cls", vec![]);
        cls.class_set(
            "f",
            ConstValue::HostObject(HostObject::new_staticmethod("Cls.f", func.clone())),
        );
        let instance = HostObject::new_instance(cls, vec![]);

        let fd = FrozenDesc::new(bk, instance).unwrap();
        let v = fd.read_attribute("f").unwrap();
        assert_eq!(v, ConstValue::HostObject(func));
    }

    #[test]
    fn frozen_desc_default_reader_binds_instance_function_method() {
        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func =
            HostObject::new_user_function(crate::flowspace::model::GraphFunc::new("f", globals));
        let cls = HostObject::new_class("Cls", vec![]);
        cls.class_set("f", ConstValue::HostObject(func));
        let instance = HostObject::new_instance(cls.clone(), vec![]);

        let fd = FrozenDesc::new(bk, instance.clone()).unwrap();
        let v = fd.read_attribute("f").unwrap();
        let ConstValue::HostObject(bound) = v else {
            panic!("expected bound-method HostObject");
        };
        assert!(bound.is_bound_method());
        assert_eq!(bound.bound_method_self(), Some(&instance));
        assert_eq!(bound.bound_method_name(), Some("f"));
        assert_eq!(bound.bound_method_origin_class(), Some(&cls));

        let s = fd.s_read_attribute("f").unwrap();
        match s {
            SomeValue::PBC(pbc) => {
                assert_eq!(
                    pbc.get_kind().unwrap(),
                    crate::annotator::model::DescKind::Method
                )
            }
            other => panic!("expected method SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn frozen_desc_default_reader_binds_classmethod() {
        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func =
            HostObject::new_user_function(crate::flowspace::model::GraphFunc::new("cm", globals));
        let cls = HostObject::new_class("Cls", vec![]);
        cls.class_set(
            "cm",
            ConstValue::HostObject(HostObject::new_classmethod("Cls.cm", func)),
        );

        let fd = FrozenDesc::new(bk, cls.clone()).unwrap();
        let v = fd.read_attribute("cm").unwrap();
        let ConstValue::HostObject(bound) = v else {
            panic!("expected bound-method HostObject");
        };
        assert!(bound.is_bound_method());
        assert_eq!(bound.bound_method_self(), Some(&cls));
        assert_eq!(bound.bound_method_name(), Some("cm"));
        assert_eq!(bound.bound_method_origin_class(), Some(&cls));

        let err = fd.s_read_attribute("cm").unwrap_err();
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("classmethods are not supported")
        );
    }

    #[test]
    fn frozen_desc_family_methods_use_unionfind() {
        let bk = bk();
        let pyobj = HostObject::new_module("mod");
        let fd = FrozenDesc::new(bk, pyobj).unwrap();
        assert!(fd.queryattrfamily().is_none());
        let family = fd.getattrfamily().expect("family");
        assert!(family.borrow().descs.contains_key(&fd.base.identity));
        assert!(!fd.mergeattrfamilies(&[]).unwrap());
    }

    #[test]
    fn method_of_frozen_desc_new_and_rowkey() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let frozen = Rc::new(RefCell::new(
            FrozenDesc::new(bk.clone(), HostObject::new_module("mod")).unwrap(),
        ));
        let mfd = MethodOfFrozenDesc::new(bk, fde(&fd), frozen);
        assert_eq!(mfd.rowkey(), FunctionDesc::rowkey(&fd));
    }

    #[test]
    fn method_of_frozen_desc_func_args_prepends_frozen_pbc() {
        let bk = bk();
        let fd = wrap_fd(&bk, "m");
        let frozen = Rc::new(RefCell::new(
            FrozenDesc::new(bk.clone(), HostObject::new_module("mod")).unwrap(),
        ));
        let mfd = MethodOfFrozenDesc::new(bk, fde(&fd), frozen);
        let args = ArgumentsForTranslation::new(vec![], None, None);
        let out = mfd.func_args(&args).expect("method-of-frozen args");
        assert!(matches!(out.arguments_w[0], Some(SomeValue::PBC(_))));
    }

    #[test]
    fn build_calltable_row_uses_method_rowkey_dispatch() {
        let (_ann, bk) = ann_bk();
        let classdef = crate::annotator::classdesc::ClassDef::new_standalone("pkg.C", None);
        bk.register_classdef(classdef.clone());
        let func = compiled_graph_func("def m(self):\n    return self\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(host),
            "m",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            None,
        )));
        let md = bk.getmethoddesc(
            &fde(&fd),
            ClassDefKey::from_classdef(&classdef),
            Some(ClassDefKey::from_classdef(&classdef)),
            "m",
            std::collections::BTreeMap::new(),
        );
        let args = ArgumentsForTranslation::new(vec![], None, None);

        let row = build_calltable_row(&[DescEntry::Method(md)], &args, None).unwrap();

        let key = FunctionDesc::rowkey(&fd);
        assert_eq!(row.len(), 1);
        assert!(row.contains_key(&key));
    }

    #[test]
    fn method_consider_call_site_partitions_by_funcdesc_rowkey() {
        // Two MethodDescs sharing one funcdesc but bound to different
        // classdefs must land in the SAME call-family partition — keyed
        // by the funcdesc rowkey (description.py), not by each
        // methoddesc's own identity. consider_call_site routes through
        // the funcdesc's call family, so the funcdesc family carries the
        // calltable rows from both sites; per-methoddesc keying would
        // scatter them into two partitions and leave this one empty.
        let (_ann, bk) = ann_bk();
        let cd_a = crate::annotator::classdesc::ClassDef::new_standalone("pkg.A", None);
        let cd_b = crate::annotator::classdesc::ClassDef::new_standalone("pkg.B", None);
        bk.register_classdef(cd_a.clone());
        bk.register_classdef(cd_b.clone());
        let func = compiled_graph_func(
            "def m(self, x=None):\n    return self\n",
            vec![Constant::new(ConstValue::None)],
        );
        let host = HostObject::new_user_function(func.clone());
        let fd = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(host),
            "m",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            None,
        )));
        let m_a = bk.getmethoddesc(
            &fde(&fd),
            ClassDefKey::from_classdef(&cd_a),
            Some(ClassDefKey::from_classdef(&cd_a)),
            "m",
            std::collections::BTreeMap::new(),
        );
        let m_b = bk.getmethoddesc(
            &fde(&fd),
            ClassDefKey::from_classdef(&cd_b),
            Some(ClassDefKey::from_classdef(&cd_b)),
            "m",
            std::collections::BTreeMap::new(),
        );
        // Distinct methoddescs (different classdef keys).
        assert!(!Rc::ptr_eq(&m_a, &m_b));

        let args = ArgumentsForTranslation::new(vec![], None, None);
        MethodDesc::consider_call_site(
            std::slice::from_ref(&m_a),
            &args,
            &SomeValue::Impossible,
            None,
        )
        .unwrap();
        let args = ArgumentsForTranslation::new(vec![Some(SomeValue::Impossible)], None, None);
        MethodDesc::consider_call_site(
            std::slice::from_ref(&m_b),
            &args,
            &SomeValue::Impossible,
            None,
        )
        .unwrap();

        let family = fd.borrow().base.getcallfamily().unwrap();
        // One call shape per site.
        assert_eq!(
            family.borrow().calltables.len(),
            2,
            "both method call sites must populate the funcdesc-keyed call family"
        );
    }

    #[test]
    fn call_family_find_row_reuses_current_bookkeeper_position() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            None,
        )));
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::default()))],
            None,
            None,
        );
        FunctionDesc::consider_call_site(
            std::slice::from_ref(&fd),
            &args,
            &SomeValue::Impossible,
            None,
        )
        .unwrap();
        bk.enter(Some(PositionKey::new(7, 8, 9)));

        let family = fd.borrow().base.getcallfamily().unwrap();
        let (shape, index) = family
            .borrow()
            .find_row(&bk, &[DescEntry::function(fd)], &args, None)
            .unwrap();

        assert_eq!(shape, args.rawshape());
        assert_eq!(index, 0);
        assert_eq!(bk.current_position_key(), Some(PositionKey::new(7, 8, 9)));
        bk.leave();
    }

    #[test]
    fn call_location_specializer_uses_current_bookkeeper_position() {
        let (_ann, bk) = ann_bk();
        let func = compiled_graph_func("def f(x):\n    return x\n", Vec::new());
        let host = HostObject::new_user_function(func.clone());
        let fd = FunctionDesc::new(
            bk.clone(),
            Some(host),
            "f",
            func.code.as_ref().unwrap().signature.clone(),
            Some(func.defaults.clone()),
            Some(Specializer::CallLocation),
        );

        let mut inputs1 = vec![Some(SomeValue::Integer(SomeInteger::default()))];
        bk.set_position_key(Some(PositionKey::new(1, 2, 3)));
        let graph1 = fd
            .specialize(&mut inputs1, None)
            .expect("first call-location specialization")
            .expect_graph()
            .unwrap();

        let mut inputs2 = vec![Some(SomeValue::Integer(SomeInteger::default()))];
        bk.set_position_key(Some(PositionKey::new(1, 2, 4)));
        let graph2 = fd
            .specialize(&mut inputs2, None)
            .expect("second call-location specialization")
            .expect_graph()
            .unwrap();

        assert!(!Rc::ptr_eq(&graph1, &graph2));
        assert_eq!(fd.cache.borrow().len(), 2);
    }
}
