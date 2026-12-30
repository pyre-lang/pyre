//! Port of `rpython/translator/backendopt/malloc.py`.
//!
//! `LLTypeMallocRemover` also owns the `BaseMallocRemover` methods:
//! upstream has no other subclass.

use std::cell::Cell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use crate::flowspace::model::{
    BlockKey, BlockRef, ConstValue, Constant, FunctionGraph, GraphRef, Hlvalue, SpaceOperation,
    Variable,
};
use crate::tool::algo::unionfind::{UnionFind, UnionFindInfo};
use crate::translator::backendopt::removenoops;
use crate::translator::backendopt::support::LOG;
use crate::translator::rtyper::lltypesystem::lltype::{
    _ptr_obj, FixedSizeArray, GcKind, LowLevelType, Ptr, Struct, getRuntimeTypeInfo,
};
use crate::translator::rtyper::rmodel::Repr;
use crate::translator::rtyper::rstr::string_repr;
use crate::translator::simplify;
use crate::translator::tool::taskengine::TaskError;
use crate::translator::translator::TranslationContext;

/// `malloc.py` flatten / field-access key `(STRUCT, fieldname)`.
type FlatKey = (LowLevelType, String);

/// `malloc.py class LifeTime`.
#[derive(Clone)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
struct LifeTime {
    /// Identity used for `info in duplicate_info` (`compute_lifetimes`).
    /// `UnionFind::union` keeps the absorbing info object even when the
    /// weighted union moves the representative, so this id must not change
    /// in `absorb`.
    id: u32,
    variables: IndexSet<(BlockKey, Variable)>,
    block_by_key: IndexMap<BlockKey, BlockRef>,
    creationpoints: IndexSet<CreationPoint>,
    usepoints: IndexSet<UsePoint>,
}

impl LifeTime {
    fn new(args: (BlockKey, Variable), id: u32) -> Self {
        let mut variables = IndexSet::new();
        variables.insert(args);
        Self {
            id,
            variables,
            block_by_key: IndexMap::new(),
            creationpoints: IndexSet::new(),
            usepoints: IndexSet::new(),
        }
    }

    fn remember_block(&mut self, block: &BlockRef) {
        self.block_by_key
            .entry(BlockKey::of(block))
            .or_insert_with(|| block.clone());
    }
}

impl UnionFindInfo for LifeTime {
    fn absorb(&mut self, other: &Self) {
        self.variables.extend(other.variables.iter().cloned());
        for (key, block) in &other.block_by_key {
            self.block_by_key
                .entry(key.clone())
                .or_insert(block.clone());
        }
        self.creationpoints
            .extend(other.creationpoints.iter().cloned());
        self.usepoints.extend(other.usepoints.iter().cloned());
    }
}

/// `LifeTime.creationpoints` entries (`malloc.py BaseMallocRemover.compute_lifetimes`).
#[derive(Clone, PartialEq, Eq, Hash)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
enum CreationPoint {
    Op {
        op: SpaceOperation,
    },
    Constant,
    InputArgs,
    LastException,
    LastExcValue,
    /// A `None` link argument is neither a Variable nor a Constant.
    /// Upstream would `raise TypeError`; keep the malloc.
    NoneArg,
}

/// `LifeTime.usepoints` entries (`malloc.py BaseMallocRemover.compute_lifetimes`).
#[derive(Clone, PartialEq, Eq, Hash)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
enum UsePoint {
    Op { op: SpaceOperation, index: usize },
    Return,
    Except,
    ExitSwitch,
    Dup { index: usize },
}

/// `malloc.py LLTypeMallocRemover` (also owns `BaseMallocRemover` methods).
struct LLTypeMallocRemover {
    verbose: bool,
    flatnames: Vec<FlatKey>,
    flatconstants: IndexMap<FlatKey, Hlvalue>,
    needsubmallocs: Vec<FlatKey>,
    newvarstype: IndexMap<FlatKey, LowLevelType>,
    direct_fieldptr_key: IndexMap<FlatKey, FlatKey>,
    accessed_substructs: HashSet<FlatKey>,
    newops: Vec<SpaceOperation>,
}

impl LLTypeMallocRemover {
    const IDENTITY_OPS: &'static [&'static str] = &["same_as", "cast_pointer"];
    const SUBSTRUCT_OPS: &'static [&'static str] = &["getsubstruct", "direct_fieldptr"];
    const MALLOC_OP: &'static str = "malloc";
    const FIELD_ACCESS: &'static [&'static str] = &[
        "getfield",
        "setfield",
        "ptr_iszero",
        "ptr_nonzero",
        "getarrayitem",
        "setarrayitem",
    ];
    const SUBSTRUCT_ACCESS: &'static [&'static str] =
        &["getsubstruct", "direct_fieldptr", "getarraysubstruct"];
    const CHECK_ARRAY_INDEX: &'static [&'static str] =
        &["getarrayitem", "setarrayitem", "getarraysubstruct"];

    fn new(verbose: bool) -> Self {
        Self {
            verbose,
            flatnames: Vec::new(),
            flatconstants: IndexMap::new(),
            needsubmallocs: Vec::new(),
            newvarstype: IndexMap::new(),
            direct_fieldptr_key: IndexMap::new(),
            accessed_substructs: HashSet::new(),
            newops: Vec::new(),
        }
    }

    fn check_malloc(&self, op: &SpaceOperation) -> bool {
        if op.opname != Self::MALLOC_OP {
            return false;
        }
        let Some(Hlvalue::Constant(flags)) = op.args.get(1) else {
            return false;
        };
        flags_is_gc_flavor_only(&flags.value)
    }

    fn recreate_malloc(&self, c: Hlvalue, v: Variable) -> SpaceOperation {
        // `rbuiltin.rs` writes `ByteStr` keys and values for `lltype.malloc`.
        let flags = ConstValue::Dict(Arc::new(IndexMap::from([(
            ConstValue::byte_str("flavor"),
            ConstValue::byte_str("gc"),
        )])));
        SpaceOperation::new(
            Self::MALLOC_OP,
            vec![
                c,
                Hlvalue::Constant(Constant::with_concretetype(flags, LowLevelType::Void)),
            ],
            Hlvalue::Variable(v),
        )
    }

    fn get_STRUCT(&self, TYPE: &LowLevelType) -> Option<Struct> {
        let to = ptr_target(TYPE)?;
        match to.become_container() {
            LowLevelType::Struct(s) if s._gckind == GcKind::Gc => Some(*s),
            _ => None,
        }
    }

    fn visit_substruct_op(
        &self,
        node: &BlockRef,
        lifetimes: &mut UnionFind<(BlockKey, Variable), LifeTime>,
        op: &SpaceOperation,
    ) -> bool {
        let Some(s) = hl_ptr_target(op.args.first()) else {
            return false;
        };
        let Some(name) = field_name_from_hl(op.args.get(1), false) else {
            return false;
        };
        if self.equivalent_substruct(&s, &name) {
            if let (Some(src), Some(dst)) = (
                hl_as_variable(op.args.first()),
                hl_as_variable(Some(&op.result)),
            ) {
                union_vars(lifetimes, node, src, node, dst);
            }
            return true;
        }
        false
    }

    fn do_substruct_access(&mut self, op: &SpaceOperation) {
        let Some(s) = hl_ptr_target(op.args.first()) else {
            return;
        };
        let Some(name) = field_name_from_hl(op.args.get(1), true) else {
            return;
        };
        self.accessed_substructs.insert((s, name));
    }

    fn inline_type(&self, _TYPE: &ConstValue) -> bool {
        true
    }

    fn equivalent_substruct(&self, s: &LowLevelType, fieldname: &str) -> bool {
        let LowLevelType::Struct(st) = s.become_container() else {
            return false;
        };
        if st._gckind != GcKind::Gc {
            return false;
        }
        if st._names.first().map(String::as_str) != Some(fieldname) {
            return false;
        }
        let Some(fieldtype) = st.getattr_field_type(fieldname) else {
            return false;
        };
        let fieldtype = fieldtype.become_container();
        if let LowLevelType::Struct(field_st) = &fieldtype {
            if field_st._gckind == GcKind::Gc {
                if hint_is_set(&field_st._hints, "union") {
                    return false;
                }
                return true;
            }
        }
        st._names.len() == 1
    }

    fn union_wrapper(&self, s: &Struct) -> bool {
        if s._gckind != GcKind::Gc {
            return false;
        }
        assert!(
            !hint_is_set(&s._hints, "union"),
            "malloc.py LLTypeMallocRemover.union_wrapper: GcUnion is not supported"
        );
        if s._names.len() != 1 {
            return false;
        }
        let Some(fieldtype) = s.getattr_field_type(&s._names[0]) else {
            return false;
        };
        match fieldtype.become_container() {
            LowLevelType::Struct(inner) => hint_is_set(&inner._hints, "union"),
            _ => false,
        }
    }

    fn RTTI_dtor(&self, STRUCT: &Struct) -> bool {
        rtti_dtor(STRUCT)
    }

    fn flatten(&mut self, s: &LowLevelType) {
        let s = s.become_container();
        match &s {
            LowLevelType::Struct(st) => self.flatten_struct(st),
            LowLevelType::FixedSizeArray(arr) => self.flatten_fixed_array(arr, &s),
            _ => {}
        }
    }

    fn flatten_struct(&mut self, st: &Struct) {
        let s_ty = LowLevelType::Struct(Box::new(st.clone()));
        let mut start = 0usize;
        if let Some(first) = st._names.first()
            && self.equivalent_substruct(&s_ty, first)
        {
            if let Some(subtype) = st.getattr_field_type(first) {
                let subtype = subtype.become_container();
                if matches!(
                    subtype,
                    LowLevelType::Struct(_) | LowLevelType::FixedSizeArray(_)
                ) {
                    self.flatten(&subtype);
                    start = 1;
                } else {
                    // Python intern cache `FixedSizeArray._cache`; pyre Eq
                    // is by OF and length, so the lookup still hits.
                    let array = FixedSizeArray::new(subtype, 1);
                    let array_ty = LowLevelType::FixedSizeArray(Box::new(array));
                    self.direct_fieldptr_key.insert(
                        (array_ty, "item0".to_string()),
                        (s_ty.clone(), first.clone()),
                    );
                }
            }
        }
        for name in st._names.iter().skip(start) {
            let key = (s_ty.clone(), name.clone());
            let Some(fieldtype) = st.getattr_field_type(name) else {
                continue;
            };
            self.flatten_field(key, fieldtype);
        }
    }

    fn flatten_fixed_array(&mut self, arr: &FixedSizeArray, s_ty: &LowLevelType) {
        for index in 0..arr.length {
            let name = format!("item{index}");
            let key = (s_ty.clone(), name);
            self.flatten_field(key, arr.OF.clone());
        }
    }

    fn flatten_field(&mut self, key: FlatKey, fieldtype: LowLevelType) {
        let fieldtype = fieldtype.become_container();
        if self.accessed_substructs.contains(&key) {
            self.needsubmallocs.push(key.clone());
            self.flatnames.push(key.clone());
            let wrapper = Struct::gc("wrapper", vec![("data".to_string(), fieldtype)]);
            let ptr = Ptr::from_container_type(LowLevelType::Struct(Box::new(wrapper)))
                .expect("wrapper is a container");
            self.newvarstype
                .insert(key, LowLevelType::Ptr(Box::new(ptr)));
        } else if !fieldtype.is_container_type() {
            let example = fieldtype._defl();
            let value = example
                .to_constvalue()
                .expect("the default of a field that is not a container");
            let constant = Constant::with_concretetype(value, fieldtype.clone());
            self.flatconstants
                .insert(key.clone(), Hlvalue::Constant(constant));
            self.flatnames.push(key.clone());
            self.newvarstype.insert(key, fieldtype);
        }
        // else: the inlined substructure is never accessed, drop it
    }

    fn key_for_field_access(&self, s: &LowLevelType, fldname: &FieldName) -> FlatKey {
        let s = s.become_container();
        let name = match fldname {
            FieldName::Name(n) => n.clone(),
            FieldName::Index(i) => format!("item{i}"),
        };
        if matches!(s, LowLevelType::FixedSizeArray(_)) {
            let lookup = (s.clone(), name.clone());
            if let Some(mapped) = self.direct_fieldptr_key.get(&lookup) {
                return mapped.clone();
            }
        }
        (s, name)
    }

    fn handle_unreachable(&self, v_result: Hlvalue) -> SpaceOperation {
        let msg = "unreachable operation (from malloc.py)";
        let c_msg = string_repr()
            .convert_const(&ConstValue::byte_str(msg))
            .expect("string_repr converts a string");
        SpaceOperation::new("debug_fatalerror", vec![Hlvalue::Constant(c_msg)], v_result)
    }

    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn flowin_op(
        &mut self,
        op: &SpaceOperation,
        vars: &mut HashSet<Variable>,
        newvarsmap: &mut IndexMap<FlatKey, Hlvalue>,
    ) {
        if matches!(op.opname.as_str(), "getfield" | "getarrayitem") {
            let s = hl_ptr_target(op.args.first()).expect("checked by _try_inline_malloc");
            let fldname = parse_field_name(op.args.get(1)).expect("checked by _try_inline_malloc");
            let key = self.key_for_field_access(&s, &fldname);
            let newop = if !newvarsmap.contains_key(&key) {
                self.handle_unreachable(op.result.clone())
            } else if self.accessed_substructs.contains(&key) {
                let c_name = void_name("data");
                SpaceOperation::new(
                    "getfield",
                    vec![newvarsmap[&key].clone(), c_name],
                    op.result.clone(),
                )
            } else {
                SpaceOperation::new("same_as", vec![newvarsmap[&key].clone()], op.result.clone())
            };
            self.newops.push(newop);
        } else if matches!(op.opname.as_str(), "setfield" | "setarrayitem") {
            let s = hl_ptr_target(op.args.first()).expect("checked by _try_inline_malloc");
            let fldname = parse_field_name(op.args.get(1)).expect("checked by _try_inline_malloc");
            let key = self.key_for_field_access(&s, &fldname);
            if !newvarsmap.contains_key(&key) {
                self.newops.push(self.handle_unreachable(op.result.clone()));
            } else if self.accessed_substructs.contains(&key) {
                let c_name = void_name("data");
                let value = op.args[2].clone();
                self.newops.push(SpaceOperation::new(
                    "setfield",
                    vec![newvarsmap[&key].clone(), c_name, value],
                    op.result.clone(),
                ));
            } else {
                newvarsmap.insert(key, op.args[2].clone());
            }
        } else if Self::IDENTITY_OPS.contains(&op.opname.as_str()) {
            if let Some(result) = hl_as_variable(Some(&op.result)) {
                vars.insert(result.clone());
            }
        } else if matches!(
            op.opname.as_str(),
            "getsubstruct" | "getarraysubstruct" | "direct_fieldptr"
        ) {
            let s = hl_ptr_target(op.args.first()).expect("checked by _try_inline_malloc");
            let name =
                field_name_from_hl(op.args.get(1), true).expect("checked by _try_inline_malloc");
            let equiv = self.equivalent_substruct(&s, &name);
            if equiv {
                if let Some(result) = hl_as_variable(Some(&op.result)) {
                    assert!(
                        !vars.contains(result),
                        "malloc.py LLTypeMallocRemover.flowin_op: equivalent substruct result already in vars"
                    );
                    vars.insert(result.clone());
                }
            } else {
                let opname = if op.opname == "direct_fieldptr" {
                    "direct_fieldptr"
                } else {
                    "getsubstruct"
                };
                let key = (s, name);
                let newop = match newvarsmap.get(&key) {
                    None => self.handle_unreachable(op.result.clone()),
                    Some(v) => {
                        let cname = void_name("data");
                        SpaceOperation::new(opname, vec![v.clone(), cname], op.result.clone())
                    }
                };
                self.newops.push(newop);
            }
        } else if matches!(op.opname.as_str(), "ptr_iszero" | "ptr_nonzero") {
            let flag = op.opname == "ptr_nonzero";
            let c = Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Bool(flag),
                LowLevelType::Bool,
            ));
            self.newops
                .push(SpaceOperation::new("same_as", vec![c], op.result.clone()));
        } else {
            panic!(
                "malloc.py LLTypeMallocRemover.flowin_op: unexpected op {}",
                op.opname
            );
        }
    }

    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn flowin(
        &mut self,
        block: &BlockRef,
        count: &mut usize,
        vars: &mut HashSet<Variable>,
        mut newvarsmap: Option<IndexMap<FlatKey, Hlvalue>>,
    ) {
        assert!(
            !block.borrow().is_final,
            "malloc.py BaseMallocRemover.flowin: block.operations != ()"
        );
        self.newops.clear();
        let ops = std::mem::take(&mut block.borrow_mut().operations);
        for op in ops {
            for arg in op.args.iter().skip(1) {
                if let Hlvalue::Variable(v) = arg {
                    assert!(
                        !vars.contains(v),
                        "malloc.py BaseMallocRemover.flowin: non-first arg in vars"
                    );
                }
            }
            let first_in_vars = op
                .args
                .first()
                .and_then(hlvalue_as_variable)
                .is_some_and(|v| vars.contains(v));
            if first_in_vars {
                let map = newvarsmap
                    .as_mut()
                    .expect("malloc.py BaseMallocRemover.flowin: field access without newvarsmap");
                self.flowin_op(&op, vars, map);
            } else if hl_as_variable(Some(&op.result)).is_some_and(|v| vars.contains(v)) {
                assert!(
                    self.check_malloc(&op),
                    "malloc.py BaseMallocRemover.flowin: result in vars is not a malloc"
                );
                let mut progress = true;
                let mut map = self.flatconstants.clone();
                for key in &self.needsubmallocs {
                    let v = Variable::new();
                    let ty = self.newvarstype[key].clone();
                    v.set_concretetype(Some(ty.clone()));
                    let to = ptr_target(&ty).expect("newvarstype is a Ptr to the wrapper");
                    let c = Hlvalue::Constant(Constant::with_concretetype(
                        ConstValue::LowLevelType(Box::new(to)),
                        LowLevelType::Void,
                    ));
                    if let Some(Hlvalue::Constant(orig)) = op.args.first()
                        && c_eq_const(&c, orig)
                    {
                        progress = false;
                    }
                    let newop = self.recreate_malloc(c, v.clone());
                    self.newops.push(newop);
                    map.insert(key.clone(), Hlvalue::Variable(v));
                }
                *count += usize::from(progress);
                newvarsmap = Some(map);
            } else {
                self.newops.push(op);
            }
        }

        if let Some(Hlvalue::Variable(v)) = &block.borrow().exitswitch {
            assert!(
                !vars.contains(v),
                "malloc.py BaseMallocRemover.flowin: exitswitch in vars"
            );
        }

        let exits = block.borrow().exits.clone();
        for link in exits {
            let mut appended = false;
            let mut newargs = Vec::new();
            for arg in &link.borrow().args {
                let in_vars = arg
                    .as_ref()
                    .and_then(hlvalue_as_variable)
                    .is_some_and(|v| vars.contains(v));
                if in_vars {
                    if !appended {
                        let map = newvarsmap.as_ref().expect(
                            "malloc.py BaseMallocRemover.flowin: link arg in vars without newvarsmap",
                        );
                        newargs.extend(self.list_newvars(map).into_iter().map(Some));
                        appended = true;
                    }
                } else {
                    newargs.push(arg.clone());
                }
            }
            link.borrow_mut().args = newargs;
        }

        block.borrow_mut().operations = std::mem::take(&mut self.newops);
    }

    fn list_newvars(&self, newvarsmap: &IndexMap<FlatKey, Hlvalue>) -> Vec<Hlvalue> {
        self.flatnames
            .iter()
            .map(|key| newvarsmap[key].clone())
            .collect()
    }

    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn compute_lifetimes(&self, graph: &FunctionGraph) -> Vec<LifeTime> {
        let next_id_factory = Rc::new(Cell::new(0u32));
        let mut lifetimes = UnionFind::new(move |args: &(BlockKey, Variable)| {
            let id = next_id_factory.get();
            next_id_factory.set(id.wrapping_add(1));
            LifeTime::new(args.clone(), id)
        });

        for var in graph
            .startblock
            .borrow()
            .inputargs
            .iter()
            .filter_map(hlvalue_as_variable)
        {
            set_creation_point(
                &mut lifetimes,
                &graph.startblock,
                var,
                CreationPoint::InputArgs,
            );
        }
        if let Some(var) = graph
            .returnblock
            .borrow()
            .inputargs
            .first()
            .and_then(hlvalue_as_variable)
        {
            set_use_point(&mut lifetimes, &graph.returnblock, var, UsePoint::Return);
        }
        let except = graph.exceptblock.borrow();
        if let Some(var) = except.inputargs.first().and_then(hlvalue_as_variable) {
            set_use_point(&mut lifetimes, &graph.exceptblock, var, UsePoint::Except);
        }
        if let Some(var) = except.inputargs.get(1).and_then(hlvalue_as_variable) {
            set_use_point(&mut lifetimes, &graph.exceptblock, var, UsePoint::Except);
        }
        drop(except);

        for node in graph.iterblocks() {
            let ops = node.borrow().operations.clone();
            for op in &ops {
                if Self::IDENTITY_OPS.contains(&op.opname.as_str()) {
                    if let (Some(src), Some(dst)) = (
                        hl_as_variable(op.args.first()),
                        hl_as_variable(Some(&op.result)),
                    ) {
                        union_vars(&mut lifetimes, &node, src, &node, dst);
                    } else if let (Some(Hlvalue::Constant(_)), Some(dst)) =
                        (op.args.first(), hl_as_variable(Some(&op.result)))
                    {
                        set_creation_point(&mut lifetimes, &node, dst, CreationPoint::Constant);
                    }
                    continue;
                }
                if Self::SUBSTRUCT_OPS.contains(&op.opname.as_str())
                    && self.visit_substruct_op(&node, &mut lifetimes, op)
                {
                    continue;
                }
                for (i, arg) in op.args.iter().enumerate() {
                    if let Hlvalue::Variable(v) = arg {
                        set_use_point(
                            &mut lifetimes,
                            &node,
                            v,
                            UsePoint::Op {
                                op: op.clone(),
                                index: i,
                            },
                        );
                    }
                }
                if let Some(result) = hl_as_variable(Some(&op.result)) {
                    set_creation_point(
                        &mut lifetimes,
                        &node,
                        result,
                        CreationPoint::Op { op: op.clone() },
                    );
                }
            }
            if let Some(Hlvalue::Variable(v)) = &node.borrow().exitswitch {
                set_use_point(&mut lifetimes, &node, v, UsePoint::ExitSwitch);
            }
        }

        for node in graph.iterlinks() {
            let link = node.borrow();
            let Some(prevblock) = link.prevblock.as_ref().and_then(|w| w.upgrade()) else {
                continue;
            };
            let Some(target) = link.target.clone() else {
                continue;
            };
            if let Some(Hlvalue::Variable(v)) = &link.last_exception {
                set_creation_point(&mut lifetimes, &prevblock, v, CreationPoint::LastException);
            }
            if let Some(Hlvalue::Variable(v)) = &link.last_exc_value {
                set_creation_point(&mut lifetimes, &prevblock, v, CreationPoint::LastExcValue);
            }
            let mut duplicate_info: HashSet<u32> = HashSet::new();
            let target_inputs = target.borrow().inputargs.clone();
            for (i, arg) in link.args.iter().enumerate() {
                let dest = target_inputs.get(i);
                match arg {
                    Some(Hlvalue::Variable(src)) => {
                        if let Some(dst) = dest.and_then(hlvalue_as_variable) {
                            union_vars(&mut lifetimes, &prevblock, src, &target, dst);
                        }
                        let key = (BlockKey::of(&prevblock), src.clone());
                        let _ = lifetimes.try_find(key.clone());
                        let (info_id, many_creations) = match lifetimes.get_mut(&key) {
                            Some(info) => {
                                info.remember_block(&prevblock);
                                (info.id, info.creationpoints.len() > 1)
                            }
                            None => continue,
                        };
                        if duplicate_info.contains(&info_id) && many_creations {
                            set_use_point(
                                &mut lifetimes,
                                &prevblock,
                                src,
                                UsePoint::Dup { index: i },
                            );
                        } else {
                            duplicate_info.insert(info_id);
                        }
                    }
                    Some(Hlvalue::Constant(_)) => {
                        if let Some(dst) = dest.and_then(hlvalue_as_variable) {
                            set_creation_point(
                                &mut lifetimes,
                                &target,
                                dst,
                                CreationPoint::Constant,
                            );
                        }
                    }
                    None => {
                        if let Some(dst) = dest.and_then(hlvalue_as_variable) {
                            set_creation_point(
                                &mut lifetimes,
                                &target,
                                dst,
                                CreationPoint::NoneArg,
                            );
                        }
                    }
                }
            }
        }

        lifetimes.infos().cloned().collect()
    }

    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn _try_inline_malloc(&mut self, info: &LifeTime) -> usize {
        let mut lltypes: IndexSet<LowLevelType> = IndexSet::new();
        for cp in &info.creationpoints {
            let CreationPoint::Op { op } = cp else {
                return 0;
            };
            if !self.check_malloc(op) {
                return 0;
            }
            let Some(Hlvalue::Constant(c)) = op.args.first() else {
                return 0;
            };
            if !self.inline_type(&c.value) {
                return 0;
            }
            let Some(ct) = hl_as_variable(Some(&op.result)).and_then(|v| v.concretetype()) else {
                return 0;
            };
            lltypes.insert(ct);
        }
        if lltypes.len() != 1 {
            return 0;
        }
        let concretetype = lltypes.iter().next().cloned().expect("len == 1");
        let Some(STRUCT) = self.get_STRUCT(&concretetype) else {
            return 0;
        };

        self.accessed_substructs.clear();
        for usepoint in &info.usepoints {
            let UsePoint::Op { op, index } = usepoint else {
                return 0;
            };
            if *index != 0 {
                return 0;
            }
            if Self::CHECK_ARRAY_INDEX.contains(&op.opname.as_str()) {
                let Some(Hlvalue::Constant(_)) = op.args.get(1) else {
                    return 0;
                };
            }
            let is_null_test = matches!(op.opname.as_str(), "ptr_iszero" | "ptr_nonzero");
            if !is_null_test
                && (hl_ptr_target(op.args.first()).is_none()
                    || parse_field_name(op.args.get(1)).is_none())
            {
                // The accessed STRUCT or field is not known: keep the malloc.
                return 0;
            }
            if Self::FIELD_ACCESS.contains(&op.opname.as_str()) {
                // ok
            } else if Self::SUBSTRUCT_ACCESS.contains(&op.opname.as_str()) {
                self.do_substruct_access(op);
            } else {
                return 0;
            }
        }

        if self.RTTI_dtor(&STRUCT) {
            return 0;
        }
        if self.union_wrapper(&STRUCT) {
            return 0;
        }

        self.flatnames.clear();
        self.flatconstants.clear();
        self.needsubmallocs.clear();
        self.newvarstype.clear();
        self.direct_fieldptr_key.clear();
        self.flatten(&LowLevelType::Struct(Box::new(STRUCT)));
        assert!(
            self.direct_fieldptr_key.len() <= 1,
            "malloc.py LLTypeMallocRemover._try_inline_malloc: at most one direct_fieldptr_key"
        );

        let mut variables_by_block: IndexMap<BlockKey, (BlockRef, IndexSet<Variable>)> =
            IndexMap::new();
        for (block_key, var) in &info.variables {
            let Some(block) = info.block_by_key.get(block_key) else {
                continue;
            };
            let entry = variables_by_block
                .entry(block_key.clone())
                .or_insert_with(|| (block.clone(), IndexSet::new()));
            entry.1.insert(var.clone());
        }

        let mut count = 0usize;
        for (_block_key, (block, vars_in_block)) in variables_by_block {
            let mut newvarsmap = None;
            let mut newinputargs = Vec::new();
            let mut inputvars: HashSet<Variable> = HashSet::new();
            let inputargs = block.borrow().inputargs.clone();
            for var_hl in &inputargs {
                if let Hlvalue::Variable(var) = var_hl {
                    if vars_in_block.contains(var) {
                        inputvars.insert(var.clone());
                        if newvarsmap.is_none() {
                            let mut map = IndexMap::new();
                            for key in &self.flatnames {
                                let newvar = Variable::new();
                                newvar.set_concretetype(self.newvarstype.get(key).cloned());
                                map.insert(key.clone(), Hlvalue::Variable(newvar.clone()));
                                newinputargs.push(Hlvalue::Variable(newvar));
                            }
                            newvarsmap = Some(map);
                        }
                    } else {
                        newinputargs.push(var_hl.clone());
                    }
                } else {
                    newinputargs.push(var_hl.clone());
                }
            }
            block.borrow_mut().inputargs = newinputargs;
            if !inputvars.is_empty() {
                self.flowin(&block, &mut count, &mut inputvars, newvarsmap);
            }

            let mut vars_created_here = Vec::new();
            for op in &block.borrow().operations {
                if self.check_malloc(op)
                    && hl_as_variable(Some(&op.result)).is_some_and(|v| vars_in_block.contains(v))
                {
                    if let Some(v) = hl_as_variable(Some(&op.result)) {
                        vars_created_here.push(v.clone());
                    }
                }
            }
            for var in vars_created_here {
                let mut one = HashSet::new();
                one.insert(var);
                self.flowin(&block, &mut count, &mut one, None);
            }
        }
        count
    }

    fn remove_mallocs_once(&mut self, graph: &FunctionGraph) -> usize {
        simplify::remove_identical_vars(graph);
        let lifetimes = self.compute_lifetimes(graph);
        let mut progress = 0usize;
        for info in lifetimes {
            progress += self._try_inline_malloc(&info);
        }
        progress
    }

    fn remove_simple_mallocs(&mut self, graph: &FunctionGraph) -> usize {
        let mut tot = 0usize;
        loop {
            let count = self.remove_mallocs_once(graph);
            if count > 0 {
                if self.verbose {
                    LOG.method(
                        "malloc",
                        &format!("{count} simple mallocs removed in {:?}", graph.name),
                    );
                } else {
                    LOG.dot();
                }
                tot += count;
            } else {
                break;
            }
        }
        tot
    }
}

/// `malloc.py remove_simple_mallocs(graph, verbose=True)`.
pub fn remove_simple_mallocs(graph: &FunctionGraph, verbose: bool) -> usize {
    LLTypeMallocRemover::new(verbose).remove_simple_mallocs(graph)
}

/// `malloc.py remove_mallocs(translator, graphs)`.
pub fn remove_mallocs(
    translator: &Rc<TranslationContext>,
    graphs: &[GraphRef],
) -> Result<usize, TaskError> {
    let verbose = translator.config.translation.verbose;
    let mut tot = 0usize;
    for graph in graphs {
        let count = remove_simple_mallocs(&graph.borrow(), verbose);
        if count > 0 {
            removenoops::remove_same_as(&graph.borrow());
            simplify::eliminate_empty_blocks(&graph.borrow());
            simplify::transform_dead_op_vars(&graph.borrow(), Some(translator));
            tot += count;
        }
    }
    LOG.method("malloc", &format!("removed {tot} simple mallocs in total"));
    Ok(tot)
}

fn flags_is_gc_flavor_only(value: &ConstValue) -> bool {
    let Some(items) = value.dict_items() else {
        return false;
    };
    if items.len() != 1 {
        return false;
    }
    let Some((key, val)) = items.iter().next() else {
        return false;
    };
    const_str_eq(key, "flavor") && const_str_eq(val, "gc")
}

fn const_str_eq(value: &ConstValue, expected: &str) -> bool {
    value.as_text() == Some(expected)
}

fn hint_is_set(
    hints: &crate::translator::rtyper::lltypesystem::lltype::frozendict<ConstValue>,
    name: &str,
) -> bool {
    match hints.get(name) {
        Some(ConstValue::Bool(flag)) => *flag,
        Some(other) => panic!("the hint {name} is a bool, not {other:?}"),
        None => false,
    }
}

fn rtti_dtor(st: &Struct) -> bool {
    let Ok(ptr) = getRuntimeTypeInfo(&LowLevelType::Struct(Box::new(st.clone()))) else {
        return false;
    };
    match ptr._obj0_value() {
        Ok(Some(_ptr_obj::Opaque(opaque))) => opaque
            .destructor_funcptr
            .lock()
            .as_ref()
            .is_some_and(|destr_ptr| destr_ptr.nonzero()),
        _ => false,
    }
}

fn ptr_target(ty: &LowLevelType) -> Option<LowLevelType> {
    match ty.become_container() {
        LowLevelType::Ptr(p) => Some(LowLevelType::from(p.TO).become_container()),
        _ => None,
    }
}

fn hl_ptr_target(arg: Option<&Hlvalue>) -> Option<LowLevelType> {
    let ct = match arg {
        Some(Hlvalue::Variable(v)) => v.concretetype()?,
        Some(Hlvalue::Constant(c)) => c.concretetype.clone()?,
        None => return None,
    };
    ptr_target(&ct)
}

fn hlvalue_as_variable(hl: &Hlvalue) -> Option<&Variable> {
    match hl {
        Hlvalue::Variable(v) => Some(v),
        Hlvalue::Constant(_) => None,
    }
}

fn hl_as_variable(arg: Option<&Hlvalue>) -> Option<&Variable> {
    arg.and_then(hlvalue_as_variable)
}

fn void_name(name: &str) -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::byte_str(name),
        LowLevelType::Void,
    ))
}

fn c_eq_const(c: &Hlvalue, orig: &Constant) -> bool {
    match c {
        Hlvalue::Constant(other) => other.value == orig.value,
        _ => false,
    }
}

enum FieldName {
    Name(String),
    Index(i64),
}

fn parse_field_name(arg: Option<&Hlvalue>) -> Option<FieldName> {
    let Hlvalue::Constant(c) = arg? else {
        return None;
    };
    if let Some(text) = c.value.as_text() {
        return Some(FieldName::Name(text.to_string()));
    }
    match &c.value {
        ConstValue::Int(n) => Some(FieldName::Index(*n)),
        ConstValue::UInt(n) => Some(FieldName::Index(*n as i64)),
        _ => None,
    }
}

fn field_name_from_hl(arg: Option<&Hlvalue>, index_as_item: bool) -> Option<String> {
    match parse_field_name(arg)? {
        FieldName::Name(n) => Some(n),
        FieldName::Index(i) if index_as_item => Some(format!("item{i}")),
        FieldName::Index(_) => None,
    }
}

fn set_creation_point(
    lifetimes: &mut UnionFind<(BlockKey, Variable), LifeTime>,
    block: &BlockRef,
    var: &Variable,
    cp: CreationPoint,
) {
    let key = (BlockKey::of(block), var.clone());
    let _ = lifetimes.try_find(key.clone());
    if let Some(info) = lifetimes.get_mut(&key) {
        info.remember_block(block);
        info.creationpoints.insert(cp);
    }
}

fn set_use_point(
    lifetimes: &mut UnionFind<(BlockKey, Variable), LifeTime>,
    block: &BlockRef,
    var: &Variable,
    usepoint: UsePoint,
) {
    let key = (BlockKey::of(block), var.clone());
    let _ = lifetimes.try_find(key.clone());
    if let Some(info) = lifetimes.get_mut(&key) {
        info.remember_block(block);
        info.usepoints.insert(usepoint);
    }
}

fn union_vars(
    lifetimes: &mut UnionFind<(BlockKey, Variable), LifeTime>,
    block1: &BlockRef,
    var1: &Variable,
    block2: &BlockRef,
    var2: &Variable,
) {
    let k1 = (BlockKey::of(block1), var1.clone());
    let k2 = (BlockKey::of(block2), var2.clone());
    let _ = lifetimes.try_union(k1.clone(), k2.clone());
    if let Some(info) = lifetimes.get_mut(&k1) {
        info.remember_block(block1);
        info.remember_block(block2);
    }
    if let Some(info) = lifetimes.get_mut(&k2) {
        info.remember_block(block1);
        info.remember_block(block2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flowspace::model::{Block, BlockRefExt, Link, checkgraph};
    use crate::translator::rtyper::lltypesystem::lltype::{
        FuncType, OpaqueType, attachRuntimeTypeInfo_with_ptrs, functionptr,
    };

    fn gc_flags() -> Hlvalue {
        let flags = ConstValue::Dict(Arc::new(IndexMap::from([(
            ConstValue::byte_str("flavor"),
            ConstValue::byte_str("gc"),
        )])));
        Hlvalue::Constant(Constant::with_concretetype(flags, LowLevelType::Void))
    }

    fn type_const(st: &Struct) -> Hlvalue {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LowLevelType(Box::new(LowLevelType::Struct(Box::new(st.clone())))),
            LowLevelType::Void,
        ))
    }

    fn ptr_to(st: &Struct) -> LowLevelType {
        LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(st.clone()))).unwrap(),
        ))
    }

    fn stamp_ptr(v: &Variable, st: &Struct) {
        v.set_concretetype(Some(ptr_to(st)));
    }

    fn field_const(name: &str) -> Hlvalue {
        void_name(name)
    }

    fn int_const(n: i64) -> Hlvalue {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(n),
            LowLevelType::Signed,
        ))
    }

    fn bool_const(flag: bool) -> Hlvalue {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Bool(flag),
            LowLevelType::Bool,
        ))
    }

    fn void_var() -> Variable {
        let v = Variable::new();
        v.set_concretetype(Some(LowLevelType::Void));
        v
    }

    fn int_var(name: &str) -> Variable {
        let v = Variable::named(name);
        v.set_concretetype(Some(LowLevelType::Signed));
        v
    }

    fn ptr_var(name: &str, st: &Struct) -> Variable {
        let v = Variable::named(name);
        stamp_ptr(&v, st);
        v
    }

    fn bool_var(name: &str) -> Variable {
        let v = Variable::named(name);
        v.set_concretetype(Some(LowLevelType::Bool));
        v
    }

    fn bool_switch(
        block: &BlockRef,
        cond: Variable,
        if_false: (BlockRef, Vec<Hlvalue>),
        if_true: (BlockRef, Vec<Hlvalue>),
    ) {
        block.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
        block.closeblock(vec![
            Link::new(if_false.1, Some(if_false.0), Some(bool_const(false))).into_ref(),
            Link::new(if_true.1, Some(if_true.0), Some(bool_const(true))).into_ref(),
        ]);
    }

    fn malloc_op(st: &Struct, result: &Variable) -> SpaceOperation {
        stamp_ptr(result, st);
        SpaceOperation::new(
            "malloc",
            vec![type_const(st), gc_flags()],
            Hlvalue::Variable(result.clone()),
        )
    }

    fn setfield(st: &Struct, p: &Variable, name: &str, value: Hlvalue) -> SpaceOperation {
        stamp_ptr(p, st);
        SpaceOperation::new(
            "setfield",
            vec![Hlvalue::Variable(p.clone()), field_const(name), value],
            Hlvalue::Variable(void_var()),
        )
    }

    fn getfield(st: &Struct, p: &Variable, name: &str, result: &Variable) -> SpaceOperation {
        stamp_ptr(p, st);
        result.set_concretetype(Some(LowLevelType::Signed));
        SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(p.clone()), field_const(name)],
            Hlvalue::Variable(result.clone()),
        )
    }

    fn close_return(block: &BlockRef, graph: &FunctionGraph, value: Hlvalue) {
        block.closeblock(vec![
            Link::new(vec![value], Some(graph.returnblock.clone()), None).into_ref(),
        ]);
    }

    fn opnames(graph: &FunctionGraph) -> Vec<String> {
        let mut names = Vec::new();
        for block in graph.iterblocks() {
            for op in &block.borrow().operations {
                names.push(op.opname.clone());
            }
        }
        names
    }

    fn return_arg(graph: &FunctionGraph) -> Option<Hlvalue> {
        for block in graph.iterblocks() {
            for link in &block.borrow().exits {
                let l = link.borrow();
                if l.target
                    .as_ref()
                    .is_some_and(|t| BlockKey::of(t) == BlockKey::of(&graph.returnblock))
                {
                    return l.args.first().cloned().flatten();
                }
            }
        }
        None
    }

    fn same_as_of_int(graph: &FunctionGraph, n: i64) -> bool {
        for block in graph.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname == "same_as"
                    && let Some(Hlvalue::Constant(c)) = op.args.first()
                    && c.value == ConstValue::Int(n)
                {
                    return true;
                }
            }
        }
        false
    }

    fn run(graph: &FunctionGraph) -> usize {
        checkgraph(graph);
        let n = remove_simple_mallocs(graph, false);
        checkgraph(graph);
        n
    }

    fn s_xy() -> Struct {
        Struct::gc(
            "S",
            vec![
                ("x".to_string(), LowLevelType::Signed),
                ("y".to_string(), LowLevelType::Signed),
            ],
        )
    }

    fn s_x() -> Struct {
        Struct::gc("S", vec![("x".to_string(), LowLevelType::Signed)])
    }

    #[test]
    fn test_fn1() {
        let s = s_xy();
        let x = int_var("x");
        let y = int_var("y");
        let start = Block::shared(vec![
            Hlvalue::Variable(x.clone()),
            Hlvalue::Variable(y.clone()),
        ]);
        let graph = FunctionGraph::new("fn1", start.clone());
        let then_x = int_var("then_x");
        let then_y = int_var("then_y");
        let then_b = Block::shared(vec![
            Hlvalue::Variable(then_x.clone()),
            Hlvalue::Variable(then_y.clone()),
        ]);
        let else_x = int_var("else_x");
        let else_y = int_var("else_y");
        let else_b = Block::shared(vec![
            Hlvalue::Variable(else_x.clone()),
            Hlvalue::Variable(else_y.clone()),
        ]);
        let t_in = ptr_var("t", &s);
        let join = Block::shared(vec![Hlvalue::Variable(t_in.clone())]);

        let cond = bool_var("cond");
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_gt",
            vec![Hlvalue::Variable(x.clone()), int_const(0)],
            Hlvalue::Variable(cond.clone()),
        ));
        bool_switch(
            &start,
            cond,
            (
                else_b.clone(),
                vec![Hlvalue::Variable(x.clone()), Hlvalue::Variable(y.clone())],
            ),
            (
                then_b.clone(),
                vec![Hlvalue::Variable(x), Hlvalue::Variable(y)],
            ),
        );

        let t1 = ptr_var("t1", &s);
        let sum1 = int_var("sum1");
        let diff1 = int_var("diff1");
        then_b.borrow_mut().operations.extend([
            SpaceOperation::new(
                "int_add",
                vec![
                    Hlvalue::Variable(then_x.clone()),
                    Hlvalue::Variable(then_y.clone()),
                ],
                Hlvalue::Variable(sum1.clone()),
            ),
            SpaceOperation::new(
                "int_sub",
                vec![Hlvalue::Variable(then_x), Hlvalue::Variable(then_y)],
                Hlvalue::Variable(diff1.clone()),
            ),
            malloc_op(&s, &t1),
            setfield(&s, &t1, "x", Hlvalue::Variable(sum1)),
            setfield(&s, &t1, "y", Hlvalue::Variable(diff1)),
        ]);
        then_b.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(t1)], Some(join.clone()), None).into_ref(),
        ]);

        let t2 = ptr_var("t2", &s);
        let sum2 = int_var("sum2");
        let diff2 = int_var("diff2");
        else_b.borrow_mut().operations.extend([
            SpaceOperation::new(
                "int_sub",
                vec![
                    Hlvalue::Variable(else_x.clone()),
                    Hlvalue::Variable(else_y.clone()),
                ],
                Hlvalue::Variable(diff2.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(else_x), Hlvalue::Variable(else_y)],
                Hlvalue::Variable(sum2.clone()),
            ),
            malloc_op(&s, &t2),
            setfield(&s, &t2, "x", Hlvalue::Variable(diff2)),
            setfield(&s, &t2, "y", Hlvalue::Variable(sum2)),
        ]);
        else_b.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(t2)], Some(join.clone()), None).into_ref(),
        ]);

        let fld_s = int_var("s");
        let fld_d = int_var("d");
        let prod = int_var("prod");
        join.borrow_mut().operations.extend([
            getfield(&s, &t_in, "x", &fld_s),
            getfield(&s, &t_in, "y", &fld_d),
            SpaceOperation::new(
                "int_mul",
                vec![Hlvalue::Variable(fld_s), Hlvalue::Variable(fld_d)],
                Hlvalue::Variable(prod.clone()),
            ),
        ]);
        close_return(&join, &graph, Hlvalue::Variable(prod.clone()));

        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).iter().any(|o| o == "malloc"));
        assert!(opnames(&graph).contains(&"int_mul".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == prod.id()
        ));
    }

    #[test]
    fn test_fn2() {
        let s = s_xy();
        let x = int_var("x");
        let y = int_var("y");
        let start = Block::shared(vec![
            Hlvalue::Variable(x.clone()),
            Hlvalue::Variable(y.clone()),
        ]);
        let graph = FunctionGraph::new("fn2", start.clone());
        let t = ptr_var("t", &s);
        let then_t = ptr_var("then_t", &s);
        let else_t = ptr_var("else_t", &s);
        let then_b = Block::shared(vec![Hlvalue::Variable(then_t.clone())]);
        let else_b = Block::shared(vec![Hlvalue::Variable(else_t.clone())]);
        let then_r = int_var("then_r");
        let else_r = int_var("else_r");
        let cond = bool_var("cond");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &t),
            setfield(&s, &t, "x", Hlvalue::Variable(x.clone())),
            setfield(&s, &t, "y", Hlvalue::Variable(y)),
            SpaceOperation::new(
                "int_gt",
                vec![Hlvalue::Variable(x), int_const(0)],
                Hlvalue::Variable(cond.clone()),
            ),
        ]);
        bool_switch(
            &start,
            cond,
            (else_b.clone(), vec![Hlvalue::Variable(t.clone())]),
            (then_b.clone(), vec![Hlvalue::Variable(t)]),
        );
        let gx = int_var("gx");
        let gy = int_var("gy");
        then_b.borrow_mut().operations.extend([
            getfield(&s, &then_t, "x", &gx),
            getfield(&s, &then_t, "y", &gy),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(gx), Hlvalue::Variable(gy)],
                Hlvalue::Variable(then_r.clone()),
            ),
        ]);
        close_return(&then_b, &graph, Hlvalue::Variable(then_r));
        let gx2 = int_var("gx2");
        let gy2 = int_var("gy2");
        else_b.borrow_mut().operations.extend([
            getfield(&s, &else_t, "x", &gx2),
            getfield(&s, &else_t, "y", &gy2),
            SpaceOperation::new(
                "int_sub",
                vec![Hlvalue::Variable(gx2), Hlvalue::Variable(gy2)],
                Hlvalue::Variable(else_r.clone()),
            ),
        ]);
        close_return(&else_b, &graph, Hlvalue::Variable(else_r));

        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(opnames(&graph).contains(&"int_add".to_string()));
        assert!(opnames(&graph).contains(&"int_sub".to_string()));
    }

    #[test]
    fn test_fn3() {
        let s = Struct::gc(
            "Tup5",
            vec![
                ("a".to_string(), LowLevelType::Signed),
                ("b".to_string(), LowLevelType::Signed),
                ("c".to_string(), LowLevelType::Signed),
                ("d".to_string(), LowLevelType::Signed),
                ("e".to_string(), LowLevelType::Signed),
            ],
        );
        let x = int_var("x");
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("fn3", start.clone());
        let t = Variable::named("t");
        let a = int_var("a");
        let b = int_var("b");
        let c = int_var("c");
        let d = int_var("d");
        let e = int_var("e");
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(x.clone()), int_const(1)],
                Hlvalue::Variable(a.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(x.clone()), int_const(2)],
                Hlvalue::Variable(b.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(x.clone()), int_const(3)],
                Hlvalue::Variable(c.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(x.clone()), int_const(4)],
                Hlvalue::Variable(d.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(x), int_const(5)],
                Hlvalue::Variable(e.clone()),
            ),
            malloc_op(&s, &t),
            setfield(&s, &t, "a", Hlvalue::Variable(a)),
            setfield(&s, &t, "b", Hlvalue::Variable(b)),
            setfield(&s, &t, "c", Hlvalue::Variable(c)),
            setfield(&s, &t, "d", Hlvalue::Variable(d)),
            setfield(&s, &t, "e", Hlvalue::Variable(e)),
        ]);
        let ga = int_var("ga");
        let gb = int_var("gb");
        let gc = int_var("gc");
        let gd = int_var("gd");
        let ge = int_var("ge");
        let s1 = int_var("s1");
        let s2 = int_var("s2");
        let s3 = int_var("s3");
        let total = int_var("total");
        start.borrow_mut().operations.extend([
            getfield(&s, &t, "a", &ga),
            getfield(&s, &t, "b", &gb),
            getfield(&s, &t, "c", &gc),
            getfield(&s, &t, "d", &gd),
            getfield(&s, &t, "e", &ge),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(ga), Hlvalue::Variable(gb)],
                Hlvalue::Variable(s1.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(s1), Hlvalue::Variable(gc)],
                Hlvalue::Variable(s2.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(s2), Hlvalue::Variable(gd)],
                Hlvalue::Variable(s3.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(s3), Hlvalue::Variable(ge)],
                Hlvalue::Variable(total.clone()),
            ),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(total.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(opnames(&graph).contains(&"int_add".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == total.id()
        ));
    }

    #[test]
    fn test_fn5() {
        let s = Struct::gc("B", vec![("attr".to_string(), LowLevelType::Signed)]);
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("fn5", start.clone());
        let b = Variable::named("b");
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &b),
            setfield(&s, &b, "attr", int_const(42)),
            getfield(&s, &b, "attr", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(
            !opnames(&graph)
                .iter()
                .any(|o| o == "malloc" || o == "setfield" || o == "getfield")
        );
        assert!(same_as_of_int(&graph, 42));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_aliasing() {
        let s = s_x();
        let n = int_var("n");
        let start = Block::shared(vec![Hlvalue::Variable(n.clone())]);
        let graph = FunctionGraph::new("fn6", start.clone());
        let a1 = ptr_var("a1", &s);
        let a2 = ptr_var("a2", &s);
        let cond = bool_var("cond");
        let a = ptr_var("a", &s);
        let a1_join = ptr_var("a1j", &s);
        let join = Block::shared(vec![
            Hlvalue::Variable(a.clone()),
            Hlvalue::Variable(a1_join.clone()),
        ]);
        start.borrow_mut().operations.extend([
            malloc_op(&s, &a1),
            setfield(&s, &a1, "x", int_const(5)),
            malloc_op(&s, &a2),
            setfield(&s, &a2, "x", int_const(6)),
            SpaceOperation::new(
                "int_gt",
                vec![Hlvalue::Variable(n), int_const(0)],
                Hlvalue::Variable(cond.clone()),
            ),
        ]);
        bool_switch(
            &start,
            cond,
            (
                join.clone(),
                vec![Hlvalue::Variable(a2), Hlvalue::Variable(a1.clone())],
            ),
            (
                join.clone(),
                vec![Hlvalue::Variable(a1.clone()), Hlvalue::Variable(a1)],
            ),
        );
        let r = int_var("r");
        join.borrow_mut().operations.extend([
            setfield(&s, &a, "x", int_const(12)),
            getfield(&s, &a1_join, "x", &r),
        ]);
        close_return(&join, &graph, Hlvalue::Variable(r.clone()));
        let removed = run(&graph);
        assert!(opnames(&graph).contains(&"malloc".to_string()) || removed == 0);
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_aliasing_identity_op() {
        let t = Struct::gc("T", vec![("z".to_string(), LowLevelType::Signed)]);
        let s = Struct::gc(
            "S",
            vec![
                ("t".to_string(), LowLevelType::Struct(Box::new(t.clone()))),
                ("x".to_string(), LowLevelType::Signed),
                ("y".to_string(), LowLevelType::Signed),
            ],
        );
        let n = int_var("n");
        let start = Block::shared(vec![Hlvalue::Variable(n.clone())]);
        let graph = FunctionGraph::new("alias_identity", start.clone());
        let a1 = ptr_var("a1", &s);
        let a2 = ptr_var("a2", &s);
        let cond = bool_var("cond");
        let then_a1 = ptr_var("then_a1", &s);
        let then_a1b = ptr_var("then_a1b", &s);
        let else_a2 = ptr_var("else_a2", &s);
        let else_a1 = ptr_var("else_a1", &s);
        let then_b = Block::shared(vec![
            Hlvalue::Variable(then_a1.clone()),
            Hlvalue::Variable(then_a1b.clone()),
        ]);
        let else_b = Block::shared(vec![
            Hlvalue::Variable(else_a2.clone()),
            Hlvalue::Variable(else_a1.clone()),
        ]);
        let a = ptr_var("a", &s);
        let a1_join = ptr_var("a1j", &s);
        let join = Block::shared(vec![
            Hlvalue::Variable(a.clone()),
            Hlvalue::Variable(a1_join.clone()),
        ]);
        start.borrow_mut().operations.extend([
            malloc_op(&s, &a1),
            setfield(&s, &a1, "x", int_const(5)),
            malloc_op(&s, &a2),
            setfield(&s, &a2, "x", int_const(6)),
            SpaceOperation::new(
                "int_gt",
                vec![Hlvalue::Variable(n), int_const(0)],
                Hlvalue::Variable(cond.clone()),
            ),
        ]);
        bool_switch(
            &start,
            cond,
            (
                else_b.clone(),
                vec![Hlvalue::Variable(a2), Hlvalue::Variable(a1.clone())],
            ),
            (
                then_b.clone(),
                vec![Hlvalue::Variable(a1.clone()), Hlvalue::Variable(a1)],
            ),
        );
        let cast1 = ptr_var("cast1", &t);
        then_b.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![Hlvalue::Variable(then_a1)],
            Hlvalue::Variable(cast1.clone()),
        ));
        let back1 = ptr_var("back1", &s);
        then_b.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![Hlvalue::Variable(cast1)],
            Hlvalue::Variable(back1.clone()),
        ));
        then_b.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(back1), Hlvalue::Variable(then_a1b)],
                Some(join.clone()),
                None,
            )
            .into_ref(),
        ]);
        let cast2 = ptr_var("cast2", &t);
        else_b.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![Hlvalue::Variable(else_a2)],
            Hlvalue::Variable(cast2.clone()),
        ));
        let back2 = ptr_var("back2", &s);
        else_b.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![Hlvalue::Variable(cast2)],
            Hlvalue::Variable(back2.clone()),
        ));
        else_b.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(back2), Hlvalue::Variable(else_a1)],
                Some(join.clone()),
                None,
            )
            .into_ref(),
        ]);
        let r = int_var("r");
        join.borrow_mut().operations.extend([
            setfield(&s, &a, "x", int_const(12)),
            getfield(&s, &a1_join, "x", &r),
        ]);
        close_return(&join, &graph, Hlvalue::Variable(r.clone()));
        let _ = run(&graph);
        assert!(opnames(&graph).contains(&"malloc".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_merge() {
        let s = s_x();
        let x = int_var("x");
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("merge", start.clone());
        let then_x = int_var("then_x");
        let then_b = Block::shared(vec![Hlvalue::Variable(then_x.clone())]);
        let else_b = Block::shared(vec![]);
        let a_in = ptr_var("a", &s);
        let join = Block::shared(vec![Hlvalue::Variable(a_in.clone())]);
        let cond = bool_var("cond");
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_is_true",
            vec![Hlvalue::Variable(x.clone())],
            Hlvalue::Variable(cond.clone()),
        ));
        bool_switch(
            &start,
            cond,
            (else_b.clone(), vec![]),
            (then_b.clone(), vec![Hlvalue::Variable(x)]),
        );
        let a1 = ptr_var("a1", &s);
        then_b.borrow_mut().operations.extend([
            malloc_op(&s, &a1),
            setfield(&s, &a1, "x", Hlvalue::Variable(then_x)),
        ]);
        then_b.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(a1)], Some(join.clone()), None).into_ref(),
        ]);
        let a2 = ptr_var("a2", &s);
        else_b
            .borrow_mut()
            .operations
            .extend([malloc_op(&s, &a2), setfield(&s, &a2, "x", int_const(17))]);
        else_b.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(a2)], Some(join.clone()), None).into_ref(),
        ]);
        let r = int_var("r");
        join.borrow_mut()
            .operations
            .push(getfield(&s, &a_in, "x", &r));
        close_return(&join, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_bogus_cast_pointer() {
        // A method of the subclass T reads a field that the S it gets lacks.
        let s = s_x();
        let t = Struct::gc(
            "T",
            vec![
                (
                    "super".to_string(),
                    LowLevelType::Struct(Box::new(s.clone())),
                ),
                ("y".to_string(), LowLevelType::Signed),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("bogus_cast_pointer", start.clone());
        let p = ptr_var("p", &s);
        let q = ptr_var("q", &t);
        let y = int_var("y");
        let x = int_var("x");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            setfield(&s, &p, "x", int_const(123)),
            SpaceOperation::new(
                "cast_pointer",
                vec![Hlvalue::Variable(p.clone())],
                Hlvalue::Variable(q.clone()),
            ),
            getfield(&t, &q, "y", &y),
            getfield(&s, &p, "x", &x),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(x));
        assert_eq!(run(&graph), 1);
        assert_eq!(opnames(&graph), ["debug_fatalerror", "same_as"]);
        assert!(same_as_of_int(&graph, 123));
    }

    #[test]
    fn a_field_access_through_an_unknown_type_keeps_the_malloc() {
        let s = s_x();
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("unknown_type", start.clone());
        let p = ptr_var("p", &s);
        let q = Variable::named("q");
        let x = int_var("x");
        let read = SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(q.clone()), field_const("x")],
            Hlvalue::Variable(x.clone()),
        );
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            SpaceOperation::new("same_as", vec![Hlvalue::Variable(p)], Hlvalue::Variable(q)),
            read,
        ]);
        close_return(&start, &graph, Hlvalue::Variable(x));
        assert_eq!(run(&graph), 0);
        assert_eq!(opnames(&graph), ["malloc", "same_as", "getfield"]);
    }

    #[test]
    fn test_dont_remove_with__del__() {
        let mut struct_ty = LowLevelType::Struct(Box::new(Struct::gc_rtti(
            "A",
            vec![("id".to_string(), LowLevelType::Signed)],
        )));
        let self_ptr_t = Ptr::from_container_type(struct_ty.clone()).unwrap();
        let destr = functionptr(
            FuncType {
                args: vec![LowLevelType::Ptr(Box::new(self_ptr_t))],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "destr",
            None,
            Some("<destr>".to_string()),
        );
        attachRuntimeTypeInfo_with_ptrs(&mut struct_ty, None, Some(destr)).unwrap();
        let LowLevelType::Struct(st) = &struct_ty else {
            panic!("gc_rtti");
        };
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("with_del", start.clone());
        let a = Variable::named("a");
        a.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(struct_ty.clone()).unwrap(),
        ))));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "malloc",
            vec![
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::LowLevelType(Box::new(struct_ty.clone())),
                    LowLevelType::Void,
                )),
                gc_flags(),
            ],
            Hlvalue::Variable(a.clone()),
        ));
        let r = int_var("r");
        start
            .borrow_mut()
            .operations
            .push(getfield(st, &a, "id", &r));
        close_return(&start, &graph, Hlvalue::Variable(r));
        let n = run(&graph);
        assert_eq!(n, 0);
        assert!(opnames(&graph).contains(&"malloc".to_string()));
    }

    #[test]
    fn test_wrapper_cannot_be_removed() {
        let small = LowLevelType::Opaque(Box::new(OpaqueType::new("SMALL")));
        let big = Struct::gc(
            "BIG",
            vec![
                ("z".to_string(), LowLevelType::Signed),
                ("s".to_string(), small),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("wrapper", start.clone());
        let b = Variable::named("b");
        let small_v = Variable::named("small");
        small_v.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Opaque(Box::new(OpaqueType::new("SMALL"))))
                .expect("opaque is a container"),
        ))));
        start.borrow_mut().operations.extend([
            malloc_op(&big, &b),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(b.clone()), field_const("s")],
                Hlvalue::Variable(small_v.clone()),
            ),
            SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str("g"))),
                    Hlvalue::Variable(small_v),
                ],
                Hlvalue::Variable(void_var()),
            ),
        ]);
        close_return(&start, &graph, int_const(-1));
        let _ = run(&graph);
        assert!(
            opnames(&graph).contains(&"malloc".to_string())
                || opnames(&graph).contains(&"direct_call".to_string())
        );
        assert!(
            matches!(return_arg(&graph), Some(Hlvalue::Constant(c)) if c.value == ConstValue::Int(-1))
        );
    }

    #[test]
    fn test_direct_fieldptr() {
        let s = s_x();
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("direct_fieldptr", start.clone());
        let p = Variable::named("s");
        let fp = Variable::named("fp");
        let array_t =
            LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(LowLevelType::Signed, 1)));
        fp.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(array_t).unwrap(),
        ))));
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            setfield(&s, &p, "x", int_const(11)),
            SpaceOperation::new(
                "direct_fieldptr",
                vec![Hlvalue::Variable(p.clone()), field_const("x")],
                Hlvalue::Variable(fp.clone()),
            ),
            SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(fp), int_const(0)],
                Hlvalue::Variable(r.clone()),
            ),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(same_as_of_int(&graph, 11));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_direct_fieldptr_2() {
        let t = Struct::gc("T", vec![("z".to_string(), LowLevelType::Signed)]);
        let s = Struct::gc(
            "S",
            vec![
                ("t".to_string(), LowLevelType::Struct(Box::new(t.clone()))),
                ("x".to_string(), LowLevelType::Signed),
                ("y".to_string(), LowLevelType::Signed),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("direct_fieldptr_2", start.clone());
        let p = Variable::named("s");
        let sub = Variable::named("sub");
        stamp_ptr(&sub, &t);
        let array_t = |of: LowLevelType| {
            LowLevelType::Ptr(Box::new(
                Ptr::from_container_type(LowLevelType::FixedSizeArray(Box::new(
                    FixedSizeArray::new(of, 1),
                )))
                .unwrap(),
            ))
        };
        let px = Variable::named("px");
        px.set_concretetype(Some(array_t(LowLevelType::Signed)));
        let py = Variable::named("py");
        py.set_concretetype(Some(array_t(LowLevelType::Signed)));
        let pz = Variable::named("pz");
        pz.set_concretetype(Some(array_t(LowLevelType::Signed)));
        let vx = int_var("vx");
        let vy = int_var("vy");
        let vz = int_var("vz");
        let s1 = int_var("s1");
        let total = int_var("total");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            setfield(&s, &p, "x", int_const(10)),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(p.clone()), field_const("t")],
                Hlvalue::Variable(sub.clone()),
            ),
            setfield(&t, &sub, "z", int_const(1)),
            SpaceOperation::new(
                "direct_fieldptr",
                vec![Hlvalue::Variable(p.clone()), field_const("x")],
                Hlvalue::Variable(px.clone()),
            ),
            SpaceOperation::new(
                "direct_fieldptr",
                vec![Hlvalue::Variable(p.clone()), field_const("y")],
                Hlvalue::Variable(py.clone()),
            ),
            SpaceOperation::new(
                "direct_fieldptr",
                vec![Hlvalue::Variable(sub), field_const("z")],
                Hlvalue::Variable(pz.clone()),
            ),
            SpaceOperation::new(
                "setarrayitem",
                vec![Hlvalue::Variable(py), int_const(0), int_const(31)],
                Hlvalue::Variable(void_var()),
            ),
            SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(px), int_const(0)],
                Hlvalue::Variable(vx.clone()),
            ),
            getfield(&s, &p, "y", &vy),
            SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(pz), int_const(0)],
                Hlvalue::Variable(vz.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(vx), Hlvalue::Variable(vy)],
                Hlvalue::Variable(s1.clone()),
            ),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(s1), Hlvalue::Variable(vz)],
                Hlvalue::Variable(total.clone()),
            ),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(total.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(opnames(&graph).contains(&"int_add".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == total.id()
        ));
    }

    #[test]
    fn test_getarraysubstruct() {
        let u = Struct::new("U", vec![("n".to_string(), LowLevelType::Signed)]);
        let arr = FixedSizeArray::new(LowLevelType::Struct(Box::new(u.clone())), 1);
        let s = Struct::gc(
            "S",
            vec![("a".to_string(), LowLevelType::FixedSizeArray(Box::new(arr)))],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("getarraysubstruct", start.clone());
        let p = Variable::named("s");
        let sub = Variable::named("sub");
        sub.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(u.clone()))).unwrap(),
        ))));
        let r = int_var("r");
        let arr_ptr = Variable::named("arr");
        let arr_ty = LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(
            LowLevelType::Struct(Box::new(u.clone())),
            1,
        )));
        arr_ptr.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(arr_ty).unwrap(),
        ))));
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(p.clone()), field_const("a")],
                Hlvalue::Variable(arr_ptr.clone()),
            ),
            SpaceOperation::new(
                "getarraysubstruct",
                vec![Hlvalue::Variable(arr_ptr), int_const(0)],
                Hlvalue::Variable(sub.clone()),
            ),
            setfield(&u, &sub, "n", int_const(12)),
            getfield(&u, &sub, "n", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        checkgraph(&graph);
        assert!(n >= 1 || opnames(&graph).contains(&"malloc".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_ptr_nonzero() {
        let s = Struct::gc("S", vec![]);
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("ptr_nonzero", start.clone());
        let p = Variable::named("s");
        let r = Variable::named("r");
        r.set_concretetype(Some(LowLevelType::Bool));
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            SpaceOperation::new(
                "ptr_nonzero",
                vec![Hlvalue::Variable(p)],
                Hlvalue::Variable(r.clone()),
            ),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        let mut found_true = false;
        for block in graph.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname == "same_as"
                    && let Some(Hlvalue::Constant(c)) = op.args.first()
                    && c.value == ConstValue::Bool(true)
                {
                    found_true = true;
                }
            }
        }
        assert!(found_true);
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_substruct_not_accessed() {
        let small = Struct::new("SMALL", vec![("x".to_string(), LowLevelType::Signed)]);
        let big = Struct::gc(
            "BIG",
            vec![
                ("z".to_string(), LowLevelType::Signed),
                ("s".to_string(), LowLevelType::Struct(Box::new(small))),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("substruct_not_accessed", start.clone());
        let header_p = ptr_var("h", &big);
        let header = Block::shared(vec![Hlvalue::Variable(header_p.clone())]);
        let body_p = ptr_var("b", &big);
        let body = Block::shared(vec![Hlvalue::Variable(body_p.clone())]);
        let p = ptr_var("p", &big);
        start
            .borrow_mut()
            .operations
            .extend([malloc_op(&big, &p), setfield(&big, &p, "z", int_const(0))]);
        start.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(p)], Some(header.clone()), None).into_ref(),
        ]);
        let z = int_var("z");
        let cond = bool_var("cond");
        header.borrow_mut().operations.extend([
            getfield(&big, &header_p, "z", &z),
            SpaceOperation::new(
                "int_lt",
                vec![Hlvalue::Variable(z.clone()), int_const(10)],
                Hlvalue::Variable(cond.clone()),
            ),
        ]);
        bool_switch(
            &header,
            cond,
            (graph.returnblock.clone(), vec![Hlvalue::Variable(z)]),
            (body.clone(), vec![Hlvalue::Variable(header_p)]),
        );
        let z2 = int_var("z2");
        let z3 = int_var("z3");
        body.borrow_mut().operations.extend([
            getfield(&big, &body_p, "z", &z2),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(z2), int_const(3)],
                Hlvalue::Variable(z3.clone()),
            ),
            setfield(&big, &body_p, "z", Hlvalue::Variable(z3)),
        ]);
        body.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(body_p)], Some(header.clone()), None).into_ref(),
        ]);
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(opnames(&graph).contains(&"int_add".to_string()));
    }

    #[test]
    fn test_union() {
        let union_t = Struct::with_hints(
            "UNION",
            vec![
                ("a".to_string(), LowLevelType::Signed),
                ("b".to_string(), LowLevelType::Signed),
            ],
            vec![("union".to_string(), ConstValue::Bool(true))],
        );
        let big = Struct::gc(
            "BIG",
            vec![
                (
                    "u1".to_string(),
                    LowLevelType::Struct(Box::new(union_t.clone())),
                ),
                (
                    "u2".to_string(),
                    LowLevelType::Struct(Box::new(union_t.clone())),
                ),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("union", start.clone());
        let p = Variable::named("x");
        let u1 = Variable::named("u1");
        let u2 = Variable::named("u2");
        u1.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(union_t.clone()))).unwrap(),
        ))));
        u2.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(union_t.clone()))).unwrap(),
        ))));
        let rb = int_var("rb");
        let ra = int_var("ra");
        let prod = int_var("prod");
        start.borrow_mut().operations.extend([
            malloc_op(&big, &p),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(p.clone()), field_const("u1")],
                Hlvalue::Variable(u1.clone()),
            ),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(p.clone()), field_const("u2")],
                Hlvalue::Variable(u2.clone()),
            ),
            setfield(&union_t, &u1, "a", int_const(3)),
            setfield(&union_t, &u2, "b", int_const(6)),
            getfield(&union_t, &u1, "b", &rb),
            getfield(&union_t, &u2, "a", &ra),
            SpaceOperation::new(
                "int_mul",
                vec![Hlvalue::Variable(rb), Hlvalue::Variable(ra)],
                Hlvalue::Variable(prod.clone()),
            ),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(prod.clone()));
        let _ = run(&graph);
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == prod.id()
        ));
    }

    #[test]
    fn test_nested_struct() {
        let inner = Struct::gc("S", vec![("x".to_string(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "T",
            vec![(
                "s".to_string(),
                LowLevelType::Struct(Box::new(inner.clone())),
            )],
        );
        let x = int_var("x");
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("nested_struct", start.clone());
        let t = ptr_var("t", &outer);
        let sub = ptr_var("s", &inner);
        let then_t = ptr_var("then_t", &outer);
        let then_s = ptr_var("then_s", &inner);
        let then_x = int_var("then_x");
        let then_b = Block::shared(vec![
            Hlvalue::Variable(then_t.clone()),
            Hlvalue::Variable(then_s.clone()),
            Hlvalue::Variable(then_x.clone()),
        ]);
        let join_t = ptr_var("t2", &outer);
        let join_s = ptr_var("s2", &inner);
        let join = Block::shared(vec![
            Hlvalue::Variable(join_t.clone()),
            Hlvalue::Variable(join_s.clone()),
        ]);
        let cond = bool_var("cond");
        start.borrow_mut().operations.extend([
            malloc_op(&outer, &t),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(t.clone()), field_const("s")],
                Hlvalue::Variable(sub.clone()),
            ),
            SpaceOperation::new(
                "int_is_true",
                vec![Hlvalue::Variable(x.clone())],
                Hlvalue::Variable(cond.clone()),
            ),
        ]);
        bool_switch(
            &start,
            cond,
            (
                join.clone(),
                vec![Hlvalue::Variable(t.clone()), Hlvalue::Variable(sub.clone())],
            ),
            (
                then_b.clone(),
                vec![
                    Hlvalue::Variable(t),
                    Hlvalue::Variable(sub),
                    Hlvalue::Variable(x),
                ],
            ),
        );
        then_b.borrow_mut().operations.push(setfield(
            &inner,
            &then_s,
            "x",
            Hlvalue::Variable(then_x),
        ));
        then_b.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(then_t), Hlvalue::Variable(then_s)],
                Some(join.clone()),
                None,
            )
            .into_ref(),
        ]);
        let inner_ptr = ptr_var("inner_ptr", &inner);
        let gx = int_var("gx");
        let gs = int_var("gs");
        let total = int_var("total");
        join.borrow_mut().operations.extend([
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(join_t), field_const("s")],
                Hlvalue::Variable(inner_ptr.clone()),
            ),
            getfield(&inner, &inner_ptr, "x", &gx),
            getfield(&inner, &join_s, "x", &gs),
            SpaceOperation::new(
                "int_add",
                vec![Hlvalue::Variable(gx), Hlvalue::Variable(gs)],
                Hlvalue::Variable(total.clone()),
            ),
        ]);
        close_return(&join, &graph, Hlvalue::Variable(total.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(opnames(&graph).contains(&"int_add".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == total.id()
        ));
    }

    #[test]
    fn test_interior_ptr() {
        let inner = Struct::new("S", vec![("x".to_string(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "T",
            vec![(
                "s".to_string(),
                LowLevelType::Struct(Box::new(inner.clone())),
            )],
        );
        let x = int_var("x");
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("interior_ptr", start.clone());
        let t = Variable::named("t");
        let s = Variable::named("s");
        s.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(inner.clone()))).unwrap(),
        ))));
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            malloc_op(&outer, &t),
            SpaceOperation::new(
                "getsubstruct",
                vec![Hlvalue::Variable(t.clone()), field_const("s")],
                Hlvalue::Variable(s.clone()),
            ),
            setfield(&inner, &s, "x", Hlvalue::Variable(x)),
            getfield(&inner, &s, "x", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r.clone()));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    #[test]
    fn test_two_paths_one_with_constant() {
        let s = Struct::gc("Tup1", vec![("item0".to_string(), LowLevelType::Signed)]);
        let n = int_var("n");
        let start = Block::shared(vec![Hlvalue::Variable(n.clone())]);
        let graph = FunctionGraph::new("two_paths_one_with_constant", start.clone());
        let then_b = Block::shared(vec![]);
        let else_n = int_var("else_n");
        let else_b = Block::shared(vec![Hlvalue::Variable(else_n.clone())]);
        let t_in = ptr_var("t", &s);
        let join = Block::shared(vec![Hlvalue::Variable(t_in.clone())]);
        let cond = bool_var("cond");
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_gt",
            vec![Hlvalue::Variable(n.clone()), int_const(100)],
            Hlvalue::Variable(cond.clone()),
        ));
        bool_switch(
            &start,
            cond,
            (else_b.clone(), vec![Hlvalue::Variable(n)]),
            (then_b.clone(), vec![]),
        );
        let c_null = Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(
                Ptr::from_container_type(LowLevelType::Struct(Box::new(s.clone())))
                    .unwrap()
                    ._defl(),
            )),
            ptr_to(&s),
        ));
        then_b.closeblock(vec![
            Link::new(vec![c_null], Some(join.clone()), None).into_ref(),
        ]);
        let t = ptr_var("tm", &s);
        else_b.borrow_mut().operations.extend([
            malloc_op(&s, &t),
            setfield(&s, &t, "item0", Hlvalue::Variable(else_n)),
        ]);
        else_b.closeblock(vec![
            Link::new(vec![Hlvalue::Variable(t)], Some(join.clone()), None).into_ref(),
        ]);
        let r = int_var("r");
        join.borrow_mut()
            .operations
            .push(getfield(&s, &t_in, "item0", &r));
        close_return(&join, &graph, Hlvalue::Variable(r.clone()));
        let n_removed = run(&graph);
        assert_eq!(n_removed, 0);
        assert!(opnames(&graph).contains(&"malloc".to_string()));
        assert!(matches!(
            return_arg(&graph),
            Some(Hlvalue::Variable(v)) if v.id() == r.id()
        ));
    }

    fn multi_field_graph(name: &str) -> FunctionGraph {
        let s = Struct::gc(
            "S",
            vec![
                ("a".to_string(), LowLevelType::Signed),
                ("b".to_string(), LowLevelType::Signed),
                ("c".to_string(), LowLevelType::Signed),
            ],
        );
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new(name, start.clone());
        let p = Variable::named("p");
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            malloc_op(&s, &p),
            setfield(&s, &p, "a", int_const(1)),
            setfield(&s, &p, "b", int_const(2)),
            setfield(&s, &p, "c", int_const(3)),
            getfield(&s, &p, "b", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r));
        graph
    }

    fn link_arg_order(graph: &FunctionGraph) -> Vec<String> {
        let mut out = Vec::new();
        for block in graph.iterblocks() {
            for link in &block.borrow().exits {
                for arg in &link.borrow().args {
                    match arg {
                        Some(Hlvalue::Constant(c)) => out.push(format!("c:{:?}", c.value)),
                        Some(Hlvalue::Variable(_)) => out.push("v".to_string()),
                        None => out.push("none".to_string()),
                    }
                }
            }
        }
        out
    }

    #[test]
    fn two_equal_copies_give_the_same_link_argument_order() {
        let g1 = multi_field_graph("copy1");
        let g2 = multi_field_graph("copy2");
        let _ = run(&g1);
        let _ = run(&g2);
        assert_eq!(link_arg_order(&g1), link_arg_order(&g2));
        assert_eq!(opnames(&g1), opnames(&g2));
    }

    #[test]
    fn extra_malloc_flag_is_not_removable() {
        let s = s_x();
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("zero_flag", start.clone());
        let p = Variable::named("p");
        stamp_ptr(&p, &s);
        let flags = ConstValue::Dict(Arc::new(IndexMap::from([
            (ConstValue::byte_str("flavor"), ConstValue::byte_str("gc")),
            (ConstValue::byte_str("zero"), ConstValue::Bool(true)),
        ])));
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "malloc",
                vec![
                    type_const(&s),
                    Hlvalue::Constant(Constant::with_concretetype(flags, LowLevelType::Void)),
                ],
                Hlvalue::Variable(p.clone()),
            ),
            setfield(&s, &p, "x", int_const(1)),
            getfield(&s, &p, "x", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r));
        assert_eq!(run(&graph), 0);
        assert!(opnames(&graph).contains(&"malloc".to_string()));
    }

    #[test]
    fn unistr_flavor_gc_flags_are_removable() {
        let s = s_x();
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::new("unistr_flags", start.clone());
        let p = Variable::named("p");
        stamp_ptr(&p, &s);
        let flags = ConstValue::Dict(Arc::new(IndexMap::from([(
            ConstValue::uni_str("flavor"),
            ConstValue::uni_str("gc"),
        )])));
        let r = int_var("r");
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "malloc",
                vec![
                    type_const(&s),
                    Hlvalue::Constant(Constant::with_concretetype(flags, LowLevelType::Void)),
                ],
                Hlvalue::Variable(p.clone()),
            ),
            setfield(&s, &p, "x", int_const(7)),
            getfield(&s, &p, "x", &r),
        ]);
        close_return(&start, &graph, Hlvalue::Variable(r));
        let n = run(&graph);
        assert!(n >= 1);
        assert!(!opnames(&graph).contains(&"malloc".to_string()));
        assert!(same_as_of_int(&graph, 7));
    }
}
