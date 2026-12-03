//! Port boundary for `rpython/translator/backendopt/malloc.py`.
//!
//! Upstream `all.py` imports `remove_mallocs` from this module and calls
//! it from `inline_malloc_removal_phase`. Pyre keeps the same module and
//! function boundary even while the 566-LOC escape-analysis pass itself is
//! still unported, so the missing pass is explicit and the default
//! `mallocs=True` pipeline keeps failing at the correct upstream point.
//!
//! The model-graph port of `remove_simple_mallocs` lives beside that stub
//! and is what the codewriter calls after `rewrite_store_through_ptr`.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::flowspace::model::{ConstValue, Constant, GraphRef, Variable};
use crate::model::{
    BlockId, CallTarget, ConcreteType, ExitSwitch, FunctionGraph, LinkArg, OpKind, SpaceOperation,
    ValueType,
};
use crate::tool::algo::unionfind::{UnionFind, UnionFindInfo};
use crate::translator::rtyper::lltypesystem::lltype::{
    _ptr_obj, GcKind, LowLevelType, LowLevelValue, PtrTarget, Struct, getRuntimeTypeInfo,
};
use crate::translator::rtyper::rclass::OBJECTPTR;
use crate::translator::tool::taskengine::TaskError;
use crate::translator::translator::TranslationContext;

/// RPython `remove_mallocs(translator, graphs)` at `malloc.py`.
///
/// The real implementation wraps `LLTypeMallocRemover` (`malloc.py`),
/// which inherits `BaseMallocRemover` (`malloc.py`) and uses
/// `LifeTime` (`malloc.py`) to prove non-escaping allocations can be
/// replaced by direct field variables.
pub fn remove_mallocs(
    _translator: &Rc<TranslationContext>,
    _graphs: &[GraphRef],
) -> Result<(), TaskError> {
    Err(TaskError {
        message: "malloc.py:553 remove_mallocs: TODO — \
                  malloc.py (566 LOC LLTypeMallocRemover / \
                  BaseMallocRemover escape-analysis pass) is unported. \
                  Upstream default has mallocs=True so the default backendopt \
                  pipeline currently surfaces this gate. Convergence path: \
                  port malloc.py:9-566 verbatim here (UnionFind / simplify / \
                  removenoops / lltype.Struct deps already landed locally)."
            .to_string(),
    })
}

/// Field list of an allocated STRUCT for `malloc.py LLTypeMallocRemover.flatten`.
///
/// `flatten` needs `STRUCT._names`. A malloc whose layout is unknown is not
/// a candidate. `has_destructor` is `malloc.py LLTypeMallocRemover.RTTI_dtor`.
#[derive(Clone, Debug)]
pub(crate) struct MallocStructLayout {
    pub names: Vec<String>,
    pub field_ty: HashMap<String, ValueType>,
    /// Exact FIELDTYPE for a concretetype layout (`malloc.py`
    /// `LLTypeMallocRemover.flatten`). Empty on the provider / Interior
    /// `ValueType` path.
    pub field_lltype: HashMap<String, LowLevelType>,
    pub has_destructor: bool,
}

impl MallocStructLayout {
    pub(crate) fn from_fields<I, N>(fields: I, has_destructor: bool) -> Self
    where
        I: IntoIterator<Item = (N, ValueType)>,
        N: Into<String>,
    {
        let mut names = Vec::new();
        let mut field_ty = HashMap::new();
        for (name, ty) in fields {
            let name = name.into();
            names.push(name.clone());
            field_ty.insert(name, ty);
        }
        Self {
            names,
            field_ty,
            field_lltype: HashMap::new(),
            has_destructor,
        }
    }
}

/// `malloc.py class LifeTime`.
#[derive(Clone)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
struct LifeTime {
    id: u32,
    variables: HashSet<(BlockId, Variable)>,
    creationpoints: HashSet<CreationPoint>,
    usepoints: HashSet<UsePoint>,
}

impl LifeTime {
    fn new(args: (BlockId, Variable), id: u32) -> Self {
        let mut variables = HashSet::new();
        variables.insert(args);
        Self {
            id,
            variables,
            creationpoints: HashSet::new(),
            usepoints: HashSet::new(),
        }
    }
}

impl UnionFindInfo for LifeTime {
    fn absorb(&mut self, other: &Self) {
        self.variables.extend(other.variables.iter().cloned());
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
    Malloc { owner: String, result: Variable },
    Other,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum MallocIdentity {
    Owner(String),
    Concrete(LowLevelType),
}

/// `LifeTime.usepoints` entries (`malloc.py BaseMallocRemover.compute_lifetimes`).
#[derive(Clone, PartialEq, Eq, Hash)]
enum UsePoint {
    Op {
        opname: String,
        arg_index: usize,
        array_index_nonconst: bool,
    },
    NonOp,
}

/// `malloc.py LLTypeMallocRemover` (also owns `BaseMallocRemover` methods).
///
/// `getsubstruct` / `direct_fieldptr` / `getarraysubstruct`
/// (`malloc.py LLTypeMallocRemover.SUBSTRUCT_ACCESS`) are not `OpKind`
/// variants, so `visit_substruct_op` / `do_substruct_access` /
/// `equivalent_substruct` / `union_wrapper` are unreached: `check_malloc`
/// accepts only `OpKind::New`.
struct LLTypeMallocRemover<'a> {
    layout: &'a dyn Fn(&str) -> Option<MallocStructLayout>,
    is_raw_flavor: &'a dyn Fn(&str) -> bool,
    flatnames: Vec<String>,
    flatconstants: HashMap<String, LinkArg>,
    newvarstype: HashMap<String, ValueType>,
    newvars_lltype: HashMap<String, LowLevelType>,
    newops: Vec<SpaceOperation>,
}

impl<'a> LLTypeMallocRemover<'a> {
    fn new(
        layout: &'a dyn Fn(&str) -> Option<MallocStructLayout>,
        is_raw_flavor: &'a dyn Fn(&str) -> bool,
    ) -> Self {
        Self {
            layout,
            is_raw_flavor,
            flatnames: Vec::new(),
            flatconstants: HashMap::new(),
            newvarstype: HashMap::new(),
            newvars_lltype: HashMap::new(),
            newops: Vec::new(),
        }
    }

    /// `malloc.py LLTypeMallocRemover.check_malloc`: `OpKind::New` is the
    /// GC `malloc` flavour when the owner is not raw
    /// (`jtransform.rs` `OpKind::New` routes
    /// `alloc_flavor_raw_contains` owners to
    /// `rewrite_raw_malloc_fixedsize_owner`). `RawMalloc`,
    /// `NewWithVtable`, arrays, `NewTuple`, and `NewList` are not
    /// candidates.
    fn check_malloc(&self, op: &SpaceOperation) -> bool {
        match &op.kind {
            OpKind::New { owner, .. } => !(self.is_raw_flavor)(owner),
            _ => false,
        }
    }

    fn get_struct(&self, owner: &str, result: &Variable) -> Option<MallocStructLayout> {
        if let Some(provider) = (self.layout)(owner) {
            let has_destructor = provider.has_destructor;
            if owner_own_gcstruct(owner, result).is_some() {
                return layout_from_concretetype(result, has_destructor);
            }
            return Some(provider);
        }
        interior_struct_layout(result)
    }

    fn rtti_dtor(&self, s: &MallocStructLayout) -> bool {
        s.has_destructor
    }

    /// `malloc.py LLTypeMallocRemover.flatten`. Primitive and pointer
    /// fields only. `equivalent_substruct` / `needsubmallocs` are the
    /// inlined-substructure path, and `SUBSTRUCT_ACCESS` ops do not
    /// exist in `OpKind`.
    fn flatten(&mut self, s: &MallocStructLayout) {
        self.flatnames.clear();
        self.flatconstants.clear();
        self.newvarstype.clear();
        self.newvars_lltype.clear();
        for name in &s.names {
            if let Some(ll) = s.field_lltype.get(name) {
                self.flatconstants
                    .insert(name.clone(), zero_linkarg_from_lltype(ll));
                self.flatnames.push(name.clone());
                self.newvarstype
                    .insert(name.clone(), value_type_from_lltype(ll));
                self.newvars_lltype.insert(name.clone(), ll.clone());
                continue;
            }
            let Some(ty) = s.field_ty.get(name) else {
                continue;
            };
            self.flatconstants.insert(name.clone(), zero_linkarg(ty));
            self.flatnames.push(name.clone());
            self.newvarstype.insert(name.clone(), ty.clone());
        }
    }

    fn key_for_field_access(&self, fldname: &str) -> String {
        fldname.to_string()
    }

    fn inline_type(&self, _owner: &str) -> bool {
        true
    }

    /// `malloc.py LLTypeMallocRemover.handle_unreachable`.
    ///
    /// The field-access preflight currently leaves no access for this path.
    ///
    /// Upstream `string_repr.convert_const(msg)` is an rstr pointer. A
    /// `ByteStr` constant is not a raise/r pool key.
    fn handle_unreachable(
        &self,
        graph: &mut FunctionGraph,
        result: Option<Variable>,
        ty: &ValueType,
    ) -> Vec<SpaceOperation> {
        let msg = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let mut ops = vec![
            SpaceOperation {
                result: Some(msg.clone()),
                kind: OpKind::ConstStr(b"unreachable operation (from malloc.py)".to_vec()),
            },
            SpaceOperation {
                result: None,
                kind: OpKind::LoweredBlackholeOp {
                    opname: "debug_fatalerror".to_string(),
                    args: vec![LinkArg::Value(msg)],
                },
            },
        ];
        if let Some(result) = result {
            ops.push(SpaceOperation {
                result: Some(result),
                kind: zero_opkind(ty),
            });
        }
        ops
    }

    fn flowin_op(
        &mut self,
        graph: &mut FunctionGraph,
        op: &SpaceOperation,
        vars: &mut HashSet<Variable>,
        newvarsmap: &mut HashMap<String, LinkArg>,
    ) {
        match &op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                let key = self.key_for_field_access(&field.name);
                if !newvarsmap.contains_key(&key) {
                    self.newops
                        .extend(self.handle_unreachable(graph, op.result.clone(), ty));
                } else {
                    let src = newvarsmap[&key].clone();
                    let Some(result) = op.result.clone() else {
                        return;
                    };
                    self.newops.push(emit_read(result, &src, ty));
                }
            }
            // `FIELD_ACCESS` includes `getarrayitem`; flatten records
            // struct fields only (`check_malloc` is struct `New`, no
            // `SUBSTRUCT_ACCESS` keys), so an array read of this
            // lifetime is unreachable and becomes `debug_fatalerror`.
            OpKind::ArrayRead { item_ty, .. } => {
                self.newops
                    .extend(self.handle_unreachable(graph, op.result.clone(), item_ty));
            }
            OpKind::FieldWrite {
                field, value, ty, ..
            } => {
                let key = self.key_for_field_access(&field.name);
                if !newvarsmap.contains_key(&key) {
                    self.newops
                        .extend(self.handle_unreachable(graph, op.result.clone(), ty));
                } else {
                    newvarsmap.insert(key, value.clone());
                }
            }
            // `FIELD_ACCESS` includes `setarrayitem`; same reason as
            // `ArrayRead`.
            OpKind::ArrayWrite { .. } => {
                self.newops.extend(self.handle_unreachable(
                    graph,
                    op.result.clone(),
                    &ValueType::Void,
                ));
            }
            OpKind::UnaryOp { op: opname, .. }
                if opname == "same_as" || opname == "cast_pointer" =>
            {
                if let Some(result) = op.result.as_ref() {
                    vars.insert(result.clone());
                }
            }
            OpKind::Call { .. } if identity_operand_var(&op.kind).is_some() => {
                if let Some(result) = op.result.as_ref() {
                    vars.insert(result.clone());
                }
            }
            OpKind::UnaryOp { op: opname, .. }
                if opname == "ptr_iszero" || opname == "ptr_nonzero" =>
            {
                // The pointer is not NULL if it comes from a successful malloc
                // (`malloc.py LLTypeMallocRemover.flowin_op`).
                self.newops.push(SpaceOperation {
                    result: op.result.clone(),
                    kind: OpKind::ConstBool(opname == "ptr_nonzero"),
                });
            }
            _ => panic!(
                "malloc.py LLTypeMallocRemover.flowin_op: unexpected op {:?}",
                op.kind
            ),
        }
    }

    /// `malloc.py BaseMallocRemover.flowin`. Empty forwarding blocks
    /// rewrite links only; upstream asserts `block.operations != ()`.
    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn flowin(
        &mut self,
        graph: &mut FunctionGraph,
        count: &mut usize,
        block_id: BlockId,
        vars: &mut HashSet<Variable>,
        mut newvarsmap: Option<HashMap<String, LinkArg>>,
    ) {
        let ops = std::mem::take(&mut graph.block_mut(block_id).operations);
        self.newops.clear();
        for op in ops {
            for (i, arg) in op_arg_vars(&op.kind) {
                if i != 0 {
                    assert!(
                        !vars.contains(&arg),
                        "malloc.py BaseMallocRemover.flowin: non-first arg in vars"
                    );
                }
            }
            let first_in_vars = op_arg_vars(&op.kind)
                .into_iter()
                .any(|(i, arg)| i == 0 && vars.contains(&arg));
            if first_in_vars {
                let map = newvarsmap
                    .as_mut()
                    .expect("malloc.py BaseMallocRemover.flowin: field access without newvarsmap");
                self.flowin_op(graph, &op, vars, map);
            } else if op
                .result
                .as_ref()
                .is_some_and(|result| vars.contains(result))
            {
                assert!(
                    self.check_malloc(&op),
                    "malloc.py BaseMallocRemover.flowin: result in vars is not a malloc"
                );
                // `needsubmallocs` is the exploded-substruct path;
                // `SUBSTRUCT_ACCESS` ops do not exist in `OpKind`.
                let map = self.flatconstants.clone();
                *count += 1;
                newvarsmap = Some(map);
            } else {
                self.newops.push(op);
            }
        }

        if let Some(ExitSwitch::Value(var)) = &graph.block(block_id).exitswitch {
            assert!(
                !vars.contains(var),
                "malloc.py BaseMallocRemover.flowin: exitswitch in vars"
            );
        }

        let list_newvars = |map: &HashMap<String, LinkArg>, flatnames: &[String]| {
            flatnames
                .iter()
                .map(|key| {
                    map.get(key)
                        .cloned()
                        .unwrap_or_else(|| zero_linkarg(&ValueType::Int))
                })
                .collect::<Vec<_>>()
        };

        for link in &mut graph.block_mut(block_id).exits {
            let mut appended = false;
            let mut newargs = Vec::new();
            for arg in &link.args {
                let in_vars = arg.as_variable().is_some_and(|var| vars.contains(var));
                if in_vars {
                    if !appended {
                        let map = newvarsmap.as_ref().expect(
                            "malloc.py BaseMallocRemover.flowin: link arg in vars without newvarsmap",
                        );
                        newargs.extend(list_newvars(map, &self.flatnames));
                        appended = true;
                    }
                } else {
                    newargs.push(arg.clone());
                }
            }
            link.args = newargs;
        }

        graph.block_mut(block_id).operations = std::mem::take(&mut self.newops);
    }

    /// `malloc.py BaseMallocRemover.compute_lifetimes`.
    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn compute_lifetimes(&self, graph: &FunctionGraph) -> Vec<LifeTime> {
        let next_lifetime_id = Rc::new(Cell::new(0u32));
        let id_source = Rc::clone(&next_lifetime_id);
        let mut lifetimes: UnionFind<(BlockId, Variable), LifeTime> =
            UnionFind::new(move |k: &(BlockId, Variable)| {
                let id = id_source.get();
                id_source.set(id.checked_add(1).expect("LifeTime identity overflow"));
                LifeTime::new(k.clone(), id)
            });

        for var in &graph.block(graph.startblock).inputargs {
            set_creation_point(
                &mut lifetimes,
                graph.startblock,
                var.clone(),
                CreationPoint::Other,
            );
        }
        let return_var = graph.block(graph.returnblock).inputargs[0].clone();
        set_use_point(
            &mut lifetimes,
            graph.returnblock,
            return_var,
            UsePoint::NonOp,
        );
        let except_args = graph.block(graph.exceptblock).inputargs.clone();
        for var in except_args {
            set_use_point(&mut lifetimes, graph.exceptblock, var, UsePoint::NonOp);
        }

        for node in graph.iterblocks() {
            for op in &node.operations {
                if let Some(operand) = identity_operand_var(&op.kind)
                    && let Some(result) = op.result.as_ref()
                {
                    lifetimes.union((node.id, operand.clone()), (node.id, result.clone()));
                    continue;
                }
                let opname = opname_of(&op.kind);
                // `LLTypeMallocRemover.SUBSTRUCT_OPS` (`getsubstruct`,
                // `direct_fieldptr`) are not `OpKind` variants;
                // `visit_substruct_op` is not reached.
                for (i, arg) in op_arg_vars(&op.kind) {
                    set_use_point(
                        &mut lifetimes,
                        node.id,
                        arg,
                        UsePoint::Op {
                            opname: opname.clone(),
                            arg_index: i,
                            array_index_nonconst: is_check_array_index(&opname),
                        },
                    );
                }
                if let Some(result) = op.result.as_ref() {
                    let cp = if let OpKind::New { owner, .. } = &op.kind {
                        CreationPoint::Malloc {
                            owner: owner.clone(),
                            result: result.clone(),
                        }
                    } else {
                        CreationPoint::Other
                    };
                    set_creation_point(&mut lifetimes, node.id, result.clone(), cp);
                }
            }
            match &node.exitswitch {
                Some(ExitSwitch::Value(var)) => {
                    set_use_point(&mut lifetimes, node.id, var.clone(), UsePoint::NonOp);
                }
                Some(ExitSwitch::Fused { args, .. }) => {
                    for var in args {
                        set_use_point(&mut lifetimes, node.id, var.clone(), UsePoint::NonOp);
                    }
                }
                Some(ExitSwitch::LastException) | None => {}
            }
        }

        for node in graph.iterblocks() {
            for link in &node.exits {
                let prev = link.prevblock.unwrap_or(node.id);
                if let Some(LinkArg::Value(var)) = &link.last_exception {
                    set_creation_point(&mut lifetimes, prev, var.clone(), CreationPoint::Other);
                }
                if let Some(LinkArg::Value(var)) = &link.last_exc_value {
                    set_creation_point(&mut lifetimes, prev, var.clone(), CreationPoint::Other);
                }
                // `unionfind.py UnionFind.union` preserves `info1` even
                // when weighted union selects `rep2`. The immutable id
                // therefore models the identity of the `LifeTime` object
                // stored by `BaseMallocRemover.compute_lifetimes`.
                let mut duplicate_info: Vec<u32> = Vec::new();
                let target_args = graph.block(link.target).inputargs.clone();
                for (i, arg) in link.args.iter().enumerate() {
                    let Some(dest) = target_args.get(i).cloned() else {
                        continue;
                    };
                    union_vars(&mut lifetimes, prev, arg, link.target, dest);
                    if let Some(var) = arg.as_variable() {
                        let current = (prev, var.clone());
                        let (current_id, many_creations) = lifetimes
                            .get(&current)
                            .map(|info| (info.id, info.creationpoints.len() > 1))
                            .expect("link variable has a LifeTime after union");
                        let is_dup = duplicate_info.contains(&current_id);
                        if is_dup && many_creations {
                            set_use_point(&mut lifetimes, prev, var.clone(), UsePoint::NonOp);
                        } else {
                            duplicate_info.push(current_id);
                        }
                    }
                }
            }
        }

        lifetimes.infos().cloned().collect()
    }

    /// `malloc.py BaseMallocRemover._try_inline_malloc`.
    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    fn try_inline_malloc(&mut self, graph: &mut FunctionGraph, info: &LifeTime) -> usize {
        let mut lltypes: HashSet<MallocIdentity> = HashSet::new();
        let mut mallocs: Vec<(String, Variable)> = Vec::new();
        for cp in &info.creationpoints {
            match cp {
                CreationPoint::Malloc { owner, result } => {
                    // `malloc.py LLTypeMallocRemover.check_malloc` on
                    // the creation op: raw-flavour `New` is not a
                    // candidate.
                    if (self.is_raw_flavor)(owner) {
                        return 0;
                    }
                    if !self.inline_type(owner) {
                        return 0;
                    }
                    // The provider row identifies the allocated STRUCT by
                    // owner. Without one, the Interior path identifies it by
                    // result concretetype, falling back to the owner only when
                    // the result has no stamp.
                    let identity = if (self.layout)(owner).is_some() {
                        MallocIdentity::Owner(owner.clone())
                    } else if let Some(ct) = result.concretetype() {
                        MallocIdentity::Concrete(ct)
                    } else {
                        MallocIdentity::Owner(owner.clone())
                    };
                    lltypes.insert(identity);
                    mallocs.push((owner.clone(), result.clone()));
                }
                CreationPoint::Other => return 0,
            }
        }
        // `malloc.py BaseMallocRemover._try_inline_malloc`: one
        // concretetype (`len(lltypes) != 1`), not one creation point.
        // Several mallocs of the same STRUCT merging through links are
        // inlined together; `duplicate_info` already marks the aliasing
        // case as a `NonOp` use.
        if lltypes.len() != 1 {
            return 0;
        }
        let (owner, result) = mallocs
            .iter()
            .find(|(owner, result)| owner_own_gcstruct(owner, result).is_some())
            .or_else(|| mallocs.first())
            .cloned()
            .expect("one lltype comes from a malloc creation point");
        // `malloc.py LLTypeMallocRemover.get_STRUCT` receives the common
        // concretetype. Prefer the result stamped with the owner's own
        // GcStruct so `flatten` sees that STRUCT rather than the provider row.
        let Some(s) = self.get_struct(&owner, &result) else {
            // `malloc.py LLTypeMallocRemover.flatten` needs `STRUCT._names`.
            return 0;
        };
        for usepoint in &info.usepoints {
            match usepoint {
                UsePoint::Op {
                    opname,
                    arg_index,
                    array_index_nonconst,
                } => {
                    if *arg_index != 0 {
                        return 0;
                    }
                    if *array_index_nonconst {
                        return 0;
                    }
                    if is_field_access(opname) {
                    } else if is_substruct_access(opname) {
                        // `SUBSTRUCT_ACCESS` ops (`getsubstruct`,
                        // `direct_fieldptr`, `getarraysubstruct`) do
                        // not exist in `OpKind`.
                        return 0;
                    } else {
                        return 0;
                    }
                }
                UsePoint::NonOp => return 0,
            }
        }

        if self.rtti_dtor(&s) {
            return 0;
        }
        // `union_wrapper` is the inlined-union STRUCT check;
        // `SUBSTRUCT_ACCESS` ops do not exist in `OpKind`.

        self.flatten(&s);
        // `OpKind` has no `SUBSTRUCT_ACCESS` operations. A field key outside
        // `LLTypeMallocRemover.flatten` therefore accesses a substructure this
        // model cannot explode through upstream `accessed_substructs` /
        // `needsubmallocs`; keep the malloc.
        if lifetime_field_access_outside_flatnames(graph, info, &self.flatnames) {
            return 0;
        }

        let mut variables_by_block: HashMap<BlockId, HashSet<Variable>> = HashMap::new();
        for (block, var) in &info.variables {
            variables_by_block
                .entry(*block)
                .or_default()
                .insert(var.clone());
        }

        let mut count = 0usize;
        let blocks: Vec<BlockId> = variables_by_block.keys().copied().collect();
        for block_id in blocks {
            let vars = variables_by_block[&block_id].clone();
            let inputargs = graph.block(block_id).inputargs.clone();
            let mut newvarsmap = None;
            let mut newinputargs = Vec::new();
            let mut inputvars: HashSet<Variable> = HashSet::new();
            for var in inputargs {
                if vars.contains(&var) {
                    inputvars.insert(var);
                    if newvarsmap.is_none() {
                        let mut map = HashMap::new();
                        for key in &self.flatnames {
                            let ty = self.newvarstype.get(key).cloned().unwrap_or(ValueType::Int);
                            let newvar = match self.newvars_lltype.get(key) {
                                Some(ll) => alloc_field_var_ll(graph, ll),
                                None => alloc_field_var(graph, &ty),
                            };
                            map.insert(key.clone(), LinkArg::Value(newvar.clone()));
                            newinputargs.push(newvar);
                        }
                        newvarsmap = Some(map);
                    }
                } else {
                    newinputargs.push(var);
                }
            }
            graph.block_mut(block_id).inputargs = newinputargs;
            if !inputvars.is_empty() {
                self.flowin(graph, &mut count, block_id, &mut inputvars, newvarsmap);
            }

            let ops = graph.block(block_id).operations.clone();
            let mut vars_created_here = Vec::new();
            for op in &ops {
                if self.check_malloc(op)
                    && let Some(result) = op.result.as_ref()
                    && vars.contains(result)
                {
                    vars_created_here.push(result.clone());
                }
            }
            for var in vars_created_here {
                let mut created = HashSet::new();
                created.insert(var);
                self.flowin(graph, &mut count, block_id, &mut created, None);
            }
        }
        count
    }

    /// `malloc.py BaseMallocRemover.remove_mallocs_once`.
    fn remove_mallocs_once(&mut self, graph: &mut FunctionGraph) -> usize {
        crate::model::remove_duplicate_inputargs(graph);
        let lifetimes = self.compute_lifetimes(graph);
        let mut progress = 0usize;
        for info in lifetimes {
            progress += self.try_inline_malloc(graph, &info);
        }
        progress
    }

    /// `malloc.py BaseMallocRemover.remove_simple_mallocs`.
    fn remove_simple_mallocs(&mut self, graph: &mut FunctionGraph) -> usize {
        let mut tot = 0usize;
        loop {
            let count = self.remove_mallocs_once(graph);
            if count == 0 {
                break;
            }
            tot += count;
        }
        tot
    }
}

/// `malloc.py remove_simple_mallocs(graph)`.
pub(crate) fn remove_simple_mallocs(
    graph: &mut FunctionGraph,
    layout: &dyn Fn(&str) -> Option<MallocStructLayout>,
    is_raw_flavor: &dyn Fn(&str) -> bool,
) -> usize {
    LLTypeMallocRemover::new(layout, is_raw_flavor).remove_simple_mallocs(graph)
}

/// `Ptr._interior_ptr_type_with_index` Interior `{ptr, index}` when the
/// layout provider has no row. Owner `"Interior"` alone is not enough:
/// the concretetype must carry `interior_ptr_type`.
fn interior_struct_layout(var: &Variable) -> Option<MallocStructLayout> {
    let Some(LowLevelType::Ptr(ptr)) = var.concretetype() else {
        return None;
    };
    let PtrTarget::Struct(struct_t) = &ptr.TO else {
        return None;
    };
    if struct_t._name != "Interior" {
        return None;
    }
    if !matches!(
        struct_t._hints.get("interior_ptr_type"),
        Some(ConstValue::Bool(true))
    ) {
        return None;
    }
    let fields = struct_t._names.iter().filter_map(|name| {
        let ty = struct_t.getattr_field_type(name)?;
        Some((name.clone(), value_type_from_lltype(&ty)))
    });
    Some(MallocStructLayout::from_fields(fields, false))
}

/// Fields of the malloc result's rtyped STRUCT (`malloc.py
/// LLTypeMallocRemover.flatten` over `STRUCT._names`). `has_destructor`
/// is the provider flag or `LLTypeMallocRemover.RTTI_dtor` of this STRUCT.
fn layout_from_concretetype(var: &Variable, has_destructor: bool) -> Option<MallocStructLayout> {
    let st = struct_of_concretetype(&var.concretetype()?)?;
    let mut names = Vec::new();
    let mut field_ty = HashMap::new();
    let mut field_lltype = HashMap::new();
    if !collect_instance_fields(&st, &mut names, &mut field_ty, &mut field_lltype) {
        return None;
    }
    Some(MallocStructLayout {
        names,
        field_ty,
        field_lltype,
        has_destructor: has_destructor || rtti_dtor(&st),
    })
}

/// `malloc.py LLTypeMallocRemover.RTTI_dtor`: true when
/// `getRuntimeTypeInfo(STRUCT)._obj.destructor_funcptr` is a non-null
/// pointer (`lltype.py` `_ptr.nonzero` / `_obj is not None`).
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

/// The codewriter has no identity source for an owner's rtyped STRUCT
/// that this pass can read: `New.owner_id` is a descr `StructId`,
/// `InstanceRepr.lowleveltype` lives on the rtyper, and the layout
/// provider's `StructLayout.ll_struct` is filled only for raw-pointer
/// seeds. Accept `result.concretetype` as `get_STRUCT` input only when
/// the recovered GcStruct's `_name` is the owner and the stamp is not
/// `rclass.OBJECTPTR` (`model.rs` `concrete_to_canonical_lltype`).
fn owner_own_gcstruct(owner: &str, result: &Variable) -> Option<Struct> {
    let ct = result.concretetype()?;
    if concretetype_is_objectptr(&ct) {
        return None;
    }
    let st = struct_of_concretetype(&ct)?;
    if st._gckind != GcKind::Gc {
        return None;
    }
    if st._name != owner {
        return None;
    }
    Some(st)
}

fn concretetype_is_objectptr(ct: &LowLevelType) -> bool {
    let resolved = resolved_lltype(ct.clone());
    if resolved == *OBJECTPTR {
        return true;
    }
    let Some(st) = struct_of_concretetype(&resolved) else {
        return false;
    };
    match &*OBJECTPTR {
        LowLevelType::Ptr(ptr) => matches!(&ptr.TO, PtrTarget::Struct(obj) if &st == obj),
        _ => false,
    }
}

fn struct_of_concretetype(ct: &LowLevelType) -> Option<Struct> {
    match ct {
        LowLevelType::Ptr(ptr) => struct_of_ptr_target(&ptr.TO),
        LowLevelType::Struct(st) => Some((**st).clone()),
        LowLevelType::ForwardReference(fwd) => match fwd.resolved()? {
            LowLevelType::Struct(st) => Some(*st),
            LowLevelType::Ptr(ptr) => struct_of_ptr_target(&ptr.TO),
            other => struct_of_concretetype(&other),
        },
        _ => None,
    }
}

fn struct_of_ptr_target(to: &PtrTarget) -> Option<Struct> {
    match to {
        PtrTarget::Struct(st) => Some(st.clone()),
        PtrTarget::ForwardReference(fwd) => match fwd.resolved()? {
            LowLevelType::Struct(st) => Some(*st),
            other => struct_of_concretetype(&other),
        },
        _ => None,
    }
}

fn resolved_lltype(ty: LowLevelType) -> LowLevelType {
    match ty {
        LowLevelType::ForwardReference(fwd) => fwd
            .resolved()
            .unwrap_or(LowLevelType::ForwardReference(fwd)),
        other => other,
    }
}

/// Maps a mangled `inst_` field to its attribute name. Upstream
/// `InstanceRepr._setup_repr` keeps that map in `self.fields`; pyre's
/// `rclass.rs` `InstanceRepr::_setup_repr` also records it on the STRUCT
/// as a `fieldnames` hint, in the shape of `rffi_platform`'s layout hints.
/// Other structs keep their literal names.
fn instance_attr_key(st: &Struct, name: &str) -> String {
    let Some(ConstValue::Dict(fieldnames)) = st._hints.get("fieldnames") else {
        return name.to_string();
    };
    match fieldnames.get(&ConstValue::byte_str(name)) {
        Some(ConstValue::ByteStr(attr)) => String::from_utf8_lossy(attr).into_owned(),
        _ => name.to_string(),
    }
}

/// True when a `FieldRead`/`FieldWrite` of this lifetime names a key
/// `flatten` did not record (`malloc.py LLTypeMallocRemover.flatten` /
/// `key_for_field_access`).
fn lifetime_field_access_outside_flatnames(
    graph: &FunctionGraph,
    info: &LifeTime,
    flatnames: &[String],
) -> bool {
    for (block, var) in &info.variables {
        for op in &graph.block(*block).operations {
            match &op.kind {
                OpKind::FieldRead { base, field, .. } | OpKind::FieldWrite { base, field, .. }
                    if base == var =>
                {
                    if !flatnames.iter().any(|name| name == &field.name) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// `malloc.py LLTypeMallocRemover.equivalent_substruct`.
fn equivalent_substruct(st: &Struct, fieldname: &str) -> bool {
    if st._gckind != GcKind::Gc {
        return false;
    }
    if st._names.first().is_none_or(|first| first != fieldname) {
        return false;
    }
    let Some(field_ty) = st.getattr_field_type(fieldname).map(resolved_lltype) else {
        return false;
    };
    if let LowLevelType::Struct(field_struct) = field_ty
        && field_struct._gckind == GcKind::Gc
    {
        return !matches!(
            field_struct._hints.get("union"),
            Some(ConstValue::Bool(true))
        );
    }
    st._names.len() == 1
}

/// `malloc.py LLTypeMallocRemover.flatten`: recurse only through an
/// equivalent first substruct and drop every other ContainerType field.
fn collect_instance_fields(
    st: &Struct,
    names: &mut Vec<String>,
    field_ty: &mut HashMap<String, ValueType>,
    field_lltype: &mut HashMap<String, LowLevelType>,
) -> bool {
    let mut start = 0usize;
    if let Some(first_name) = st._names.first()
        && equivalent_substruct(st, first_name)
        && let Some(LowLevelType::Struct(first_struct)) =
            st.getattr_field_type(first_name).map(resolved_lltype)
    {
        if !collect_instance_fields(&first_struct, names, field_ty, field_lltype) {
            return false;
        }
        start = 1;
    }
    for name in st._names.iter().skip(start) {
        let Some(ty) = st.getattr_field_type(name) else {
            continue;
        };
        let ty = resolved_lltype(ty);
        if ty.is_container_type() {
            continue;
        }
        let key = instance_attr_key(st, name);
        if field_ty.contains_key(&key) {
            // Upstream `flatten` keys by `(STRUCT, fieldname)`; a model field
            // key is only the field name, so two fields that flatten to the
            // same key are not representable and the malloc is kept.
            return false;
        }
        let value_ty = value_type_from_lltype(&ty);
        let kind = crate::model::try_getkind(&ty, true, true, true);
        // The codewriter cannot stamp an exploded variable with a rejected
        // FIELDTYPE. Use the ValueType-only path when it faithfully carries
        // that primitive; otherwise, such as an oversized LongFloat, keep the
        // malloc by rejecting this concretetype layout.
        if kind.is_err() && !value_type_faithfully_carries_lltype(&value_ty, &ty) {
            return false;
        }
        names.push(key.clone());
        field_ty.insert(key.clone(), value_ty);
        if kind.is_ok() {
            field_lltype.insert(key, ty);
        }
    }
    true
}

fn value_type_faithfully_carries_lltype(value_ty: &ValueType, ty: &LowLevelType) -> bool {
    matches!(
        (value_ty, resolved_lltype(ty.clone())),
        (ValueType::Int128, LowLevelType::SignedLongLongLong)
            | (ValueType::UInt128, LowLevelType::UnsignedLongLongLong)
    )
}

/// Primitive `LowLevelType` → the `ValueType` that preserves it.
/// `history.getkind` collapses `SignedLongLongLong` as unsupported;
/// `flatten` still records FIELDTYPE, so the exploded default must keep
/// `Int128` / `UInt128`.
fn value_type_from_lltype(ty: &LowLevelType) -> ValueType {
    match resolved_lltype(ty.clone()) {
        LowLevelType::Void => ValueType::Void,
        LowLevelType::Signed | LowLevelType::SignedLongLong => ValueType::Int,
        LowLevelType::Unsigned | LowLevelType::UnsignedLongLong => ValueType::Unsigned,
        LowLevelType::SignedLongLongLong => ValueType::Int128,
        LowLevelType::UnsignedLongLongLong => ValueType::UInt128,
        LowLevelType::Bool => ValueType::Bool,
        LowLevelType::Float => ValueType::Float,
        // `history.getkind` banks a host-sized LongFloat as int; an
        // oversized LongFloat is rejected before flatten.
        LowLevelType::LongFloat => ValueType::Int,
        LowLevelType::SingleFloat => ValueType::SingleFloat,
        LowLevelType::Char | LowLevelType::UniChar | LowLevelType::Address => ValueType::Int,
        LowLevelType::Number(n) => {
            if n._type.bits > 64 {
                if n._type.sign {
                    ValueType::Int128
                } else {
                    ValueType::UInt128
                }
            } else if n._type.sign {
                ValueType::Int
            } else {
                ValueType::Unsigned
            }
        }
        LowLevelType::Ptr(ptr) => match ptr._gckind() {
            GcKind::Raw => ValueType::Int,
            GcKind::Gc | GcKind::Prebuilt => ValueType::Ref(None),
        },
        LowLevelType::InteriorPtr(ip) => {
            if ip.TO.is_container_type() {
                match ip.TO._gckind() {
                    GcKind::Raw => ValueType::Int,
                    GcKind::Gc | GcKind::Prebuilt => ValueType::Ref(None),
                }
            } else {
                value_type_from_lltype(&ip.TO)
            }
        }
        LowLevelType::Func(_)
        | LowLevelType::Struct(_)
        | LowLevelType::Array(_)
        | LowLevelType::FixedSizeArray(_)
        | LowLevelType::Opaque(_)
        | LowLevelType::ForwardReference(_) => ValueType::Int,
    }
}

fn value_type_to_lltype(ty: &ValueType) -> Option<LowLevelType> {
    match ty {
        ValueType::Int | ValueType::Unknown | ValueType::State => Some(LowLevelType::Signed),
        ValueType::Unsigned => Some(LowLevelType::Unsigned),
        ValueType::Bool => Some(LowLevelType::Bool),
        ValueType::Float => Some(LowLevelType::Float),
        ValueType::SingleFloat => Some(LowLevelType::SingleFloat),
        ValueType::Int128 => Some(LowLevelType::SignedLongLongLong),
        ValueType::UInt128 => Some(LowLevelType::UnsignedLongLongLong),
        ValueType::Void => Some(LowLevelType::Void),
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => None,
    }
}

fn alloc_field_var(graph: &mut FunctionGraph, ty: &ValueType) -> Variable {
    let var = graph.alloc_value_var_with_type(value_type_to_concrete(ty));
    if let Some(ll) = value_type_to_lltype(ty) {
        var.set_concretetype(Some(ll));
    }
    var
}

fn alloc_field_var_ll(graph: &mut FunctionGraph, ll: &LowLevelType) -> Variable {
    let kind = crate::model::try_getkind(ll, true, true, true)
        .expect("flatten already rejected a FIELDTYPE history.getkind does not support");
    let var = graph.alloc_value_var_with_type(kind);
    var.set_concretetype(Some(ll.clone()));
    var
}

fn zero_linkarg_from_lltype(ll: &LowLevelType) -> LinkArg {
    LinkArg::Const(Constant::with_concretetype(
        const_value_from_defl(ll),
        ll.clone(),
    ))
}

/// `FIELDTYPE._defl()` as the `Constant.value` `flatten` stores with
/// `concretetype = FIELDTYPE`.
fn const_value_from_defl(ll: &LowLevelType) -> ConstValue {
    match ll._defl() {
        LowLevelValue::Void => ConstValue::None,
        LowLevelValue::Signed(n) => ConstValue::Int(n),
        LowLevelValue::Unsigned(u) => ConstValue::UInt(u),
        LowLevelValue::SignedLongLongLong(n) => ConstValue::Int128(n),
        LowLevelValue::UnsignedLongLongLong(u) => ConstValue::UInt128(u),
        LowLevelValue::Bool(b) => ConstValue::Bool(b),
        LowLevelValue::Float(bits) => ConstValue::Float(bits),
        LowLevelValue::SingleFloat(bits) => ConstValue::SingleFloat(bits),
        LowLevelValue::LongFloat(bits) => ConstValue::LongFloat(bits),
        LowLevelValue::Char(c) => ConstValue::ByteStr(vec![c as u8]),
        LowLevelValue::UniChar(c) => ConstValue::uni_str(c.to_string()),
        LowLevelValue::Address(a) => ConstValue::LLAddress(a),
        LowLevelValue::Number(n, v) => ConstValue::rint(n._type, v),
        LowLevelValue::Ptr(p) => ConstValue::LLPtr(p),
        other => panic!(
            "malloc.py LLTypeMallocRemover.flatten: FIELDTYPE._defl has no Constant carrier {other:?}"
        ),
    }
}

/// FIELDTYPEs that `value_type_to_lltype` would collapse. Emitting
/// `materialize_const_result` restamps the FieldRead result and, for a
/// raw null, becomes `ConstRefNull`. Keep the Constant operand so the
/// result Variable keeps its own concretetype.
fn keep_fieldtype_const_operand(c: &Constant) -> bool {
    match c.concretetype.clone().map(resolved_lltype) {
        Some(LowLevelType::Char)
        | Some(LowLevelType::UniChar)
        | Some(LowLevelType::Address)
        | Some(LowLevelType::LongFloat)
        | Some(LowLevelType::Number(_)) => true,
        Some(LowLevelType::Ptr(ptr)) => matches!(ptr._gckind(), GcKind::Raw),
        _ => false,
    }
}

fn value_type_to_concrete(ty: &ValueType) -> ConcreteType {
    match ty {
        ValueType::Int
        | ValueType::Unsigned
        | ValueType::Bool
        | ValueType::SingleFloat
        | ValueType::Int128
        | ValueType::UInt128
        | ValueType::Unknown
        | ValueType::State => ConcreteType::Signed,
        ValueType::Float => ConcreteType::Float,
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => ConcreteType::GcRef,
        ValueType::Void => ConcreteType::Void,
    }
}

fn zero_opkind(ty: &ValueType) -> OpKind {
    match ty {
        ValueType::Int | ValueType::Unknown | ValueType::State => OpKind::ConstInt(0),
        ValueType::Unsigned => OpKind::ConstUInt(0),
        ValueType::Bool => OpKind::ConstBool(false),
        ValueType::Float => OpKind::ConstFloat(0.0f64.to_bits()),
        ValueType::SingleFloat => OpKind::ConstSingleFloat(0),
        ValueType::Int128 => OpKind::ConstInt128(0),
        ValueType::UInt128 => OpKind::ConstUInt128(0),
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => OpKind::ConstRefNull,
        ValueType::Void => OpKind::ConstNone,
    }
}

fn zero_linkarg(ty: &ValueType) -> LinkArg {
    let value = match ty {
        ValueType::Int | ValueType::Unknown | ValueType::State => ConstValue::Int(0),
        ValueType::Unsigned => ConstValue::UInt(0),
        ValueType::Bool => ConstValue::Bool(false),
        ValueType::Float => ConstValue::Float(0.0f64.to_bits()),
        ValueType::SingleFloat => ConstValue::SingleFloat(0),
        ValueType::Int128 => ConstValue::Int128(0),
        ValueType::UInt128 => ConstValue::UInt128(0),
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder | ValueType::Void => {
            ConstValue::None
        }
    };
    match value_type_to_lltype(ty) {
        Some(ll) => LinkArg::Const(Constant::with_concretetype(value, ll)),
        None => LinkArg::Const(Constant::new(value)),
    }
}

fn emit_read(result: Variable, src: &LinkArg, ty: &ValueType) -> SpaceOperation {
    match src {
        LinkArg::Value(v) => SpaceOperation {
            result: Some(result),
            kind: OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand: v.clone(),
                result_ty: ty.clone(),
            },
        },
        LinkArg::Const(c)
            if matches!(c.value, ConstValue::None)
                && matches!(
                    ty,
                    ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder
                ) =>
        {
            SpaceOperation {
                result: Some(result),
                kind: OpKind::ConstRefNull,
            }
        }
        LinkArg::Const(c) => {
            let prior = result.concretetype();
            let op = if keep_fieldtype_const_operand(c) {
                crate::codewriter::jtransform::materialize_const_result_copy(result.clone(), c)
            } else {
                crate::codewriter::jtransform::materialize_const_result(result.clone(), c)
            };
            result.set_concretetype(prior);
            op
        }
    }
}

fn set_creation_point(
    lifetimes: &mut UnionFind<(BlockId, Variable), LifeTime>,
    block: BlockId,
    var: Variable,
    cp: CreationPoint,
) {
    lifetimes.find((block, var.clone()));
    if let Some(info) = lifetimes.get_mut(&(block, var)) {
        info.creationpoints.insert(cp);
    }
}

fn set_use_point(
    lifetimes: &mut UnionFind<(BlockId, Variable), LifeTime>,
    block: BlockId,
    var: Variable,
    usepoint: UsePoint,
) {
    lifetimes.find((block, var.clone()));
    if let Some(info) = lifetimes.get_mut(&(block, var)) {
        info.usepoints.insert(usepoint);
    }
}

fn union_vars(
    lifetimes: &mut UnionFind<(BlockId, Variable), LifeTime>,
    block1: BlockId,
    var1: &LinkArg,
    block2: BlockId,
    var2: Variable,
) {
    match var1 {
        LinkArg::Value(v) => {
            lifetimes.union((block1, v.clone()), (block2, var2));
        }
        LinkArg::Const(_) => {
            set_creation_point(lifetimes, block2, var2, CreationPoint::Other);
        }
    }
}

fn identity_operand_var(kind: &OpKind) -> Option<&Variable> {
    match kind {
        OpKind::UnaryOp { op, operand, .. } if op == "same_as" || op == "cast_pointer" => {
            Some(operand)
        }
        // A cast to `llmemory.GCREF` is `cast_opaque_ptr`
        // (`annlowlevel.py cast_instance_to_gcref`), which is not in
        // `LLTypeMallocRemover.IDENTITY_OPS`: it is a use.
        OpKind::Call { args, .. }
            if crate::model::cast_pointer_root(kind).is_some()
                || crate::model::cast_instance_root(kind).is_some_and(|root| root != "GCREF") =>
        {
            args.first().and_then(LinkArg::as_variable)
        }
        _ => None,
    }
}

fn opname_of(kind: &OpKind) -> String {
    match kind {
        OpKind::FieldRead { .. } => "getfield".into(),
        OpKind::FieldWrite { .. } => "setfield".into(),
        OpKind::ArrayRead { .. } => "getarrayitem".into(),
        OpKind::ArrayWrite { .. } => "setarrayitem".into(),
        OpKind::UnaryOp { op, .. } | OpKind::BinOp { op, .. } => op.clone(),
        OpKind::New { .. } => "malloc".into(),
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } if segments.as_slice() == ["__cast_pointer"] => "cast_pointer".into(),
        OpKind::Call { .. } => "direct_call".into(),
        OpKind::InteriorFieldRead { .. } => "getinteriorfield".into(),
        OpKind::InteriorFieldWrite { .. } => "setinteriorfield".into(),
        OpKind::NewWithVtable { .. } => "new_with_vtable".into(),
        OpKind::RawMalloc { .. } => "raw_malloc".into(),
        OpKind::NewTuple { .. } => "newtuple".into(),
        OpKind::NewList { .. } => "newlist".into(),
        OpKind::NewArray { .. } | OpKind::NewArrayClear { .. } | OpKind::NewListClear { .. } => {
            "malloc_varsize".into()
        }
        _ => "other".into(),
    }
}

fn is_field_access(opname: &str) -> bool {
    matches!(
        opname,
        "getfield" | "setfield" | "ptr_iszero" | "ptr_nonzero" | "getarrayitem" | "setarrayitem"
    )
}

fn is_check_array_index(opname: &str) -> bool {
    matches!(
        opname,
        "getarrayitem" | "setarrayitem" | "getarraysubstruct"
    )
}

fn is_substruct_access(opname: &str) -> bool {
    matches!(
        opname,
        "getsubstruct" | "direct_fieldptr" | "getarraysubstruct"
    )
}

fn op_arg_vars(kind: &OpKind) -> Vec<(usize, Variable)> {
    match kind {
        OpKind::FieldRead { base, .. } => vec![(0, base.clone())],
        OpKind::FieldWrite { base, value, .. } => {
            let mut args = vec![(0, base.clone())];
            if let Some(var) = value.as_variable() {
                args.push((2, var.clone()));
            }
            args
        }
        OpKind::ArrayRead { base, index, .. } => {
            vec![(0, base.clone()), (1, index.clone())]
        }
        OpKind::ArrayWrite {
            base, index, value, ..
        } => {
            let mut args = vec![(0, base.clone()), (1, index.clone())];
            if let Some(var) = value.as_variable() {
                args.push((2, var.clone()));
            }
            args
        }
        OpKind::UnaryOp { operand, .. } => vec![(0, operand.clone())],
        OpKind::BinOp { lhs, rhs, .. } => vec![(0, lhs.clone()), (1, rhs.clone())],
        OpKind::Call { args, .. } => args
            .iter()
            .enumerate()
            .filter_map(|(i, arg)| arg.as_variable().cloned().map(|var| (i, var)))
            .collect(),
        OpKind::New { .. } => Vec::new(),
        _ => crate::inline::op_variable_refs(kind)
            .into_iter()
            .enumerate()
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FieldDescriptor;
    use crate::translator::rtyper::lltypesystem::lltype::{
        Array, ForwardReference, FuncType, LowLevelType, Ptr, PtrTarget, Struct,
        attachRuntimeTypeInfo_with_ptrs, functionptr, nullptr,
    };
    use crate::translator::rtyper::rclass::OBJECTPTR;
    use indexmap::IndexMap;
    use std::sync::Arc;

    fn layout_s(name: &str) -> Option<MallocStructLayout> {
        if name == "S" {
            Some(MallocStructLayout::from_fields(
                [("a".to_string(), ValueType::Int)],
                false,
            ))
        } else {
            None
        }
    }

    fn input_int(graph: &mut FunctionGraph, block: BlockId, name: &str) -> Variable {
        let var = graph
            .push_op_var(
                block,
                OpKind::Input {
                    name: name.into(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(block, var.clone());
        var
    }

    fn input_float(graph: &mut FunctionGraph, block: BlockId, name: &str) -> Variable {
        let var = graph
            .push_op_var(
                block,
                OpKind::Input {
                    name: name.into(),
                    ty: ValueType::Float,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        var.set_concretetype(Some(LowLevelType::Float));
        graph.push_inputarg_var(block, var.clone());
        var
    }

    fn news(graph: &mut FunctionGraph, block: BlockId) -> Variable {
        graph
            .push_op_var(
                block,
                OpKind::New {
                    owner: "S".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap()
    }

    fn field_a() -> FieldDescriptor {
        FieldDescriptor::new("a", Some("S".into()))
    }

    fn has_new(graph: &FunctionGraph) -> bool {
        graph
            .iter_block_ops()
            .any(|(_, op)| matches!(&op.kind, OpKind::New { owner, .. } if owner == "S"))
    }

    #[test]
    fn malloc_setfield_getfield_in_one_block_is_removed() {
        let mut graph = FunctionGraph::new("one_block");
        let entry = graph.startblock;
        let x = input_int(&mut graph, entry, "x");
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Value(x.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        match read {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &x);
            }
            other => panic!("read should be same_as of the stored value, got {other:?}"),
        }
    }

    #[test]
    fn malloc_crossing_a_link_threads_field_values() {
        let mut graph = FunctionGraph::new("across_link");
        let entry = graph.startblock;
        let x = input_int(&mut graph, entry, "x");
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Value(x.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let v = b_args[0].clone();
        graph.set_goto(entry, b, vec![p]);
        let r = graph
            .push_op_var(
                b,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(b, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        let link = &graph.block(entry).exits[0];
        let target = link.target;
        assert_eq!(link.args.len(), graph.block(target).inputargs.len());
        assert_eq!(
            link.args[0].as_variable(),
            Some(&x),
            "stored field is threaded as a link arg"
        );
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        match read {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &graph.block(target).inputargs[0]);
            }
            other => panic!("read should be same_as of the threaded inputarg, got {other:?}"),
        }
    }

    #[test]
    fn malloc_returned_or_passed_to_a_call_is_kept() {
        let mut graph = FunctionGraph::new("returned");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        graph.set_return(entry, Some(p));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph), "returned malloc is kept");

        let mut graph = FunctionGraph::new("called");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::function_path(["foo"]),
                args: crate::model::call_args(vec![p]),
                result_ty: ValueType::Void,
            },
            false,
        );
        graph.set_return(entry, None);
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph), "malloc passed to a call is kept");
    }

    /// `cast_instance_to_gcref` is `cast_opaque_ptr`, not an identity op,
    /// so a malloc that reaches it escapes; a cast to another class root is
    /// `cast_pointer` and keeps the lifetime.
    #[test]
    fn gcref_cast_is_a_use_and_class_cast_is_an_identity() {
        let mut graph = FunctionGraph::new("gcref_cast");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let gcref = graph
            .push_op_var(entry, crate::model::cast_instance_call("GCREF", p), true)
            .unwrap();
        graph.set_return(entry, Some(gcref));
        assert_eq!(remove_simple_mallocs(&mut graph, &layout_s, &|_| false), 0);
        assert!(
            has_new(&graph),
            "a malloc cast to GCREF and returned is kept"
        );

        let mut graph = FunctionGraph::new("class_cast");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let q = graph
            .push_op_var(entry, crate::model::cast_instance_call("S", p), true)
            .unwrap();
        graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: q,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, None);
        assert_eq!(remove_simple_mallocs(&mut graph, &layout_s, &|_| false), 1);
        assert!(
            !has_new(&graph),
            "a malloc read through a class cast is removed"
        );
    }

    #[test]
    fn read_before_any_write_is_the_zero_default() {
        let mut graph = FunctionGraph::new("zero_default");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        assert!(
            matches!(read, Some(OpKind::ConstInt(0))),
            "unread field is the zero default, got {read:?}"
        );
    }

    #[test]
    fn two_creation_points_of_one_type_merging_are_inlined() {
        let mut graph = FunctionGraph::new("two_mallocs_same_type");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let t = graph.create_block();
        let f = graph.create_block();
        let (m, m_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, t, vec![], f, vec![]);
        let x1 = graph
            .push_op_var(
                t,
                OpKind::Input {
                    name: "x1".into(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let p1 = news(&mut graph, t);
        graph.push_op_var(
            t,
            OpKind::FieldWrite {
                base: p1.clone(),
                field: field_a(),
                value: LinkArg::Value(x1.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        graph.set_goto(t, m, vec![p1]);
        let x2 = graph
            .push_op_var(
                f,
                OpKind::Input {
                    name: "x2".into(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let p2 = news(&mut graph, f);
        graph.push_op_var(
            f,
            OpKind::FieldWrite {
                base: p2.clone(),
                field: field_a(),
                value: LinkArg::Value(x2.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        graph.set_goto(f, m, vec![p2]);
        let v = m_args[0].clone();
        let r = graph
            .push_op_var(
                m,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(m, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "both mallocs of one type are gone");
        let t_link = &graph.block(t).exits[0];
        let f_link = &graph.block(f).exits[0];
        let join = t_link.target;
        assert_eq!(t_link.args.len(), graph.block(join).inputargs.len());
        assert_eq!(f_link.args.len(), graph.block(join).inputargs.len());
        assert_eq!(
            t_link.args[0].as_variable(),
            Some(&x1),
            "true predecessor threads its stored field"
        );
        assert_eq!(
            f_link.args[0].as_variable(),
            Some(&x2),
            "false predecessor threads its stored field"
        );
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        match read {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &graph.block(join).inputargs[0]);
            }
            other => panic!("join read should be same_as of the threaded inputarg, got {other:?}"),
        }
    }

    #[test]
    fn two_creation_points_of_different_owners_are_kept() {
        let mut graph = FunctionGraph::new("two_mallocs_diff_type");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let t = graph.create_block();
        let f = graph.create_block();
        let (m, m_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, t, vec![], f, vec![]);
        let p1 = news(&mut graph, t);
        graph.set_goto(t, m, vec![p1]);
        let p2 = graph
            .push_op_var(
                f,
                OpKind::New {
                    owner: "T".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        graph.set_goto(f, m, vec![p2]);
        let v = m_args[0].clone();
        let r = graph
            .push_op_var(
                m,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(m, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        let news: Vec<_> = graph
            .iter_block_ops()
            .filter(|(_, op)| matches!(&op.kind, OpKind::New { .. }))
            .collect();
        assert_eq!(news.len(), 2, "mallocs of two owners are kept");
    }

    #[test]
    fn malloc_bytestr_field_read_keeps_the_constant() {
        let mut graph = FunctionGraph::new("bytestr_field");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Const(Constant::new(ConstValue::ByteStr(b"x".to_vec()))),
                ty: ValueType::Str,
            },
            false,
        );
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Str,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        match read {
            Some(OpKind::ConstStr(s)) => assert_eq!(s, b"x"),
            other => panic!("read should be ConstStr(b\"x\"), got {other:?}"),
        }
    }

    #[test]
    fn raw_flavor_new_written_and_read_locally_is_kept() {
        fn layout_raw(name: &str) -> Option<MallocStructLayout> {
            if name == "RawS" {
                Some(MallocStructLayout::from_fields(
                    [("a".to_string(), ValueType::Int)],
                    false,
                ))
            } else {
                None
            }
        }
        let mut graph = FunctionGraph::new("raw_flavor");
        let entry = graph.startblock;
        let x = input_int(&mut graph, entry, "x");
        let p = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "RawS".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: FieldDescriptor::new("a", Some("RawS".into())),
                value: LinkArg::Value(x),
                ty: ValueType::Int,
            },
            false,
        );
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: FieldDescriptor::new("a", Some("RawS".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_raw, &|name| name == "RawS");
        assert_eq!(n, 0);
        assert!(
            graph
                .iter_block_ops()
                .any(|(_, op)| matches!(&op.kind, OpKind::New { owner, .. } if owner == "RawS")),
            "raw-flavour New is kept"
        );
    }

    fn same_as(graph: &mut FunctionGraph, block: BlockId, operand: Variable) -> Variable {
        graph
            .push_op_var(
                block,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand,
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap()
    }

    #[test]
    fn duplicate_lifetime_on_a_link_keeps_the_malloc_when_union_moves_the_rep() {
        let mut graph = FunctionGraph::new("dup_lifetime");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let t = graph.create_block();
        let f = graph.create_block();
        let (m, m_args) = graph.create_block_with_arg_vars(1);
        let (u, u_args) = graph.create_block_with_arg_vars(2);
        // `set_branch` stores `[false, true]`; `iterblocks` pops the
        // reversed exits, so the false arm is visited first. False=`t`
        // makes `t→m` run before `f`.
        graph.set_branch(entry, cond, f, vec![], t, vec![]);
        let p1 = news(&mut graph, t);
        graph.set_goto(t, m, vec![p1]);
        let p2 = news(&mut graph, f);
        let p2b = same_as(&mut graph, f, p2.clone());
        let cond2 = graph
            .push_op_var(
                f,
                OpKind::Input {
                    name: "cond2".into(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        // False=`f→m` is exits[0]; true=`f→u` is exits[1], so the
        // aliasing link runs after both mallocs share a lifetime.
        graph.set_branch(f, cond2, u, vec![p2.clone(), p2b], m, vec![p2]);
        let v = m_args[0].clone();
        let r_m = graph
            .push_op_var(
                m,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(m, Some(r_m));
        let d0 = u_args[0].clone();
        let d1 = u_args[1].clone();
        for _ in 0..8 {
            same_as(&mut graph, u, d0.clone());
        }
        for _ in 0..20 {
            same_as(&mut graph, u, d1.clone());
        }
        let r = graph
            .push_op_var(
                u,
                OpKind::FieldRead {
                    base: d0,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(u, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph), "aliased multi-creation lifetime is kept");
    }

    #[test]
    fn absorbed_duplicate_info_identity_does_not_mark_a_duplicate() {
        let mut graph = FunctionGraph::new("absorbed_duplicate_info");
        let entry = graph.startblock;
        let p_stored = news(&mut graph, entry);
        let p_absorbing = news(&mut graph, entry);
        let (target, args) = graph.create_block_with_arg_vars(2);
        graph.block_mut(target).operations.push(SpaceOperation {
            result: Some(args[1].clone()),
            kind: OpKind::UnaryOp {
                op: "same_as".into(),
                operand: args[0].clone(),
                result_ty: ValueType::Ref(None),
            },
        });
        graph.set_goto(entry, target, vec![p_stored, p_absorbing]);
        let result = graph
            .push_op_var(
                target,
                OpKind::FieldRead {
                    base: args[1].clone(),
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(target, Some(result));

        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(
            !has_new(&graph),
            "an absorbed info object is distinct from the earlier stored object"
        );
    }

    fn stamp_interior(result: &Variable, item: LowLevelType) {
        let parent = Ptr {
            TO: PtrTarget::Array(Array::gc(item.clone())),
        };
        let interior_struct = parent._interior_ptr_type_with_index(&item);
        result.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(interior_struct),
        }))));
    }

    fn news_interior(graph: &mut FunctionGraph, block: BlockId, item: LowLevelType) -> Variable {
        let p = graph
            .push_op_var(
                block,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior(&p, item);
        p
    }

    #[test]
    fn two_interior_mallocs_with_different_concretetypes_are_kept() {
        let mut graph = FunctionGraph::new("two_interior");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let t = graph.create_block();
        let f = graph.create_block();
        let (m, m_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, t, vec![], f, vec![]);
        let p1 = news_interior(&mut graph, t, LowLevelType::Signed);
        graph.set_goto(t, m, vec![p1]);
        let p2 = news_interior(&mut graph, f, LowLevelType::Float);
        graph.set_goto(f, m, vec![p2]);
        let v = m_args[0].clone();
        let r = graph
            .push_op_var(
                m,
                OpKind::FieldRead {
                    base: v,
                    field: FieldDescriptor::new("ptr", Some("Interior".into())),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(m, Some(r));
        let n = remove_simple_mallocs(&mut graph, &|_| None, &|_| false);
        assert_eq!(n, 0);
        let news: Vec<_> = graph
            .iter_block_ops()
            .filter(|(_, op)| matches!(&op.kind, OpKind::New { .. }))
            .collect();
        assert_eq!(
            news.len(),
            2,
            "Interior mallocs with different concretetypes are kept"
        );
    }

    #[test]
    fn bool_field_unread_zero_default_is_const_bool_false() {
        fn layout_flag(name: &str) -> Option<MallocStructLayout> {
            if name == "S" {
                Some(MallocStructLayout::from_fields(
                    [("flag".to_string(), ValueType::Bool)],
                    false,
                ))
            } else {
                None
            }
        }
        let mut graph = FunctionGraph::new("bool_zero");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: FieldDescriptor::new("flag", Some("S".into())),
                    ty: ValueType::Bool,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_flag, &|_| false);
        assert!(n >= 1);
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        assert!(
            matches!(read, Some(OpKind::ConstBool(false))),
            "Bool field zero default is ConstBool(false), got {read:?}"
        );
    }

    #[test]
    fn unsigned_field_crossing_a_link_stamps_the_inputarg() {
        fn layout_u(name: &str) -> Option<MallocStructLayout> {
            if name == "S" {
                Some(MallocStructLayout::from_fields(
                    [("a".to_string(), ValueType::Unsigned)],
                    false,
                ))
            } else {
                None
            }
        }
        let mut graph = FunctionGraph::new("unsigned_link");
        let entry = graph.startblock;
        let x = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "x".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, x.clone());
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Value(x.clone()),
                ty: ValueType::Unsigned,
            },
            false,
        );
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let v = b_args[0].clone();
        graph.set_goto(entry, b, vec![p]);
        let r = graph
            .push_op_var(
                b,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Unsigned,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(b, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_u, &|_| false);
        assert!(n >= 1);
        let target = graph.block(entry).exits[0].target;
        assert_eq!(
            graph.block(target).inputargs[0].concretetype(),
            Some(LowLevelType::Unsigned)
        );
    }

    #[test]
    fn unread_ref_field_zero_default_is_null() {
        fn layout_ref(name: &str) -> Option<MallocStructLayout> {
            if name == "S" {
                Some(MallocStructLayout::from_fields(
                    [("a".to_string(), ValueType::Ref(None))],
                    false,
                ))
            } else {
                None
            }
        }
        let mut graph = FunctionGraph::new("ref_zero");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Ref(Some("T".into())),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_ref, &|_| false);
        assert!(n >= 1);
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        assert!(
            matches!(read, Some(OpKind::ConstRefNull)),
            "Ref field zero default is null, got {read:?}"
        );
        let transformed = crate::codewriter::jtransform::transform_graph(
            &graph,
            &crate::codewriter::jtransform::GraphTransformConfig::default(),
        );
        assert!(
            transformed
                .graph
                .iter_block_ops()
                .any(|(_, op)| matches!(&op.kind, OpKind::ConstRefNull))
        );
    }

    #[test]
    fn handle_unreachable_emits_debug_fatalerror() {
        let mut graph = FunctionGraph::new("unreachable_field");
        let layout = |_: &str| None;
        let is_raw = |_: &str| false;
        let remover = LLTypeMallocRemover::new(&layout, &is_raw);
        let result = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let ops = remover.handle_unreachable(&mut graph, Some(result.clone()), &ValueType::Int);
        match ops.as_slice() {
            [
                SpaceOperation {
                    result: Some(msg),
                    kind: OpKind::ConstStr(s),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::LoweredBlackholeOp { opname, args },
                },
                SpaceOperation {
                    result: Some(defined),
                    kind: OpKind::ConstInt(0),
                },
            ] => {
                assert_eq!(s, b"unreachable operation (from malloc.py)");
                assert_eq!(opname, "debug_fatalerror");
                assert_eq!(args.as_slice(), [LinkArg::Value(msg.clone())]);
                assert_eq!(defined, &result);
            }
            other => panic!("debug_fatalerror takes a ConstStr rstr pointer, got {other:?}"),
        }
    }

    fn layout_wrapper(name: &str) -> Option<MallocStructLayout> {
        if name == "W_TextIOWrapper" {
            Some(MallocStructLayout::from_fields(
                [
                    ("decoded".to_string(), ValueType::Int),
                    ("state".to_string(), ValueType::Int),
                ],
                false,
            ))
        } else {
            None
        }
    }

    fn stamp_wrapper_concretetype(result: &Variable) {
        let mut parent_fieldnames = IndexMap::new();
        parent_fieldnames.insert(
            ConstValue::byte_str("inst_ob_type"),
            ConstValue::byte_str("ob_type"),
        );
        let parent = Struct::gc_with_hints(
            "pyobject::PyObject",
            vec![("inst_ob_type".into(), LowLevelType::Signed)],
            vec![(
                "fieldnames".into(),
                ConstValue::Dict(Arc::new(parent_fieldnames)),
            )],
        );
        let decoded = Struct::new("DecodeBuffer", vec![("pos".into(), LowLevelType::Signed)]);
        let mut wrapper_fieldnames = IndexMap::new();
        wrapper_fieldnames.insert(
            ConstValue::byte_str("inst_decoded.pos"),
            ConstValue::byte_str("decoded.pos"),
        );
        let wrapper = Struct::gc_with_hints(
            "W_TextIOWrapper",
            vec![
                ("super".into(), LowLevelType::Struct(Box::new(parent))),
                (
                    "inst_decoded".into(),
                    LowLevelType::Struct(Box::new(decoded)),
                ),
                ("inst_decoded.pos".into(), LowLevelType::Signed),
            ],
            vec![(
                "fieldnames".into(),
                ConstValue::Dict(Arc::new(wrapper_fieldnames)),
            )],
        );
        let fwd = ForwardReference::gc();
        fwd.r#become(LowLevelType::Struct(Box::new(wrapper)))
            .unwrap();
        result.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::ForwardReference(fwd),
        }))));
    }

    #[test]
    fn malloc_nested_concretetype_fields_are_inlined() {
        let mut graph = FunctionGraph::new("nested_concretetype");
        let entry = graph.startblock;
        let x = input_int(&mut graph, entry, "x");
        let y = input_int(&mut graph, entry, "y");
        let p = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "W_TextIOWrapper".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_wrapper_concretetype(&p);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: FieldDescriptor::new("ob_type", Some("pyobject::PyObject".into())),
                value: LinkArg::Value(x.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: FieldDescriptor::new("decoded.pos", Some("W_TextIOWrapper".into())),
                value: LinkArg::Value(y.clone()),
                ty: ValueType::Int,
            },
            false,
        );
        let r_ob = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p.clone(),
                    field: FieldDescriptor::new("ob_type", Some("pyobject::PyObject".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let r_pos = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: FieldDescriptor::new("decoded.pos", Some("W_TextIOWrapper".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_ob.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_wrapper, &|_| false);
        assert!(n >= 1);
        assert!(
            graph
                .iter_block_ops()
                .all(|(_, op)| !matches!(&op.kind, OpKind::New { .. })),
            "malloc is gone"
        );
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                &op.kind,
                OpKind::LoweredBlackholeOp { opname, .. } if opname == "debug_fatalerror"
            )),
            "nested field access is not unreachable"
        );
        let read_ob = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r_ob))
            .map(|(_, op)| &op.kind);
        match read_ob {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &x);
            }
            other => panic!("ob_type read should be same_as of the stored value, got {other:?}"),
        }
        let read_pos = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r_pos))
            .map(|(_, op)| &op.kind);
        match read_pos {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &y);
            }
            other => {
                panic!("decoded.pos read should be same_as of the stored value, got {other:?}")
            }
        }
    }

    #[test]
    fn non_instance_struct_keeps_literal_super_and_inst_names() {
        let st = Struct::gc(
            "LiteralNames",
            vec![
                ("super".into(), LowLevelType::Signed),
                ("inst_x".into(), LowLevelType::Bool),
            ],
        );
        let mut names = Vec::new();
        let mut field_ty = HashMap::new();
        let mut field_lltype = HashMap::new();
        assert!(collect_instance_fields(
            &st,
            &mut names,
            &mut field_ty,
            &mut field_lltype
        ));
        assert_eq!(names, ["super", "inst_x"]);
        assert_eq!(field_ty.get("super"), Some(&ValueType::Int));
        assert_eq!(field_ty.get("inst_x"), Some(&ValueType::Bool));
        assert_eq!(field_lltype.get("super"), Some(&LowLevelType::Signed));
        assert_eq!(field_lltype.get("inst_x"), Some(&LowLevelType::Bool));
    }

    #[test]
    fn non_first_inlined_struct_field_is_dropped_not_recursed() {
        let nested = Struct::new("Nested", vec![("x".into(), LowLevelType::Signed)]);
        let st = Struct::gc(
            "Outer",
            vec![
                ("head".into(), LowLevelType::Signed),
                ("nested".into(), LowLevelType::Struct(Box::new(nested))),
            ],
        );
        let mut names = Vec::new();
        let mut field_ty = HashMap::new();
        let mut field_lltype = HashMap::new();
        assert!(collect_instance_fields(
            &st,
            &mut names,
            &mut field_ty,
            &mut field_lltype
        ));
        assert_eq!(names, ["head"]);
        assert!(!field_ty.contains_key("x"));
        assert!(!field_lltype.contains_key("x"));
    }

    #[test]
    fn non_first_inlined_struct_field_access_keeps_malloc() {
        let nested = Struct::new("Nested", vec![("x".into(), LowLevelType::Signed)]);
        let st = Struct::gc(
            "S",
            vec![
                ("head".into(), LowLevelType::Signed),
                ("nested".into(), LowLevelType::Struct(Box::new(nested))),
            ],
        );
        let mut graph = FunctionGraph::new("nested_substruct_access");
        let entry = graph.startblock;
        let value = input_int(&mut graph, entry, "value");
        let p = news(&mut graph, entry);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        let field = FieldDescriptor::new("nested.x", Some("S".into()));
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field.clone(),
                value: LinkArg::Value(value),
                ty: ValueType::Int,
            },
            false,
        );
        let result = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field,
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result));

        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph));
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            &op.kind,
            OpKind::LoweredBlackholeOp { opname, .. } if opname == "debug_fatalerror"
        )));
    }

    #[test]
    fn same_name_in_equivalent_substruct_and_outer_keeps_malloc() {
        let inner = Struct::gc("Inner", vec![("x".into(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "Outer",
            vec![
                ("inner".into(), LowLevelType::Struct(Box::new(inner))),
                ("x".into(), LowLevelType::Signed),
            ],
        );
        fn layout_outer(name: &str) -> Option<MallocStructLayout> {
            if name == "Outer" {
                Some(MallocStructLayout::from_fields(
                    [("x".to_string(), ValueType::Int)],
                    false,
                ))
            } else {
                None
            }
        }
        let mut graph = FunctionGraph::new("same_name_substruct_and_outer");
        let entry = graph.startblock;
        let value = input_int(&mut graph, entry, "value");
        let p = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Outer".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(outer),
        }))));
        let field = FieldDescriptor::new("x", Some("Outer".into()));
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field.clone(),
                value: LinkArg::Value(value),
                ty: ValueType::Int,
            },
            false,
        );
        let result = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field,
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result));

        let n = remove_simple_mallocs(&mut graph, &layout_outer, &|_| false);
        assert_eq!(n, 0);
        assert!(
            graph
                .iter_block_ops()
                .any(|(_, op)| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Outer")),
            "malloc is kept"
        );
    }

    #[test]
    fn provider_miss_with_gcstruct_concretetype_keeps_malloc() {
        let mut graph = FunctionGraph::new("provider_miss_gcstruct");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let st = Struct::gc("S", vec![("a".into(), LowLevelType::Signed)]);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        let result = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result));

        let n = remove_simple_mallocs(&mut graph, &|_| None, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph));
    }

    #[test]
    fn malloc_unknown_field_key_is_kept() {
        let mut graph = FunctionGraph::new("unknown_field");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let st = Struct::gc("S", vec![("a".into(), LowLevelType::Signed)]);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: FieldDescriptor::new("missing", Some("S".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r));
        // The concretetype layout has no such flattened key, so the access
        // keeps the malloc instead of becoming `debug_fatalerror`.
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(has_new(&graph));
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            &op.kind,
            OpKind::LoweredBlackholeOp { opname, .. } if opname == "debug_fatalerror"
        )));
    }

    /// FIELDTYPE is `Float`; both FieldWrite and FieldRead advertise
    /// `Ref`, so a last-wins overlay of `info.variables` would always
    /// stamp `Ref` onto the exploded var. The stored value is `Float`.
    /// `malloc.py LLTypeMallocRemover.flatten` keeps FIELDTYPE.
    #[test]
    fn malloc_float_field_keeps_fieldtype_kind_when_op_ty_is_ref() {
        fn layout_ratio(name: &str) -> Option<MallocStructLayout> {
            if name == "S" {
                Some(MallocStructLayout::from_fields(
                    [("b2cratio".to_string(), ValueType::Float)],
                    false,
                ))
            } else {
                None
            }
        }
        let field = FieldDescriptor::new("b2cratio", Some("S".into()));
        let mut graph = FunctionGraph::new("float_field_kind");
        let entry = graph.startblock;
        let x = input_float(&mut graph, entry, "x");
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field.clone(),
                value: LinkArg::Value(x.clone()),
                ty: ValueType::Ref(None),
            },
            false,
        );
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let v = b_args[0].clone();
        graph.set_goto(entry, b, vec![p]);
        let r = graph
            .push_op_var(
                b,
                OpKind::FieldRead {
                    base: v,
                    field,
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(b, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_ratio, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        let link = &graph.block(entry).exits[0];
        let target = link.target;
        assert_eq!(link.args.len(), graph.block(target).inputargs.len());
        assert_eq!(
            link.args[0].as_variable(),
            Some(&x),
            "stored Float field is threaded as a link arg"
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&graph.block(target).inputargs[0]),
            ConcreteType::Float,
            "exploded field var keeps FIELDTYPE Float, not FieldWrite.ty Ref"
        );
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        match read {
            Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
                assert_eq!(operand, &graph.block(target).inputargs[0]);
            }
            other => panic!("read should be same_as of the threaded inputarg, got {other:?}"),
        }
    }

    #[test]
    fn conflicting_same_bank_op_types_keep_provider_fieldtype() {
        let mut graph = FunctionGraph::new("conflicting_same_bank_types");
        let entry = graph.startblock;
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "value".into(),
                    ty: ValueType::Bool,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        value.set_concretetype(Some(LowLevelType::Bool));
        graph.push_inputarg_var(entry, value.clone());
        let p = news(&mut graph, entry);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Value(value.clone()),
                ty: ValueType::Bool,
            },
            false,
        );
        let (target, args) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, target, vec![p]);
        let result = graph
            .push_op_var(
                target,
                OpKind::FieldRead {
                    base: args[0].clone(),
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(target, Some(result));

        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert_eq!(
            graph.block(target).inputargs[0].concretetype(),
            Some(LowLevelType::Signed),
            "conflicting Bool/Int observations keep provider FIELDTYPE Int"
        );
    }

    #[test]
    fn malloc_unused_signedlonglonglong_field_uses_int128_zero() {
        let mut graph = FunctionGraph::new("unused_int128_field");
        let entry = graph.startblock;
        let value = input_int(&mut graph, entry, "value");
        let p = news(&mut graph, entry);
        let st = Struct::gc(
            "S",
            vec![
                ("wide".into(), LowLevelType::SignedLongLongLong),
                ("a".into(), LowLevelType::Signed),
            ],
        );
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: p.clone(),
                field: field_a(),
                value: LinkArg::Value(value),
                ty: ValueType::Int,
            },
            false,
        );
        let (target, args) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, target, vec![p]);
        let r = graph
            .push_op_var(
                target,
                OpKind::FieldRead {
                    base: args[0].clone(),
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(target, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(
            crate::model::try_getkind(&LowLevelType::SignedLongLongLong, true, true, true).ok(),
            None
        );
        assert!(n >= 1);
        assert!(!has_new(&graph));
        let wide_default = &graph.block(entry).exits[0].args[0];
        assert!(matches!(
            wide_default,
            LinkArg::Const(Constant {
                value: ConstValue::Int128(0),
                concretetype: Some(LowLevelType::SignedLongLongLong),
                ..
            })
        ));
    }

    #[test]
    fn malloc_gcstruct_rtti_destructor_is_kept() {
        let mut struct_ty = LowLevelType::Struct(Box::new(Struct::gc_rtti(
            "S",
            vec![("a".into(), LowLevelType::Signed)],
        )));
        let self_ptr_t = Ptr::from_container_type(struct_ty.clone()).unwrap();
        let destr = functionptr(
            FuncType {
                args: vec![LowLevelType::Ptr(Box::new(self_ptr_t))],
                result: LowLevelType::Void,
            },
            "destr",
            None,
            Some("<destr>".to_string()),
        );
        attachRuntimeTypeInfo_with_ptrs(&mut struct_ty, None, Some(destr)).unwrap();
        let mut graph = FunctionGraph::new("rtti_dtor");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(struct_ty).unwrap(),
        ))));
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        assert!(
            has_new(&graph),
            "RTTI destructor_funcptr keeps the malloc when the provider flag is false"
        );
    }

    #[test]
    fn malloc_objectptr_stamp_uses_provider_layout() {
        let mut graph = FunctionGraph::new("objectptr_stamp");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        p.set_concretetype(Some(OBJECTPTR.clone()));
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                &op.kind,
                OpKind::LoweredBlackholeOp { opname, .. } if opname == "debug_fatalerror"
            )),
            "provider layout for S supplies field a"
        );
        let read = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r))
            .map(|(_, op)| &op.kind);
        assert!(
            matches!(read, Some(OpKind::ConstInt(0))),
            "unread provider field is the zero default, got {read:?}"
        );
    }

    #[test]
    fn two_owners_stamped_objectptr_are_kept() {
        let mut graph = FunctionGraph::new("two_owners_objectptr");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let t = graph.create_block();
        let f = graph.create_block();
        let (m, m_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, t, vec![], f, vec![]);
        let p1 = news(&mut graph, t);
        p1.set_concretetype(Some(OBJECTPTR.clone()));
        graph.set_goto(t, m, vec![p1]);
        let p2 = graph
            .push_op_var(
                f,
                OpKind::New {
                    owner: "T".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        p2.set_concretetype(Some(OBJECTPTR.clone()));
        graph.set_goto(f, m, vec![p2]);
        let v = m_args[0].clone();
        let r = graph
            .push_op_var(
                m,
                OpKind::FieldRead {
                    base: v,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(m, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert_eq!(n, 0);
        let news: Vec<_> = graph
            .iter_block_ops()
            .filter(|(_, op)| matches!(&op.kind, OpKind::New { .. }))
            .collect();
        assert_eq!(news.len(), 2, "two owners stamped OBJECTPTR are kept");
    }

    #[test]
    fn same_owner_own_gcstruct_and_objectptr_creation_points_are_removed() {
        let mut graph = FunctionGraph::new("same_owner_mixed_stamps");
        let entry = graph.startblock;
        let cond = input_int(&mut graph, entry, "cond");
        let value = input_int(&mut graph, entry, "value");
        let t = graph.create_block();
        let f = graph.create_block();
        let (merge, merge_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, t, vec![], f, vec![]);

        let own_struct = Struct::gc("S", vec![("a".into(), LowLevelType::Signed)]);
        let p1 = news(&mut graph, t);
        p1.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(own_struct),
        }))));
        graph.set_goto(t, merge, vec![p1]);

        let p2 = news(&mut graph, f);
        p2.set_concretetype(Some(OBJECTPTR.clone()));
        graph.set_goto(f, merge, vec![p2]);

        let merged = merge_args[0].clone();
        graph.push_op_var(
            merge,
            OpKind::FieldWrite {
                base: merged.clone(),
                field: field_a(),
                value: LinkArg::Value(value),
                ty: ValueType::Int,
            },
            false,
        );
        let result = graph
            .push_op_var(
                merge,
                OpKind::FieldRead {
                    base: merged,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(merge, Some(result));

        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph));
    }

    #[test]
    fn char_and_raw_ptr_unread_keep_exact_lltype_and_prior_result() {
        let raw_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::new(
                "RawPointee",
                vec![("x".into(), LowLevelType::Signed)],
            )),
        }));
        let st = Struct::gc(
            "S",
            vec![
                ("ch".into(), LowLevelType::Char),
                ("p".into(), raw_ptr.clone()),
            ],
        );
        let mut graph = FunctionGraph::new("char_raw_ptr");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        let r_ch = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p.clone(),
                    field: FieldDescriptor::new("ch", Some("S".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let r_p = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: FieldDescriptor::new("p", Some("S".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let prior_ch = r_ch.concretetype();
        let prior_p = r_p.concretetype();
        graph.set_return(entry, Some(r_ch.clone()));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(!has_new(&graph), "malloc is gone");
        assert_eq!(r_ch.concretetype(), prior_ch);
        assert_eq!(r_p.concretetype(), prior_p);
        let read_ch = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r_ch))
            .map(|(_, op)| &op.kind);
        match read_ch {
            Some(OpKind::LoweredBlackholeOp { opname, args }) if opname == "int_copy" => {
                match args.as_slice() {
                    [LinkArg::Const(c)] => {
                        assert_eq!(c.concretetype, Some(LowLevelType::Char));
                        assert_eq!(c.value, ConstValue::ByteStr(vec![0]));
                    }
                    other => panic!("Char default is a Char-typed Constant, got {other:?}"),
                }
            }
            other => panic!("Char unread is int_copy of the default Constant, got {other:?}"),
        }
        let read_p = graph
            .iter_block_ops()
            .find(|(_, op)| op.result.as_ref() == Some(&r_p))
            .map(|(_, op)| &op.kind);
        match read_p {
            Some(OpKind::LoweredBlackholeOp { opname, args }) if opname == "int_copy" => {
                match args.as_slice() {
                    [LinkArg::Const(c)] => {
                        assert_eq!(c.concretetype, Some(raw_ptr));
                        match &c.value {
                            ConstValue::LLPtr(ptr) => assert!(!ptr.nonzero()),
                            other => panic!("raw pointer default is a null LLPtr, got {other:?}"),
                        }
                    }
                    other => panic!("raw pointer default is a typed Constant, got {other:?}"),
                }
            }
            other => {
                panic!("raw pointer unread is int_copy of the default Constant, got {other:?}")
            }
        }
    }

    #[test]
    fn malloc_longfloat_field_keeps_when_getkind_rejects() {
        let mut graph = FunctionGraph::new("longfloat_field");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        let st = Struct::gc("S", vec![("a".into(), LowLevelType::LongFloat)]);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(st),
        }))));
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Float,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        if crate::model::try_getkind(&LowLevelType::LongFloat, true, true, true).is_err() {
            assert_eq!(n, 0);
            assert!(
                has_new(&graph),
                "oversized LongFloat FIELDTYPE keeps the malloc"
            );
        } else {
            assert!(n >= 1);
            assert!(
                !has_new(&graph),
                "host-sized LongFloat FIELDTYPE is inlined"
            );
        }
    }

    #[test]
    fn null_destructor_funcptr_is_not_a_dtor() {
        let mut struct_ty = LowLevelType::Struct(Box::new(Struct::gc_rtti(
            "S",
            vec![("a".into(), LowLevelType::Signed)],
        )));
        let self_ptr_t = Ptr::from_container_type(struct_ty.clone()).unwrap();
        let null_destr = nullptr(LowLevelType::Func(Box::new(FuncType {
            args: vec![LowLevelType::Ptr(Box::new(self_ptr_t))],
            result: LowLevelType::Void,
        })))
        .unwrap();
        attachRuntimeTypeInfo_with_ptrs(&mut struct_ty, None, Some(null_destr)).unwrap();
        let mut graph = FunctionGraph::new("null_rtti_dtor");
        let entry = graph.startblock;
        let p = news(&mut graph, entry);
        p.set_concretetype(Some(LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(struct_ty).unwrap(),
        ))));
        let r = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: p,
                    field: field_a(),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r));
        let n = remove_simple_mallocs(&mut graph, &layout_s, &|_| false);
        assert!(n >= 1);
        assert!(
            !has_new(&graph),
            "a null destructor_funcptr is not a destructor"
        );
    }
}
