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

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::flowspace::model::{ConstValue, Constant, GraphRef, Variable};
use crate::model::{
    BlockId, CallTarget, ConcreteType, ExitSwitch, FunctionGraph, LinkArg, OpKind, SpaceOperation,
    ValueType,
};
use crate::tool::algo::unionfind::{UnionFind, UnionFindInfo};
use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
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
    variables: HashSet<(BlockId, Variable)>,
    creationpoints: HashSet<CreationPoint>,
    usepoints: HashSet<UsePoint>,
}

impl LifeTime {
    fn new(args: (BlockId, Variable)) -> Self {
        let mut variables = HashSet::new();
        variables.insert(args);
        Self {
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
/// (`malloc.py LLTypeMallocRemover.SUBSTRUCT_ACCESS`) are not represented
/// on this graph; `SUBSTRUCT_OPS` is empty.
struct LLTypeMallocRemover<'a> {
    layout: &'a dyn Fn(&str) -> Option<MallocStructLayout>,
    flatnames: Vec<String>,
    flatconstants: HashMap<String, LinkArg>,
    needsubmallocs: Vec<String>,
    newvarstype: HashMap<String, ValueType>,
    accessed_substructs: HashSet<String>,
    newops: Vec<SpaceOperation>,
}

impl<'a> LLTypeMallocRemover<'a> {
    fn new(layout: &'a dyn Fn(&str) -> Option<MallocStructLayout>) -> Self {
        Self {
            layout,
            flatnames: Vec::new(),
            flatconstants: HashMap::new(),
            needsubmallocs: Vec::new(),
            newvarstype: HashMap::new(),
            accessed_substructs: HashSet::new(),
            newops: Vec::new(),
        }
    }

    /// `malloc.py LLTypeMallocRemover.check_malloc`: `OpKind::New` is the
    /// GC `malloc` flavour. `RawMalloc`, `NewWithVtable`, arrays,
    /// `NewTuple`, and `NewList` are not candidates.
    fn check_malloc(&self, op: &SpaceOperation) -> bool {
        matches!(op.kind, OpKind::New { .. })
    }

    fn recreate_malloc(&self, owner: &str, result: Variable) -> SpaceOperation {
        SpaceOperation {
            result: Some(result),
            kind: OpKind::New {
                owner: owner.to_string(),
                owner_id: None,
            },
        }
    }

    fn get_struct(&self, owner: &str, result: &Variable) -> Option<MallocStructLayout> {
        (self.layout)(owner).or_else(|| interior_struct_layout(result))
    }

    fn visit_substruct_op(
        &self,
        _union: &mut impl FnMut(BlockId, &Variable, BlockId, &Variable),
        _block: BlockId,
        _op: &SpaceOperation,
    ) -> bool {
        false
    }

    fn do_substruct_access(&mut self, op: &SpaceOperation) {
        if let OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } = &op.kind {
            self.accessed_substructs.insert(field.name.clone());
        }
    }

    fn union_wrapper(&self, _s: &MallocStructLayout) -> bool {
        false
    }

    fn rtti_dtor(&self, s: &MallocStructLayout) -> bool {
        s.has_destructor
    }

    fn equivalent_substruct(&self, _s: &MallocStructLayout, _fieldname: &str) -> bool {
        false
    }

    /// `malloc.py LLTypeMallocRemover.flatten`. Primitive and pointer
    /// fields only; this graph has no inlined substructure ops, so
    /// `needsubmallocs` stays empty.
    fn flatten(&mut self, s: &MallocStructLayout) {
        self.flatnames.clear();
        self.flatconstants.clear();
        self.needsubmallocs.clear();
        self.newvarstype.clear();
        let mut start = 0;
        if let Some(first) = s.names.first()
            && self.equivalent_substruct(s, first)
        {
            start = 1;
        }
        for name in s.names.iter().skip(start) {
            if self.accessed_substructs.contains(name) {
                self.needsubmallocs.push(name.clone());
                self.flatnames.push(name.clone());
                if let Some(ty) = s.field_ty.get(name) {
                    self.newvarstype.insert(name.clone(), ty.clone());
                }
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

    /// Model graph has no `debug_fatalerror`
    /// (`malloc.py LLTypeMallocRemover.handle_unreachable`); emit the
    /// field's zero default on the original result.
    fn handle_unreachable(&self, result: Option<Variable>, ty: &ValueType) -> SpaceOperation {
        SpaceOperation {
            result,
            kind: zero_opkind(ty),
        }
    }

    fn flowin_op(
        &mut self,
        op: &SpaceOperation,
        vars: &mut HashSet<Variable>,
        newvarsmap: &mut HashMap<String, LinkArg>,
    ) {
        match &op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                let key = self.key_for_field_access(&field.name);
                if !newvarsmap.contains_key(&key) {
                    self.newops
                        .push(self.handle_unreachable(op.result.clone(), ty));
                } else if self.accessed_substructs.contains(&key) {
                    self.newops
                        .push(self.handle_unreachable(op.result.clone(), ty));
                } else {
                    let src = newvarsmap[&key].clone();
                    let Some(result) = op.result.clone() else {
                        return;
                    };
                    self.newops.push(emit_read(result, &src, ty));
                }
            }
            OpKind::ArrayRead { item_ty, .. } => {
                self.newops
                    .push(self.handle_unreachable(op.result.clone(), item_ty));
            }
            OpKind::FieldWrite {
                field, value, ty, ..
            } => {
                let key = self.key_for_field_access(&field.name);
                if !newvarsmap.contains_key(&key) {
                    self.newops
                        .push(self.handle_unreachable(op.result.clone(), ty));
                } else if self.accessed_substructs.contains(&key) {
                    self.newops
                        .push(self.handle_unreachable(op.result.clone(), ty));
                } else {
                    newvarsmap.insert(key, value.clone());
                }
            }
            OpKind::ArrayWrite { .. } => {
                self.newops
                    .push(self.handle_unreachable(op.result.clone(), &ValueType::Void));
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
                self.flowin_op(&op, vars, map);
            } else if op
                .result
                .as_ref()
                .is_some_and(|result| vars.contains(result))
            {
                assert!(
                    self.check_malloc(&op),
                    "malloc.py BaseMallocRemover.flowin: result in vars is not a malloc"
                );
                let mut progress = true;
                let mut map = self.flatconstants.clone();
                for key in self.needsubmallocs.clone() {
                    let ty = self
                        .newvarstype
                        .get(&key)
                        .cloned()
                        .unwrap_or(ValueType::Ref(None));
                    let v = graph.alloc_value_var_with_type(value_type_to_concrete(&ty));
                    if let OpKind::New { owner, .. } = &op.kind
                        && owner == &key
                    {
                        progress = false;
                    }
                    self.newops.push(self.recreate_malloc(&key, v.clone()));
                    map.insert(key, LinkArg::Value(v));
                }
                *count += usize::from(progress);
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
        let mut lifetimes: UnionFind<(BlockId, Variable), LifeTime> =
            UnionFind::new(|k: &(BlockId, Variable)| LifeTime::new(k.clone()));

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
                if is_substruct_op(&opname)
                    && self.visit_substruct_op(
                        &mut |b1, v1, b2, v2| {
                            lifetimes.union((b1, v1.clone()), (b2, v2.clone()));
                        },
                        node.id,
                        op,
                    )
                {
                    continue;
                }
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
                let mut duplicate_info: HashSet<(BlockId, Variable)> = HashSet::new();
                let target_args = graph.block(link.target).inputargs.clone();
                for (i, arg) in link.args.iter().enumerate() {
                    let Some(dest) = target_args.get(i).cloned() else {
                        continue;
                    };
                    union_vars(&mut lifetimes, prev, arg, link.target, dest);
                    if let Some(var) = arg.as_variable() {
                        let rep = lifetimes.find_rep((prev, var.clone()));
                        let many_creations = lifetimes
                            .get(&(prev, var.clone()))
                            .is_some_and(|info| info.creationpoints.len() > 1);
                        if duplicate_info.contains(&rep) && many_creations {
                            set_use_point(&mut lifetimes, prev, var.clone(), UsePoint::NonOp);
                        } else {
                            duplicate_info.insert(rep);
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
        let mut lltypes: HashSet<String> = HashSet::new();
        let mut mallocs: Vec<(String, Variable)> = Vec::new();
        for cp in &info.creationpoints {
            match cp {
                CreationPoint::Malloc { owner, result } => {
                    if !self.inline_type(owner) {
                        return 0;
                    }
                    lltypes.insert(owner.clone());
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
            .into_iter()
            .next()
            .expect("one lltype comes from a malloc creation point");
        // `get_struct` needs one result for the Interior concretetype
        // fallback; any creation point's result works (they share one type).
        let Some(s) = self.get_struct(&owner, &result) else {
            // `malloc.py LLTypeMallocRemover.flatten` needs `STRUCT._names`.
            return 0;
        };

        self.accessed_substructs.clear();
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
                        self.do_substruct_access(&SpaceOperation {
                            result: None,
                            kind: OpKind::ConstNone,
                        });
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
        if self.union_wrapper(&s) {
            return 0;
        }

        self.flatten(&s);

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
                            let newvar =
                                graph.alloc_value_var_with_type(value_type_to_concrete(&ty));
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
) -> usize {
    LLTypeMallocRemover::new(layout).remove_simple_mallocs(graph)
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

fn value_type_from_lltype(ty: &LowLevelType) -> ValueType {
    match crate::model::try_getkind(ty, true, true, true) {
        Ok(ConcreteType::Signed) => ValueType::Int,
        Ok(ConcreteType::GcRef) => ValueType::Ref(None),
        Ok(ConcreteType::Float) => ValueType::Float,
        Ok(ConcreteType::Void) => ValueType::Void,
        Ok(ConcreteType::Unknown) | Err(_) => ValueType::Int,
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
    LinkArg::Const(Constant::new(value))
}

fn const_value_to_opkind(value: &ConstValue, ty: &ValueType) -> OpKind {
    match value {
        ConstValue::Int(i) => OpKind::ConstInt(*i),
        ConstValue::UInt(u) => OpKind::ConstUInt(*u),
        ConstValue::Bool(b) => OpKind::ConstBool(*b),
        ConstValue::Float(f) => OpKind::ConstFloat(*f),
        ConstValue::SingleFloat(f) => OpKind::ConstSingleFloat(*f),
        ConstValue::Int128(i) => OpKind::ConstInt128(*i),
        ConstValue::UInt128(u) => OpKind::ConstUInt128(*u),
        ConstValue::None => match ty {
            ValueType::Void => OpKind::ConstNone,
            _ => OpKind::ConstRefNull,
        },
        _ => zero_opkind(ty),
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
        LinkArg::Const(c) => SpaceOperation {
            result: Some(result),
            kind: const_value_to_opkind(&c.value, ty),
        },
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

fn is_substruct_op(opname: &str) -> bool {
    matches!(opname, "getsubstruct" | "direct_fieldptr")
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        assert_eq!(remove_simple_mallocs(&mut graph, &layout_s), 0);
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
        assert_eq!(remove_simple_mallocs(&mut graph, &layout_s), 1);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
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
        let n = remove_simple_mallocs(&mut graph, &layout_s);
        assert_eq!(n, 0);
        let news: Vec<_> = graph
            .iter_block_ops()
            .filter(|(_, op)| matches!(&op.kind, OpKind::New { .. }))
            .collect();
        assert_eq!(news.len(), 2, "mallocs of two owners are kept");
    }
}
