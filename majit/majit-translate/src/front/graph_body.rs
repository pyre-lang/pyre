//! On-demand construction of a funcobj's lowered body.
//!
//! `translator.py buildflowgraph(func)` builds a function's flow graph
//! from the function object when a consumer first asks for it, and
//! `description.py FunctionDesc.cachedgraph` is that consumer: a
//! cache miss builds, a hit returns.  Nothing in upstream builds every
//! reachable function's graph up front — `translator.graphs` *is* the set
//! that demand has already reached.
//!
//! Pyre's funcobjs are Charon-extracted `FunDecl`s rather than Python
//! function objects, so the analogue of "build the flow graph from the
//! function object" is "lower the `FunDecl` from the LLBC it came from".
//! That requires the LLBC set to stay alive past the whole-program build,
//! which is what a [`GraphBodyProvider`] owns.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::{Rc, Weak};

use crate::front::clause_spec::{CrateView, CrossCrateLookup};

use majit_charon_reader::Llbc;

use crate::codewriter::call::{DeclaredFuncObj, FuncObjDeclarations, StructLayoutTable};
#[cfg(test)]
use crate::front::mir::LowerError;
use crate::front::mir::{self, CrateLowering, CrateLoweringState, DeclBuildError, GraphStamp};
use crate::front::semantic::{SemanticFunction, SemanticProgram};
use crate::model::{FunctionGraph, GraphKey, LazyGraph};

/// Where a funcobj's body comes from: the LLBC that carries it and the
/// Charon `def_id` that indexes it there (`Llbc::fn_by_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg(test)]
pub(crate) struct GraphBodySource {
    pub llbc_index: u32,
    pub def_id: u64,
}

/// Owns the extracted LLBC set and everything else the lowering reads, so
/// a funcobj's body can be built after the whole-program pass has run.
/// Each funcobj's [`LazyGraph`] holds its crate and the tables, and builds
/// its body from them on first demand.
pub(crate) struct GraphBodyProvider {
    crates: Vec<Rc<ProvidedCrate>>,
    tables: Rc<ProviderTables>,
}

/// What every crate's lowering reads besides its own artefact and state.
///
/// The three `HostStaticAddrs` tables and the error-carrier spec are held
/// owned because [`crate::HostStaticAddrs`] borrows all of them from the
/// caller's frame; the borrowed view is rebuilt per lowering call.
struct ProviderTables {
    jitdriver_receiver_roots: Vec<String>,
    pytypes: Vec<(String, i64)>,
    pytypes_by_struct: Vec<(String, i64)>,
    refs: Vec<(String, i64)>,
    ref_kinds: Vec<(String, crate::StaticRefKind)>,
    /// Owned [`crate::HostStaticAddrs::memo`] rows:
    /// `(callee, receiver, args, result, encoded pairing name)`.
    memo: Vec<(String, String, Vec<OwnedMemoArg>, i64, String)>,
    int_values: Vec<(String, i64)>,
    error_carrier: crate::OwnedErrorCarrierSpec,
    scalar_field_stores: Vec<OwnedScalarFieldStore>,
    /// The funcobj hint attributes harvested across the whole input; every
    /// crate's headers read them ([`CrateLoweringState`]).
    func_hints: HashMap<String, Vec<String>>,
    /// Where the funcobjs declared apart from a crate's program go: the
    /// clause specializations, each declared when the body whose call names
    /// it is built (`specialize.py default_specialize` runs as the annotator
    /// reaches the call).
    declarations: FuncObjDeclarations,
    /// Where every crate logs a declaration whose body did not lower; the
    /// pipeline reports it once the bodies it builds are built.
    skipped: mir::LoweringSkips,
    /// Artefacts of this program, held as `Weak` so a crate's state can
    /// point at the same registry without an `Rc` cycle. Identity of a
    /// FunDecl across artefacts is its `name_path` (`bookkeeper.py`
    /// `getdesc` / `FunctionDesc.cachedgraph` on the defining funcobj).
    cross: Rc<CrossCrateSpec>,
    /// One live layout table for the translation (`descr.py` `get_size_descr`).
    struct_layouts: StructLayoutTable,
    /// Driver `specialize:memo` evaluator (`specialize.py memo` `func(*args)`).
    /// Owned because [`crate::HostStaticAddrs::memo_host_call`] borrows the
    /// caller's frame; demanded bodies rebuild that view per lowering.
    memo_host_call: Option<crate::flowspace::model::HostCall>,
    memo_host_call_keys: Vec<crate::parse::CallPath>,
    /// Live freeze nested pointers (`HostStaticAddrs::ptr_fields`).
    ptr_fields: Vec<(i64, String, i64)>,
}

/// Loaded crates of one `GraphBodyProvider`, for Opaque-import
/// specialization (`specialize.py` `default_specialize` / `argtype`).
struct CrossCrateSpec {
    crates: RefCell<Vec<Weak<ProvidedCrate>>>,
}

impl CrossCrateSpec {
    fn register(&self, krate: Weak<ProvidedCrate>) {
        self.crates.borrow_mut().push(krate);
    }

    fn release_clean_mmap_pages(&self) {
        for krate in self.crates.borrow().iter().filter_map(Weak::upgrade) {
            krate.llbc.release_body_cache();
            krate.llbc.release_clean_mmap_pages();
        }
    }
}

impl CrossCrateLookup for CrossCrateSpec {
    // Views carry the registration id; positions in this slice are not identities.
    fn with_crates(&self, f: &mut dyn FnMut(&[CrateView<'_>])) {
        let strong = live_registered(&self.crates.borrow());
        let views: Vec<CrateView<'_>> = strong
            .iter()
            .map(|(id, krate)| CrateView {
                id: *id,
                llbc: &krate.llbc,
                spec: krate.state.spec_queue(),
                binding_graphs: krate.state.binding_graphs(),
                dont_look_inside: krate.state.dont_look_inside(),
            })
            .collect();
        f(&views);
    }
}

/// Live crates with their uncompacted registration ids (`CrossCrateSpec::register`).
fn live_registered<T>(registry: &[Weak<T>]) -> Vec<(usize, Rc<T>)> {
    registry
        .iter()
        .enumerate()
        .filter_map(|(id, w)| w.upgrade().map(|rc| (id, rc)))
        .collect()
}

/// Deliver foreign `addpendingblock`s (`reflowfromposition`) by registration id.
fn deliver_foreign_pending<T, K>(
    registry: &[Weak<T>],
    outbound: impl IntoIterator<Item = (usize, K)>,
    mut deliver: impl FnMut(Rc<T>, K),
) {
    for (crate_id, key) in outbound {
        let Some(target) = registry.get(crate_id).and_then(Weak::upgrade) else {
            // Dead crate: waiter dropped; its graphs are gone with it.
            continue;
        };
        deliver(target, key);
    }
}

/// One lowered crate: its artefact and the lowering state its decls were
/// lowered with.
struct ProvidedCrate {
    llbc: Llbc,
    state: CrateLoweringState,
}

/// Owned mirror of [`crate::ScalarFieldStore`], held for the reason the
/// carrier spec above it is: a demanded body has to lower the declared
/// boundaries the whole-program pass lowered, and the declaration borrows
/// from the caller's frame.
#[derive(Debug)]
struct OwnedScalarFieldStore {
    function_path: String,
    owner_root: String,
    field: String,
    bank: crate::ScalarBank,
}

enum OwnedMemoArg {
    Str(String),
    Int(i128),
    Bool(bool),
}

impl OwnedMemoArg {
    fn from_arg(arg: &crate::MemoArg<'_>) -> Self {
        match arg {
            crate::MemoArg::Str(s) => Self::Str((*s).to_string()),
            crate::MemoArg::Int(n) => Self::Int(*n),
            crate::MemoArg::Bool(b) => Self::Bool(*b),
        }
    }

    fn borrowed(&self) -> crate::MemoArg<'_> {
        match self {
            Self::Str(s) => crate::MemoArg::Str(s.as_str()),
            Self::Int(n) => crate::MemoArg::Int(*n),
            Self::Bool(b) => crate::MemoArg::Bool(*b),
        }
    }
}

impl OwnedScalarFieldStore {
    fn own(store: &crate::ScalarFieldStore<'_>) -> Self {
        Self {
            function_path: store.function_path.to_string(),
            owner_root: store.owner_root.to_string(),
            field: store.field.to_string(),
            bank: store.bank,
        }
    }

    fn borrowed(&self) -> crate::ScalarFieldStore<'_> {
        crate::ScalarFieldStore {
            function_path: &self.function_path,
            owner_root: &self.owner_root,
            field: &self.field,
            bank: self.bank,
        }
    }
}

impl GraphBodyProvider {
    pub(crate) fn new(
        static_addrs: crate::HostStaticAddrs<'_>,
        jitdriver_receiver_roots: &[String],
        func_hints: HashMap<String, Vec<String>>,
        declarations: FuncObjDeclarations,
        skipped: mir::LoweringSkips,
    ) -> Self {
        if let Err(msg) = static_addrs.check_memo_table_invariants() {
            panic!("{msg}");
        }
        let own = |rows: &[(&str, i64)]| -> Vec<(String, i64)> {
            rows.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
        };
        let tables = ProviderTables {
            jitdriver_receiver_roots: jitdriver_receiver_roots.to_vec(),
            pytypes: own(static_addrs.pytypes),
            pytypes_by_struct: own(static_addrs.pytypes_by_struct),
            refs: own(static_addrs.refs),
            ref_kinds: static_addrs
                .ref_kinds
                .iter()
                .map(|(k, kind)| ((*k).to_string(), *kind))
                .collect(),
            memo: static_addrs
                .memo
                .iter()
                .map(|(callee, key, args, result, name)| {
                    (
                        (*callee).to_string(),
                        (*key).to_string(),
                        args.iter().map(OwnedMemoArg::from_arg).collect(),
                        *result,
                        (*name).to_string(),
                    )
                })
                .collect(),
            int_values: own(static_addrs.int_values),
            error_carrier: crate::OwnedErrorCarrierSpec::own(static_addrs.error_carrier),
            scalar_field_stores: static_addrs
                .scalar_field_stores
                .iter()
                .map(OwnedScalarFieldStore::own)
                .collect(),
            func_hints,
            declarations,
            skipped,
            cross: Rc::new(CrossCrateSpec {
                crates: RefCell::new(Vec::new()),
            }),
            struct_layouts: Default::default(),
            memo_host_call: static_addrs.memo_host_call.cloned(),
            memo_host_call_keys: static_addrs.memo_host_call_keys.to_vec(),
            ptr_fields: static_addrs
                .ptr_fields
                .iter()
                .map(|(parent, field, child)| (*parent, (*field).to_string(), *child))
                .collect(),
        };
        let tables = Rc::new(tables);
        let cross = Rc::downgrade(&tables.cross);
        tables.declarations.set_release_mmap_hook(move || {
            if let Some(cross) = cross.upgrade() {
                cross.release_clean_mmap_pages();
            }
        });
        Self {
            crates: Vec::new(),
            tables,
        }
    }

    /// Declare the funcobjs of one already-linked artefact and keep it. No
    /// body is built here: each is built when something first asks for its
    /// graph (`description.py FunctionDesc.getgraphs` / `cachedgraph`), and
    /// building one declares the clause specializations it names. The
    /// caller applied
    /// `discover_transparent_scalar_kinds` and `discover_foldable_const_lits`
    /// across the whole set first, and `cross_tombstoned_leaves` is the
    /// duplicate-leaf verdict across that set.
    pub(crate) fn lower_prelinked_crate(
        &mut self,
        mut llbc: Llbc,
        module_paths: &[&str],
        cross_tombstoned_leaves: &HashSet<String>,
        gc_struct_ids: &HashSet<majit_ir::descr::StructId>,
        raw_alloc_flavor_structs: &HashSet<String>,
    ) -> SemanticProgram {
        mir::retype_paired_raw_owned_root_guard_fields(&mut llbc);
        let module_filter = mir::normalize_module_filter(module_paths);
        let paint_tombstones =
            mir::prelink_crate(&llbc, cross_tombstoned_leaves, raw_alloc_flavor_structs);
        let mut state = CrateLoweringState::new(
            &llbc,
            &paint_tombstones,
            self.tables.func_hints.clone(),
            self.tables.skipped.clone(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
            None,
            None,
            self.tables.struct_layouts.clone(),
            &self
                .crates
                .iter()
                .map(|prev| prev.state.struct_fields())
                .collect::<Vec<_>>(),
        );
        for prev in &self.crates {
            state.absorb_raw_alloc_flavor_structs(prev.state.raw_alloc_flavor_structs());
        }
        // Stub FUNC.RESULT tokens read the harvested intern rows ordinary
        // lowering uses (`std_cell_layout_present`). Collect after
        // `CrateLoweringState::new` so the
        // classifier sees one registry, including instantiation keys
        // published from earlier crates' layout rows.
        let (stubs, foreign) = self.collect_residual_stubs(
            &llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            state.struct_fields(),
        );
        llbc.release_body_cache();
        llbc.release_clean_mmap_pages();
        crate::trim_host_allocator();
        let krate = self.wrap_crate(llbc, state);
        let functions = self.declare_crate(&krate, module_filter.as_ref(), None);
        let mut program = krate.state.finish(functions);
        mir::harden_duplicate_leaf_metadata(
            &mut program.struct_fields,
            &mut program.struct_origins,
            &mut program.enum_variant_by_discriminant,
            Some(&program.struct_ids),
        );
        program.unsafe_fn_stubs = stubs;
        program.foreign_opaque_method_externals = foreign;
        self.crates.push(krate);
        program
    }

    /// `lower_prelinked_crate` restricted to leaf names. The production
    /// pipeline declares every admitted funcobj; a test that only reads
    /// one body should not lower the rest.
    #[cfg(test)]
    pub(crate) fn lower_named_for_test(
        &mut self,
        mut llbc: Llbc,
        function_names: &[&str],
    ) -> SemanticProgram {
        mir::retype_paired_raw_owned_root_guard_fields(&mut llbc);
        let function_filter: HashSet<String> = function_names
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        let paint_tombstones = mir::prelink_crate(&llbc, &HashSet::new(), &HashSet::new());
        let gc_struct_ids = mir::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let mut state = CrateLoweringState::new(
            &llbc,
            &paint_tombstones,
            self.tables.func_hints.clone(),
            self.tables.skipped.clone(),
            &gc_struct_ids,
            &HashSet::new(),
            None,
            Some(&function_filter),
            self.tables.struct_layouts.clone(),
            &self
                .crates
                .iter()
                .map(|prev| prev.state.struct_fields())
                .collect::<Vec<_>>(),
        );
        for prev in &self.crates {
            state.absorb_raw_alloc_flavor_structs(prev.state.raw_alloc_flavor_structs());
        }
        let empty_raw = HashSet::new();
        let (stubs, foreign) =
            self.collect_residual_stubs(&llbc, &gc_struct_ids, &empty_raw, state.struct_fields());
        llbc.release_body_cache();
        llbc.release_clean_mmap_pages();
        crate::trim_host_allocator();
        let krate = self.wrap_crate(llbc, state);
        let functions = self.declare_crate(&krate, None, Some(&function_filter));
        let mut program = krate.state.finish(functions);
        mir::harden_duplicate_leaf_metadata(
            &mut program.struct_fields,
            &mut program.struct_origins,
            &mut program.enum_variant_by_discriminant,
            Some(&program.struct_ids),
        );
        program.unsafe_fn_stubs = stubs;
        program.foreign_opaque_method_externals = foreign;
        self.crates.push(krate);
        program
    }

    /// Residual stub FUNC.RESULT after intern-row harvest
    /// (`derive_program_metadata`). The collector reads the same
    /// `struct_fields` ordinary lowering uses.
    fn collect_residual_stubs(
        &self,
        llbc: &Llbc,
        gc_struct_ids: &HashSet<majit_ir::descr::StructId>,
        raw_alloc_flavor_structs: &HashSet<String>,
        struct_fields: &crate::front::semantic::StructFieldRegistry,
    ) -> (
        Vec<crate::translator::rtyper::cutover::ResidualStubSpec>,
        Vec<crate::translator::rtyper::cutover::ForeignOpaqueMethodExternal>,
    ) {
        self.tables.with_static_addrs(|static_addrs| {
            let mut stubs = mir::collect_unsafe_fn_stubs_from_llbc(
                llbc,
                gc_struct_ids,
                static_addrs.error_carrier,
                raw_alloc_flavor_structs,
                Some(struct_fields),
            );
            stubs.extend(mir::collect_policy_opaque_fn_stubs_from_llbc(
                llbc,
                gc_struct_ids,
                static_addrs.error_carrier,
                raw_alloc_flavor_structs,
                Some(struct_fields),
            ));
            let foreign = mir::collect_foreign_opaque_method_externals(llbc, Some(struct_fields));
            (stubs, foreign)
        })
    }

    fn wrap_crate(&self, llbc: Llbc, mut state: CrateLoweringState) -> Rc<ProvidedCrate> {
        state.attach_cross_crate(self.tables.cross.clone());
        let krate = Rc::new(ProvidedCrate { llbc, state });
        self.tables.cross.register(Rc::downgrade(&krate));
        krate
    }

    #[cfg(test)]
    fn declared_funcobjs(&self) -> Vec<DeclaredFuncObj> {
        self.tables.declarations.snapshot()
    }

    /// A funcobj per declaration of `krate` the membership gates admit,
    /// each holding its body unbuilt.
    fn declare_crate(
        &self,
        krate: &Rc<ProvidedCrate>,
        module_filter: Option<&HashSet<String>>,
        function_filter: Option<&HashSet<String>>,
    ) -> Vec<SemanticFunction> {
        // `bookkeeper.py` `Bookkeeper.getdesc` keys by the function object.
        // Body-carrying FunDecls were recorded on this crate's
        // `StructFieldRegistry` in `CrateLoweringState::new`.
        krate.lowering(&self.tables, |lowering| {
            krate
                .llbc
                .iter_local_fns()
                .filter(|fd| lowering.admit_decl(fd, module_filter, function_filter))
                .filter_map(|fd| {
                    let header = lowering.decl_header(fd);
                    let stamp = header.graph_stamp();
                    // A declaration with no body (a required trait method,
                    // an extern) is no function object.
                    let Some(declared) = lowering.decl_header_graph(fd, &stamp) else {
                        lowering.record_decl_failure(fd, DeclBuildError::NoBody);
                        return None;
                    };
                    let declared = Rc::new(declared);
                    if lowering.declare_llexternal(fd) {
                        return Some(header.into_semantic(LazyGraph::external(declared)));
                    }
                    let (krate, tables, def_id) = (krate.clone(), self.tables.clone(), fd.def_id);
                    let graph = LazyGraph::deferred(declared.clone(), move || {
                        let graph = krate.build_decl_graph(&tables, def_id, &stamp, &declared);
                        tables.complete_pending();
                        graph
                    });
                    Some(header.into_semantic(graph))
                })
                .collect()
        })
    }

    /// Locate the funcobj whose Charon `name_path()` is `name_path`, if
    /// exactly one carries it.
    ///
    /// `bookkeeper.py getdesc(pyobj)` keys a descriptor by the function
    /// object itself, so two distinct functions are never conflated even
    /// when they render the same name.  A name path carries no such
    /// identity, and nothing stops two extracted `FunDecl`s from sharing
    /// one, so an ambiguous name resolves to nothing rather than to an
    /// arbitrary one of the candidates: binding the wrong body is silent,
    /// while a miss is not.  Identity on the demand path is
    /// [`GraphBodySource`], recorded when the funcobj was registered.
    ///
    /// Linear over the corpus, so it is a registration-time helper (and
    /// the test seam), not a per-demand lookup.
    #[cfg(test)]
    pub(crate) fn source_for_name_path(&self, name_path: &str) -> Option<GraphBodySource> {
        let mut found = None;
        for (i, krate) in self.crates.iter().enumerate() {
            for fd in krate.llbc.iter_local_fns() {
                if fd.item_meta.name_path_str() != name_path {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(GraphBodySource {
                    llbc_index: i as u32,
                    def_id: fd.def_id,
                });
            }
        }
        found
    }

    /// Build the funcobj `src` names with the state its crate was lowered
    /// with, reproducing what the whole-program loop produced for it. Which
    /// funcobjs exist is decided when they are registered, so no membership
    /// gate runs here, and a body that does not lower answers its own error.
    #[cfg(test)]
    pub(crate) fn build(&self, src: GraphBodySource) -> Result<SemanticFunction, LowerError> {
        let idx = src.llbc_index as usize;
        let krate = self
            .crates
            .get(idx)
            .ok_or_else(|| LowerError::Unsupported(format!("llbc index {idx} out of range")))?;
        let fd = krate.llbc.fn_by_id(src.def_id).ok_or_else(|| {
            LowerError::Unsupported(format!("no FunDecl for def_id {}", src.def_id))
        })?;
        // Same order as the deferred closure in `declare_crate`: the header
        // is snapshotted before the body exists, the body is stamped
        // afterwards, and clause specializations the body queued are
        // declared before the funcobj is returned.
        let (header, stamp, declared) = krate.lowering(&self.tables, |lowering| {
            let header = lowering.decl_header(fd);
            let stamp = header.graph_stamp();
            let declared = lowering.decl_header_graph(fd, &stamp);
            (header, stamp, declared)
        });
        let Some(declared) = declared else {
            return Err(LowerError::Unsupported(format!(
                "{}: no Unstructured body",
                fd.item_meta.name_path_str()
            )));
        };
        let Some(graph) = krate.build_decl_graph(&self.tables, src.def_id, &stamp, &declared)
        else {
            let detail = self
                .tables
                .skipped
                .borrow()
                .last()
                .cloned()
                .map(|(name, msg)| format!(" ({name}: {msg})"))
                .unwrap_or_default();
            return Err(LowerError::Unsupported(format!(
                "{}: body did not lower{detail}",
                fd.item_meta.name_path_str()
            )));
        };
        self.tables.complete_pending();
        Ok(header.into_semantic(LazyGraph::built(graph)))
    }
}

impl ProviderTables {
    /// Declare every queued clause specialization across the loaded
    /// crates. A caller body may enqueue on a dependency's queue
    /// (`FunctionDesc.cachedgraph` of the defining funcobj); draining
    /// only the crate that just built would leave that spec undeclared.
    fn declare_all_queued(self: &Rc<Self>) {
        loop {
            let crates: Vec<Rc<ProvidedCrate>> = self
                .cross
                .crates
                .borrow()
                .iter()
                .filter_map(Weak::upgrade)
                .collect();
            if crates
                .iter()
                .all(|krate| krate.state.spec_queue().borrow().is_empty())
            {
                break;
            }
            for krate in &crates {
                while let Some(req) = krate.lowering(self, |lowering| lowering.pop_spec()) {
                    if let Some(declared) = krate.declare_spec(self, req) {
                        for item in declared {
                            self.declarations.push(item);
                        }
                    }
                }
            }
        }
    }

    /// Specs and the binding worklist drain in one fixed point
    /// (`complete_pending_blocks` / `pycall`). A rebuilt caller can
    /// enqueue a new spec. Foreign `NotifySite`s are `addpendingblock`
    /// on the owner crate (`reflowfromposition`).
    fn complete_pending(self: &Rc<Self>) {
        loop {
            self.declare_all_queued();
            let crates: Vec<Rc<ProvidedCrate>> = self
                .cross
                .crates
                .borrow()
                .iter()
                .filter_map(Weak::upgrade)
                .collect();
            let mut progress = false;
            for krate in &crates {
                krate.lowering(self, |lowering| {
                    if lowering.has_pending_bindings() {
                        progress = true;
                        let _ = lowering.drain_binding_graphs();
                    }
                });
            }
            let mut outbound = Vec::new();
            for krate in &crates {
                krate.lowering(self, |lowering| {
                    outbound.extend(lowering.take_foreign_pending());
                });
            }
            deliver_foreign_pending(&self.cross.crates.borrow(), outbound, |target, key| {
                target.lowering(self, |lowering| {
                    lowering.enqueue_binding_pending(key);
                });
                progress = true;
            });
            let specs_left = crates
                .iter()
                .any(|krate| !krate.state.spec_queue().borrow().is_empty());
            if !progress && !specs_left {
                break;
            }
        }
    }
}

impl ProvidedCrate {
    /// The funcobj of the clause specialization `req`, its graph unbuilt.
    /// `None`, recorded, when its body does not substitute.
    fn declare_spec(
        self: &Rc<Self>,
        tables: &Rc<ProviderTables>,
        req: crate::front::clause_spec::SpecRequest,
    ) -> Option<Vec<DeclaredFuncObj>> {
        self.lowering(tables, |lowering| {
            let spec = lowering.declare_spec(req)?;
            let stamp = spec.header.graph_stamp();
            let declared = Rc::new(lowering.spec_header_graph(&spec));
            let (krate, tables, body) = (self.clone(), tables.clone(), spec.body.clone());
            let graph = LazyGraph::deferred(declared.clone(), move || {
                let spec_key = crate::front::repr_binding::BindingCacheKey {
                    fn_id: body.fn_id,
                    leaf: body.spec.leaf.clone(),
                    bindings: body.bindings.clone(),
                };
                let first = krate.lowering(&tables, |lowering| {
                    let graph = lowering.build_spec_body(&body)?;
                    let _ = lowering.drain_binding_graphs();
                    if lowering.binding_graph_is_failed(&spec_key) {
                        None
                    } else {
                        Some(graph)
                    }
                });
                if let Some(fd) = krate.llbc.fn_by_id(body.fn_id) {
                    fd.release_unstructured_shared();
                }
                let first = first?;
                tables.complete_pending();
                let graph = krate.lowering(&tables, |lowering| {
                    if lowering.binding_graph_is_failed(&spec_key) {
                        None
                    } else {
                        lowering.finished_binding_graph(&spec_key).or(Some(first))
                    }
                })?;
                let mut graph = stamp_declared(&stamp, graph, &declared);
                // A spec that folded the const has no sentinel and stays
                // look-inside. One that still passes it is the template.
                mir::stamp_unresolved_trait_const_residual(&mut graph);
                Some(graph)
            });
            Some(spec.into_declared(graph))
        })
    }

    /// Run `f` over this crate's lowering context.
    fn lowering<R>(&self, tables: &ProviderTables, f: impl FnOnce(&CrateLowering<'_>) -> R) -> R {
        tables.with_static_addrs(|static_addrs| {
            f(&CrateLowering::new(
                &self.llbc,
                static_addrs,
                &tables.jitdriver_receiver_roots,
                &self.state,
            ))
        })
    }

    /// Build the body of the declaration `def_id` and stamp its header on
    /// it. `None`, recorded as the declaration's failure, when it does not
    /// lower.
    fn build_decl_graph(
        &self,
        tables: &Rc<ProviderTables>,
        def_id: u64,
        stamp: &GraphStamp,
        declared: &FunctionGraph,
    ) -> Option<FunctionGraph> {
        let fd = self.llbc.fn_by_id(def_id)?;
        let key = crate::front::repr_binding::BindingCacheKey::harvest(
            def_id,
            crate::front::repr_binding::BindingKey::all_one(),
        );
        let built = self.lowering(tables, |lowering| match lowering.build_decl_body(fd) {
            Ok(graph) => {
                let _ = lowering.drain_binding_graphs();
                if lowering.binding_graph_is_failed(&key) {
                    None
                } else {
                    Some(graph)
                }
            }
            Err(error) => {
                lowering.record_decl_failure(fd, error);
                None
            }
        });
        fd.release_unstructured_shared();
        let first = built?;
        tables.complete_pending();
        self.lowering(tables, |lowering| {
            if lowering.binding_graph_is_failed(&key) {
                return None;
            }
            let graph = lowering.finished_binding_graph(&key).unwrap_or(first);
            // The header stamp was taken before this body existed, so
            // it cannot see an unresolved `TraitConst`. Same residual
            // as `residualize_unresolved_trait_const`: `policy.py`
            // `look_inside_graph` reads the hint off the built graph.
            let mut graph = stamp_declared(stamp, graph, declared);
            mir::stamp_unresolved_trait_const_residual(&mut graph);
            Some(graph)
        })
    }
}

/// Stamp the funcobj's header on its built body, which must keep what the
/// funcobj declared.
fn stamp_declared(
    stamp: &GraphStamp,
    graph: FunctionGraph,
    declared: &FunctionGraph,
) -> FunctionGraph {
    let graph = stamp.apply(graph);
    assert_eq!(
        declaration(&graph),
        declaration(declared),
        "the built body of {} departs from its declaration",
        graph.name
    );
    graph
}

/// The part of a graph its declaration fixes: identity, `FUNC.RESULT`,
/// and the startblock's parameters with their declared types.
pub(crate) fn declaration(
    graph: &FunctionGraph,
) -> (
    GraphKey,
    Option<String>,
    Vec<String>,
    usize,
    Vec<(String, crate::model::ValueType, Option<String>)>,
) {
    let startblock = graph.block(graph.startblock);
    let inputs = startblock
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            crate::model::OpKind::Input {
                name,
                ty,
                class_root,
                ..
            } => {
                let index = startblock
                    .inputargs
                    .iter()
                    .position(|arg| op.result.as_ref() == Some(arg))?;
                Some((format!("{index}:{name}"), ty.clone(), class_root.clone()))
            }
            _ => None,
        })
        .collect();
    (
        graph.graph_key(),
        graph.return_type.clone(),
        graph.hints.clone(),
        startblock.inputargs.len(),
        inputs,
    )
}

impl ProviderTables {
    /// The artefact that extracted an `Unstructured` body for `name_path`.
    /// `None` when no crate has one, or two do (`source_for_name_path`).
    fn crate_with_fun_body(&self, name_path: &str) -> Option<(Rc<ProvidedCrate>, u64)> {
        let crates: Vec<Rc<ProvidedCrate>> = self
            .cross
            .crates
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        let mut found = None;
        for krate in crates.iter() {
            for fd in krate.llbc.iter_local_fns() {
                if fd.item_meta.name_path() != name_path {
                    continue;
                }
                if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some((krate.clone(), fd.def_id));
            }
        }
        found
    }

    /// Run `f` with the borrowed [`crate::HostStaticAddrs`] view of the
    /// owned tables.
    fn with_static_addrs<R>(&self, f: impl FnOnce(crate::HostStaticAddrs<'_>) -> R) -> R {
        let pytypes = borrowed(&self.pytypes);
        let pytypes_by_struct = borrowed(&self.pytypes_by_struct);
        let refs = borrowed(&self.refs);
        let ref_kinds: Vec<(&str, crate::StaticRefKind)> = self
            .ref_kinds
            .iter()
            .map(|(k, kind)| (k.as_str(), *kind))
            .collect();
        let memo_arg_rows: Vec<Vec<crate::MemoArg<'_>>> = self
            .memo
            .iter()
            .map(|(_, _, args, _, _)| args.iter().map(OwnedMemoArg::borrowed).collect())
            .collect();
        let memo: Vec<crate::MemoRow<'_>> = self
            .memo
            .iter()
            .zip(memo_arg_rows.iter())
            .map(|((callee, key, _, result, name), args)| {
                (
                    callee.as_str(),
                    key.as_str(),
                    args.as_slice(),
                    *result,
                    name.as_str(),
                )
            })
            .collect();
        let int_values = borrowed(&self.int_values);
        let carrier = &self.error_carrier;
        let carrier_wrappers = borrowed_segments(&carrier.carrier_wrappers);
        let scalar_field_stores: Vec<crate::ScalarFieldStore<'_>> = self
            .scalar_field_stores
            .iter()
            .map(OwnedScalarFieldStore::borrowed)
            .collect();
        let to_exc_object = carrier.to_exc_object.as_deref().map(borrowed_segments);
        let ptr_fields: Vec<(i64, &str, i64)> = self
            .ptr_fields
            .iter()
            .map(|(parent, field, child)| (*parent, field.as_str(), *child))
            .collect();
        f(crate::HostStaticAddrs {
            pytypes: &pytypes,
            pytypes_by_struct: &pytypes_by_struct,
            refs: &refs,
            ref_kinds: &ref_kinds,
            memo: &memo,
            int_values: &int_values,
            error_carrier: crate::ErrorCarrierSpec {
                carrier_path: &carrier.carrier_path,
                carrier_class: &carrier.carrier_class,
                carrier_wrappers: &carrier_wrappers,
                to_exc_object: to_exc_object.as_deref(),
                from_exc_object: carrier
                    .from_exc_object
                    .as_ref()
                    .map(|(receiver, method)| (receiver.as_str(), method.as_str())),
            },
            scalar_field_stores: &scalar_field_stores,
            memo_host_call: self.memo_host_call.as_ref(),
            memo_host_call_keys: &self.memo_host_call_keys,
            ptr_fields: &ptr_fields,
        })
    }
}

fn borrowed(rows: &[(String, i64)]) -> Vec<(&str, i64)> {
    rows.iter().map(|(k, v)| (k.as_str(), *v)).collect()
}

fn borrowed_segments(segments: &[String]) -> Vec<&str> {
    segments.iter().map(String::as_str).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::flowspace::model::Variable;
    use crate::model::{
        BlockId, CallTarget, FunctionGraph, GraphReturnBinding, OpKind, SpaceOperation, ValueType,
    };

    const CORPUS: &str = crate::runtime_names::artifacts::CHARON_CORPUS_ULLBC;

    #[test]
    fn with_crates_ids_keep_registration_index_across_dead_weak() {
        let first = Rc::new(0);
        let second = Rc::new(1);
        let third = Rc::new(2);
        let registry = vec![
            Rc::downgrade(&first),
            Rc::downgrade(&second),
            Rc::downgrade(&third),
        ];
        drop(first);
        let ids: Vec<usize> = live_registered(&registry)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn deliver_foreign_pending_targets_third_crate_when_first_is_dead() {
        let first = Rc::new(0);
        let second = Rc::new(1);
        let third = Rc::new(2);
        let registry = vec![
            Rc::downgrade(&first),
            Rc::downgrade(&second),
            Rc::downgrade(&third),
        ];
        drop(first);
        let mut delivered = Vec::new();
        deliver_foreign_pending(&registry, [(2usize, ())], |target, ()| {
            delivered.push(target);
        });
        assert_eq!(delivered.len(), 1);
        assert!(Rc::ptr_eq(&delivered[0], &third));
        assert!(!Rc::ptr_eq(&delivered[0], &second));
    }

    #[test]
    fn refs_and_memo_sharing_a_key_is_accepted() {
        let _ = GraphBodyProvider::new(
            crate::HostStaticAddrs {
                refs: &[("fixture::CELL", 0xA0)],
                ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
                memo: &[(
                    "get",
                    "fixture::CELL",
                    &[crate::MemoArg::Str("utf-8")],
                    0x1111,
                    "c3:get|fixture::CELL(s5:utf-8)",
                )],
                ..Default::default()
            },
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
    }

    #[test]
    #[should_panic(
        expected = "encoded memo name c3:get|fixture::CELL(s5:utf-8) appears in more than one memo row"
    )]
    fn duplicate_encoded_memo_name_is_an_error() {
        let _ = GraphBodyProvider::new(
            crate::HostStaticAddrs {
                memo: &[
                    (
                        "get",
                        "fixture::CELL",
                        &[crate::MemoArg::Str("utf-8")],
                        0x1111,
                        "c3:get|fixture::CELL(s5:utf-8)",
                    ),
                    (
                        "get",
                        "fixture::CELL",
                        &[crate::MemoArg::Str("utf-8")],
                        0x2222,
                        "c3:get|fixture::CELL(s5:utf-8)",
                    ),
                ],
                ..Default::default()
            },
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
    }

    #[test]
    #[should_panic(
        expected = "encoded memo name c3:get|fixture::CELL(s5:utf-8) is also a refs key"
    )]
    fn encoded_memo_name_equal_to_refs_name_is_an_error() {
        let _ = GraphBodyProvider::new(
            crate::HostStaticAddrs {
                refs: &[("c3:get|fixture::CELL(s5:utf-8)", 0x1111)],
                memo: &[(
                    "get",
                    "fixture::CELL",
                    &[crate::MemoArg::Str("utf-8")],
                    0x2222,
                    "c3:get|fixture::CELL(s5:utf-8)",
                )],
                ..Default::default()
            },
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
    }

    #[test]
    fn intern_ref_rows_for_jitcodes_uses_encoded_memo_names() {
        let utf8 = [crate::MemoArg::Str("utf-8")];
        let latin = [crate::MemoArg::Str("latin-1")];
        let refs = [("fixture::CELL", 0xA0_i64)];
        let memo = [
            (
                "get",
                "fixture::CELL",
                utf8.as_slice(),
                0x1111_i64,
                "c3:get|fixture::CELL(s5:utf-8)",
            ),
            (
                "get",
                "fixture::CELL",
                latin.as_slice(),
                0x2222_i64,
                "c3:get|fixture::CELL(s7:latin-1)",
            ),
        ];
        let interned = crate::intern_ref_rows_for_jitcodes(&refs, &memo);
        assert_eq!(
            interned,
            vec![
                ("fixture::CELL", 0xA0),
                ("c3:get|fixture::CELL(s5:utf-8)", 0x1111),
                ("c3:get|fixture::CELL(s7:latin-1)", 0x2222),
            ]
        );
    }

    #[test]
    fn two_memo_rows_with_the_same_receiver_key_are_legal() {
        let _ = GraphBodyProvider::new(
            crate::HostStaticAddrs {
                memo: &[
                    (
                        "get",
                        "fixture::CELL",
                        &[crate::MemoArg::Str("utf-8")],
                        0x1111,
                        "c3:get|fixture::CELL(s5:utf-8)",
                    ),
                    (
                        "get",
                        "fixture::CELL",
                        &[crate::MemoArg::Str("latin-1")],
                        0x2222,
                        "c3:get|fixture::CELL(s7:latin-1)",
                    ),
                ],
                ..Default::default()
            },
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
    }

    /// Rewrite every `id: N` in `s` to the position at which that id was
    /// first seen across the graph, so two lowerings that differ only in
    /// which range of the process-global `NEXT_VAR_ID` they drew from
    /// render the same.  Aliasing is preserved: one id maps to one slot,
    /// so "these two operands are the same variable" still shows up.
    fn normalize_ids(s: &str, seen: &mut HashMap<u64, usize>) -> String {
        const KEY: &str = "id: ";
        let mut out = String::with_capacity(s.len());
        let mut rest = s;
        while let Some(at) = rest.find(KEY) {
            let (before, after) = rest.split_at(at + KEY.len());
            out.push_str(before);
            let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
            match digits.parse::<u64>() {
                Ok(id) => {
                    let next = seen.len();
                    let slot = *seen.entry(id).or_insert(next);
                    out.push_str(&format!("#{slot}"));
                    rest = &after[digits.len()..];
                }
                Err(_) => rest = after,
            }
        }
        out.push_str(rest);
        out
    }

    /// An id-independent shape of a lowered graph.  Variables carry ids
    /// from process-global counters, so two lowerings of one funcobj are
    /// never `==`; what must match is the structure the codewriter reads.
    fn shape(
        g: &FunctionGraph,
    ) -> (
        String,
        Option<String>,
        usize,
        Vec<(usize, usize)>,
        Vec<String>,
    ) {
        let mut seen: HashMap<u64, usize> = HashMap::new();
        let mut ops = Vec::new();
        let mut blocks = Vec::new();
        for b in &g.blocks {
            blocks.push((b.inputargs.len(), b.operations.len()));
            for arg in &b.inputargs {
                ops.push(normalize_ids(&format!("inputarg {arg:?}"), &mut seen));
            }
            for op in &b.operations {
                ops.push(normalize_ids(&format!("{:?}", op.kind), &mut seen));
            }
        }
        (
            g.name.clone(),
            g.return_type.clone(),
            g.blocks.len(),
            blocks,
            ops,
        )
    }

    /// A body built through the provider is the body the whole-program
    /// loop built: same graph shape, from the same `FunDecl`, for every
    /// funcobj in the corpus that lowers at all.
    ///
    /// Also asserts every lowered funcobj's name path is unique in the
    /// corpus: `source_for_name_path` resolves an ambiguous name to
    /// `None`, so a duplicate surfaces here as a lookup miss.
    #[test]
    fn provider_reproduces_the_eagerly_lowered_body() {
        let llbc = Llbc::load(CORPUS).expect("load corpus.ullbc");
        let gc_struct_ids = mir::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        let program = provider.lower_prelinked_crate(
            llbc,
            &[],
            &HashSet::new(),
            &gc_struct_ids,
            &HashSet::new(),
        );
        let mut compared = 0;
        let mut accepted_declines = Vec::new();
        for f in &program.functions {
            let Some(fd) = f
                .fun_decl_id
                .and_then(|id| provider.crates[0].llbc.fn_by_id(id))
            else {
                continue;
            };
            let name_path = fd.item_meta.name_path_str();
            let src = provider
                .source_for_name_path(&name_path)
                .unwrap_or_else(|| panic!("no unique GraphBodySource for {name_path}"));
            // Demand the program's graph first (`FunctionDesc.cachedgraph`).
            // A body that does not lower is logged on `LoweringSkips`.
            let eager_graph = f.lazy_graph().get();
            let eager_declined = eager_graph.is_none()
                && provider.tables.skipped.borrow().iter().any(|(name, _)| {
                    name == name_path
                        || name_path
                            .rsplit_once("::")
                            .is_some_and(|(_, leaf)| leaf == name)
                });
            let got = match provider.build(src) {
                Ok(got) => got,
                Err(_) if eager_declined => {
                    accepted_declines.push(name_path.to_string());
                    continue;
                }
                Err(e) => panic!("provider failed to build {name_path}: {e}"),
            };
            // A clause specialization shares its generic's `FunDecl` under
            // its own name.
            if got.name != f.name {
                continue;
            }
            assert_eq!(shape(got.graph()), shape(f.graph()), "{name_path}");
            compared += 1;
        }
        assert!(compared > 0, "corpus fixture lowered no bodies at all");
        assert!(
            accepted_declines
                .iter()
                .any(|n| n == "charon_corpus::gcref_raw_local_to_callback"),
            "charon_corpus::gcref_raw_local_to_callback must be among the accepted declines; got {accepted_declines:?}"
        );
    }

    /// A funcobj's harvested `_jit_*_` attributes land on it and on its
    /// graph when the header is built, with no pass over the program
    /// afterwards.
    #[test]
    fn a_harvested_hint_is_stamped_as_the_funcobj_is_built() {
        let fn_path = |f: &SemanticFunction| {
            if f.module_path.is_empty() {
                f.name.clone()
            } else {
                format!("{}::{}", f.module_path, f.name)
            }
        };
        let llbc = Llbc::load(CORPUS).expect("load corpus.ullbc");
        let gc_struct_ids = mir::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let unhinted = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        )
        .lower_prelinked_crate(llbc, &[], &HashSet::new(), &gc_struct_ids, &HashSet::new());
        let target = unhinted
            .functions
            .iter()
            .find(|f| f.hints.is_empty())
            .map(fn_path)
            .expect("corpus has an unhinted funcobj");
        let hints = HashMap::from([(target.clone(), vec!["unroll_safe".to_string()])]);
        let llbc = Llbc::load(CORPUS).expect("load corpus.ullbc");
        let gc_struct_ids = mir::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let program = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            hints,
            FuncObjDeclarations::default(),
            Default::default(),
        )
        .lower_prelinked_crate(llbc, &[], &HashSet::new(), &gc_struct_ids, &HashSet::new());
        let f = program
            .functions
            .iter()
            .find(|f| fn_path(f) == target)
            .expect("the hinted funcobj still lowers");
        assert_eq!(f.hints, vec!["unroll_safe".to_string()]);
        assert!(f.graph().hints.iter().any(|h| h == "unroll_safe"));
    }

    /// The dispatcher builds through `GraphBodyProvider`, which snapshots
    /// the header before the body exists. `malloc_typed_stable` still
    /// passes the unresolved `TraitConst` sentinel, so the built graph
    /// carries `dont_look_inside` and `policy.py` `look_inside_graph`
    /// declines it. `malloc_typed` mentions `T::SIZE` only inside
    /// `debug_assert`, so that operand does not survive and the graph
    /// stays look-inside. The header's `SemanticFunction.hints` is the
    /// snapshot, not the hint the codewriter reads.
    #[test]
    fn deferred_malloc_template_with_a_clause_size_is_not_look_inside() {
        let llbc = Llbc::load(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-object.ullbc"
        ))
        .expect("pyre-object.ullbc is already extracted");
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        let program = provider.lower_named_for_test(
            llbc,
            &[
                "malloc_typed",
                "malloc_typed_managed",
                "malloc_typed_stable",
            ],
        );
        let function = |name: &str| {
            program
                .functions
                .iter()
                .find(|function| function.name == name)
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        let calls_sentinel = |name: &str| {
            function(name).graph().blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        crate::model::OpKind::Call {
                            target: crate::model::CallTarget::FunctionPath { segments, .. },
                            ..
                        } if segments.len() == 2
                            && segments[0] == "__str_const"
                            && segments[1] == "__trait_const"
                    )
                })
            })
        };
        for name in ["malloc_typed_managed", "malloc_typed_stable"] {
            assert!(
                calls_sentinel(name),
                "{name} dropped the unresolved TraitConst"
            );
            assert!(
                function(name)
                    .graph()
                    .hints
                    .iter()
                    .any(|hint| hint == "dont_look_inside"),
                "{name} graph hints {:?}",
                function(name).graph().hints
            );
        }
        assert!(
            !calls_sentinel("malloc_typed"),
            "malloc_typed kept a TraitConst the debug_assert dropped"
        );
        assert!(
            !function("malloc_typed")
                .graph()
                .hints
                .iter()
                .any(|hint| hint == "dont_look_inside"),
            "malloc_typed graph hints {:?}",
            function("malloc_typed").graph().hints
        );
        // `build` is the demand entry. It must stamp the same header and
        // the same body the deferred closure did, including a template
        // whose `dont_look_inside` exists only on the built graph.
        for name in ["malloc_typed", "malloc_typed_stable"] {
            let deferred = function(name);
            let src = GraphBodySource {
                llbc_index: 0,
                def_id: deferred
                    .fun_decl_id
                    .unwrap_or_else(|| panic!("{name} has no FunDecl")),
            };
            let demanded = provider
                .build(src)
                .unwrap_or_else(|e| panic!("build {name}: {e}"));
            assert_eq!(demanded.hints, deferred.hints, "{name} header hints");
            assert_eq!(
                demanded.graph().hints,
                deferred.graph().hints,
                "{name} graph hints"
            );
        }
    }

    /// Two call sites of an Opaque-imported generic, at i64 and String,
    /// name two `__spec_` graphs declared on the defining crate
    /// (`specialize.py` `default_specialize` / `FunctionDesc.cachedgraph`).
    #[test]
    fn opaque_import_specs_are_declared_on_the_defining_crate() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_cast_llbc(), &["cast"]);
        let caller = provider.lower_named_for_test(caller_cast_llbc(), &["use_i64", "use_string"]);
        assert_eq!(caller.functions.len(), 2, "caller funcobjs");
        for function in &caller.functions {
            let _ = function.graph();
        }
        let declared = provider.declared_funcobjs();
        let specs: Vec<_> = declared
            .iter()
            .filter(|decl| decl.path.segments.iter().any(|seg| seg.contains("__spec_")))
            .collect();
        let mut unique_graphs: Vec<(&DeclaredFuncObj, Vec<String>)> = Vec::new();
        for spec in &specs {
            let name = spec.path.segments.join("::");
            if let Some((_, names)) = unique_graphs
                .iter_mut()
                .find(|(seen, _)| seen.graph.ptr_eq(&spec.graph))
            {
                names.push(name);
            } else {
                unique_graphs.push((spec, vec![name]));
            }
        }
        assert_eq!(
            unique_graphs.len(),
            2,
            "expected two __spec_ graphs, got {:?}",
            declared
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        for (spec, names) in &unique_graphs {
            assert_eq!(
                names.len(),
                2,
                "{} harvest+unique paths, got {names:?}",
                spec.path.segments.join("::")
            );
        }
        let mut kinds = Vec::new();
        for (spec, _) in &unique_graphs {
            let graph = spec
                .graph
                .get()
                .unwrap_or_else(|| panic!("{} did not build", spec.path.segments.join("::")));
            let kind = graph_return_kind(graph);
            assert!(
                kind == "Int" || kind == "Ref",
                "{} return kind {kind} return_type {:?}",
                spec.path.segments.join("::"),
                graph.return_type,
            );
            kinds.push(kind);
        }
        kinds.sort();
        assert_eq!(kinds, ["Int", "Ref"]);
        let spec_names: Vec<String> = specs
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        for function in &caller.functions {
            let called = call_paths(function.graph());
            assert!(
                called.iter().any(|path| spec_names.iter().any(|spec| {
                    path == spec || path.rsplit("::").next() == spec.rsplit("::").next()
                })),
                "{} did not name a defining-crate spec; calls {called:?} specs {spec_names:?}",
                function.name
            );
        }
    }

    /// Cross-crate look-inside `id(&*p)`: `enqueue_cross_crate_spec`
    /// returns the un-postfixed leaf; `apply_binding_key_to_call_target`
    /// is the single applier (`FunctionDesc.specialize`).
    #[test]
    fn cross_crate_binding_key_call_leaf_carries_postfix_once() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_id_llbc(), &["id"]);
        let caller = provider.lower_named_for_test(caller_id_llbc(), &["use_id"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut binding_calls: Vec<(&str, &CallTarget)> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf.contains("__p0_sa_") {
                binding_calls.push((leaf, target));
            }
        }
        assert_eq!(
            binding_calls.len(),
            1,
            "one cross-crate BindingKey Call; ops={:?} declared={:?}",
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            provider
                .declared_funcobjs()
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        let (leaf, target) = binding_calls[0];
        assert_eq!(
            leaf.match_indices("__p0_sa_").count(),
            1,
            "cross-crate BindingKey Call leaf carries the postfix once; {leaf}"
        );
        if let CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } = target
        {
            if let Some(path) = resolved_path {
                assert_eq!(
                    path.segments.last().map(String::as_str),
                    Some(leaf),
                    "resolved_path and segments name one graph; segments={segments:?} resolved={path:?}"
                );
            }
        }
        let declared_leaves: Vec<String> = provider
            .declared_funcobjs()
            .iter()
            .filter_map(|decl| decl.path.segments.last().cloned())
            .collect();
        assert!(
            declared_leaves.iter().any(|name| name == leaf),
            "declare_spec name equals the Call leaf; leaf={leaf} declared={declared_leaves:?}"
        );
    }

    /// Cross-crate Opaque `id(&*p)` of `&f64`: address preservation
    /// follows the BindingKey graph decision (`find_all_graphs` /
    /// `callparse`), so the Call arg is the address word.
    #[test]
    fn cross_crate_opaque_f64_arg_is_the_address_word() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_id_f64_llbc(), &["id"]);
        let caller = provider.lower_named_for_test(caller_id_f64_llbc(), &["use_id"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut binding_calls: Vec<(&str, &CallTarget, &[crate::model::LinkArg])> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf.contains("__p0_sa_") {
                binding_calls.push((leaf, target, args));
            }
        }
        assert_eq!(
            binding_calls.len(),
            1,
            "one cross-crate BindingKey Call; ops={:?} declared={:?}",
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            provider
                .declared_funcobjs()
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        let (leaf, target, args) = binding_calls[0];
        assert_eq!(
            leaf.match_indices("__p0_sa_").count(),
            1,
            "cross-crate BindingKey Call leaf carries the postfix once; {leaf}"
        );
        if let CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } = target
        {
            if let Some(path) = resolved_path {
                assert_eq!(
                    path.segments.last().map(String::as_str),
                    Some(leaf),
                    "resolved_path and segments name one graph; segments={segments:?} resolved={path:?}"
                );
            }
        }
        assert_eq!(args.len(), 1, "id takes one arg; args={args:?}");
        let arg = args[0]
            .as_variable()
            .unwrap_or_else(|| panic!("id arg is a Variable; {args:?}"));
        assert_eq!(
            FunctionGraph::concretetype_of(arg),
            crate::model::ConcreteType::Signed,
            "Call arg is the address word; arg={arg:?}"
        );
        let declared = provider.declared_funcobjs();
        let spec = declared
            .iter()
            .find(|decl| decl.path.segments.last().is_some_and(|name| name == leaf))
            .unwrap_or_else(|| {
                panic!(
                    "declared BindingKey graph; leaf={leaf} declared={:?}",
                    declared
                        .iter()
                        .map(|decl| decl.path.segments.join("::"))
                        .collect::<Vec<_>>()
                )
            });
        let spec_graph = spec
            .graph
            .get()
            .unwrap_or_else(|| panic!("{} did not build", spec.path.segments.join("::")));
        let input_tys: Vec<&ValueType> = spec_graph
            .block(spec_graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input { ty, .. } => Some(ty),
                _ => None,
            })
            .collect();
        assert_eq!(
            input_tys,
            vec![&ValueType::Int],
            "callee Input is the address word; inputs={input_tys:?} {}",
            spec.path.segments.join("::")
        );
    }

    /// Cross-crate Opaque `id(&*p)` of `&f64` where the callee returns
    /// its argument (`fn id(x: &f64) -> &f64 { x }`). Dest is
    /// `binding(getreturnvar())` of the selected graph (`recursivecall` /
    /// `FunctionReprBase.call`), the address word.
    #[test]
    fn cross_crate_opaque_f64_identity_dest_is_the_address_word() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_id_identity_f64_llbc(), &["id"]);
        let caller = provider.lower_named_for_test(caller_id_identity_f64_llbc(), &["use_id"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut binding_calls: Vec<(
            &str,
            &CallTarget,
            &ValueType,
            Option<&crate::flowspace::model::Variable>,
        )> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf.contains("__p0_sa_") {
                binding_calls.push((leaf, target, result_ty, op.result.as_ref()));
            }
        }
        assert_eq!(
            binding_calls.len(),
            1,
            "one cross-crate BindingKey Call; ops={:?} declared={:?}",
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            provider
                .declared_funcobjs()
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        let (leaf, target, result_ty, result) = binding_calls[0];
        assert_eq!(
            leaf.match_indices("__p0_sa_").count(),
            1,
            "cross-crate BindingKey Call leaf carries the postfix once; {leaf}"
        );
        if let CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } = target
        {
            if let Some(path) = resolved_path {
                assert_eq!(
                    path.segments.last().map(String::as_str),
                    Some(leaf),
                    "resolved_path and segments name one graph; segments={segments:?} resolved={path:?}"
                );
            }
        }
        assert_eq!(
            *result_ty,
            ValueType::Int,
            "Call dest is the address word; result_ty={result_ty:?} target={target:?}"
        );
        let result = result.unwrap_or_else(|| panic!("Call result Variable; leaf={leaf}"));
        assert_eq!(
            FunctionGraph::concretetype_of(result),
            crate::model::ConcreteType::Signed,
            "Call dest concretetype is the address word; result={result:?}"
        );
        let declared = provider.declared_funcobjs();
        let spec = declared
            .iter()
            .find(|decl| decl.path.segments.last().is_some_and(|name| name == leaf))
            .unwrap_or_else(|| {
                panic!(
                    "declared BindingKey graph; leaf={leaf} declared={:?}",
                    declared
                        .iter()
                        .map(|decl| decl.path.segments.join("::"))
                        .collect::<Vec<_>>()
                )
            });
        let spec_graph = spec
            .graph
            .get()
            .unwrap_or_else(|| panic!("{} did not build", spec.path.segments.join("::")));
        assert_eq!(
            spec_graph.return_binding,
            GraphReturnBinding::ScalarAddressRaw,
            "callee spec return_binding is the address; {}",
            spec.path.segments.join("::")
        );
        assert_eq!(
            graph.return_binding, spec_graph.return_binding,
            "caller dest Repr matches the callee spec graph return_binding"
        );
    }

    /// Cross-crate FieldInterior return whose parent type exists only in
    /// the defining crate: `remap_return_binding_to_llbc` is
    /// `remap-fi-no-dest`, a lowering error (`FunctionReprBase.call` /
    /// `RPythonAnnotator.processblock`), not an all-One Call.
    #[test]
    fn cross_crate_field_interior_return_remap_failure_is_a_lowering_error() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        let defining = provider.lower_named_for_test(defining_field_mut_llbc(), &["field_mut"]);
        assert_eq!(defining.functions.len(), 1, "defining funcobjs");
        let defining_graph = defining.functions[0].graph();
        assert!(
            matches!(
                defining_graph.return_binding,
                GraphReturnBinding::FieldInterior(ref key)
                    if key.field_name == "f" && key.owner_def_id.is_some()
            ),
            "defining field_mut returns FieldInterior of Obj.f; {:?}",
            defining_graph.return_binding
        );
        let caller =
            provider.lower_named_for_test(caller_field_mut_absent_obj_llbc(), &["use_field"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        assert!(
            caller.functions[0].lazy_graph().get().is_none(),
            "caller graph is unpublished after the remap lowering error"
        );
        let skipped: Vec<(String, String)> = provider.tables.skipped.borrow().clone();
        assert!(
            skipped.iter().any(|(name, reason)| {
                reason.contains("remap-fi-no-dest")
                    && (reason.contains("field_mut") || name.contains("field_mut"))
            }),
            "decl failure carries remap-fi-no-dest and the callee path; skipped={skipped:?}"
        );
        let call_leaves: Vec<String> = caller
            .functions
            .iter()
            .filter_map(|function| function.lazy_graph().get())
            .flat_map(|graph| {
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .filter_map(|op| match &op.kind {
                        OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(
            call_leaves.is_empty(),
            "no caller Call naming an all-One target; calls={call_leaves:?}"
        );
    }

    /// Opaque import of a defining-crate `dont_look_inside` `id(&*p)`:
    /// `find_all_graphs` / `JitPolicy.look_inside_graph` has no graph, so
    /// `FunctionReprBase.call` keeps residual target, args and dest.
    #[test]
    fn cross_crate_opaque_dont_look_inside_identity_is_residual() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_id_identity_f64_dont_look_inside_llbc(), &["id"]);
        let caller = provider.lower_named_for_test(caller_id_identity_f64_llbc(), &["use_id"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut id_calls: Vec<(
            &str,
            &CallTarget,
            &[crate::model::LinkArg],
            &ValueType,
            Option<&crate::flowspace::model::Variable>,
        )> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call {
                target,
                args,
                result_ty,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf == "id" || leaf.starts_with("id__") {
                id_calls.push((leaf, target, args, result_ty, op.result.as_ref()));
            }
        }
        let call_leaves: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                _ => None,
            })
            .collect();
        let declared: Vec<String> = provider
            .declared_funcobjs()
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            id_calls.len(),
            1,
            "one Call to id; ops={call_leaves:?} declared={declared:?}"
        );
        let (leaf, target, args, result_ty, result) = id_calls[0];
        assert!(
            !leaf.contains("__p0_"),
            "residual Call leaf has no BindingKey postfix; leaf={leaf} ops={call_leaves:?}"
        );
        match target {
            CallTarget::FunctionPath {
                segments,
                resolved_path,
                ..
            } => {
                assert!(
                    segments.iter().all(|seg| !seg.contains("__p0_")),
                    "Call segments have no BindingKey postfix; segments={segments:?}"
                );
                if let Some(path) = resolved_path {
                    assert!(
                        path.segments.iter().all(|seg| !seg.contains("__p0_")),
                        "resolved_path has no BindingKey postfix; resolved={path:?}"
                    );
                }
            }
            other => panic!("id Call is a FunctionPath; target={other:?}"),
        }
        assert_eq!(args.len(), 1, "id takes one arg; args={args:?}");
        let arg = args[0]
            .as_variable()
            .unwrap_or_else(|| panic!("id arg is a Variable; {args:?}"));
        assert_ne!(
            FunctionGraph::concretetype_of(arg),
            crate::model::ConcreteType::Signed,
            "Call arg is the residual value, not the address word; arg={arg:?}"
        );
        assert!(
            declared.iter().all(|path| !path.contains("__p0_")),
            "dest is not rewritten from a BindingKey graph return binding; result_ty={result_ty:?} result={result:?} declared={declared:?}"
        );
    }

    /// Opaque import of a defining-crate generic `dont_look_inside`
    /// `cast`: `enqueue_cross_crate_spec` refuses with
    /// `unique_defining_spec_fun`, so the Call keeps the residual leaf
    /// (`residual_generic_fun_segments` / `FunctionReprBase.call`).
    #[test]
    fn cross_crate_opaque_dont_look_inside_generic_is_residual() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_cast_dont_look_inside_llbc(), &["cast"]);
        let caller = provider.lower_named_for_test(caller_cast_llbc(), &["use_i64"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut cast_calls: Vec<&str> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf == "cast" || leaf.starts_with("cast__") {
                cast_calls.push(leaf);
            }
        }
        let call_leaves: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                _ => None,
            })
            .collect();
        let declared: Vec<String> = provider
            .declared_funcobjs()
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            cast_calls.len(),
            1,
            "one Call to cast; ops={call_leaves:?} declared={declared:?}"
        );
        let leaf = cast_calls[0];
        let expected = format!(
            "cast{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["i64"])
        );
        assert_eq!(
            leaf, expected,
            "residual Call names the instantiation; ops={call_leaves:?} declared={declared:?}"
        );
        assert!(
            !leaf.contains("__spec_"),
            "residual Call leaf has no spec postfix; leaf={leaf} ops={call_leaves:?} declared={declared:?}"
        );
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(name) = call_leaf_name(target) else {
                continue;
            };
            if name != leaf {
                continue;
            }
            match target {
                CallTarget::FunctionPath {
                    segments,
                    resolved_path,
                    ..
                } => {
                    assert!(
                        segments.iter().all(|seg| !seg.contains("__spec_")),
                        "Call segments have no spec postfix; segments={segments:?}"
                    );
                    if let Some(path) = resolved_path {
                        assert!(
                            path.segments.iter().all(|seg| !seg.contains("__spec_")),
                            "resolved_path has no spec postfix; resolved={path:?}"
                        );
                    }
                }
                other => panic!("cast Call is a FunctionPath; target={other:?}"),
            }
        }
    }

    /// Opaque import of a defining-crate generic `dont_look_inside`
    /// `alloc<T>() -> *mut T`: the substituted raw pointer passes the
    /// residual-inst enqueue gate, so the defining crate declares the
    /// `leaf__inst_*` copy (`annlowlevel.specialize` /
    /// `FunctionReprBase.call`).
    #[test]
    fn cross_crate_opaque_dont_look_inside_generic_raw_ptr_enqueues_residual_inst() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_alloc_dont_look_inside_llbc(), &["alloc"]);
        let caller = provider.lower_named_for_test(caller_alloc_llbc(), &["use_item"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut alloc_calls: Vec<&str> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf == "alloc" || leaf.starts_with("alloc__") {
                alloc_calls.push(leaf);
            }
        }
        let call_leaves: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                _ => None,
            })
            .collect();
        let declared: Vec<String> = provider
            .declared_funcobjs()
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            alloc_calls.len(),
            1,
            "one Call to alloc; ops={call_leaves:?} declared={declared:?}"
        );
        let expected = format!(
            "alloc{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["defn::Item"])
        );
        assert_eq!(
            alloc_calls[0], expected,
            "residual Call names the instantiation; ops={call_leaves:?} declared={declared:?}"
        );
        assert!(
            !alloc_calls[0].contains("__spec_"),
            "residual Call leaf has no spec postfix; leaf={} ops={call_leaves:?} declared={declared:?}",
            alloc_calls[0]
        );
        assert!(
            declared
                .iter()
                .any(|path| path.rsplit("::").next() == Some(expected.as_str())),
            "defining crate declared the residual-inst copy; expected={expected} declared={declared:?}"
        );
    }

    /// Generic `dont_look_inside` `fn count<T>(x: T) -> i64` instantiated
    /// at `i64` and `f64`. `LowLevelAnnotatorPolicy.lowlevelspecialize` /
    /// `specialize_argtype` / `FunctionReprBase.call` key a copy on the
    /// argument annotations, so each `leaf__inst_*` header's Input kinds
    /// are the substituted argument representations.
    #[test]
    fn residual_inst_scalar_return_keys_on_substituted_input_kinds() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_count_dont_look_inside_llbc(), &["count"]);
        let caller = provider.lower_named_for_test(caller_count_llbc(), &["use_i64", "use_f64"]);
        assert_eq!(caller.functions.len(), 2, "caller funcobjs");
        for function in &caller.functions {
            let _ = function.graph();
        }
        let expected_i64 = format!(
            "count{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["i64"])
        );
        let expected_f64 = format!(
            "count{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["f64"])
        );
        let mut count_calls: Vec<&str> = Vec::new();
        for function in &caller.functions {
            for op in function
                .graph()
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
            {
                let OpKind::Call { target, .. } = &op.kind else {
                    continue;
                };
                let Some(leaf) = call_leaf_name(target) else {
                    continue;
                };
                if leaf == "count" || leaf.starts_with("count__") {
                    count_calls.push(leaf);
                }
            }
        }
        let declared = provider.declared_funcobjs();
        let declared_paths: Vec<String> = declared
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            count_calls.len(),
            2,
            "one Call per instantiation; calls={count_calls:?} declared={declared_paths:?}"
        );
        assert!(
            count_calls.contains(&expected_i64.as_str())
                && count_calls.contains(&expected_f64.as_str()),
            "residual Calls name each instantiation; expected={expected_i64} {expected_f64} calls={count_calls:?} declared={declared_paths:?}"
        );
        let input_ty = |leaf: &str| -> Vec<ValueType> {
            let spec = declared
                .iter()
                .find(|decl| decl.path.segments.last().map(String::as_str) == Some(leaf))
                .unwrap_or_else(|| {
                    panic!(
                        "defining crate declared the residual-inst copy; expected={leaf} declared={declared_paths:?}"
                    )
                });
            spec.graph
                .header()
                .block(spec.graph.header().startblock)
                .operations
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Input { ty, .. } => Some(ty.clone()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            input_ty(&expected_i64),
            vec![ValueType::Int],
            "i64 instantiation Input is the substituted argument; declared={declared_paths:?}"
        );
        assert_eq!(
            input_ty(&expected_f64),
            vec![ValueType::Float],
            "f64 instantiation Input is the substituted argument; declared={declared_paths:?}"
        );
    }

    /// Generic `dont_look_inside` `fn as_ptr<T>(x: T) -> *mut T`
    /// instantiated at `u8` and `i8`. The substituted output is the
    /// raw `Ptr` token (`i64`, `history.py` `getkind`). `LowLevelAnnotatorPolicy.lowlevelspecialize`
    /// / `specialize_argtype` / `FunctionDesc.cachedgraph` /
    /// `FunctionReprBase.call` key a copy on the argument annotations,
    /// so each instantiation gets its own `leaf__inst_*` graph.
    #[test]
    fn residual_inst_unrooted_ref_output_keys_on_substituted_input_kinds() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_as_ptr_dont_look_inside_llbc(), &["as_ptr"]);
        let caller = provider.lower_named_for_test(caller_as_ptr_llbc(), &["use_u8", "use_i8"]);
        assert_eq!(caller.functions.len(), 2, "caller funcobjs");
        for function in &caller.functions {
            let _ = function.graph();
        }
        let expected_u8 = format!(
            "as_ptr{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["u8"])
        );
        let expected_i8 = format!(
            "as_ptr{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["i8"])
        );
        let mut as_ptr_calls: Vec<&str> = Vec::new();
        for function in &caller.functions {
            for op in function
                .graph()
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
            {
                let OpKind::Call { target, .. } = &op.kind else {
                    continue;
                };
                let Some(leaf) = call_leaf_name(target) else {
                    continue;
                };
                if leaf == "as_ptr" || leaf.starts_with("as_ptr__") {
                    as_ptr_calls.push(leaf);
                }
            }
        }
        let declared = provider.declared_funcobjs();
        let declared_paths: Vec<String> = declared
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            as_ptr_calls.len(),
            2,
            "one Call per instantiation; calls={as_ptr_calls:?} declared={declared_paths:?}"
        );
        assert!(
            as_ptr_calls.contains(&expected_u8.as_str())
                && as_ptr_calls.contains(&expected_i8.as_str()),
            "residual Calls name each instantiation; expected={expected_u8} {expected_i8} calls={as_ptr_calls:?} declared={declared_paths:?}"
        );
        let spec_of = |leaf: &str| {
            declared
                .iter()
                .find(|decl| decl.path.segments.last().map(String::as_str) == Some(leaf))
                .unwrap_or_else(|| {
                    panic!(
                        "defining crate declared the residual-inst copy; expected={leaf} declared={declared_paths:?}"
                    )
                })
        };
        let input_ty = |leaf: &str| -> Vec<ValueType> {
            let spec = spec_of(leaf);
            spec.graph
                .header()
                .block(spec.graph.header().startblock)
                .operations
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Input { ty, .. } => Some(ty.clone()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            input_ty(&expected_u8),
            vec![ValueType::Unsigned],
            "u8 instantiation Input is the substituted argument; declared={declared_paths:?}"
        );
        assert_eq!(
            input_ty(&expected_i8),
            vec![ValueType::Int],
            "i8 instantiation Input is the substituted argument; declared={declared_paths:?}"
        );
        assert_eq!(
            spec_of(&expected_u8).graph.header().return_type.as_deref(),
            Some("i64"),
            "u8 instantiation output is the raw Ptr address; declared={declared_paths:?}"
        );
        assert_eq!(
            spec_of(&expected_i8).graph.header().return_type.as_deref(),
            Some("i64"),
            "i8 instantiation output is the raw Ptr address; declared={declared_paths:?}"
        );
    }

    /// Generic `dont_look_inside` `fn get_fn<T>() -> fn() -> T`
    /// instantiated at `u8` and `i8`. There is no input, so the
    /// substituted signature is only the function-pointer output.
    /// `LowLevelAnnotatorPolicy.lowlevelspecialize` / `specialize_argtype`
    /// / `FunctionDesc.cachedgraph` / `FunctionReprBase.call` key a copy
    /// per concrete type-argument tuple, so each instantiation gets its
    /// own `leaf__inst_*` graph.
    #[test]
    fn residual_inst_fn_ptr_output_keys_on_substituted_signature() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_get_fn_dont_look_inside_llbc(), &["get_fn"]);
        let caller = provider.lower_named_for_test(caller_get_fn_llbc(), &["use_u8", "use_i8"]);
        assert_eq!(caller.functions.len(), 2, "caller funcobjs");
        for function in &caller.functions {
            let _ = function.graph();
        }
        let expected_u8 = format!(
            "get_fn{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["u8"])
        );
        let expected_i8 = format!(
            "get_fn{}",
            majit_ir::helper_fnaddr::residual_inst_suffix(&["i8"])
        );
        let mut get_fn_calls: Vec<&str> = Vec::new();
        for function in &caller.functions {
            for op in function
                .graph()
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
            {
                let OpKind::Call { target, .. } = &op.kind else {
                    continue;
                };
                let Some(leaf) = call_leaf_name(target) else {
                    continue;
                };
                if leaf == "get_fn" || leaf.starts_with("get_fn__") {
                    get_fn_calls.push(leaf);
                }
            }
        }
        let declared = provider.declared_funcobjs();
        let declared_paths: Vec<String> = declared
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert_eq!(
            get_fn_calls.len(),
            2,
            "one Call per instantiation; calls={get_fn_calls:?} declared={declared_paths:?}"
        );
        assert!(
            get_fn_calls.contains(&expected_u8.as_str())
                && get_fn_calls.contains(&expected_i8.as_str()),
            "residual Calls name each instantiation; expected={expected_u8} {expected_i8} calls={get_fn_calls:?} declared={declared_paths:?}"
        );
        let spec_of = |leaf: &str| {
            declared
                .iter()
                .find(|decl| decl.path.segments.last().map(String::as_str) == Some(leaf))
                .unwrap_or_else(|| {
                    panic!(
                        "defining crate declared the residual-inst copy; expected={leaf} declared={declared_paths:?}"
                    )
                })
        };
        let input_ty = |leaf: &str| -> Vec<ValueType> {
            let spec = spec_of(leaf);
            spec.graph
                .header()
                .block(spec.graph.header().startblock)
                .operations
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Input { ty, .. } => Some(ty.clone()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            input_ty(&expected_u8),
            Vec::<ValueType>::new(),
            "u8 instantiation has no Input; declared={declared_paths:?}"
        );
        assert_eq!(
            input_ty(&expected_i8),
            Vec::<ValueType>::new(),
            "i8 instantiation has no Input; declared={declared_paths:?}"
        );
        assert_eq!(
            spec_of(&expected_u8).graph.header().return_type.as_deref(),
            Some("fn:fn() -> u8"),
            "u8 instantiation output is the substituted function pointer; declared={declared_paths:?}"
        );
        assert_eq!(
            spec_of(&expected_i8).graph.header().return_type.as_deref(),
            Some("fn:fn() -> i8"),
            "i8 instantiation output is the substituted function pointer; declared={declared_paths:?}"
        );
    }

    /// Opaque import of `alloc<T>() -> *mut T` instantiated at a nominal
    /// type that exists only in the caller crate: `remap_generics_to_llbc`
    /// is `remap-adt-foreign-nominal`, a lowering error
    /// (`FunctionReprBase.call` / `MixLevelHelperAnnotator.finish_annotate`),
    /// not a `leaf__inst_*` Call with the template signature.
    #[test]
    fn cross_crate_opaque_dont_look_inside_generic_remap_failure_is_a_lowering_error() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_alloc_dont_look_inside_llbc(), &["alloc"]);
        let caller = provider.lower_named_for_test(caller_alloc_local_llbc(), &["use_local"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        assert!(
            caller.functions[0].lazy_graph().get().is_none(),
            "caller graph is unpublished after the remap lowering error"
        );
        let skipped: Vec<(String, String)> = provider.tables.skipped.borrow().clone();
        assert!(
            skipped.iter().any(|(name, reason)| {
                reason.contains("remap-adt-foreign-nominal")
                    && (reason.contains("alloc") || name.contains("alloc"))
            }),
            "decl failure carries remap-adt-foreign-nominal and the callee path; skipped={skipped:?}"
        );
        let call_leaves: Vec<String> = caller
            .functions
            .iter()
            .filter_map(|function| function.lazy_graph().get())
            .flat_map(|graph| {
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .filter_map(|op| match &op.kind {
                        OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(
            call_leaves.iter().all(|leaf| !leaf.contains("__inst_")),
            "no caller Call naming leaf__inst_*; calls={call_leaves:?}"
        );
        let declared: Vec<String> = provider
            .declared_funcobjs()
            .iter()
            .map(|decl| decl.path.segments.join("::"))
            .collect();
        assert!(
            declared.iter().all(|path| !path
                .rsplit("::")
                .next()
                .is_some_and(|leaf| leaf.contains("__inst_"))),
            "no residual-inst copy declared after remap failure; declared={declared:?}"
        );
    }

    /// Cross-crate non-generic BindingKey `id(&*p)`: the Call names the
    /// same `FunctionDesc.cachedgraph` entry
    /// `defining_crate_return_binding` analyzed (`FunctionReprBase.call`).
    #[test]
    fn cross_crate_binding_key_call_names_the_return_binding_cache_leaf() {
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(defining_id_identity_f64_llbc(), &["id"]);
        let caller = provider.lower_named_for_test(caller_id_identity_f64_llbc(), &["use_id"]);
        assert_eq!(caller.functions.len(), 1, "caller funcobjs");
        let graph = caller.functions[0].graph();
        let mut binding_calls: Vec<&str> = Vec::new();
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(leaf) = call_leaf_name(target) else {
                continue;
            };
            if leaf.contains("__p0_sa_") {
                binding_calls.push(leaf);
            }
        }
        assert_eq!(
            binding_calls.len(),
            1,
            "one cross-crate BindingKey Call; ops={:?} declared={:?}",
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => call_leaf_name(target).map(str::to_string),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            provider
                .declared_funcobjs()
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        let leaf = binding_calls[0];
        assert!(
            !leaf.contains("__spec_"),
            "Call names the harvest cache leaf; {leaf}"
        );
        let declared = provider.declared_funcobjs();
        let mut id_binding: Vec<String> = declared
            .iter()
            .filter_map(|decl| decl.path.segments.last().cloned())
            .filter(|name| name.contains("__p0_sa_"))
            .collect();
        id_binding.sort();
        id_binding.dedup();
        assert_eq!(
            id_binding.len(),
            1,
            "one BindingKey graph for id; declared={:?} paths={:?}",
            id_binding,
            declared
                .iter()
                .map(|decl| decl.path.segments.join("::"))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            id_binding[0], leaf,
            "published graph is the Call target; leaf={leaf}"
        );
    }

    fn graph_return_kind(graph: &FunctionGraph) -> &'static str {
        use crate::model::ValueType;
        let mut saw_int = false;
        let mut saw_ref = false;
        for op in &graph.block(graph.startblock).operations {
            if let OpKind::Input { ty, .. } = &op.kind {
                match ty {
                    ValueType::Int | ValueType::Unsigned | ValueType::Bool => saw_int = true,
                    ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => saw_ref = true,
                    ValueType::Void => {}
                    _ => {}
                }
            }
        }
        if saw_int && !saw_ref {
            "Int"
        } else if saw_ref && !saw_int {
            "Ref"
        } else if graph.return_is_str {
            "Ref"
        } else if graph
            .return_type
            .as_deref()
            .is_some_and(|t| crate::front::mir::int_result_token_kind(t) == Some(true))
        {
            "Int"
        } else {
            "mixed"
        }
    }

    fn call_paths(graph: &FunctionGraph) -> Vec<String> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => Some(segments.join("::")),
                _ => None,
            })
            .collect()
    }

    fn defining_cast_llbc() -> Llbc {
        Llbc::from_slice(cast_defining_json().as_bytes()).expect("defining cast llbc")
    }

    fn defining_cast_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(cast_defining_json_for_look_inside(false).as_bytes())
            .expect("defining cast dont_look_inside llbc")
    }

    fn caller_cast_llbc() -> Llbc {
        Llbc::from_slice(cast_caller_json().as_bytes()).expect("caller cast llbc")
    }

    fn defining_alloc_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(alloc_defining_json().as_bytes())
            .expect("defining alloc dont_look_inside llbc")
    }

    fn caller_alloc_llbc() -> Llbc {
        Llbc::from_slice(alloc_caller_json().as_bytes()).expect("caller alloc llbc")
    }

    fn caller_alloc_local_llbc() -> Llbc {
        Llbc::from_slice(alloc_caller_local_json().as_bytes()).expect("caller alloc local llbc")
    }

    fn defining_id_llbc() -> Llbc {
        Llbc::from_slice(id_defining_json().as_bytes()).expect("defining id llbc")
    }

    fn caller_id_llbc() -> Llbc {
        Llbc::from_slice(id_caller_json().as_bytes()).expect("caller id llbc")
    }

    fn defining_id_f64_llbc() -> Llbc {
        Llbc::from_slice(id_defining_json_for(id_f64_ty()).as_bytes())
            .expect("defining id f64 llbc")
    }

    fn caller_id_f64_llbc() -> Llbc {
        Llbc::from_slice(id_caller_json_for(id_f64_ty()).as_bytes()).expect("caller id f64 llbc")
    }

    fn defining_id_identity_f64_llbc() -> Llbc {
        Llbc::from_slice(id_identity_defining_json_for(id_f64_ty()).as_bytes())
            .expect("defining id identity f64 llbc")
    }

    fn defining_id_identity_f64_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(id_identity_defining_json_for_look_inside(id_f64_ty(), false).as_bytes())
            .expect("defining id identity f64 dont_look_inside llbc")
    }

    fn defining_field_mut_llbc() -> Llbc {
        Llbc::from_slice(field_mut_defining_json().as_bytes()).expect("defining field_mut llbc")
    }

    fn caller_field_mut_absent_obj_llbc() -> Llbc {
        Llbc::from_slice(field_mut_caller_absent_obj_json().as_bytes())
            .expect("caller field_mut absent obj llbc")
    }

    fn caller_id_identity_f64_llbc() -> Llbc {
        Llbc::from_slice(id_identity_caller_json_for(id_f64_ty()).as_bytes())
            .expect("caller id identity f64 llbc")
    }

    fn id_i64_ty() -> serde_json::Value {
        serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})
    }

    fn id_f64_ty() -> serde_json::Value {
        serde_json::json!({"Scalar": {"Float": "F64"}})
    }

    fn id_defining_json() -> String {
        id_defining_json_for(id_i64_ty())
    }

    fn id_caller_json() -> String {
        id_caller_json_for(id_i64_ty())
    }

    fn id_defining_json_for(scalar_ty: serde_json::Value) -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let shared = json!({"Ref": [null, scalar_ty.clone(), "Shared"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let deref_x = json!({
            "kind": {"Projection": [place(1, &shared), "Deref"]},
            "ty": scalar_ty.clone()
        });
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "id"], true),
                    "signature": {"is_unsafe": true, "inputs": [shared.clone()], "output": scalar_ty.clone()},
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &scalar_ty), local(1, Some("x"), &shared)]
                        },
                        "body": [{
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &scalar_ty),
                                    {"Use": [{"Read": deref_x}, "No"]}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn id_caller_json_for(scalar_ty: serde_json::Value) -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let shared = json!({"Ref": [null, scalar_ty.clone(), "Shared"]});
        let ptr_ty = json!({"RawPtr": [scalar_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let deref_p = json!({
            "kind": {"Projection": [place(1, &ptr_ty), "Deref"]},
            "ty": scalar_ty.clone()
        });
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "id"], false),
                        "signature": {"is_unsafe": true, "inputs": [shared.clone()], "output": scalar_ty.clone()},
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["caller", "use_id"], true),
                        "signature": {"is_unsafe": true, "inputs": [ptr_ty.clone()], "output": scalar_ty.clone()},
                        "body": {"Unstructured": {
                            "span": span,
                            "locals": {
                                "arg_count": 1,
                                "locals": [
                                    local(0, None, &scalar_ty),
                                    local(1, Some("p"), &ptr_ty),
                                    local(2, Some("q"), &shared)
                                ]
                            },
                            "body": [
                                {
                                    "statements": [{
                                        "span": span,
                                        "kind": {"Assign": [
                                            place(2, &shared),
                                            {"Ref": {
                                                "place": deref_p,
                                                "kind": "Shared",
                                                "ptr_metadata": null
                                            }}
                                        ]}
                                    }],
                                    "kind": "Regular",
                                    "terminator": {"span": span, "kind": {"Call": {
                                        "call": {
                                            "func": {"Regular": {
                                                "kind": {"Fun": 0},
                                                "generics": {
                                                    "regions": [],
                                                    "types": [],
                                                    "const_generics": [],
                                                    "trait_refs": []
                                                }
                                            }},
                                            "args": [{"Read": place(2, &shared)}]
                                        },
                                        "dest": place(0, &scalar_ty),
                                        "target": 2,
                                        "on_unwind": 1
                                    }}}
                                },
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                            ]
                        }}
                    }
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    /// `fn id(x: &T) -> &T { x }` on the defining crate.
    fn id_identity_defining_json_for(scalar_ty: serde_json::Value) -> String {
        id_identity_defining_json_for_look_inside(scalar_ty, true)
    }

    fn id_identity_defining_json_for_look_inside(
        scalar_ty: serde_json::Value,
        look_inside: bool,
    ) -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let shared = json!({"Ref": [null, scalar_ty.clone(), "Shared"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let global_decls = if look_inside {
            json!([])
        } else {
            json!([{
                "def_id": 0,
                "item_meta": meta(&["defn", "_jit_look_inside_id"], true),
                "global_kind": "NamedConst",
                "ty": {"Scalar": "Bool"},
                "value": [{"Bool": false}, {"Scalar": "Bool"}]
            }])
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "id"], true),
                    "signature": {"is_unsafe": true, "inputs": [shared.clone()], "output": shared.clone()},
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &shared), local(1, Some("x"), &shared)]
                        },
                        "body": [{
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &shared),
                                    {"Use": [{"Read": place(1, &shared)}, "No"]}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": global_decls,
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    /// `fn use_id(p: *mut T) -> &T { id(&*p) }` calling an Opaque import of
    /// `id`. Same `p` / `&*p` scaffolding as [`id_caller_json_for`]; dest
    /// and the callee result are `&T`.
    fn id_identity_caller_json_for(scalar_ty: serde_json::Value) -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let shared = json!({"Ref": [null, scalar_ty.clone(), "Shared"]});
        let ptr_ty = json!({"RawPtr": [scalar_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let deref_p = json!({
            "kind": {"Projection": [place(1, &ptr_ty), "Deref"]},
            "ty": scalar_ty.clone()
        });
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "id"], false),
                        "signature": {"is_unsafe": true, "inputs": [shared.clone()], "output": shared.clone()},
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["caller", "use_id"], true),
                        "signature": {"is_unsafe": true, "inputs": [ptr_ty.clone()], "output": shared.clone()},
                        "body": {"Unstructured": {
                            "span": span,
                            "locals": {
                                "arg_count": 1,
                                "locals": [
                                    local(0, None, &shared),
                                    local(1, Some("p"), &ptr_ty),
                                    local(2, Some("q"), &shared)
                                ]
                            },
                            "body": [
                                {
                                    "statements": [{
                                        "span": span,
                                        "kind": {"Assign": [
                                            place(2, &shared),
                                            {"Ref": {
                                                "place": deref_p,
                                                "kind": "Shared",
                                                "ptr_metadata": null
                                            }}
                                        ]}
                                    }],
                                    "kind": "Regular",
                                    "terminator": {"span": span, "kind": {"Call": {
                                        "call": {
                                            "func": {"Regular": {
                                                "kind": {"Fun": 0},
                                                "generics": {
                                                    "regions": [],
                                                    "types": [],
                                                    "const_generics": [],
                                                    "trait_refs": []
                                                }
                                            }},
                                            "args": [{"Read": place(2, &shared)}]
                                        },
                                        "dest": place(0, &shared),
                                        "target": 2,
                                        "on_unwind": 1
                                    }}}
                                },
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                            ]
                        }}
                    }
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    /// `fn field_mut(o: &mut Obj) -> &mut i64 { &mut o.f }` on the defining crate.
    fn field_mut_defining_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let obj_ty = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let mut_obj = json!({"Ref": [null, obj_ty.clone(), "Mut"]});
        let mut_i64 = json!({"Ref": [null, i64_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let field_f = json!({
            "kind": {
                "Projection": [
                    {
                        "kind": {"Projection": [place(1, &mut_obj), "Deref"]},
                        "ty": obj_ty.clone()
                    },
                    {"Field": [null, 0]}
                ]
            },
            "ty": i64_ty.clone()
        });
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "field_mut"], true),
                    "signature": {"is_unsafe": true, "inputs": [mut_obj.clone()], "output": mut_i64.clone()},
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &mut_i64), local(1, Some("o"), &mut_obj)]
                        },
                        "body": [{
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &mut_i64),
                                    {"Ref": {
                                        "place": field_f,
                                        "kind": "Mut",
                                        "ptr_metadata": null
                                    }}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "Obj"], true),
                    "kind": {"Struct": [{"name": "f", "ty": i64_ty, "attr_info": null}]},
                    "layout": [{
                        "key": "fixture-target",
                        "value": {
                            "size": 8,
                            "align": 8,
                            "variant_layouts": [{"field_offsets": [0]}],
                            "repr": {"transparent": false}
                        }
                    }]
                }],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    /// `fn use_field(x: i64) -> &mut i64 { field_mut(x) }` calling an Opaque
    /// import of `field_mut`. The parent `defn::Obj` is absent here, so
    /// remapping the defining crate's FieldInterior return is
    /// `remap-fi-no-dest`.
    fn field_mut_caller_absent_obj_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let mut_i64 = json!({"Ref": [null, i64_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "field_mut"], false),
                        "signature": {"is_unsafe": true, "inputs": [i64_ty.clone()], "output": mut_i64.clone()},
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["caller", "use_field"], true),
                        "signature": {"is_unsafe": true, "inputs": [i64_ty.clone()], "output": mut_i64.clone()},
                        "body": {"Unstructured": {
                            "span": span,
                            "locals": {
                                "arg_count": 1,
                                "locals": [local(0, None, &mut_i64), local(1, Some("x"), &i64_ty)]
                            },
                            "body": [
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                                    "call": {
                                        "func": {"Regular": {
                                            "kind": {"Fun": 0},
                                            "generics": {
                                                "regions": [],
                                                "types": [],
                                                "const_generics": [],
                                                "trait_refs": []
                                            }
                                        }},
                                        "args": [{"Read": place(1, &i64_ty)}]
                                    },
                                    "dest": place(0, &mut_i64),
                                    "target": 2,
                                    "on_unwind": 1
                                }}}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                            ]
                        }}
                    }
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn cast_defining_json() -> String {
        cast_defining_json_for_look_inside(true)
    }

    fn cast_defining_json_for_look_inside(look_inside: bool) -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let global_decls = if look_inside {
            json!([])
        } else {
            json!([{
                "def_id": 0,
                "item_meta": meta(&["defn", "_jit_look_inside_cast"], true),
                "global_kind": "NamedConst",
                "ty": {"Scalar": "Bool"},
                "value": [{"Bool": false}, {"Scalar": "Bool"}]
            }])
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "cast"], true),
                    "signature": {"is_unsafe": false, "inputs": [tvar], "output": tvar},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &tvar), local(1, Some("v"), &tvar)]
                        },
                        "body": [{
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &tvar),
                                    {"Use": [{"Read": place(1, &tvar)}, "Yes"]}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": global_decls,
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["alloc", "string", "String"], false),
                    "kind": "Opaque",
                    "src": "Normal"
                }],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn cast_caller_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let string_ty = json!({"Adt": {"id": 1, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let call_cast = |id: u64, name: &str, ty: &serde_json::Value| {
            json!({
                "def_id": id,
                "item_meta": meta(&["caller", name], true),
                "signature": {"is_unsafe": false, "inputs": [ty], "output": ty},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {
                        "arg_count": 1,
                        "locals": [local(0, None, ty), local(1, Some("v"), ty)]
                    },
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                            "call": {
                                "func": {"Regular": {
                                    "kind": {"Fun": 0},
                                    "generics": {"regions": [], "types": [ty], "const_generics": [], "trait_refs": []}
                                }},
                                "args": [{"Read": place(1, ty)}]
                            },
                            "dest": place(0, ty),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                    ]
                }}
            })
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "cast"], false),
                        "signature": {"is_unsafe": false, "inputs": [tvar], "output": tvar},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    call_cast(1, "use_i64", &i64_ty),
                    call_cast(2, "use_string", &string_ty)
                ],
                "global_decls": [],
                "type_decls": [
                    null,
                    {
                        "def_id": 1,
                        "item_meta": meta(&["alloc", "string", "String"], false),
                        "kind": "Opaque",
                        "src": "Normal"
                    }
                ],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn alloc_defining_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let star_mut_t = json!({"RawPtr": [tvar.clone(), "Mut"]});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "alloc"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": star_mut_t.clone()},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 0,
                            "locals": [local(0, None, &star_mut_t)]
                        },
                        "body": [{
                            "statements": [],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "_jit_look_inside_alloc"], true),
                    "global_kind": "NamedConst",
                    "ty": {"Scalar": "Bool"},
                    "value": [{"Bool": false}, {"Scalar": "Bool"}]
                }],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "Item"], true),
                    "kind": "Opaque",
                    "src": "Normal"
                }],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn alloc_caller_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let star_mut_t = json!({"RawPtr": [tvar.clone(), "Mut"]});
        let item_ty = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let star_mut_item = json!({"RawPtr": [item_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "alloc"], false),
                        "signature": {"is_unsafe": false, "inputs": [], "output": star_mut_t.clone()},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["caller", "use_item"], true),
                        "signature": {"is_unsafe": false, "inputs": [], "output": star_mut_item.clone()},
                        "body": {"Unstructured": {
                            "span": span,
                            "locals": {
                                "arg_count": 0,
                                "locals": [local(0, None, &star_mut_item)]
                            },
                            "body": [
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                                    "call": {
                                        "func": {"Regular": {
                                            "kind": {"Fun": 0},
                                            "generics": {"regions": [], "types": [item_ty], "const_generics": [], "trait_refs": []}
                                        }},
                                        "args": []
                                    },
                                    "dest": place(0, &star_mut_item),
                                    "target": 2,
                                    "on_unwind": 1
                                }}}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                            ]
                        }}
                    }
                ],
                "global_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "Item"], false),
                    "kind": "Opaque",
                    "src": "Normal"
                }],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    /// `fn use_local() -> *mut Local { alloc::<Local>() }` calling an
    /// Opaque import of `alloc`. `caller::Local` is absent from the
    /// defining crate, so remapping the caller's generics is
    /// `remap-adt-foreign-nominal`.
    fn alloc_caller_local_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let star_mut_t = json!({"RawPtr": [tvar.clone(), "Mut"]});
        let local_ty = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let star_mut_local = json!({"RawPtr": [local_ty.clone(), "Mut"]});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "alloc"], false),
                        "signature": {"is_unsafe": false, "inputs": [], "output": star_mut_t.clone()},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["caller", "use_local"], true),
                        "signature": {"is_unsafe": false, "inputs": [], "output": star_mut_local.clone()},
                        "body": {"Unstructured": {
                            "span": span,
                            "locals": {
                                "arg_count": 0,
                                "locals": [local(0, None, &star_mut_local)]
                            },
                            "body": [
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                                    "call": {
                                        "func": {"Regular": {
                                            "kind": {"Fun": 0},
                                            "generics": {"regions": [], "types": [local_ty], "const_generics": [], "trait_refs": []}
                                        }},
                                        "args": []
                                    },
                                    "dest": place(0, &star_mut_local),
                                    "target": 2,
                                    "on_unwind": 1
                                }}}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                            ]
                        }}
                    }
                ],
                "global_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["caller", "Local"], true),
                    "kind": "Opaque",
                    "src": "Normal"
                }],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn defining_count_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(count_defining_json().as_bytes())
            .expect("defining count dont_look_inside llbc")
    }

    fn caller_count_llbc() -> Llbc {
        Llbc::from_slice(count_caller_json().as_bytes()).expect("caller count llbc")
    }

    fn count_defining_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "count"], true),
                    "signature": {"is_unsafe": false, "inputs": [tvar.clone()], "output": i64_ty.clone()},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &i64_ty), local(1, Some("x"), &tvar)]
                        },
                        "body": [{
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &i64_ty),
                                    {"Use": [{"Const": [
                                        {"Integer": {"Signed": ["I64", "0"]}},
                                        i64_ty.clone()
                                    ]}, "No"]}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "_jit_look_inside_count"], true),
                    "global_kind": "NamedConst",
                    "ty": {"Scalar": "Bool"},
                    "value": [{"Bool": false}, {"Scalar": "Bool"}]
                }],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn count_caller_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let f64_ty = json!({"Scalar": {"Float": "F64"}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let call_count = |id: u64, name: &str, arg_ty: &serde_json::Value| {
            json!({
                "def_id": id,
                "item_meta": meta(&["caller", name], true),
                "signature": {"is_unsafe": false, "inputs": [arg_ty], "output": i64_ty.clone()},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {
                        "arg_count": 1,
                        "locals": [local(0, None, &i64_ty), local(1, Some("v"), arg_ty)]
                    },
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                            "call": {
                                "func": {"Regular": {
                                    "kind": {"Fun": 0},
                                    "generics": {"regions": [], "types": [arg_ty], "const_generics": [], "trait_refs": []}
                                }},
                                "args": [{"Read": place(1, arg_ty)}]
                            },
                            "dest": place(0, &i64_ty),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                    ]
                }}
            })
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "count"], false),
                        "signature": {"is_unsafe": false, "inputs": [tvar.clone()], "output": i64_ty.clone()},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    call_count(1, "use_i64", &i64_ty),
                    call_count(2, "use_f64", &f64_ty)
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn defining_as_ptr_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(as_ptr_defining_json().as_bytes())
            .expect("defining as_ptr dont_look_inside llbc")
    }

    fn caller_as_ptr_llbc() -> Llbc {
        Llbc::from_slice(as_ptr_caller_json().as_bytes()).expect("caller as_ptr llbc")
    }

    fn as_ptr_defining_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let star_mut_t = json!({"RawPtr": [tvar.clone(), "Mut"]});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "as_ptr"], true),
                    "signature": {"is_unsafe": false, "inputs": [tvar.clone()], "output": star_mut_t.clone()},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 1,
                            "locals": [local(0, None, &star_mut_t), local(1, Some("x"), &tvar)]
                        },
                        "body": [{
                            "statements": [],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "_jit_look_inside_as_ptr"], true),
                    "global_kind": "NamedConst",
                    "ty": {"Scalar": "Bool"},
                    "value": [{"Bool": false}, {"Scalar": "Bool"}]
                }],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn as_ptr_caller_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let star_mut_t = json!({"RawPtr": [tvar.clone(), "Mut"]});
        let u8_ty = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
        let i8_ty = json!({"Scalar": {"Integer": {"Signed": "I8"}}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let call_as_ptr = |id: u64, name: &str, arg_ty: &serde_json::Value| {
            let dest_ty = json!({"RawPtr": [arg_ty.clone(), "Mut"]});
            json!({
                "def_id": id,
                "item_meta": meta(&["caller", name], true),
                "signature": {"is_unsafe": false, "inputs": [arg_ty], "output": dest_ty.clone()},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {
                        "arg_count": 1,
                        "locals": [local(0, None, &dest_ty), local(1, Some("v"), arg_ty)]
                    },
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                            "call": {
                                "func": {"Regular": {
                                    "kind": {"Fun": 0},
                                    "generics": {"regions": [], "types": [arg_ty], "const_generics": [], "trait_refs": []}
                                }},
                                "args": [{"Read": place(1, arg_ty)}]
                            },
                            "dest": place(0, &dest_ty),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                    ]
                }}
            })
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "as_ptr"], false),
                        "signature": {"is_unsafe": false, "inputs": [tvar.clone()], "output": star_mut_t.clone()},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    call_as_ptr(1, "use_u8", &u8_ty),
                    call_as_ptr(2, "use_i8", &i8_ty)
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn defining_get_fn_dont_look_inside_llbc() -> Llbc {
        Llbc::from_slice(get_fn_defining_json().as_bytes())
            .expect("defining get_fn dont_look_inside llbc")
    }

    fn caller_get_fn_llbc() -> Llbc {
        Llbc::from_slice(get_fn_caller_json().as_bytes()).expect("caller get_fn llbc")
    }

    fn get_fn_defining_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let fn_ptr_t = json!({"FnPtr": {"skip_binder": {
            "inputs": [],
            "output": tvar.clone(),
            "is_unsafe": false
        }}});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "get_fn"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": fn_ptr_t.clone()},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {
                            "arg_count": 0,
                            "locals": [local(0, None, &fn_ptr_t)]
                        },
                        "body": [{
                            "statements": [],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": "Return"}
                        }]
                    }}
                }],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["defn", "_jit_look_inside_get_fn"], true),
                    "global_kind": "NamedConst",
                    "ty": {"Scalar": "Bool"},
                    "value": [{"Bool": false}, {"Scalar": "Bool"}]
                }],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    fn get_fn_caller_json() -> String {
        use serde_json::json;
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], local: bool| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": local
            })
        };
        let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
        let fn_ptr_t = json!({"FnPtr": {"skip_binder": {
            "inputs": [],
            "output": tvar.clone(),
            "is_unsafe": false
        }}});
        let u8_ty = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
        let i8_ty = json!({"Scalar": {"Integer": {"Signed": "I8"}}});
        let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
        let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
        let call_get_fn = |id: u64, name: &str, arg_ty: &serde_json::Value| {
            let dest_ty = json!({"FnPtr": {"skip_binder": {
                "inputs": [],
                "output": arg_ty.clone(),
                "is_unsafe": false
            }}});
            json!({
                "def_id": id,
                "item_meta": meta(&["caller", name], true),
                "signature": {"is_unsafe": false, "inputs": [], "output": dest_ty.clone()},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {
                        "arg_count": 0,
                        "locals": [local(0, None, &dest_ty)]
                    },
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                            "call": {
                                "func": {"Regular": {
                                    "kind": {"Fun": 0},
                                    "generics": {"regions": [], "types": [arg_ty], "const_generics": [], "trait_refs": []}
                                }},
                                "args": []
                            },
                            "dest": place(0, &dest_ty),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                    ]
                }}
            })
        };
        let file = json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["defn", "get_fn"], false),
                        "signature": {"is_unsafe": false, "inputs": [], "output": fn_ptr_t.clone()},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "T"}],
                            "const_generics": [],
                            "trait_clauses": []
                        },
                        "body": "Opaque"
                    },
                    call_get_fn(1, "use_u8", &u8_ty),
                    call_get_fn(2, "use_i8", &i8_ty)
                ],
                "global_decls": [],
                "type_decls": [],
                "trait_decls": [],
                "trait_impls": [],
                "files": []
            }
        });
        file.to_string()
    }

    const OBJECT_LLBC: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-object.ullbc"
    );
    const INTERP_LLBC: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );

    fn load_llbc_if_present(path: &str) -> Option<Llbc> {
        if !std::path::Path::new(path).is_file() {
            eprintln!("skipping: {path} is missing; run `python3 scripts/extract-llbc.py`");
            return None;
        }
        Some(Llbc::load(path).unwrap_or_else(|err| panic!("load {path}: {err}")))
    }

    /// DirectCall of a capturing-closure body through a wrapper must be a
    /// regular candidate (`call.py guess_call_kind` / `is_candidate`). A
    /// residual of that FunDecl has no `getfunctionptr`.
    #[test]
    fn capturing_closure_through_wrapper_is_regular_candidate() {
        use crate::call::{CallControl, CallKind, GraphSource, GraphTransform};
        use crate::front::mir::{harvest_path_for_fun_decl, registered_path_for_fun_decl};
        use crate::parse::CallPath;
        use crate::policy::DefaultJitPolicy;
        use majit_charon_reader::TypeDeclSrc;

        let Some(llbc) = load_llbc_if_present(INTERP_LLBC) else {
            return;
        };
        let body_ids: Vec<u64> = llbc
            .iter_type_decls()
            .filter_map(|td| {
                let TypeDeclSrc::Closure(info) = &td.src else {
                    return None;
                };
                td.item_meta
                    .name_path_str()
                    .contains("builtin_code_fastcall_1")
                    .then_some(info.closure_body_id)?
            })
            .collect();
        assert!(
            !body_ids.is_empty(),
            "builtin_code_fastcall_1 owns a closure body"
        );
        let mut body_paths: Vec<(CallPath, CallPath)> = Vec::new();
        for id in &body_ids {
            let Some(fd) = llbc.fn_by_id(*id) else {
                continue;
            };
            body_paths.push((
                harvest_path_for_fun_decl(&llbc, fd),
                registered_path_for_fun_decl(&llbc, fd),
            ));
        }
        let gc_struct_ids = mir::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let declarations = FuncObjDeclarations::default();
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            declarations.clone(),
            Default::default(),
        );
        let program = provider.lower_prelinked_crate(
            llbc,
            &["gateway"],
            &HashSet::new(),
            &gc_struct_ids,
            &HashSet::new(),
        );
        let mut declared = 0usize;
        let mut built = 0usize;
        for id in &body_ids {
            let Some(func) = program
                .functions
                .iter()
                .find(|f| f.fun_decl_id == Some(*id))
            else {
                continue;
            };
            declared += 1;
            if func.lazy_graph().get().is_some() {
                built += 1;
            }
        }
        let wrapper = program
            .functions
            .iter()
            .find(|f| f.module_path == "gateway" && f.name == "builtin_code_fastcall_1");

        let mut cc = CallControl::new();
        cc.use_funcobj_declarations(declarations);
        for func in &program.functions {
            let source = GraphSource::Lazy {
                graph: func.lazy_graph().clone(),
                transform: GraphTransform::default(),
            };
            if !func.harvest_segments.is_empty() {
                let harvest = CallPath::from_segments(func.harvest_segments.iter().cloned());
                cc.register_function_graph(harvest.clone(), source.clone());
                cc.function_graphs_mut().mark_canonical_path(&harvest);
                if !func.call_segments.is_empty() {
                    let unique = CallPath::from_segments(func.call_segments.iter().cloned());
                    if unique != harvest {
                        cc.function_graphs_mut().share_path(unique, &harvest);
                    }
                }
            } else if !func.call_segments.is_empty() {
                cc.register_function_graph(
                    CallPath::from_segments(func.call_segments.iter().cloned()),
                    source,
                );
            }
        }
        let wrapper_path = wrapper
            .map(|func| {
                if !func.harvest_segments.is_empty() {
                    CallPath::from_segments(func.harvest_segments.iter().cloned())
                } else {
                    CallPath::from_segments(["gateway", "builtin_code_fastcall_1"])
                }
            })
            .unwrap_or_else(|| CallPath::from_segments(["gateway", "builtin_code_fastcall_1"]));
        cc.mark_portal(wrapper_path.clone());
        let mut policy = DefaultJitPolicy::new();
        cc.find_all_graphs(&mut policy);
        let body_is_candidate = body_paths
            .iter()
            .any(|(harvest, identity)| cc.is_candidate(harvest) || cc.is_candidate(identity));
        let mut residual_names_closure_body = false;
        let candidates: Vec<CallPath> = cc.candidate_graphs().iter().cloned().collect();
        for path in &candidates {
            let Some(graph) = cc.function_graphs().get(path) else {
                continue;
            };
            for block in &graph.blocks {
                for op in &block.operations {
                    let OpKind::Call { target, .. } = &op.kind else {
                        continue;
                    };
                    if target.is_closure_body() && cc.guess_call_kind(op) == CallKind::Residual {
                        residual_names_closure_body = true;
                    }
                }
            }
        }
        assert!(
            declared > 0 && built == declared && body_is_candidate && !residual_names_closure_body,
            "capturing closure through builtin_code_fastcall_1 must be a regular candidate \
             (declared={declared} built={built} body={body_is_candidate} \
             residual_body={residual_names_closure_body})"
        );
    }

    fn program_function<'a>(
        program: &'a SemanticProgram,
        module_path: &str,
        name: &str,
    ) -> &'a SemanticFunction {
        program
            .functions
            .iter()
            .find(|function| function.module_path == module_path && function.name == name)
            .unwrap_or_else(|| {
                let names: Vec<_> = program
                    .functions
                    .iter()
                    .map(|function| format!("{}::{}", function.module_path, function.name))
                    .collect();
                panic!("missing {module_path}::{name} in {names:?}")
            })
    }

    fn producer(graph: &FunctionGraph, var_id: u64) -> Option<(BlockId, &SpaceOperation)> {
        graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| {
                    op.result
                        .as_ref()
                        .is_some_and(|result| result.id() == var_id)
                })
                .map(|op| (block.id, op))
        })
    }

    fn is_cast_op(kind: &OpKind) -> Option<&Variable> {
        match kind {
            OpKind::UnaryOp { op, operand, .. }
                if op == "same_as" || op == "cast_int_to_ptr" || op == "cast_ptr_to_int" =>
            {
                Some(operand)
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().is_some_and(|s| {
                s == "cast_int_to_ptr" || s == "cast_ptr_to_int" || s == "same_as"
            }) =>
            {
                args.first().and_then(|arg| arg.as_variable())
            }
            _ => None,
        }
    }

    fn call_leaf_name(target: &CallTarget) -> Option<&str> {
        match target {
            CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
            CallTarget::Method { name, .. } => Some(name.as_str()),
            _ => None,
        }
    }

    fn op_call_leaf(op: &SpaceOperation) -> Option<&str> {
        match &op.kind {
            OpKind::Call { target, .. } => call_leaf_name(target),
            _ => None,
        }
    }

    fn is_pair_slot_helper(leaf: &str) -> bool {
        matches!(
            leaf,
            "ll_slice_len_slot_new"
                | "ll_slice_len_slot_take"
                | "ll_slice_len_slot_store"
                | "ll_dyn_meta_slot_take"
                | "ll_dyn_meta_slot_store"
        )
    }

    fn unwrap_same_as<'a>(graph: &'a FunctionGraph, var: &'a Variable) -> &'a Variable {
        if let Some((_, op)) = producer(graph, var.id()) {
            match &op.kind {
                OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                    return unwrap_same_as(graph, operand);
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("same_as") => {
                    if let Some(src) = args.first().and_then(|arg| arg.as_variable()) {
                        return unwrap_same_as(graph, src);
                    }
                }
                _ => {}
            }
        }
        var
    }

    /// Follow casts / `same_as` / block-argument links to the `Call` that
    /// produced `var`. Phi predecessors must agree on the call leaf.
    fn walk_to_producing_call<'a>(
        graph: &'a FunctionGraph,
        block: BlockId,
        var: &Variable,
        seen: &mut HashSet<(usize, u64)>,
    ) -> Option<&'a SpaceOperation> {
        if !seen.insert((block.0, var.id())) {
            return None;
        }
        if let Some((def_block, op)) = producer(graph, var.id()) {
            return match &op.kind {
                kind if is_cast_op(kind).is_some() => {
                    walk_to_producing_call(graph, def_block, is_cast_op(kind).unwrap(), seen)
                }
                OpKind::Call { .. } => Some(op),
                _ => None,
            };
        }
        let Some(block_ref) = graph.blocks.get(block.0) else {
            return None;
        };
        let preds = graph.predecessors(block);
        if preds.is_empty() {
            return None;
        }
        let index = block_ref.inputargs.iter().position(|arg| arg == var);
        let mut found: Option<&SpaceOperation> = None;
        for pred in &preds {
            let Some(pred_block) = graph.blocks.get(pred.0) else {
                return None;
            };
            let incoming: Vec<_> = pred_block
                .exits
                .iter()
                .filter(|link| link.target == block)
                .collect();
            if incoming.is_empty() {
                return None;
            }
            for link in &incoming {
                let src = if let Some(index) = index {
                    link.args.get(index).and_then(|arg| arg.as_variable())
                } else {
                    Some(var)
                };
                let Some(src) = src else {
                    return None;
                };
                let Some(op) = walk_to_producing_call(graph, *pred, src, seen) else {
                    return None;
                };
                match found {
                    None => found = Some(op),
                    Some(prev) if op_call_leaf(prev) == op_call_leaf(op) => {}
                    Some(_) => return None,
                }
            }
        }
        found
    }

    /// The pair-ABI data call is the non-helper `Call` that received the
    /// same slot `ll_dyn_meta_slot_take` later reads.
    fn pair_abi_data_call_leaf(graph: &FunctionGraph, meta_op: &SpaceOperation) -> Option<String> {
        let OpKind::Call { target, args, .. } = &meta_op.kind else {
            return None;
        };
        if call_leaf_name(target) != Some("ll_dyn_meta_slot_take") {
            return None;
        }
        let slot = args.first().and_then(|arg| arg.as_variable())?;
        let slot_id = unwrap_same_as(graph, slot).id();
        let mut found: Option<String> = None;
        for block in &graph.blocks {
            for op in &block.operations {
                let OpKind::Call { target, args, .. } = &op.kind else {
                    continue;
                };
                let Some(leaf) = call_leaf_name(target) else {
                    continue;
                };
                if is_pair_slot_helper(leaf) {
                    continue;
                }
                let uses_slot = args.iter().any(|arg| {
                    arg.as_variable()
                        .is_some_and(|var| unwrap_same_as(graph, var).id() == slot_id)
                });
                if !uses_slot {
                    continue;
                }
                match &found {
                    None => found = Some(leaf.to_string()),
                    Some(prev) if prev == leaf => {}
                    Some(_) => return None,
                }
            }
        }
        found
    }

    fn assert_vtable_slot_indirect_call(
        graph: &FunctionGraph,
        trait_root: &str,
        method_name: &str,
    ) {
        let field_name = format!("method_{method_name}");
        let expected_key = Some(crate::model::IndirectFamilyKey::dyn_trait(
            trait_root,
            method_name,
        ));
        let mut hits = 0usize;
        for block in &graph.blocks {
            for op in &block.operations {
                let OpKind::IndirectCall {
                    funcptr,
                    args,
                    family_key,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if family_key != &expected_key {
                    continue;
                }
                hits += 1;
                let Some((_, funcptr_op)) = producer(graph, funcptr.id()) else {
                    panic!(
                        "{trait_root}::{method_name} funcptr has no producer\n{}",
                        graph.dump()
                    );
                };
                let OpKind::FieldRead { base, field, .. } = &funcptr_op.kind else {
                    panic!(
                        "{trait_root}::{method_name} funcptr is not a FieldRead: {:?}\n{}",
                        funcptr_op.kind,
                        graph.dump()
                    );
                };
                assert_eq!(
                    field.name, field_name,
                    "{trait_root}::{method_name} funcptr field"
                );
                assert_eq!(
                    field.owner_root.as_deref(),
                    Some("dictmultiobject::DictStrategy::{vtable}"),
                    "{trait_root}::{method_name} vtable owner_root"
                );
                let mut seen = HashSet::new();
                let Some(meta_op) = walk_to_producing_call(graph, block.id, base, &mut seen) else {
                    panic!("{field_name} base does not reach a Call\n{}", graph.dump());
                };
                assert_eq!(
                    op_call_leaf(meta_op),
                    Some("ll_dyn_meta_slot_take"),
                    "{field_name} base does not reach ll_dyn_meta_slot_take\n{}",
                    graph.dump()
                );
                let data_leaf = pair_abi_data_call_leaf(graph, meta_op).unwrap_or_else(|| {
                    panic!(
                        "{trait_root}::{method_name} ll_dyn_meta_slot_take slot has no unique pair-ABI data call\n{}",
                        graph.dump()
                    )
                });
                let receiver = args.first().unwrap_or_else(|| {
                    panic!("{trait_root}::{method_name} IndirectCall has no args[0]")
                });
                let mut seen = HashSet::new();
                let Some(data_op) = walk_to_producing_call(graph, block.id, receiver, &mut seen)
                else {
                    panic!(
                        "{trait_root}::{method_name} args[0] does not reach a Call\n{}",
                        graph.dump()
                    );
                };
                assert_eq!(
                    op_call_leaf(data_op),
                    Some(data_leaf.as_str()),
                    "{trait_root}::{method_name} args[0] does not reach {data_leaf}\n{}",
                    graph.dump()
                );
                let concrete = FunctionGraph::concretetype_of(base);
                let OpKind::Call { result_ty, .. } = &meta_op.kind else {
                    panic!(
                        "{field_name} producer is not a Call: {:?}\n{}",
                        meta_op.kind,
                        graph.dump()
                    );
                };
                assert_eq!(
                    result_ty,
                    &ValueType::Int,
                    "vtable word must be an int so getfield_raw_i loads it; concretetype={concrete:?} result_ty={result_ty:?}\n{}",
                    graph.dump()
                );
            }
        }
        assert!(
            hits > 0,
            "no IndirectCall family_key=({trait_root}, {method_name})\n{}",
            graph.dump()
        );
    }

    /// Path B: a bodyless `dyn DictStrategy` method lowers to a
    /// `{vtable}.method_*` FieldRead plus `IndirectCall { family_key }`
    /// (`rclass.py` `getclsfield`, `rpbc.py` `FunctionReprBase.call`).
    /// The vtable word is `ll_dyn_meta_slot_take` of the pair-ABI slot the
    /// `&dyn` call filled; the receiver is that call's data word.
    ///
    /// `finditem_str_named`'s jitted shortcut calls
    /// `get_strategy().getitem_str_hashed` (`W_DictMultiObject.getitem_str`
    /// is `get_strategy().getitem_str`; hashed is the digest-carrying slot,
    /// `rstr.py` `ll_strhash`). The default of `getitem_str_hashed` is
    /// `getitem_str`, but overrides live on the hashed slot, so the vtable
    /// word is `method_getitem_str_hashed`.
    #[test]
    fn finditem_str_named_calls_getitem_str_hashed_through_the_vtable_slot() {
        let Some(object_llbc) = load_llbc_if_present(OBJECT_LLBC) else {
            return;
        };
        let Some(interp_llbc) = load_llbc_if_present(INTERP_LLBC) else {
            return;
        };
        let mut provider = GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            HashMap::new(),
            FuncObjDeclarations::default(),
            Default::default(),
        );
        provider.lower_named_for_test(object_llbc, &["w_dict_get_strategy"]);
        let program =
            provider.lower_named_for_test(interp_llbc, &["finditem_str_named", "view_as_kwargs"]);
        let finditem = program_function(&program, "baseobjspace", "finditem_str_named");
        let finditem_graph = finditem.lazy_graph().get().unwrap_or_else(|| {
            panic!(
                "{}::{} body did not lower",
                finditem.module_path, finditem.name
            )
        });
        assert_vtable_slot_indirect_call(finditem_graph, "DictStrategy", "getitem_str_hashed");
        let view = program_function(&program, "baseobjspace", "view_as_kwargs");
        let view_graph = view
            .lazy_graph()
            .get()
            .unwrap_or_else(|| panic!("{}::{} body did not lower", view.module_path, view.name));
        assert_vtable_slot_indirect_call(view_graph, "DictStrategy", "view_as_kwargs");
    }

    fn impls_with_owner_leaf<'a>(
        program: &'a SemanticProgram,
        method: &str,
        owner_leaf: &str,
    ) -> Vec<&'a SemanticFunction> {
        program
            .functions
            .iter()
            .filter(|function| {
                function.name == method
                    && function
                        .self_ty_root
                        .as_deref()
                        .is_some_and(|owner| owner.rsplit("::").next() == Some(owner_leaf))
            })
            .collect()
    }

    fn require_impl<'a>(
        program: &'a SemanticProgram,
        method: &str,
        owner_leaf: &str,
    ) -> &'a SemanticFunction {
        let impls = impls_with_owner_leaf(program, method, owner_leaf);
        let trait_impls: Vec<_> = impls
            .iter()
            .copied()
            .filter(|function| function.trait_root.is_some())
            .collect();
        match trait_impls.as_slice() {
            [one] => *one,
            [] => panic!(
                "no trait-impl {owner_leaf}::{method}; candidates: {:?}",
                impls
                    .iter()
                    .map(|function| (
                        function.self_ty_root.as_deref(),
                        function.trait_root.as_deref(),
                        function.trait_qualified.as_deref(),
                        function.trait_impl_identity.as_deref()
                    ))
                    .collect::<Vec<_>>()
            ),
            _ => panic!(
                "ambiguous trait-impl {owner_leaf}::{method}: {} matches",
                trait_impls.len()
            ),
        }
    }

    fn family_mentions(family: &[crate::parse::CallPath], needle: &str) -> bool {
        family
            .iter()
            .any(|path| path.segments.iter().any(|segment| segment.contains(needle)))
    }

    /// `lib.rs` family insert (`rpbc.py FunctionReprBase.call` /
    /// `row_of_graphs.values()`): every `(self_ty_root, trait_root)` pair.
    fn register_trait_families_like_production(
        program: &SemanticProgram,
        call_control: &mut crate::call::CallControl,
    ) {
        for func in &program.functions {
            let (Some(owner), Some(trait_leaf)) = (&func.self_ty_root, &func.trait_root) else {
                continue;
            };
            let path = match func.trait_impl_identity.as_deref() {
                Some(identity) => crate::parse::CallPath::from_segments(
                    crate::front::mir::trait_impl_identity_path(owner, identity, &func.name),
                ),
                None => crate::parse::CallPath::for_impl_method(owner, &func.name),
            };
            call_control.register_trait_family_path(&func.name, trait_leaf, path);
        }
        for func in &program.functions {
            let (None, Some(trait_leaf)) = (&func.self_ty_root, &func.trait_root) else {
                continue;
            };
            let impl_type = format!("<default methods of {trait_leaf}>");
            call_control.register_trait_family_member(&func.name, trait_leaf, &impl_type);
        }
    }

    /// Interpreter-crate overrides of a pyre-object trait join the same
    /// PBC family the object-crate impls and the vtable call sites use.
    /// Charon `item_meta.is_local` is the extraction crate, not the
    /// translated-program boundary (`local_crates::is_local_crate_root`).
    #[test]
    fn dict_strategy_indirect_families_include_cross_crate_overrides() {
        let Some(object_llbc) = load_llbc_if_present(OBJECT_LLBC) else {
            return;
        };
        let Some(interp_llbc) = load_llbc_if_present(INTERP_LLBC) else {
            return;
        };
        let object_crate = object_llbc.crate_name().to_string();
        let interp_crate = interp_llbc.crate_name().to_string();
        crate::local_crates::with_local_crate_root(&object_crate, || {
            crate::local_crates::with_local_crate_root(&interp_crate, || {
                let skipped: mir::LoweringSkips = Default::default();
                let mut provider = GraphBodyProvider::new(
                    crate::HostStaticAddrs::default(),
                    &[],
                    HashMap::new(),
                    FuncObjDeclarations::default(),
                    skipped.clone(),
                );
                let object_program =
                    provider.lower_named_for_test(object_llbc, &["getitem_str", "view_as_kwargs"]);
                let interp_program =
                    provider.lower_named_for_test(interp_llbc, &["getitem_str", "view_as_kwargs"]);

                let object_get = require_impl(&object_program, "getitem_str", "ObjectDictStrategy");
                let unicode_get =
                    require_impl(&object_program, "getitem_str", "UnicodeDictStrategy");
                let module_get = require_impl(&object_program, "getitem_str", "ModuleDictStrategy");
                let mapdict_get = require_impl(&interp_program, "getitem_str", "MapDictStrategy");
                let classdict_get =
                    require_impl(&interp_program, "getitem_str", "ClassDictStrategySlot");
                let unicode_kwargs =
                    require_impl(&object_program, "view_as_kwargs", "UnicodeDictStrategy");
                let default_get = object_program
                    .functions
                    .iter()
                    .find(|function| {
                        function.name == "getitem_str"
                            && function.self_ty_root.is_none()
                            && function.trait_root.as_deref() == Some("DictStrategy")
                    })
                    .expect("DictStrategy default getitem_str");

                let trait_root = object_get.trait_root.as_deref();
                let trait_qualified = object_get.trait_qualified.as_deref();
                assert_eq!(
                    trait_root,
                    Some("DictStrategy"),
                    "object-side trait_root={trait_root:?} trait_qualified={trait_qualified:?}"
                );
                for (label, function) in [
                    ("ObjectDictStrategy", object_get),
                    ("UnicodeDictStrategy", unicode_get),
                    ("ModuleDictStrategy", module_get),
                    ("MapDictStrategy", mapdict_get),
                    ("ClassDictStrategySlot", classdict_get),
                    ("UnicodeDictStrategy.view_as_kwargs", unicode_kwargs),
                ] {
                    assert_eq!(
                        (
                            function.trait_root.as_deref(),
                            function.trait_qualified.as_deref()
                        ),
                        (trait_root, trait_qualified),
                        "{label} trait_root={:?} trait_qualified={:?} vs object-side {trait_root:?} {trait_qualified:?}",
                        function.trait_root,
                        function.trait_qualified
                    );
                }
                // Default bodies leave `trait_qualified` empty; the family
                // key is still the leaf `trait_root`.
                assert_eq!(default_get.trait_root.as_deref(), Some("DictStrategy"));
                assert_eq!(default_get.trait_qualified, None);

                let mut call_control = crate::call::CallControl::new();
                register_trait_families_like_production(&object_program, &mut call_control);
                register_trait_families_like_production(&interp_program, &mut call_control);
                let family_get = call_control.all_impls_for_indirect("DictStrategy", "getitem_str");
                let family_kw =
                    call_control.all_impls_for_indirect("DictStrategy", "view_as_kwargs");
                for needle in [
                    "MapDictStrategy",
                    "ClassDictStrategySlot",
                    "ObjectDictStrategy",
                    "UnicodeDictStrategy",
                    "ModuleDictStrategy",
                    "<default methods of DictStrategy>",
                ] {
                    assert!(
                        family_mentions(&family_get, needle),
                        "getitem_str family missing {needle}: {family_get:?}"
                    );
                }
                assert!(
                    family_mentions(&family_kw, "UnicodeDictStrategy"),
                    "view_as_kwargs family missing UnicodeDictStrategy: {family_kw:?}"
                );

                let unicode_lowered = unicode_kwargs.lazy_graph().get();
                let skips = skipped.borrow();
                let unicode_skips: Vec<_> = skips
                    .iter()
                    .filter(|(name, _)| name.contains("view_as_kwargs"))
                    .cloned()
                    .collect();
                eprintln!(
                    "UnicodeDictStrategy::view_as_kwargs lowered={} DeclBuildError skips={unicode_skips:?}",
                    unicode_lowered.is_some()
                );
            })
        });
    }
}
