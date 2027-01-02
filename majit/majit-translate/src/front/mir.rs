//! MIR-driven flowspace driver.
//!
//! This module consumes Charon's ULLBC (a basic-block CFG derived from
//! rustc MIR) and produces the same [`FunctionGraph`] shape the rest of
//! the codewriter pipeline consumes.
//!
//! It is structurally simpler than a recursive-walk driver because the
//! input is already in CFG form: a driver that reconstructs a CFG from a
//! recursive AST walk needs to reconstruct join points, lazily install
//! per-block locals, thread Variables between blocks, and track per-scope
//! bindings. None of that is needed here, because every join point is
//! already an explicit MIR basic block with explicit predecessor edges.
//!
//! ## Reference
//!
//! `rpython/flowspace/flowcontext.py build_flow`
//! ([`FlowContext.build_flow`], [`FlowContext.record_block`],
//! [`FlowContext.mergeblock`]).
//!
//! The RPython reference iterates Python *bytecode positions* and uses
//! `mergeblock` to discover join points lazily. MIR's CFG already has
//! explicit predecessor edges and explicit block boundaries, so the
//! mergeblock dance collapses to a no-op: every join point is already
//! a single MIR basic block with N predecessors.
//!
//! ## Scope — production coverage
//!
//! The driver lowers the entire 4-function corpus end-to-end (see
//! `tests/interpreter_lowering/test_mir_frontend.rs`) and achieves ≥ 99.9% coverage on the
//! real `pyre-interpreter.ullbc` (5434 / 5435 functions) and
//! `pyre-object.ullbc` (1717 / 1718) snapshots.
//! Surfaces handled:
//!
//! ### Statements
//!   - `Assign(Local, Rvalue)` — primary lowering site.
//!   - `Assign(Projection(.., Field|Deref|Index), ...)` — emits a
//!     side-effectful `FieldWrite` / `ArrayWrite` / `__deref_write`.
//!   - `StorageLive` / `StorageDead` — honoured for address-taken
//!     primitive scalar locals that live in a scoped Char-varsize cell
//!     (`scoped_alloc`) and for by-value raw C-struct locals that live
//!     in a scoped `lltype.malloc(STRUCT, flavor='raw')` (`scoped_alloc`
//!     / `ScopedAlloc`). `StorageDead` of a window local emits
//!     `objectmodel.keepalive_until_here` (`rtype_keepalive_until_here`).
//!     Other locals still skip them. `PlaceMention` — skipped.
//!   - `Assert` — stripped (overflow asserts collapse into success
//!     edge; see the `TermKind::Assert` lowering note below).
//!
//! ### Rvalues
//!   - `Use(operand)` — same-Variable alias.
//!   - `BinaryOp` — `OpKind::BinOp` with a canonical snake_case label
//!     (`add`, `eq`, `and`, …) so the assembler reaches the wired
//!     `int_*` / `ptr_*` keys without inventing PascalCase shapes.
//!     Integer ops with no pointer form (`lt`/`le`/`gt`/`ge`,
//!     `mod`/`floordiv`/`div`) over a Ref operand first emit
//!     `simple_call(lltype.cast_ptr_to_int)` — there is no `ptr_lt`.
//!   - `UnaryOp` — `OpKind::UnaryOp` with a canonical label
//!     (`neg`, `invert`, `cast_int_to_float`, …) per `binop_label` /
//!     `unary_op_label`.
//!   - `Ref` / `RawPtr` — same-Variable alias (JIT does not model
//!     lifetimes), except an address-taken primitive local whose
//!     address is passed as a raw scalar pointer: that local lives in
//!     one Char-varsize cell for its storage scope (`scoped_alloc` /
//!     `OS_RAW_MALLOC_VARSIZE_CHAR`). Reads are `raw_load`, writes
//!     `raw_store`, and the address is the cell pointer. A residual
//!     `&T` of a parameter or field uses one extra Char-varsize cell
//!     for the enclosing function, freed on every modeled exit. A raw
//!     `*const T` of a parameter or projection still materializes a
//!     per-call Char-varsize cell. The local cell is freed at
//!     `StorageDead` and at each modeled scope exit. A result that
//!     carries a pointer or a reference is
//!     not lowered: the result itself, a payload, a field, or an
//!     opaque body whose layout is not zero-sized. A generic argument
//!     counts when a field stores it. That address would outlive the
//!     free. An uninspectable callee is not itself a refusal: the cell
//!     outlives the call.
//!   - `Cast` — same-Variable alias.
//!   - `Discriminant(place)` — synthetic `FieldRead("__discriminant")`.
//!   - `Aggregate` — a named struct is its fields (`OptVirtualize.make_vstruct`):
//!     the constructor is a temporary marker so boxing fusion and the
//!     consumer rewrites still see the construct-on-stack spelling, then
//!     [`scalar_replace_named_struct_aggregates`] replaces field reads
//!     with the stored SSA values. A by-value copy, return, store, or phi
//!     use materialises one `New` + `setfield`s per use so later mutation
//!     of one copy is not visible through the others. Closure environments
//!     and field-less structs stay constructors: `rewrite_op_malloc` needs
//!     a non-empty `all_fielddescrs`. Transparent newtype wrappers stay a
//!     no-op alias. Enum variants, tuples, and arrays still emit
//!     `Call(SyntheticTransparentCtor)` for later rewrites. An all-const
//!     `[u8; N]` Array of valid UTF-8 (`b"..."` inlined) whose
//!     copy-component is single-assignment and immutable is `__str_const`
//!     instead (`rstr.py` `AbstractStringRepr.rtype_getitem` /
//!     `ll_stritem_nonneg` on a Constant string). A dest that may meet
//!     array storage (`lltype.py` `_ptr.__setattr__` / `_ptr.__setitem__`;
//!     `framestate.py` `FrameState.union`) keeps the Array ctor.
//!   - `ShallowInitBox` — synthetic `Call(SyntheticTransparentCtor)`.
//!   - `Repeat` / `Len` / `NullaryOp` — a small literal scalar `[T; N]` Repeat
//!     is `rffi.CFixedArray` initialisation (`CConfig.in6_addr.s6_addr`):
//!     the same Array ctor plus per-slot `__pos_i` writes as `Aggregate`
//!     of N copies of the fill. A large, non-literal, object, or resizable
//!     repeat stays `__array_repeat` (`rlist.py` `ll_alloc_and_set`).
//!     `new_array_clear` is produced later by `do_fixed_newlist_clear`.
//!     The call's result type is the dest's `Array<T;N>` so
//!     `fixed_repeat_identity` can redirect without a later
//!     `ArrayRead` / `ArrayWrite` of the same SSA.
//!
//! ### Terminators
//!   - `Return` → `returnblock`.
//!   - `UnwindResume` / `Abort` → `exceptblock`.
//!   - `Goto { target }` — direct edge.
//!   - `Switch { discr, targets }` — `ExitSwitch::Value` + per-arm
//!     `Link` with `ExitCase::Bool` / `ExitCase::Const`.
//!   - `Call` — Direct / Trait → `Call(FunctionPath)`; Dynamic vtable calls
//!     use the trait-family indirect pipeline, plain safe function pointers
//!     become `IndirectCall`, and the residue — `unsafe fn` pointers and
//!     `dyn` receivers the vtable arm could not resolve — uses synthetic
//!     `Call(__dyn_call)`.
//!   - `Drop` — a local type with a user `Drop` impl lowers as the
//!     drop-glue call Charon named (`Drop::drop` then field glue), the
//!     finally body `flowspace/flowcontext.py` `FinallyBlock.handle` /
//!     `SETUP_FINALLY` / `END_FINALLY` records on every modelled exit.
//!     Types with no drop glue and drops `emit_place_drop` already accounts
//!     for (root brackets, erased guards, owned `Vec`) stay `Goto`. A
//!     struct whose field type implements `Drop` and holds a root-bracket
//!     guard lowers as that field's drop (`root_scope_close_word`). A local
//!     aggregate of a `_virtualizable_` root is ordinary user Drop; Deref of
//!     the portal red virtualizable stays `Goto`
//!     (`drop_place_is_live_virtualizable`). `on_unwind` is panic cleanup
//!     and is not a successor.
//!   - `Assert` — strip and forward to the success target.
//!
//! ### Constants
//!   - `Scalar(Signed|Isize)` → `ConstInt`; `Scalar(Unsigned|Usize)` →
//!     `ConstUInt`.
//!   - `Bool` → `ConstBool`. `Float` → `ConstFloat`.
//!   - `Str` / `ByteStr` → synthetic `Call(__str_const)`.
//!   - A const `[u8; N]` Array aggregate of UTF-8 bytes (inlined `b"..."`)
//!     whose copy-component is single-assignment and immutable is the
//!     same `__str_const` Constant. Indexing it is
//!     `__string_byte_getitem` (`rstr.py` `ll_stritem_nonneg`).
//!   - `Char` → `ConstInt` of the code point then `builtin_unichr`
//!     (`__majit_unichr`), so a Rust `char` annotates as
//!     `SomeUnicodeCodePoint` while staying in the Int bank
//!     (`getkind` of UniChar).
//!   - `FnDef` → synthetic 0-arg `Call(FunctionPath)`.
//!   - `Opaque(reason)` / `VTableRef` — synthetic opaque-string Call.
//!   - `TraitConst` on a selected impl folds to that impl's `NamedConst`
//!     (`resolved_trait_const_op`). A `Clause` that names no impl stays
//!     on the opaque-string path in `decode_constant`.
//!
//! Anything not in the above set returns [`LowerError::Unsupported`]
//! with the precise shape that prompted the failure — the driver grows
//! by widening this surface, not by failing silently.

use majit_charon_reader::{
    LayoutUseError, Llbc,
    ullbc::{
        BasicBlock, CallClass, CallFunc, CallKind, CallPayload, FieldDecl, FunDecl, FunGenerics,
        FunId, GlobalDecl, JsonVal, NameSeg, Operand, Place, PlaceKind, ProjectionElem,
        RegularCall, Rvalue, StmtKind, SwitchTargets, TermKind, TyRef, TypeDecl, TypeDeclKind,
        TypeDeclSrc, TypeLayout, Unstructured, VariantDecl, const_fn_def_regular_id,
    },
};

use crate::flowspace::model::{ConstValue, Variable};
use crate::model::{
    Block, BlockId, CallTarget, ExitCase, ExitSwitch, FieldDescriptor, FrameState, FunctionGraph,
    InlineLeaf, Link, LinkArg, OpKind, RawWordDescr, SpaceOperation, ValueType,
    container_leaf_descriptor, nest_inline_leaf,
};
pub(in crate::front::mir) use crate::model::{PrebuiltConst, PrebuiltGlobalKey};
use serde_json::Value;

/// Opaque non-null value for a prebuilt JIT-driver `NamedConst`.
///
/// The driver instance is only the receiver constant of its marker methods;
/// rtyping erases that receiver to `Void`, and `jtransform` discards operand
/// zero while rewriting the marker.  It therefore has no runtime address to
/// preserve, but the front-end graph still needs one constant-producing
/// operation until that rewrite.  Non-null keeps it distinct from the null
/// reference representation on every backend.
const JITDRIVER_NAMEDCONST_SENTINEL_ADDR: i64 = 8;

/// Locals some forward-reached `Call` terminator writes whole, plus the
/// unique Regular call's argument operands so [`Lowering::place_address_source`]
/// can follow a pointer-identity cast (`is_ptr_identity_cast`).
struct CallDestLocals {
    dests: bit_set::BitSet,
    /// Unique whole-local Regular call writing this dest, with its
    /// argument operands. Empty when two calls write the same local, or
    /// the writer is not Regular.
    unique: Vec<Option<(RegularCall, Vec<Operand>)>>,
}

/// Top-level entry — load `function_name` out of `llbc`, lower it,
/// return the constructed [`FunctionGraph`].
///
/// The lookup is the same `ends_with("::<name>")` rule the reader's
/// `local_fn` uses. Replace with a fully-qualified-path lookup once
/// the call graph plumbing makes it useful.
pub fn lower_function(llbc: &Llbc, function_name: &str) -> Result<FunctionGraph, LowerError> {
    lower_function_with_static_addrs(llbc, function_name, crate::HostStaticAddrs::default())
}

/// [`lower_function`] against a caller-supplied host table — the same pairing
/// [`lower_fun_decl`] and [`lower_fun_decl_with_static_addrs`] already have.
/// A caller that lowers a fallible-returning graph needs this one, because the
/// default names no error carrier.
pub fn lower_function_with_static_addrs(
    llbc: &Llbc,
    function_name: &str,
    static_addrs: crate::HostStaticAddrs<'_>,
) -> Result<FunctionGraph, LowerError> {
    let fd = crate::front::llbc_hints::fun_decl_for_name(llbc, function_name)
        .ok_or_else(|| LowerError::FunctionNotFound(function_name.to_string()))?;
    let context = LowerContext::new(llbc);
    lower_fun_decl_with_static_addrs(&context, fd, static_addrs)
}

/// Merge functions and metadata from a slice of LLBCs into one
/// `SemanticProgram`.  When `pyre-jit-trace` parses pyre-object +
/// pyre-interpreter together, each crate's `.ullbc` is supplied so
/// cross-crate calls in the merged SemanticProgram resolve.  Per-LLBC
/// duplicates (a function defined in both, e.g. via dependency closure)
/// keep the first occurrence.
pub fn build_semantic_program_from_llbcs(
    llbcs: &[Llbc],
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    build_semantic_program_from_llbcs_with_static_addrs(llbcs, crate::HostStaticAddrs::default())
}

pub fn build_semantic_program_from_llbcs_with_static_addrs(
    llbcs: &[Llbc],
    static_addrs: crate::HostStaticAddrs<'_>,
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let jitdriver_receiver_roots =
        crate::codewriter::jtransform::default_jitdriver_receiver_roots();
    build_semantic_program_from_llbcs_with_static_addrs_filtered(
        llbcs,
        static_addrs,
        &jitdriver_receiver_roots,
        None,
        None,
        true,
        no_tombstoned_leaves(),
    )
}

pub fn build_semantic_program_from_llbcs_with_static_addrs_and_module_paths<
    L: std::borrow::Borrow<Llbc>,
>(
    llbcs: &[L],
    static_addrs: crate::HostStaticAddrs<'_>,
    module_paths: &[&str],
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let jitdriver_receiver_roots =
        crate::codewriter::jtransform::default_jitdriver_receiver_roots();
    build_semantic_program_from_llbcs_with_static_addrs_module_paths_and_jitdriver_roots(
        llbcs,
        static_addrs,
        module_paths,
        &jitdriver_receiver_roots,
    )
}

pub(crate) fn build_semantic_program_from_llbcs_with_static_addrs_module_paths_and_jitdriver_roots<
    L: std::borrow::Borrow<Llbc>,
>(
    llbcs: &[L],
    static_addrs: crate::HostStaticAddrs<'_>,
    module_paths: &[&str],
    jitdriver_receiver_roots: &[String],
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let module_filter = normalize_module_filter(module_paths);
    build_semantic_program_from_llbcs_with_static_addrs_filtered(
        llbcs,
        static_addrs,
        jitdriver_receiver_roots,
        module_filter.as_ref(),
        None,
        true,
        no_tombstoned_leaves(),
    )
}

/// The single-artefact prelude of
/// [`build_semantic_program_from_llbcs_with_static_addrs_filtered`] for a
/// crate the production frontend loads on its own: the duplicate-leaf
/// tombstones to paint (this artefact's and `cross_tombstoned_leaves`),
/// its named-const folds merged into the invocation table, and its
/// eval-hook graph list. Returns the tombstones.
///
/// `program_raw_alloc_flavor_structs` is the program-wide
/// `_alloc_flavor_ = raw` set (`rclass.py` `getgcflavor`). Discovery
/// registers marked exception classes and reads that set.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn prelink_crate(
    llbc: &Llbc,
    cross_tombstoned_leaves: &std::collections::HashSet<String>,
    program_raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> std::collections::HashSet<String> {
    let mut duplicate_leaf_facts = DuplicateLeafFacts::default();
    duplicate_leaf_facts.absorb(DuplicateLeafFacts::discover(
        llbc,
        program_raw_alloc_flavor_structs,
    ));
    let mut paint_tombstones = duplicate_leaf_facts.tombstoned_leaves();
    paint_tombstones.extend(cross_tombstoned_leaves.iter().cloned());
    merge_named_const_folds(llbc.crate_name(), harvest_named_const_folds(llbc));
    let published = llbc.eval_hook_graphs();
    let paths = if published.is_empty() {
        discover_eval_hook_graphs(llbc)
    } else {
        published
    };
    let mut eval_hook_graphs = Vec::new();
    for path in paths {
        if !eval_hook_graphs.contains(&path) {
            eval_hook_graphs.push(path);
        }
    }
    if !eval_hook_graphs.is_empty() && llbc.eval_hook_graphs() != eval_hook_graphs {
        llbc.set_eval_hook_graphs(eval_hook_graphs);
    }
    let published_profilefunc = llbc.profilefunc_graphs();
    let profilefunc_paths = if published_profilefunc.is_empty() {
        discover_profilefunc_graphs(llbc)
    } else {
        published_profilefunc
    };
    let mut profilefunc_graphs = Vec::new();
    for path in profilefunc_paths {
        if !profilefunc_graphs.contains(&path) {
            profilefunc_graphs.push(path);
        }
    }
    if !profilefunc_graphs.is_empty() && llbc.profilefunc_graphs() != profilefunc_graphs {
        llbc.set_profilefunc_graphs(profilefunc_graphs);
    }
    let published_spellings = llbc.profilefunc_spellings();
    let spelling_paths = if published_spellings.is_empty() {
        discover_profilefunc_spellings(llbc)
    } else {
        published_spellings
    };
    let mut profilefunc_spellings = Vec::new();
    for spelling in spelling_paths {
        if !profilefunc_spellings.contains(&spelling) {
            profilefunc_spellings.push(spelling);
        }
    }
    if !profilefunc_spellings.is_empty() && llbc.profilefunc_spellings() != profilefunc_spellings {
        llbc.set_profilefunc_spellings(profilefunc_spellings);
    }
    crate::profilefunc_family::register_profilefunc_family(
        llbc.profilefunc_graphs(),
        llbc.profilefunc_spellings(),
    );
    paint_tombstones
}

/// The `module_paths` entry point narrowed further to a set of leaf
/// function names.
///
/// A fixture that asserts on a handful of named graphs pays for lowering
/// every function the module filter admits, which for `pyre-interpreter`
/// is thousands of bodies. `function_names` keeps the same whole-program
/// metadata — the type and trait tables that decide how a body lowers are
/// still derived from the entire `llbc` — and only skips building the
/// bodies nothing will read. A name that matches in several modules
/// lowers in each; the allowlist is a leaf name, not a path.
///
/// Only the bodies are dropped, so a fixture that reaches for a graph it
/// forgot to list fails loudly on the missing lookup rather than
/// silently asserting over a smaller program.
pub fn build_semantic_program_from_llbcs_with_static_addrs_and_function_names<
    L: std::borrow::Borrow<Llbc>,
>(
    llbcs: &[L],
    static_addrs: crate::HostStaticAddrs<'_>,
    module_paths: &[&str],
    function_names: &[&str],
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let module_filter = normalize_module_filter(module_paths);
    let function_filter = normalize_function_filter(function_names);
    let jitdriver_receiver_roots =
        crate::codewriter::jtransform::default_jitdriver_receiver_roots();
    build_semantic_program_from_llbcs_with_static_addrs_filtered(
        llbcs,
        static_addrs,
        &jitdriver_receiver_roots,
        module_filter.as_ref(),
        function_filter.as_ref(),
        true,
        no_tombstoned_leaves(),
    )
}

pub(crate) fn semantic_function_dedup_key(f: &crate::front::semantic::SemanticFunction) -> String {
    // `FunctionDesc.cachedgraph` keeps one graph per (desc, key).
    // `Bookkeeper.getdesc` is the function object; `graph_key_of` adds the
    // specialization cache key so `f` / `f__spec_A` / `f__spec_B` stay
    // distinct. Display name is `SemanticFunction.name`; specialization is
    // the header field (`lazy_graph`), not a built body.
    if let Some(identity) = f.funcobj_identity.as_deref() {
        let key = crate::model::graph_key_of(
            Some(identity),
            &f.name,
            f.lazy_graph().header().specialization,
        );
        return format!("{key:?}");
    }
    let path = if f.module_path.is_empty() {
        f.name.clone()
    } else {
        format!("{}::{}", f.module_path, f.name)
    };
    let path = match f.self_ty_root.as_deref() {
        Some(owner) => format!("{path}@{owner}"),
        None => path,
    };
    match f.trait_impl_identity.as_deref() {
        Some(identity) => format!("{path}::<impl {identity}>"),
        None => path,
    }
}

/// Call-path segments for one concrete trait-impl method, keyed by the
/// impl's trait-ref + Self identity rather than the extraction-local
/// impl index (`Bookkeeper.getdesc`).
pub(crate) fn trait_impl_identity_path(module: &str, identity: &str, leaf: &str) -> Vec<String> {
    let mut segments: Vec<String> = if module.is_empty() {
        Vec::new()
    } else {
        module.split("::").map(str::to_string).collect()
    };
    segments.push(format!("<impl {identity}>"));
    segments.push(leaf.to_string());
    segments
}

/// Whether `segment` is the trait-impl identity segment
/// [`trait_impl_identity_path`] writes between the impl owner and the
/// method leaf (`"<impl {identity}>"`). Charon's FunDecl placeholder
/// `"<Impl>"` is a different spelling and does not match.
pub(crate) fn is_trait_impl_identity_segment(segment: &str) -> bool {
    segment.starts_with("<impl ") && segment.ends_with('>')
}

/// `segments` with [`is_trait_impl_identity_segment`] entries removed.
/// Std matchers keyed on Charon's `"<Impl>"` token still see that
/// spelling after [`spec_segments`] stamps Self (`Bookkeeper.getdesc`).
pub(crate) fn path_without_impl_identity(segments: &[String]) -> Vec<&str> {
    segments
        .iter()
        .map(String::as_str)
        .filter(|s| !is_trait_impl_identity_segment(s))
        .collect()
}

/// Inherent integer primitive Self (`FUN_DECL_IDENT`
/// `core::num::usize::checked_add`). `"<Impl>"` is the template
/// `name_path` token; identity uses the primitive instead.
fn is_core_num_primitive_self(seg: &str) -> bool {
    matches!(
        seg,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
    )
}

/// Leaf of a `core::num::<Impl>::{leaf}` call, including the
/// crate-stripped `num::<Impl>::{leaf}` spelling `spec_segments`
/// emits, the FunDecl-identity primitive Self
/// `core::num::usize::{leaf}`, and crate-stripped
/// `convert::num::<Impl>::try_from` (`core::convert::num` integer
/// `TryFrom`). Identity segments are skipped, so a
/// colliding primitive method keeps the leaf its matcher reads.
pub(crate) fn num_impl_method_leaf(segments: &[String]) -> Option<&str> {
    match path_without_impl_identity(segments).as_slice() {
        ["core", .., "num", "<Impl>", leaf] => {
            Some(crate::front::clause_spec::template_callable_leaf(leaf))
        }
        ["convert", "num", "<Impl>", leaf]
            if crate::front::clause_spec::template_callable_leaf(leaf) == "try_from" =>
        {
            Some(crate::front::clause_spec::template_callable_leaf(leaf))
        }
        ["num", "<Impl>", leaf] => Some(crate::front::clause_spec::template_callable_leaf(leaf)),
        ["core", "num", prim, leaf] if is_core_num_primitive_self(prim) => {
            Some(crate::front::clause_spec::template_callable_leaf(leaf))
        }
        ["num", prim, leaf] if is_core_num_primitive_self(prim) => {
            Some(crate::front::clause_spec::template_callable_leaf(leaf))
        }
        _ => None,
    }
}

/// `core::array::equality::<Impl>::{eq,ne}` (and the crate-stripped
/// twin). `[u8; N]` / `&[u8]` `!=` is `AbstractStringRepr.rtype_ne` /
/// `ll_streq`, not a residual PartialEq callee.
pub(crate) fn is_core_array_equality_segments(segments: &[String]) -> Option<&str> {
    let segs = path_without_impl_identity(segments);
    let leaf = match segs.as_slice() {
        ["core" | "std", "array", "equality", "<Impl>", leaf]
        | ["array", "equality", "<Impl>", leaf] => {
            crate::front::clause_spec::template_callable_leaf(leaf)
        }
        _ => return None,
    };
    matches!(leaf, "eq" | "ne").then_some(leaf)
}

/// A row only the earlier program has moves with its nearest ancestor
/// the incoming layout carries.
fn merge_exact_layout_field_offsets(
    dest: &mut crate::front::semantic::ExactFieldMap,
    incoming: &crate::front::semantic::ExactFieldMap,
) {
    let mut shifts: Vec<(String, i64)> = Vec::new();
    for k in dest.keys() {
        if incoming.contains_key(k) {
            continue;
        }
        let mut best_len = 0usize;
        let mut best_delta = 0i64;
        let mut found = false;
        for (n, &incoming_off) in incoming {
            if !k.starts_with(&format!("{n}.")) {
                continue;
            }
            let Some(&old) = dest.get(n) else {
                continue;
            };
            if !found || n.len() > best_len {
                found = true;
                best_len = n.len();
                best_delta = incoming_off as i64 - old as i64;
            }
        }
        if found && best_delta != 0 {
            shifts.push((k.clone(), best_delta));
        }
    }
    for (k, delta) in shifts {
        if let Some(v) = dest.get_mut(&k) {
            *v = (*v as i64 + delta) as u64;
        }
    }
    for (name, offset) in incoming {
        dest.insert(name.clone(), *offset);
        if let Some(sz) = incoming.type_size(name) {
            dest.set_type_size(name, sz);
        }
    }
}

pub(crate) fn absorb_semantic_program(
    merged: &mut Option<crate::front::semantic::SemanticProgram>,
    prog: crate::front::semantic::SemanticProgram,
    seen_function_keys: &mut std::collections::HashSet<String>,
    seen_struct_names: &mut std::collections::HashSet<String>,
    seen_trait_names: &mut std::collections::HashSet<String>,
    dedup_key: &dyn Fn(&crate::front::semantic::SemanticFunction) -> String,
) {
    match merged {
        None => {
            for f in &prog.functions {
                seen_function_keys.insert(dedup_key(f));
            }
            for n in &prog.known_struct_names {
                seen_struct_names.insert(n.clone());
            }
            for n in &prog.known_trait_names {
                seen_trait_names.insert(n.clone());
            }
            *merged = Some(prog);
        }
        Some(acc) => {
            let mut index: std::collections::HashMap<String, usize> = acc
                .functions
                .iter()
                .enumerate()
                .map(|(i, func)| (dedup_key(func), i))
                .collect();
            for f in prog.functions {
                let key = dedup_key(&f);
                if let Some(&i) = index.get(&key) {
                    // Same GraphKey (`FunctionDesc.cachedgraph` /
                    // `Bookkeeper.getdesc`): one function object and one
                    // specialization cache key. Occupancy harvest of a
                    // later artefact is another DISPLAY spelling of that
                    // graph.
                    if !f.harvest_segments.is_empty() {
                        let existing = &mut acc.functions[i];
                        if existing.harvest_segments != f.harvest_segments
                            && !existing
                                .harvest_aliases
                                .iter()
                                .any(|alias| alias == &f.harvest_segments)
                        {
                            existing.harvest_aliases.push(f.harvest_segments);
                        }
                    }
                } else {
                    index.insert(key.clone(), acc.functions.len());
                    seen_function_keys.insert(key);
                    acc.functions.push(f);
                }
            }
            for n in prog.known_struct_names {
                if seen_struct_names.insert(n.clone()) {
                    acc.known_struct_names.insert(n);
                }
            }
            for n in prog.known_trait_names {
                if seen_trait_names.insert(n.clone()) {
                    acc.known_trait_names.insert(n);
                }
            }
            // One STRUCT per key (`descr.py get_field_descr` caches on the
            // STRUCT object); a crate that cannot see a payload's TypeDecl
            // contributes a partial view, so views are merged, not first-wins.
            for (key, fields) in prog.struct_fields.fields {
                // #433: empty Opaque identity rows yield to a non-empty
                // TypeDecl (`lltype.py` `Struct`). Partial views then
                // union extra names (`descr.py` `get_field_descr`).
                absorb_struct_field_rows(
                    &mut acc.struct_fields.fields,
                    key.clone(),
                    fields.clone(),
                );
                let existing = acc.struct_fields.fields.entry(key).or_insert(Vec::new());
                for row in fields {
                    if existing.iter().any(|have| have.name == row.name) {
                        continue;
                    }
                    existing.push(row);
                }
            }
            acc.struct_fields
                .raw_word_owners
                .extend(prog.struct_fields.raw_word_owners);
            acc.struct_fields
                .gc_struct_ids
                .extend(prog.struct_fields.gc_struct_ids);
            acc.struct_fields
                .exact_layout_ids
                .extend(prog.struct_fields.exact_layout_ids);
            acc.struct_fields.exact_layout_ids.sort_unstable();
            acc.struct_fields.exact_layout_ids.dedup();
            for (key, kind) in prog.struct_fields.transparent_scalar_kinds {
                acc.struct_fields
                    .transparent_scalar_kinds
                    .entry(key)
                    .or_insert(kind);
            }
            for (key, inner) in prog.struct_fields.transparent_inners {
                acc.struct_fields.note_transparent_inner(key, inner);
            }
            acc.struct_fields
                .option_struct_ids
                .extend(prog.struct_fields.option_struct_ids);
            acc.struct_fields
                .result_struct_ids
                .extend(prog.struct_fields.result_struct_ids);
            for root in prog.struct_fields.foreign_body_roots {
                acc.struct_fields.note_foreign_body_crate_root(&root);
            }
            for (crate_root, stripped) in prog.struct_fields.foreign_callables {
                acc.struct_fields
                    .note_foreign_body_callable(&crate_root, &stripped);
            }
            for (enum_key, by_discr) in prog.enum_variant_by_discriminant {
                acc.enum_variant_by_discriminant
                    .entry(enum_key)
                    .or_insert(by_discr);
            }
            for (leaf, module) in prog.struct_origins {
                acc.struct_origins.entry(leaf).or_insert(module);
            }
            for (key, rows) in prog.struct_field_attrs {
                acc.struct_field_attrs.entry(key).or_insert(rows);
            }
            // Per-target sidecars are absorbed last and carry the product's
            // offsetof (`symbolic.py get_field_token`); a later row replaces
            // an earlier one. A row only the earlier program has moves with
            // its nearest ancestor the incoming layout carries.
            for (key, layout) in prog.exact_layouts {
                if let Some(dest) = acc.exact_layouts.get_mut(&key) {
                    merge_exact_layout_field_offsets(
                        &mut dest.field_offsets,
                        &layout.field_offsets,
                    );
                    dest.size = layout.size.or(dest.size);
                    dest.align = layout.align.or(dest.align);
                    if layout.host.is_some() {
                        dest.host = layout.host;
                    }
                } else {
                    acc.exact_layouts.insert(key, layout);
                }
            }
            for (key, id) in prog.struct_ids {
                acc.struct_ids
                    .entry(key)
                    .and_modify(|slot| {
                        if *slot != id {
                            *slot = None;
                        }
                    })
                    .or_insert(id);
            }
            for (key, identity) in prog.struct_fields.class_identity {
                acc.struct_fields
                    .class_identity
                    .entry(key)
                    .and_modify(|slot| {
                        let same = match (slot.as_ref(), identity.as_ref()) {
                            (Some(a), Some(b)) => a.id == b.id,
                            (None, None) => true,
                            _ => false,
                        };
                        if !same {
                            *slot = None;
                        }
                    })
                    .or_insert(identity);
            }
            acc.raw_alloc_flavor_structs
                .extend(prog.raw_alloc_flavor_structs);
            acc.freeze_classes.extend(prog.freeze_classes);
            for hint in prog.exception_class_hints {
                crate::front::llbc_hints::push_program_exception_class_hint(
                    &mut acc.exception_class_hints,
                    hint,
                );
            }
            acc.atomic_load_decls.extend(prog.atomic_load_decls);
            // Every crate already shares one table; keep the accumulator's handle.
            acc.residual_fn_catalog.extend(prog.residual_fn_catalog);
        }
    }
}

fn build_semantic_program_from_llbcs_with_static_addrs_filtered<L: std::borrow::Borrow<Llbc>>(
    llbcs: &[L],
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    module_filter: Option<&std::collections::HashSet<String>>,
    function_filter: Option<&std::collections::HashSet<String>>,
    link_scalars: bool,
    cross_tombstoned_leaves: &std::collections::HashSet<String>,
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let llbc_refs: Vec<&Llbc> = llbcs.iter().map(std::borrow::Borrow::borrow).collect();
    let llbcs: &[&Llbc] = &llbc_refs;
    // Same seed as `build_semantic_program_via_active_frontend`
    // (`local_crates.rs`). Fixtures that skip that driver still lower
    // `<localcrate>::m::f` as one DefPath with `m::f`
    // (`bookkeeper.py Bookkeeper.getdesc`).
    crate::local_crates::register_local_crate_roots(
        llbcs.iter().map(|llbc| llbc.crate_name().to_string()),
    );
    if link_scalars {
        link_transparent_scalar_types(llbcs);
    }
    // One duplicate-leaf verdict for the whole input, computed before any
    // body is painted. A leaf unique inside each artefact (the two
    // `FrameBlock`s) is still withdrawn once the artefacts are merged, and
    // the per-file lowering has to paint that qualified root up front.
    // The raw-flavor set is the same program-wide harvest the lowering
    // uses (`rclass.py` `getgcflavor`): a type-decl layout copy carries
    // the class and none of the marker globals.
    let mut program_raw_alloc_flavor_structs = std::collections::HashSet::new();
    for llbc in llbcs {
        program_raw_alloc_flavor_structs.extend(
            value_type_inputs(llbc)
                .raw_alloc_flavor_structs
                .iter()
                .cloned(),
        );
    }
    let mut duplicate_leaf_facts = DuplicateLeafFacts::default();
    for llbc in llbcs {
        duplicate_leaf_facts.absorb(DuplicateLeafFacts::discover(
            llbc,
            &program_raw_alloc_flavor_structs,
        ));
    }
    let mut paint_tombstones = duplicate_leaf_facts.tombstoned_leaves();
    paint_tombstones.extend(cross_tombstoned_leaves.iter().cloned());
    // Defining-crate NamedConst values have to be harvested while that
    // crate's artefact is loaded: a foreign `const` is `Opaque` in the
    // caller's LLBC.  The production frontend reloads one crate at a
    // time (`build_semantic_program_from_prelinked_llbc`), so a
    // single-artefact call MERGES into the invocation table and later
    // crates see earlier ones — production load order puts
    // `pyre-object` before `pyre-interpreter`.  A multi-artefact call
    // has every tree live and replaces the table for the duration.
    let _named_const_folds = if llbcs.len() > 1 {
        let mut folds = std::collections::HashMap::new();
        for llbc in llbcs {
            for (key, value) in harvest_named_const_folds(llbc) {
                merge_named_const_fold_entry(&mut folds, key, value);
            }
        }
        Some(push_named_const_folds(folds))
    } else {
        for llbc in llbcs {
            merge_named_const_folds(llbc.crate_name(), harvest_named_const_folds(llbc));
        }
        None
    };
    // Union of each artefact's published list, or the family discovered
    // in that artefact when nothing has been published yet. The first
    // nonempty list is not the whole set: a later crate can publish or
    // discover paths the earlier one never saw.
    let mut eval_hook_graphs = Vec::new();
    for llbc in llbcs {
        let published = llbc.eval_hook_graphs();
        let paths = if published.is_empty() {
            // A leaf-name filter keeps this fixture from lowering the
            // eval-hook family; discovering it walks every body in the
            // crate. The unfiltered production path still harvests.
            if function_filter.is_some() {
                Vec::new()
            } else {
                discover_eval_hook_graphs(llbc)
            }
        } else {
            published
        };
        for path in paths {
            if !eval_hook_graphs.contains(&path) {
                eval_hook_graphs.push(path);
            }
        }
    }
    if !eval_hook_graphs.is_empty() {
        for llbc in llbcs {
            if llbc.eval_hook_graphs() != eval_hook_graphs {
                llbc.set_eval_hook_graphs(eval_hook_graphs.clone());
            }
        }
    }
    let mut profilefunc_graphs = Vec::new();
    let mut profilefunc_spellings = Vec::new();
    for llbc in llbcs {
        let published = llbc.profilefunc_graphs();
        let paths = if published.is_empty() {
            if function_filter.is_some() {
                Vec::new()
            } else {
                discover_profilefunc_graphs(llbc)
            }
        } else {
            published
        };
        for path in paths {
            if !profilefunc_graphs.contains(&path) {
                profilefunc_graphs.push(path);
            }
        }
        let published_spellings = llbc.profilefunc_spellings();
        let spellings = if published_spellings.is_empty() {
            if function_filter.is_some() {
                Vec::new()
            } else {
                discover_profilefunc_spellings(llbc)
            }
        } else {
            published_spellings
        };
        for spelling in spellings {
            if !profilefunc_spellings.contains(&spelling) {
                profilefunc_spellings.push(spelling);
            }
        }
    }
    if !profilefunc_graphs.is_empty() {
        for llbc in llbcs {
            if llbc.profilefunc_graphs() != profilefunc_graphs {
                llbc.set_profilefunc_graphs(profilefunc_graphs.clone());
            }
        }
    }
    if !profilefunc_spellings.is_empty() {
        for llbc in llbcs {
            if llbc.profilefunc_spellings() != profilefunc_spellings {
                llbc.set_profilefunc_spellings(profilefunc_spellings.clone());
            }
        }
    }
    crate::profilefunc_family::register_profilefunc_family(
        profilefunc_graphs,
        profilefunc_spellings,
    );
    let fnptr_field_families = if function_filter.is_some() {
        Vec::new()
    } else {
        publish_fnptr_field_families_across(llbcs)
    };
    let inherited_trait_defaults = if function_filter.is_some() {
        Vec::new()
    } else {
        inherited_dyn_impl_methods_across(llbcs)
    };
    let mut merged: Option<crate::front::semantic::SemanticProgram> = None;
    // Dedup key is [`crate::model::graph_key_of`] when `funcobj_identity`
    // is present: `FunctionDesc.cachedgraph` keeps one graph per (desc,
    // key). Synthetic graphs without it fall back to
    // `{module_path}::{name}@{owner}::<impl identity>`.
    let mut seen_function_keys = std::collections::HashSet::new();
    let mut seen_struct_names = std::collections::HashSet::new();
    let mut seen_trait_names = std::collections::HashSet::new();
    let dedup_key = semantic_function_dedup_key;
    let struct_layouts = crate::codewriter::call::StructLayoutTable::default();
    // A callee whose Unstructured body lives in another loaded artefact
    // is a regular call (`fun_decl_has_body_in_loaded_crate`). The
    // per-artefact state is rebuilt each time, so note every artefact's
    // local bodies into it before that artefact lowers.
    for llbc in llbcs {
        // Earlier crates' intern rows (`graph_body.rs`
        // `lower_prelinked_crate` `CrateLoweringState::new`): a
        // later crate's Opaque `TypedItemsBlock` identity is empty,
        // and `ll_fixed_items` reads the defining crate's
        // `{integer, [T; 0]}` layout (`rlist.py`).
        let prog = {
            let prior: Vec<&crate::front::semantic::StructFieldRegistry> = merged
                .as_ref()
                .map(|program| vec![&program.struct_fields])
                .unwrap_or_default();
            build_semantic_program_from_llbc_with_static_addrs_filtered(
                llbc,
                llbcs,
                static_addrs,
                jitdriver_receiver_roots,
                module_filter,
                function_filter,
                &paint_tombstones,
                struct_layouts.clone(),
                &prior,
            )?
        };
        absorb_semantic_program(
            &mut merged,
            prog,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup_key,
        );
    }
    // The per-file builder hardened each program individually, but the
    // `or_insert` merges above can re-introduce a bare-leaf alias that
    // is unique within one crate yet collides across crates (e.g. the
    // pyre-interpreter and pyre-jit `FrameBlock`s).  Re-derive the
    // verdict from the merged qualified keys.  (The exact-layout channel
    // is keyed by `StructId` and so is collision-free by construction —
    // only the still-string-keyed metadata channels need hardening.)
    if let Some(acc) = &mut merged {
        harden_duplicate_leaf_metadata(
            &mut acc.struct_fields,
            &mut acc.struct_origins,
            &mut acc.enum_variant_by_discriminant,
            Some(&acc.struct_ids),
        );
        acc.fnptr_field_families = fnptr_field_families;
        // Only the whole-program pipeline reads the catalog
        // (`CallControl.residual_shim_targets`).
        if function_filter.is_none()
            && module_filter.is_none()
            && acc.residual_fn_catalog.is_empty()
        {
            for llbc in llbcs {
                acc.residual_fn_catalog
                    .extend(crate::residual_shim::catalog_from_llbc(llbc));
            }
        }
        acc.struct_fields
            .promote_cross_crate_object_headed_layouts();
        acc.inherited_trait_defaults = inherited_trait_defaults;
    }
    Ok(
        merged.unwrap_or_else(|| crate::front::semantic::SemanticProgram {
            functions: Vec::new(),
            harvested_hints: std::collections::HashMap::new(),
            known_struct_names: std::collections::HashSet::new(),
            known_trait_names: std::collections::HashSet::new(),
            struct_fields: crate::front::semantic::StructFieldRegistry::default(),
            immutable_fields: std::collections::HashMap::new(),
            freeze_classes: std::collections::HashMap::new(),
            raw_alloc_flavor_structs: std::collections::HashSet::new(),
            elidable_result_tuples: std::collections::HashSet::new(),
            exception_class_hints: Vec::new(),
            enum_variant_by_discriminant: std::collections::HashMap::new(),
            struct_origins: std::collections::HashMap::new(),
            struct_field_attrs: std::collections::HashMap::new(),
            exact_layouts: std::collections::HashMap::new(),
            struct_ids: std::collections::HashMap::new(),
            unsafe_fn_stubs: Vec::new(),
            fun_decl_identity_aliases: Vec::new(),
            foreign_opaque_method_externals: Vec::new(),
            atomic_load_decls: Vec::new(),
            fnptr_field_families: Vec::new(),
            inherited_trait_defaults: Vec::new(),
            struct_layouts: Default::default(),
            residual_fn_catalog: Vec::new(),
        }),
    )
}

pub(crate) fn normalize_module_filter(
    module_paths: &[&str],
) -> Option<std::collections::HashSet<String>> {
    let modules: std::collections::HashSet<String> = module_paths
        .iter()
        .copied()
        .filter(|module_path| !module_path.is_empty())
        .map(str::to_string)
        .collect();
    (!modules.is_empty()).then_some(modules)
}

fn normalize_function_filter(function_names: &[&str]) -> Option<std::collections::HashSet<String>> {
    let names: std::collections::HashSet<String> = function_names
        .iter()
        .copied()
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect();
    (!names.is_empty()).then_some(names)
}

/// Build a [`SemanticProgram`] by lowering every local function
/// declaration in `llbc`.  This is the production pipeline's
/// program-build entry point (`lib.rs`).
///
/// **Whole-program metadata** (`known_struct_names`,
/// `known_trait_names`, `struct_fields`) is populated from
/// `type_decls` / `trait_decls`; struct field-type strings are resolved
/// by [`tyref_to_ast_string`] from Charon's type IR.  `immutable_fields`
/// is left empty here and filled by
/// [`crate::front::llbc_hints::harvest_immutable_fields_from_llbcs`],
/// which reads the `_immutable_fields_<Struct>` marker consts
/// `#[majit_macros::jit_immutable_fields]` leaves in `global_decls` —
/// the attribute itself is consumed at expansion time and never
/// reaches Charon's `attr_info`.
///
/// Functions Charon could not extract (opaque body / `null` entry) or
/// global-initializer bodies are skipped silently — they are not JIT
/// call targets.  A function whose MIR shape the driver cannot yet lower
/// produces a [`LowerError`] that is captured per-function: whether it is
/// a recognised, tracked gap (an uninitialised-local read that survives
/// even the reverse-postorder re-lower) or any other unrecognised failure,
/// body is omitted and callers can take the residual path. This is
/// PRE-EXISTING-ADAPTATION, not exceptiontransform.py parity:
/// `ExceptionTransformer.transform_completely` transforms every graph
/// without an exception-to-residual catch. A residual is executable only
/// with a registered target and a compatible ABI; dropping a graph alone
/// does not establish safety. #346 must close the lowering gaps and remove
/// this per-function fallback. The coverage reporting below currently
/// reports the gap and proceeds rather than enforcing that terminal gate.
fn is_known_lowering_gap(msg: &str) -> bool {
    // The forward-reference shape: a body reads a MIR local on a path the
    // driver has not yet bound (`read of MIR local N before any Assign`).
    // `lower_fun_decl` first hits this under MIR-index order, then retries
    // the body in reverse-postorder — which orders the defining block
    // before the reading block and resolves every such read in the
    // current snapshot.  This predicate triggers that RPO retry, and
    // (defensively) if even RPO cannot bind the read it classifies the
    // residual failure as a tracked degradation (the function becomes a
    // residual call) rather than a build-failing regression.
    //
    // Loop-carried definitions (a local defined on a back-edge and read
    // at the loop header) are NOT a residual case: every block's live-in
    // locals already receive a block inputarg in `Lowering::new`, and
    // `edge_args` threads each predecessor's binding — including the
    // back-edge — into it, so the header read resolves to the inputarg
    // regardless of processing order.  The only requirement is that
    // `compute_mir_liveness` mark every local the lowering reads; see
    // `mark_projection_index_offset_use` for the `place[idx]` and
    // `Offset.bytes` cases.
    if msg.contains("uninitialised local") {
        return true;
    }
    // A Result-of-PyError wrapper whose body is a pure tail-forward of a
    // callee whose `?`-site the caller rule did not record
    // (`let step = executor.method()?; Ok(step)` where `method`'s return is
    // not `Result<T, PyError>`).  The forward collapses to a direct
    // returnblock link with no `Ok`/`Err` shell, so the callee rule finds
    // nothing to rewrite and the caller rule never saw a scoped call —
    // `result_exc::lower_result_exc_returns` reports "no rewritable
    // returns".  The exception-link lowering cannot model this shape, so
    // the wrapper degrades to a residual call (the trivial forward runs
    // unchanged at the interpreter level); the inner method still JITs
    // through its own scoped callees.
    msg.contains("no rewritable returns")
}

/// A discovered reference-payload generic-enum instantiation: the enum's
/// Charon def id and qualified name, the intern payload rows in
/// generic-parameter order (`["Tuple", "PyError"]`), the `<…>` suffix
/// the per-instantiation classdef carries (`<Tuple,PyError>`), and the
/// `render_adt_type_args` spellings [`concrete_adt_struct_id`] uses for
/// the layout STRUCT.
///
/// Ordered by `(name_path, suffix, args, layout_args, def_id)` so intern
/// registration walks one stable sequence; `{base}{suffix}::{variant}` is
/// first-writer. `subst` is the JSON `generics.types` of that same
/// instantiation (`clause_spec::subst_tyref`).
/// Identity is `(def_id, suffix)` so equality does not depend on the retained
/// [`TyRef`] or the JSON subst. `tyref_by_value_struct_decl` reads `instantiated` when a variant
/// payload is an inlined STRUCT (`heaptracker.all_fielddescrs`).
#[derive(Clone)]
struct RefEnumInst {
    def_id: u64,
    name_path: String,
    args: Vec<String>,
    suffix: String,
    layout_args: Vec<String>,
    subst: Vec<serde_json::Value>,
    instantiated: TyRef,
}

impl PartialEq for RefEnumInst {
    fn eq(&self, other: &Self) -> bool {
        self.def_id == other.def_id && self.suffix == other.suffix
    }
}
impl Eq for RefEnumInst {}
impl std::hash::Hash for RefEnumInst {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.def_id.hash(state);
        self.suffix.hash(state);
    }
}

impl PartialOrd for RefEnumInst {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RefEnumInst {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.name_path
            .cmp(&other.name_path)
            .then_with(|| self.suffix.cmp(&other.suffix))
            .then_with(|| self.args.cmp(&other.args))
            .then_with(|| self.layout_args.cmp(&other.layout_args))
            .then_with(|| self.def_id.cmp(&other.def_id))
    }
}

/// Physical layout identity for a concrete ADT use. The defining path supplies
/// the template identity; all rendered type arguments supply the
/// monomorphization identity. This is deliberately broader than
/// `adt_head_instantiation_suffix`, whose reference-payload predicate controls
/// annotator class splitting rather than Rust memory layout.
fn concrete_adt_struct_id(
    template: majit_ir::descr::StructId,
    adt: Option<&serde_json::Map<String, serde_json::Value>>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> majit_ir::descr::StructId {
    let Some(adt) = adt else {
        return template;
    };
    let args = render_adt_type_args(adt, llbc, 0, tombstoned);
    if args.is_empty() {
        template
    } else {
        template.instantiate(&format!("<{}>", args.join(",")))
    }
}

/// A variant payload that occupies no STRUCT field.
///
/// `heaptracker.all_fielddescrs` skips `lltype.Void`. A TypeVar on the
/// generic TypeDecl is not a field of any concrete STRUCT:
/// `get_type_flag`'s unknown→Ref default must not mint `__pos_0: Ref`
/// for it. Pair-slice payloads keep both words.
fn enum_variant_field_occupies_storage(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_pair_field_kind(ty, llbc).is_some() {
        return true;
    }
    if tyref_is_type_parameter(ty, llbc) {
        return false;
    }
    if is_unit_type(ty, llbc) || tyref_is_void_zst(ty, llbc) {
        return false;
    }
    true
}

/// Occupying storage for a substituted variant-field type string.
fn enum_variant_row_occupies_storage(ty: &str) -> bool {
    let trimmed = ty.trim();
    if trimmed.is_empty() || trimmed == "()" || trimmed == "!" || trimmed == "Never" {
        return false;
    }
    if trimmed.starts_with("TypeVar") || trimmed.contains("??") {
        return false;
    }
    if crate::codewriter::call::type_str_leaf_is_void_zst(trimmed) {
        return false;
    }
    true
}

/// The [`RefEnumInst`] for the ADT descriptor `adt` (`{"id": …,
/// "generics": …}`) when it names a split-eligible reference-payload
/// generic enum, else `None`.  Shared by both instantiation scans below so
/// a constructor head and a type-node receiver seed the identical set and
/// spelling.
fn ref_enum_instantiation_of_adt(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<RefEnumInst> {
    let suffix = adt_head_instantiation_suffix(adt, llbc, tombstoned)?;
    let def_id = type_decl_ref_adt_id(adt)?;
    let name_path = llbc.type_by_id(def_id)?.item_meta.name_path();
    let node = {
        let mut m = serde_json::Map::new();
        m.insert("Adt".into(), serde_json::Value::Object(adt.clone()));
        serde_json::Value::Object(m)
    };
    // A pointer-niche Option is the null word (`tyref_is_niche_option`,
    // including Option of a thin Arc/Rc/Box and OwnerRootGuard). Intern of
    // a tagged variant class would mint `__pos_0` on a ClassDef the
    // FieldRead identity fold never reads; CAST then getattr a missing attr.
    if lltype::tyref_is_niche_option(&TyRef::Other(node.into()), llbc) {
        return None;
    }
    // Payload rows, not the `<…>` class suffix. The suffix stays the
    // rendered argument (`PyError`); a handle's row is `*mut` of its
    // `Deref::Target` class so the payload attr and the cast agree. A
    // pointer-niche Option payload is `*mut` of the pointee: CAST keeps
    // `&` on `Option<&T>`, and intern of that as `Option<T>` would
    // getattr a tagged class over a pointer word. Type-arg nodes from
    // call generics are hash-consed (`Value` / `Deduplicated`); intern
    // ROW peels those wrappers so the niche test sees the Option ADT.
    let args = render_adt_payload_type_args(
        adt,
        llbc,
        0,
        gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        tombstoned,
    );
    // Same type-arg spellings `resolve_adt_field` / `stamp_enum_variant_instance_layout`
    // pass to `concrete_adt_struct_id`. Intern suffix keeps `&` on a scalar
    // Ref (`charon_type_value_to_enum_arg`); the layout STRUCT does not
    // (`render_adt_type_args` / `type_arg_referent_is_raw_storage`).
    let layout_args = render_adt_type_args(adt, llbc, 0, tombstoned);
    Some(RefEnumInst {
        def_id,
        name_path,
        args,
        suffix,
        layout_args,
        subst: adt_map_type_args(adt, llbc),
        instantiated: TyRef::Other(serde_json::json!({"Adt": adt.clone()}).into()),
    })
}

/// Collect every reference-payload generic-enum instantiation in the
/// program as `(name_path, "<…>")` pairs (`Result`, `<Tuple>`).  Two
/// sources, both filtered through [`adt_head_instantiation_suffix`] so the
/// discovered set agrees with what the constructor / field-read / receiver
/// sites project (a non-enum `Vec<T>` / `Box<T>` yields `None`; only the
/// intended `Option`/`Result`-family enums seed).
///
/// A module or leaf-name filter walks only the declarations that filter
/// admits: those are the bodies whose constructors and locals can mention
/// an instantiation this program will lower. No filter still walks every
/// local function, including global initialisers.
///   - CONSTRUCTOR heads — a `Result::Ok` / `Option::Some` payload
///     `setattr("__pos_0")` carries its concrete generics inline on the
///     `Rvalue::Aggregate(AggregateKind::Adt, …)` head.
///   - TYPE-NODE receivers — a function that only READS an instantiation
///     (a `__discriminant` match on a `Result<Tuple>` parameter, never a
///     constructor) carries it solely in a local's declared type.  Seeding
///     these pre-mints the variant subclasses before
///     `assign_inheritance_ids`; otherwise the discriminant narrowing mints
///     them lazily afterwards, unnumbered (per-graph Skip→legacy walker).
///   - CONCRETE CALLEE SIGNATURES — a `RegularCall` `Fun { id }` or
///     `CallKind::Trait` (via `trait_impl_method`) whose generic arguments
///     are already concrete (`clause_spec::concrete_type_args`) specialises
///     the callee signature (`substituted_signature`). The caller's locals
///     need not name the enum: `Option::map`'s first input is `Option<T>`,
///     and the substituted `T` intern the instantiation the spec copy will
///     read.
fn maybe_insert_ref_enum_inst(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    tombstoned: &std::collections::HashSet<String>,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
) {
    let Some(suffix) = adt_head_instantiation_suffix(adt, llbc, tombstoned) else {
        return;
    };
    let Some(def_id) = type_decl_ref_adt_id(adt) else {
        return;
    };
    let key = (def_id, suffix);
    if found.contains_key(&key) {
        return;
    }
    let Some(name_path) = llbc.type_by_id(def_id).map(|td| td.item_meta.name_path()) else {
        return;
    };
    let mut m = serde_json::Map::with_capacity(1);
    m.insert("Adt".into(), serde_json::Value::Object(adt.clone()));
    let instantiated = TyRef::Other(serde_json::Value::Object(m).into());
    if lltype::tyref_is_niche_option(&instantiated, llbc) {
        return;
    }
    let args = render_adt_payload_type_args(
        adt,
        llbc,
        0,
        gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        tombstoned,
    );
    let layout_args = render_adt_type_args(adt, llbc, 0, tombstoned);
    let inst = RefEnumInst {
        def_id,
        name_path,
        args,
        suffix: key.1.clone(),
        layout_args,
        subst: adt_map_type_args(adt, llbc),
        instantiated,
    };
    found.insert(key, inst);
}

fn collect_ref_enum_instantiations(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    module_filter: Option<&std::collections::HashSet<String>>,
    function_filter: Option<&std::collections::HashSet<String>>,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<RefEnumInst> {
    let mut found: rustc_hash::FxHashMap<(u64, String), RefEnumInst> =
        rustc_hash::FxHashMap::default();
    let mut queue: Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)> = Vec::new();
    let mut seen: std::collections::HashSet<(u64, String)> = std::collections::HashSet::new();
    let mut visited_depth: Vec<u8> = Vec::new();
    let filtered = module_filter.is_some() || function_filter.is_some();
    // TypeDecl field types (`Vec<Option<T>>` on a struct) are not in any
    // Unstructured body. Walk them when the harvest is whole-program so a
    // payload that only lives in a field still intern's its variant rows.
    if !filtered {
        for td in llbc.iter_type_decls() {
            intern_enums_from_type_decl(
                llbc,
                gc_struct_ids,
                td,
                &mut found,
                tombstoned,
                &mut visited_depth,
            );
        }
    }
    for fd in llbc.iter_local_fns() {
        if filtered {
            if fd.is_global_initializer().is_some() {
                continue;
            }
            let (module_path, name) = decl_module_path_and_name(fd);
            if !should_lower_module(module_filter, &module_path)
                || !should_lower_function(function_filter, &name, fd.item_meta.name_path_stripped())
            {
                continue;
            }
        }
        intern_enums_from_signature(
            llbc,
            gc_struct_ids,
            fd,
            &mut found,
            tombstoned,
            &mut visited_depth,
        );
        // A fresh parse, dropped at the end of this iteration: `unstructured_shared` would
        // keep every admitted body alive in `FunDecl::unstructured_cache` for the whole run.
        let Some(u) = fd.unstructured() else {
            continue;
        };
        let forward_blocks = forward_reachable_mask(llbc, &u);
        intern_enums_from_unstructured_with_mask(
            llbc,
            gc_struct_ids,
            &u,
            &forward_blocks,
            &mut found,
            tombstoned,
            &mut visited_depth,
        );
        intern_enqueue_generic_calls_with_mask(llbc, &u, &forward_blocks, &mut queue, &mut seen);
    }
    // Spec copies are not in original LLBC (`specialize.py`
    // `FunctionDesc.cachedgraph`). Walk each concrete generic callee
    // through its substituted signature and body so `Option<T>` locals
    // inside `map` / nested RegularCalls intern before numbering.
    while let Some((id, types, const_generics, trait_refs)) = queue.pop() {
        let Some(callee) = llbc.fn_by_id(id) else {
            continue;
        };
        let sig = crate::front::clause_spec::substituted_signature(
            &callee.signature,
            llbc,
            &types,
            &const_generics,
        );
        for ty in sig.inputs.iter().chain(std::iter::once(&sig.output)) {
            intern_enum_from_ty(
                llbc,
                gc_struct_ids,
                ty,
                &mut found,
                tombstoned,
                &mut visited_depth,
            );
        }
        if let Some(u) = crate::front::clause_spec::substituted_unstructured(
            callee,
            llbc,
            &trait_refs,
            &types,
            &const_generics,
        ) {
            let forward_blocks = forward_reachable_mask(llbc, &u);
            intern_enums_from_unstructured_with_mask(
                llbc,
                gc_struct_ids,
                &u,
                &forward_blocks,
                &mut found,
                tombstoned,
                &mut visited_depth,
            );
            intern_enqueue_generic_calls_with_mask(
                llbc,
                &u,
                &forward_blocks,
                &mut queue,
                &mut seen,
            );
        }
    }
    let mut insts: Vec<RefEnumInst> = found.into_values().collect();
    insts.sort();
    insts
}

fn intern_enum_from_ty(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    ty: &TyRef,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
) {
    intern_enum_from_ty_at(llbc, gc_struct_ids, ty, found, tombstoned, visited_depth, 0);
}

fn intern_enum_from_ty_at(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    ty: &TyRef,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    let encoded = (depth as u8) + 1;
    let node = match ty {
        TyRef::Dedup { id } => {
            let idx = *id as usize;
            if idx >= visited_depth.len() {
                visited_depth.resize(idx + 1, 0);
            }
            if visited_depth[idx] != 0 && visited_depth[idx] <= encoded {
                return;
            }
            visited_depth[idx] = encoded;
            let Some(body) = llbc.dedup_body(*id) else {
                return;
            };
            body
        }
        TyRef::Inline { value: (id, body) } => {
            let idx = *id as usize;
            if idx >= visited_depth.len() {
                visited_depth.resize(idx + 1, 0);
            }
            if visited_depth[idx] != 0 && visited_depth[idx] <= encoded {
                return;
            }
            visited_depth[idx] = encoded;
            body
        }
        TyRef::Other(body) => body,
    };
    intern_enum_from_value_at(
        llbc,
        gc_struct_ids,
        node,
        found,
        tombstoned,
        visited_depth,
        depth,
    );
}

fn intern_enum_from_value_at<'a>(
    llbc: &'a Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    mut node: &'a serde_json::Value,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    let encoded = (depth as u8) + 1;
    let adt = 'peel: {
        for _ in 0..24 {
            let Some(obj) = node.as_object() else {
                return;
            };
            match type_node_entry(obj) {
                Some(("Deduplicated", id_val)) => {
                    let Some(id) = id_val.as_u64() else {
                        return;
                    };
                    let idx = id as usize;
                    if idx >= visited_depth.len() {
                        visited_depth.resize(idx + 1, 0);
                    }
                    if visited_depth[idx] != 0 && visited_depth[idx] <= encoded {
                        return;
                    }
                    visited_depth[idx] = encoded;
                    let Some(body) = llbc.dedup_body(id) else {
                        return;
                    };
                    node = body;
                }
                Some(("Value" | "HashConsedValue", arr_val)) => {
                    let Some(arr) = arr_val.as_array().filter(|a| a.len() == 2) else {
                        return;
                    };
                    if let Some(id) = arr[0].as_u64() {
                        let idx = id as usize;
                        if idx >= visited_depth.len() {
                            visited_depth.resize(idx + 1, 0);
                        }
                        if visited_depth[idx] != 0 && visited_depth[idx] <= encoded {
                            return;
                        }
                        visited_depth[idx] = encoded;
                    }
                    node = &arr[1];
                }
                Some(("Ref", arr_val)) => {
                    let Some(inner) = arr_val.as_array().and_then(|a| a.get(1)) else {
                        return;
                    };
                    node = inner;
                }
                Some(("Adt", adt_val)) => {
                    let Some(adt) = adt_val.as_object() else {
                        return;
                    };
                    break 'peel adt;
                }
                _ => return,
            }
        }
        return;
    };
    maybe_insert_ref_enum_inst(adt, llbc, gc_struct_ids, tombstoned, found);
    // Nested payloads (`Vec<Option<T>>`, `HashMap<K, Option<T>>`) are
    // not the head ADT. Walk the type arguments so a tagged Option that
    // only appears inside another constructor still intern's.
    let Some(types) = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
    else {
        return;
    };
    for t in types {
        intern_enum_from_value_at(
            llbc,
            gc_struct_ids,
            t,
            found,
            tombstoned,
            visited_depth,
            depth + 1,
        );
    }
}

fn intern_enums_from_signature(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    fd: &FunDecl,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
) {
    for ty in fd
        .signature
        .inputs
        .iter()
        .chain(std::iter::once(&fd.signature.output))
    {
        intern_enum_from_ty(llbc, gc_struct_ids, ty, found, tombstoned, visited_depth);
    }
}

fn intern_enums_from_type_decl(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    td: &TypeDecl,
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
) {
    match &td.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            for f in fields {
                intern_enum_from_ty(llbc, gc_struct_ids, &f.ty, found, tombstoned, visited_depth);
            }
        }
        TypeDeclKind::Enum(variants) => {
            for v in variants {
                for f in &v.fields {
                    intern_enum_from_ty(
                        llbc,
                        gc_struct_ids,
                        &f.ty,
                        found,
                        tombstoned,
                        visited_depth,
                    );
                }
            }
        }
        TypeDeclKind::Alias(body) => {
            intern_enum_from_ty(
                llbc,
                gc_struct_ids,
                &TyRef::Other(body.clone().into()),
                found,
                tombstoned,
                visited_depth,
            );
        }
        TypeDeclKind::Opaque | TypeDeclKind::Unknown => {}
    }
}

fn intern_enums_from_unstructured_with_mask(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    u: &Unstructured,
    forward_blocks: &[bool],
    found: &mut rustc_hash::FxHashMap<(u64, String), RefEnumInst>,
    tombstoned: &std::collections::HashSet<String>,
    visited_depth: &mut Vec<u8>,
) {
    // Constructor heads that exist only on an `on_unwind` cleanup chain
    // are not part of the lowered body. The local-type scan below still
    // sees an instantiation a normal block only reads.
    for (bb_idx, bb) in u.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) {
            intern_enum_from_ty(
                llbc,
                gc_struct_ids,
                &call.dest.ty,
                found,
                tombstoned,
                visited_depth,
            );
            for arg in &call.args {
                match arg {
                    Operand::Copy(place) | Operand::Move(place) => {
                        intern_enum_from_ty(
                            llbc,
                            gc_struct_ids,
                            &place.ty,
                            found,
                            tombstoned,
                            visited_depth,
                        );
                    }
                    Operand::Const(_) => {}
                }
            }
        }
        for st in &bb.statements {
            if majit_charon_reader::ullbc::raw_variant_name(st.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            intern_enum_from_ty(
                llbc,
                gc_struct_ids,
                &place.ty,
                found,
                tombstoned,
                visited_depth,
            );
            match rvalue {
                Rvalue::Aggregate(kind, _) => {
                    if let Some(head) = kind
                        .get("Adt")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|adt| adt.first())
                        .and_then(serde_json::Value::as_object)
                    {
                        maybe_insert_ref_enum_inst(head, llbc, gc_struct_ids, tombstoned, found);
                    }
                }
                Rvalue::Discriminant(src) => {
                    intern_enum_from_ty(
                        llbc,
                        gc_struct_ids,
                        &src.ty,
                        found,
                        tombstoned,
                        visited_depth,
                    );
                }
                _ => {}
            }
        }
    }
    for local in &u.locals.locals {
        intern_enum_from_ty(
            llbc,
            gc_struct_ids,
            &local.ty,
            found,
            tombstoned,
            visited_depth,
        );
    }
}

fn intern_enqueue_generic_calls_with_mask(
    llbc: &Llbc,
    u: &Unstructured,
    forward_blocks: &[bool],
    queue: &mut Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)>,
    seen: &mut std::collections::HashSet<(u64, String)>,
) {
    for (bb_idx, bb) in u.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        intern_enqueue_regular_call(llbc, reg, queue, seen);
    }
}

fn intern_enqueue_generic_calls_terms(
    llbc: &Llbc,
    blocks: &[majit_charon_reader::ullbc::BasicBlockTerminator],
    forward_blocks: &[bool],
    queue: &mut Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)>,
    seen: &mut std::collections::HashSet<(u64, String)>,
) {
    for (bb_idx, bb) in blocks.iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        intern_enqueue_regular_call(llbc, reg, queue, seen);
    }
}

fn intern_enqueue_regular_call(
    llbc: &Llbc,
    reg: &RegularCall,
    queue: &mut Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)>,
    seen: &mut std::collections::HashSet<(u64, String)>,
) {
    match &reg.kind {
        CallKind::Fun(FunId::Regular { id }) => {
            intern_enqueue_fun_spec(llbc, *id, &reg.generics, queue, seen);
        }
        // `specialized_trait_target`: rustc already selected the impl, and the
        // lowering specializes that method with `trait_impl_method`'s
        // instantiation (Self + TraitSelf for a provided default), so
        // the harvest queues the same spec copy.
        CallKind::Trait(payload) => {
            if let Some((fn_id, generics)) =
                crate::front::clause_spec::trait_impl_method(payload, Some(&reg.generics), llbc)
            {
                intern_enqueue_fun_spec(llbc, fn_id, &generics, queue, seen);
            }
        }
        _ => {}
    }
}

fn intern_enqueue_fun_spec(
    llbc: &Llbc,
    id: u64,
    generics: &Value,
    queue: &mut Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)>,
    seen: &mut std::collections::HashSet<(u64, String)>,
) {
    let Some(callee) = llbc.fn_by_id(id) else {
        return;
    };
    if !crate::front::clause_spec::decl_is_generic(callee) {
        return;
    }
    // A later type arg may still name a TypeVar (closure `F` trait-ref
    // JSON). `concrete_type_args` would drop the whole call; intern still
    // needs `Option<T>` from `types[0]` (`specialize.py`
    // `FunctionDesc.cachedgraph`). A leftover TypeVar suffix is skipped
    // by `intern_enum_from_ty`. `decl_is_generic` also admits a
    // trait-clause-only declaration; `FunctionDesc.cachedgraph` caches
    // that key too, so empty types/const_generics still enqueue when
    // `trait_refs` is nonempty.
    let (types, const_generics) = crate::front::clause_spec::generic_args_lists(generics);
    let trait_refs = intern_call_trait_refs(generics);
    if types.is_empty() && const_generics.is_empty() && trait_refs.is_empty() {
        return;
    }
    // `description.py FunctionDesc.cachedgraph` is keyed by every specialization value.
    let key = (
        id,
        serde_json::to_string(&(&types, &const_generics, &trait_refs)).unwrap_or_default(),
    );
    if !seen.insert(key) {
        return;
    }
    queue.push((id, types, const_generics, trait_refs));
}

fn intern_call_trait_refs(generics: &Value) -> Vec<Value> {
    generics
        .get("trait_refs")
        .or_else(|| {
            generics
                .get("skip_binder")
                .and_then(|binder| binder.get("trait_refs"))
        })
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// Instantiated FunDecl body: the same substitution `declare_spec`
/// applies to a clause copy (`substituted_unstructured` /
/// `FunctionDesc.cachedgraph`). HOST_ENV Instantiated residuals stay
/// unsubstituted (`rlib/jit.py` `ConditionalCallEntry`).
fn instantiated_unstructured(llbc: &Llbc, fd: &FunDecl) -> Option<Unstructured> {
    if fun_decl_name_path_is_host_env(fd) || fun_decl_is_host_env_jit(fd) {
        return None;
    }
    let inst = fd.item_meta.instantiation()?;
    let generics = instantiation_generic_args(inst, llbc).unwrap_or(inst);
    let (types, const_generics) = crate::front::clause_spec::generic_args_lists(generics);
    let trait_refs = intern_call_trait_refs(generics);
    if types.is_empty() && const_generics.is_empty() && trait_refs.is_empty() {
        return None;
    }
    crate::front::clause_spec::substituted_unstructured(
        fd,
        llbc,
        &trait_refs,
        &types,
        &const_generics,
    )
}

/// Unstructured body of `fd`: identity `Arg::get`, else the Instantiated
/// substitution, else the template body.
fn unstructured_body_for_decl(llbc: &Llbc, fd: &FunDecl) -> Option<Unstructured> {
    maybe_oparg_arg_get_identity_body(llbc, fd, &fd.signature.inputs, &fd.signature.output)
        .or_else(|| instantiated_unstructured(llbc, fd))
        .or_else(|| fd.unstructured())
}

/// `Ref` / `RawPtr` prefixes `PtrRepr.rtype_getattr` keeps on a field
/// whose payload is a type variable ([`tyref_subst_bound_typevar`]).
/// `&B` with `B = [u8]` is `&[u8]`, the two-word window
/// (`rffi.get_nonmovingbuffer`), not the peeled `[u8]` list.
fn pointer_wrapper_spelling_prefixes<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> (Vec<&'static str>, &'l serde_json::Value) {
    let mut prefixes = Vec::new();
    for _ in 0..24 {
        let Some(obj) = node.as_object() else {
            break;
        };
        if let Some(r) = obj.get("Ref") {
            let (inner, kind) = ref_inner_and_kind(r);
            let Some(inner) = inner.and_then(|n| strip_ty_indirections(n, llbc)) else {
                break;
            };
            prefixes.push(if json_ref_kind_is_mut(kind) {
                "&mut "
            } else {
                "&"
            });
            node = inner;
            continue;
        }
        if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            let mut_kind = arr.get(1).and_then(serde_json::Value::as_str);
            let Some(inner) = arr.first().and_then(|n| strip_ty_indirections(n, llbc)) else {
                break;
            };
            prefixes.push(if json_ref_kind_is_mut(mut_kind) {
                "*mut "
            } else {
                "*const "
            });
            node = inner;
            continue;
        }
        break;
    }
    (prefixes, node)
}

/// Substitute the instantiation's concrete type args into a variant
/// field's type. A bound type variable at this field (after declared
/// `Ref` / `RawPtr` wrappers) resolves to `args[idx]`: `&T` with
/// `T = [u8]` is `&[u8]` (`PtrRepr.rtype_getattr`,
/// [`tyref_subst_bound_typevar`]). Nested generics that mention a type
/// variable substitute bound type variables on the field TyRef first
/// (`clause_spec::subst_tyref` / `description.py` `FunctionDesc.specialize`),
/// then render with [`annotation_struct_field_type`] — the same spelling
/// a concrete field of a non-generic struct publishes
/// (`published_struct_field_layout`) and a non-generic enum variant row
/// uses: a leading `Ref` is a pointer row (`rptr.py` `PtrRepr`;
/// `descr.py` `get_type_flag`), a one-word-item `Vec` is the
/// `RustVecRepr` header pointer that `project_rust_vec` accepts, and a
/// tombstoned leaf is the qualified identity (`bookkeeper.py`
/// `Bookkeeper.getdesc`). A reference field that mentions no type variable
/// is the same pointer row. Any other field that mentions none renders
/// unchanged (`FunctionDesc.specialize` only rebinds the specialized
/// arguments). Empty `subst` also renders the declared type unchanged.
pub(in crate::front::mir) fn substitute_field_type(
    ty: &TyRef,
    args: &[String],
    subst: &[serde_json::Value],
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) {
        let (prefixes, inner) = pointer_wrapper_spelling_prefixes(node, llbc);
        if let Some(idx) = typevar_bound_index(inner) {
            let mut spelling = args
                .get(idx as usize)
                .cloned()
                .unwrap_or_else(|| "??typevar_oob".to_string());
            for prefix in prefixes.iter().rev() {
                spelling = format!("{prefix}{spelling}");
            }
            return spelling;
        }
    }
    // A concrete payload that is itself the handle (a monomorphized
    // `Result::Err` field) has to name the same class the cast writes.
    // A type variable already carries that spelling in `args`.
    if let Some(spelling) = transparent_handle_field_spelling(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return spelling;
    }
    if !subst.is_empty() && tyref_mentions_typevar(ty, llbc) {
        let substituted = crate::front::clause_spec::subst_tyref(ty, llbc, subst, &[]);
        return annotation_struct_field_type(
            &substituted,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            tombstoned,
            None,
        );
    }
    // `tyref_to_ast_string` peels the reference: `&[u32]` would read as the
    // list `[u32]`.
    if tyref_reference_layout_string_with(ty, llbc, tombstoned).is_some() {
        return annotation_struct_field_type(
            ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            tombstoned,
            None,
        );
    }
    tyref_to_ast_string(ty, llbc)
}

/// Entry-row spelling of one `DICTENTRY` field.
///
/// [`substitute_field_type`] renders the type argument. When that
/// argument's `TypeDecl` is `#[repr(transparent)]` and its unique
/// non-ZST field is a thin `RawPtr`, the field is that pointer
/// ([`transparent_rawptr_field_spelling`]). `lltype.py` `Ptr` is one
/// word. A `str` / `[T]` / `dyn` pointee stays the wrapper spelling.
/// The struct's own name keeps [`render_adt_type_args`]. `rmodel.py`
/// `externalvsinternal` (`gcref=False`): an instance key's internal
/// repr is its object pointer. `rordereddict.py` `DICTENTRY` stores
/// `key` as `DICTKEY`, one field.
fn entry_substituted_field_type(
    ty: &TyRef,
    args: &[String],
    subst: &[serde_json::Value],
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if let Some(spelling) = entry_typevar_transparent_rawptr_spelling(ty, subst, llbc, tombstoned) {
        return spelling;
    }
    substitute_field_type(
        ty,
        args,
        subst,
        llbc,
        gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        tombstoned,
    )
}

/// `*mut` / `*const` spelling of a type-variable field whose argument is
/// a transparent thin-`RawPtr` wrapper (`lltype.py` `Ptr`, one word).
/// A fat pointee (`str`, `[T]`, `dyn`) stays with
/// [`substitute_field_type`]. A type argument that is already a `RawPtr`
/// (or an alias of one) stays there too.
fn entry_typevar_transparent_rawptr_spelling(
    ty: &TyRef,
    subst: &[serde_json::Value],
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    let (prefixes, inner) = pointer_wrapper_spelling_prefixes(node, llbc);
    let idx = typevar_bound_index(inner)? as usize;
    let arg = subst.get(idx)?;
    let arg = strip_ty_indirections(arg, llbc)?;
    let arg_peeled = type_node_peel_aliases_subst(arg, llbc)?;
    let arg = arg_peeled.as_ref();
    let decl = llbc.type_by_id(adt_node_def_id(arg)?)?;
    let mut spelling = transparent_rawptr_field_spelling(decl, arg, llbc, tombstoned)?;
    for prefix in prefixes.iter().rev() {
        spelling = format!("{prefix}{spelling}");
    }
    Some(spelling)
}

/// `generics.types` of an `Adt` map (`type_decl_ref_generics`).
fn adt_map_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> Vec<serde_json::Value> {
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// `generics.trait_refs` of an `Adt` map (`type_decl_ref_generics`).
fn adt_map_trait_refs(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> Vec<serde_json::Value> {
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.get("trait_refs"))
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// Whether a rendered payload type is an unboxed scalar rather than a
/// one-GC-word heap reference.  The textual descr path resolves a scalar's
/// bank/width from the row type string via `type_flag_from_str`
/// (`assembler.rs`) / `get_type_flag` (`call.rs`), so a scalar row is
/// layout-safe *as a variant's sole field* (byte offset 0).  In a
/// multi-field variant, mixed scalar widths could reorder under
/// `repr(Rust)` away from the textual offset accumulator, so a primitive
/// field there stays fail-closed (offset ambiguity).
fn is_primitive_payload_type(s: &str) -> bool {
    matches!(
        s.trim(),
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "char"
            | "()"
            | ""
    )
}

/// Whether a rendered payload remains an inline Rust array/slice for which
/// the translated field representation has not been established here.  A
/// tuple is deliberately excluded: RPython gives every non-empty tuple a
/// `Ptr(GcStruct(...))` representation, and pyre lowers tuple construction to
/// that same GC-managed object shape.
fn is_inline_array_or_slice_type(s: &str) -> bool {
    s.trim().starts_with('[')
}

/// Physical dotted leaves of a by-value `lltype.Struct` variant payload
/// (`lltypesystem/lltype.py` Struct inlined substructure /
/// `heaptracker.all_fielddescrs`).
///
/// The logical `fname` row is registry/annotation only: it has no
/// ExactLayout offset. Exact descrs are `fname.<leaf>`. Intern still
/// puts the logical row in the FieldRow list so `from_type_strings`
/// keeps it for `getattr(STRUCT, fname)`.
struct InlineByValueVariantLayout {
    logical_row: crate::front::semantic::FieldRow,
    /// Dotted leaf rows in intern `dotted_rows` order, each with its
    /// ExactLayout offset (`heaptracker.all_fielddescrs`). Parallel
    /// name lookup is not used: intern and the stamper walk this vec.
    dotted: Vec<(crate::front::semantic::FieldRow, u64)>,
    size: u64,
    align: u64,
    field: lltype::InlineVariantField,
}

/// Eligibility plus row/offset construction shared by intern
/// (`register_ref_enum_instantiation_rows`) and runtime stamping
/// (`ensure_enum_variant_instance_layout`).
enum InlineByValueVariantLayoutResult {
    /// Pointer, scalar, pair, GcStruct, or a struct with a GC-pointer leaf.
    NotByValueStruct,
    /// Eligible payload whose `expand_inline_field` did not finish.
    ExpansionFailed,
    Ready(InlineByValueVariantLayout),
}

/// The variant payload sits past the discriminant word. A GcStruct
/// inlines only as the first field (`lltype.GcStruct` / `rclass`
/// `super`). A by-value struct whose leaves include a GC pointer is
/// that GcStruct: `backendopt/malloc.py` materializes it when the
/// pointer is a call argument.
fn inline_by_value_variant_layout(
    payload_ty: &TyRef,
    fname: &str,
    owner: &str,
    field_index: usize,
    field: &FieldDecl,
    concrete: &str,
    single_field: bool,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> InlineByValueVariantLayoutResult {
    let Some(nested) = tyref_by_value_struct_decl(
        payload_ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        None,
    ) else {
        return InlineByValueVariantLayoutResult::NotByValueStruct;
    };
    // A one-word transparent pointer wrapper is not a by-value struct:
    // intern falls through to `positional_field_type`.
    if nested.is_repr_transparent() {
        let unique_field_is_pointer = unique_nonzst_field(nested, llbc)
            .and_then(|(index, _)| {
                let TypeDeclKind::Struct(fields) = &nested.kind else {
                    return None;
                };
                let field = fields.get(index)?;
                tyref_node(&field.ty, llbc)
            })
            .is_some_and(|node| {
                one_level_pointer_pointee(node, llbc).is_some()
                    || type_node_is_mut_ref(node, llbc)
                    || type_node_shared_ref_pointee(node, llbc).is_some()
                    || type_node_is_thin_box(node, llbc)
            });
        if tyref_one_word_handle_payload_field(payload_ty, llbc, tombstoned).is_some()
            || transparent_handle_field_spelling(
                payload_ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )
            .is_some()
            || unique_field_is_pointer
        {
            return InlineByValueVariantLayoutResult::NotByValueStruct;
        }
    }
    let raw_payload = tyref_node(payload_ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(|node| {
            lltype::declared_raw_adt_node(
                node,
                llbc,
                gc_struct_ids,
                lltype::no_immutable_fields(),
                raw_alloc_flavor_structs,
            )
        });
    if raw_payload.is_none() {
        return InlineByValueVariantLayoutResult::NotByValueStruct;
    }
    if gc_struct_ids.contains(&struct_id_for_type_decl(nested))
        || lltype::by_value_struct_has_gc_pointer_leaf(
            payload_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        )
    {
        return InlineByValueVariantLayoutResult::NotByValueStruct;
    }
    // A sole payload field sits past the discriminant word
    // (`get_field_token`). A multi-field by-value payload can reorder
    // under `repr(Rust)`, the same fail-closed rule as a primitive in a
    // multi-field variant.
    if !single_field {
        return InlineByValueVariantLayoutResult::ExpansionFailed;
    }
    // `heaptracker.all_fielddescrs` emits the payload's non-Struct
    // leaves. The logical `fname` row stays in `struct_fields` without
    // an ExactLayout offset (`GcStructLayout::apply_exact_layout`).
    let spec = lltype::InlineVariantField {
        owner: owner.to_string(),
        owner_is_gc: true,
        field: fname.to_string(),
        payload_offset: 8,
        payload_ty: clone_tyref(payload_ty),
    };
    let crate::model::InlineFieldShape::Inline(expansion) = lltype::expand_inline_field(
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        std::slice::from_ref(&spec),
        owner,
        fname,
        None,
    ) else {
        return InlineByValueVariantLayoutResult::ExpansionFailed;
    };
    let payload_offset = align_up_bytes(8, expansion.align.max(1)).unwrap_or(8);
    let spec = lltype::InlineVariantField {
        payload_offset,
        ..spec
    };
    let mut dotted: Vec<(crate::front::semantic::FieldRow, u64)> = Vec::new();
    for leaf in &expansion.leaves {
        let dotted_name = format!("{}.{}{}", fname, leaf.super_path, leaf.field.name);
        if dotted.iter().any(|(row, _)| row.name == dotted_name) {
            continue;
        }
        let row_ty = tyref_to_field_layout_string(
            &leaf.source_ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            None,
        );
        dotted.push((
            crate::front::semantic::FieldRow::named(dotted_name, row_ty),
            payload_offset + leaf.offset,
        ));
    }
    let align = 8.max(expansion.align);
    let extent = expansion
        .leaves
        .iter()
        .map(|leaf| payload_offset + leaf.offset + leaf.size)
        .max()
        .unwrap_or(payload_offset);
    InlineByValueVariantLayoutResult::Ready(InlineByValueVariantLayout {
        logical_row: field_row_from_decl(field_index, field, concrete, llbc),
        dotted,
        size: (extent + align - 1) & !(align - 1),
        align,
        field: spec,
    })
}

/// Register per-instantiation SUFFIXED variant payload rows for the
/// discovered reference-payload enum instantiations (#312 C4).
///
/// The unsuffixed template rows (`Result::Ok`, [`derive_program_metadata`])
/// carry the bare type variable, which `tyref_to_ast_string` renders as
/// `??TypeVar` → `project_struct_field_type` → `Impossible`.  So a
/// narrowing-only receiver (`Result<Tuple>` matched + read, never
/// constructed in-graph) finds no concrete payload: its suffixed variant
/// classdef `__pos_0` stays `Impossible` (annotator bottom) and the graph
/// routes Skip → legacy walker.  A constructor instead flows the concrete
/// payload onto the classdef via `setattr`, so only the read-only case
/// gaps.
///
/// Substituting the instantiation's concrete type args into each variant
/// field's type-var position recovers the concrete row, keyed under the
/// same suffixed spellings (`{enum}{suffix}::{variant}`) that
/// `getuniqueclassdef_for_enum_variant` projects through.  A tuple payload is
/// a GC reference in the translated program, even though Rust stores it
/// inline: RPython's `TupleRepr` uses
/// `Ptr(GcStruct('tupleN', ...))` (`rpython/rtyper/rtuple.py`), and
/// pyre's synthetic aggregate constructor follows that representation.
/// Consequently its textual field descr must use the ordinary one-word
/// `Ref` fallback, not reject the row based on the source Rust width.  A
/// variant registers when every payload field resolves and a primitive
/// scalar in a multi-field source variant cannot make the descriptor offset
/// ambiguous.  An unresolved `??` placeholder, an array/slice aggregate whose
/// translated field representation is not established here, or a primitive
/// field in a multi-field variant (mixed scalar widths could reorder under
/// `repr(Rust)`) leaves the variant unregistered (fail-closed Skip).  The
/// qualified spelling always publishes; the bare-leaf / crate-
/// stripped spellings publish only while the leaf survived
/// `harden_duplicate_leaf_metadata`, so a duplicate enum leaf fails closed
/// instead of projecting whichever colliding decl was inserted first.  The
/// rows only ever fill an `Impossible`/force-shell attr, so a constructed
/// instantiation already carrying its concrete payload is left untouched
/// (monotonic).
fn register_ref_enum_instantiation_rows(
    llbc: &Llbc,
    insts: &[RefEnumInst],
    enum_variant_by_discriminant: &std::collections::HashMap<
        String,
        std::collections::HashMap<i64, String>,
    >,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    exception_class_hints: &[crate::front::llbc_hints::ExceptionClassHint],
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    inline_variant_fields: &mut Vec<lltype::InlineVariantField>,
    tombstoned: &std::collections::HashSet<String>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) {
    for inst in insts {
        let Some(td) = llbc.type_by_id(inst.def_id) else {
            continue;
        };
        let TypeDeclKind::Enum(variants) = &td.kind else {
            continue;
        };
        let name = td.item_meta.name_path_str();
        let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
        let canon_base = strip_crate_prefix(&name);
        if exception_class_hint_for_paths(exception_class_hints, &name, &canon_base).is_some() {
            continue;
        }
        // The bare leaf survives in `enum_variant_by_discriminant` only when
        // `harden_duplicate_leaf_metadata` did not withdraw it on cross-decl
        // collision; gate the ambiguous bare spellings on that, same as the
        // discriminant-map mirror.
        let leaf_survived = enum_variant_by_discriminant.contains_key(&leaf);
        let mut bases: Vec<&str> = vec![name];
        // FieldRead / getuniqueclassdef owner_root is crate-stripped
        // (`class_identity_spelling` / `strip_crate_prefix`):
        // `option::Option<CodePoint>::Some`, not `core::option::Option<…>`.
        // A withdrawn leaf still needs this key; the qualified intern
        // spelling is not the lookup lowering emits. The bare leaf stays
        // gated: it collides across modules sharing an enum name.
        if !canon_base.is_empty() && canon_base != name {
            bases.push(canon_base.as_str());
        }
        if leaf_survived {
            bases.push(leaf.as_str());
        }
        for v in variants {
            if v.fields.is_empty() {
                continue;
            }
            // A sole payload field sits at byte offset 0, so a resolved
            // primitive scalar is layout-safe there; a primitive in a
            // multi-field variant could reorder under `repr(Rust)`.
            let single_field = v.fields.len() == 1;
            let mut rows: Vec<crate::front::semantic::FieldRow> =
                Vec::with_capacity(v.fields.len());
            let mut registrable = true;
            let identity = format!("{canon_base}{}::{}", inst.suffix, v.name);
            // `descr.py get_field_descr`: `parent_descr = get_size_descr(STRUCT)`.
            // FieldRead `owner_id` is `concrete_adt_struct_id` of the variant
            // template. NEW looks that STRUCT up through `struct_id_for_name`
            // of `{base}{suffix}::{variant}`, so intern mints the same
            // identity rather than `from_canonical_spelling` of the intern
            // suffix (which keeps `&` on a scalar Ref).
            let template =
                majit_ir::descr::StructId::from_canonical(&format!("{canon_base}::{}", v.name));
            let sid = if inst.layout_args.is_empty() {
                template
            } else {
                template.instantiate(&format!("<{}>", inst.layout_args.join(",")))
            };
            let instantiated_node =
                tyref_node(&inst.instantiated, llbc).and_then(|node| strip_ty_wrappers(node, llbc));
            for (i, f) in v.fields.iter().enumerate() {
                let fname = field_decl_name(i, f);
                let payload_ty = instantiated_node
                    .and_then(|owner| substitute_spill_typevars(&f.ty, owner, llbc))
                    .unwrap_or_else(|| clone_tyref(&f.ty));
                let concrete = intern_payload_registry_spelling(
                    llbc,
                    &substitute_field_type(
                        &f.ty,
                        &inst.args,
                        &inst.subst,
                        llbc,
                        gc_struct_ids,
                        &std::collections::HashSet::<String>::new(),
                        tombstoned,
                    ),
                    struct_fields,
                    tombstoned,
                );
                match inline_by_value_variant_layout(
                    &payload_ty,
                    &fname,
                    &identity,
                    i,
                    f,
                    &concrete,
                    single_field,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                ) {
                    InlineByValueVariantLayoutResult::ExpansionFailed => {
                        registrable = false;
                        break;
                    }
                    InlineByValueVariantLayoutResult::Ready(layout) => {
                        // `explicit_sum_shell` records `__discriminant` as the
                        // variant's first FieldRow. ExactLayout already has that
                        // tag at byte 0; without the FieldRow,
                        // `GcStructLayout::apply_exact_layout` omits it,
                        // `result_variant` is false, and
                        // `bh_all_field_specs_for_struct_into` lists both the
                        // logical `__pos_0` leaves and these dotted rows
                        // (`heaptracker.all_fielddescrs`).
                        if !rows.iter().any(|row| row.name == "__discriminant") {
                            rows.push(crate::front::semantic::FieldRow::named(
                                "__discriminant",
                                "i64",
                            ));
                        }
                        rows.push(layout.logical_row);
                        let exact = exact_layouts.entry(sid).or_default();
                        exact.align = Some(layout.align);
                        exact.field_offsets.insert("__discriminant".into(), 0);
                        for (row, off) in layout.dotted {
                            if rows.iter().any(|existing| existing.name == row.name) {
                                continue;
                            }
                            exact.field_offsets.insert(row.name.clone(), off);
                            rows.push(row);
                        }
                        exact.size = Some(layout.size);
                        for base in &bases {
                            let key = format!("{base}{}::{}", inst.suffix, v.name);
                            inline_variant_fields.push(lltype::InlineVariantField {
                                owner: key,
                                owner_is_gc: layout.field.owner_is_gc,
                                field: fname.clone(),
                                payload_offset: layout.field.payload_offset,
                                payload_ty: clone_tyref(&layout.field.payload_ty),
                            });
                        }
                        continue;
                    }
                    InlineByValueVariantLayoutResult::NotByValueStruct => {}
                }
                let trimmed = concrete.trim();
                // A sole pair-slice payload is its pointer and length words,
                // under the same rule as a sole scalar.
                if spelling_pair_field_kind(trimmed).is_some() {
                    if !single_field {
                        registrable = false;
                        break;
                    }
                    let len = pair_len_field_name(&fname);
                    rows.push(field_decl_row(i, f, "usize"));
                    rows.push(crate::front::semantic::FieldRow::named(len, "usize"));
                    continue;
                }
                // A sole unresolved associated-type projection is one GC
                // word (`InstanceRepr`), the same intern Opaque payloads
                // take. Nested unresolved stays fail-closed.
                if lltype::type_arg_is_whole_unresolved_projection(trimmed) {
                    if !single_field {
                        registrable = false;
                        break;
                    }
                    intern_projection_payload_spelling(trimmed, struct_fields);
                    rows.push(field_decl_row(i, f, positional_field_type(&concrete)));
                    continue;
                }
                // Register a field only when it is layout-safe for the
                // translated suffixed owner's textual descr: a GC-managed
                // value (including RPython tuples, represented by one
                // pointer), or (sole field, offset 0) a real unboxed scalar.
                // Fail closed on an unresolved `??` placeholder, an
                // array/slice aggregate, the unit / empty render, or a scalar
                // outside a single-field variant. `??scalar` is Charon's
                // Never / Infallible JSON (a fully substituted uninhabited
                // type, not an open parameter) — the same rule as
                // `type_arg_is_concrete`, so `ControlFlow<Result<??scalar, E>,
                // T>::Break` publishes its Result payload row.
                let layout_safe = type_arg_is_concrete(trimmed)
                    && !is_inline_array_or_slice_type(trimmed)
                    && trimmed != "()"
                    && !trimmed.is_empty()
                    && (!is_primitive_payload_type(&concrete) || single_field);
                if !layout_safe {
                    registrable = false;
                    break;
                }
                // `rtuple.py TupleRepr` / `rclass.py InstanceRepr` lowleveltype
                // of an instance-typed item is `Ptr(GcStruct)`. The variant
                // shell is `New` + `setfield` of that pointer, so intern
                // `__pos_N` through `positional_field_type` the same way a
                // Tuple row is interned.
                rows.push(field_row_from_decl(
                    i,
                    f,
                    positional_field_type(&concrete),
                    llbc,
                ));
            }
            if !registrable {
                continue;
            }
            for row in &rows {
                intern_opaque_payload_spelling(llbc, &row.ty, struct_fields, tombstoned);
            }
            // Mirror the unsuffixed dual-publish so the suffixed variant path
            // the narrowing builds — `canonical_struct_name("{base}{suffix}")
            // ::{variant}` — hits regardless of which spelling the receiver
            // carries.  The qualified `name` is unambiguous and always
            // publishes; the bare-leaf / crate-stripped spellings collide
            // across modules sharing an enum leaf, so they publish only while
            // the bare leaf survived `harden_duplicate_leaf_metadata` (mirrors
            // the discriminant-map guard) — a withdrawn leaf fails closed
            // rather than projecting whichever colliding decl was inserted
            // first.
            for base in &bases {
                let key = format!("{base}{}::{}", inst.suffix, v.name);
                struct_fields
                    .fields
                    .entry(key.clone())
                    .or_insert_with(|| rows.clone());
                // Layout id is the instance STRUCT (`concrete_adt_struct_id`).
                // Class identity is not published here: `Bookkeeper.getdesc`
                // of a constructed generic is the template class object plus
                // its args (`intern_class_key_from_registry` reattaches
                // them).
                record_layout_struct_id(struct_ids, key, sid);
            }
        }
        // Suffixed enum BASE (`{base}{suffix}`): copy the unsuffixed
        // `__discriminant` row so `getuniqueclassdef` of a tagged
        // instantiation (`Option<char>`) has a classdef (`rclass.py`
        // `getuniqueclassdef`). `lookup_fields` strips `<…>`; the
        // bookkeeper exact-key (`reg.fields.get`) consumes this spelling.
        // Copy the `__discriminant` row even when the unsuffixed base
        // carries extra rows. Requiring the exact `[__discriminant]`
        // sentinel dropped a tagged primitive instantiation
        // (`Option<char>`) whose template later gained a payload alias.
        let disc_rows = bases.iter().find_map(|base| {
            struct_fields.fields.get(base).and_then(|rows| {
                rows.iter()
                    .find(|row| row.name == "__discriminant")
                    .cloned()
                    .map(|row| vec![row])
            })
        });
        if let Some(disc_rows) = disc_rows {
            for base in &bases {
                struct_fields
                    .fields
                    .entry(format!("{base}{}", inst.suffix))
                    .or_insert_with(|| disc_rows.clone());
            }
        }
        for arg in &inst.args {
            intern_opaque_payload_spelling(
                llbc,
                &intern_payload_registry_spelling(llbc, arg, struct_fields, tombstoned),
                struct_fields,
                tombstoned,
            );
        }
    }
}

/// Empty registry row for a whole-arg unresolved associated-type
/// projection. `intern_opaque_payload_spelling` looks up an Opaque
/// TypeDecl and skips `??`; this spelling has none. One GC word
/// (`InstanceRepr`), same as that Opaque arm.
fn intern_projection_payload_spelling(
    spelling: &str,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
) {
    let spelling = spelling.trim();
    if !lltype::type_arg_is_whole_unresolved_projection(spelling) {
        return;
    }
    struct_fields
        .fields
        .entry(spelling.to_string())
        .or_insert_with(Vec::new);
}

/// Intern payload field types render as a TypeDecl leaf
/// (`charon_adt_to_ast_string`). The intern pass runs per LLBC, before
/// the cross-crate `harden_duplicate_leaf_metadata` that withdraws a
/// duplicate last-segment. A leaf still present in this crate's
/// `struct_fields` can vanish from the merged registry; `project_struct_field_type`
/// of that spelling is then Impossible and getattr of the interned
/// variant's `__pos_0` blocks. Map a unique TypeDecl leaf onto
/// [`class_identity_spelling`] of that declaration — the same intern
/// key a parameter class_root uses (`adt_node_class_root_identity`) —
/// whether or not a harvested row exists yet. Two TypeDecls sharing the
/// leaf keep the original spelling (fail-closed). The intern `<…>` class
/// suffix is unchanged: CAST owner_root still uses the leaf render.
fn intern_payload_registry_spelling(
    llbc: &Llbc,
    spelling: &str,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    let spelling = spelling.trim();
    if spelling.is_empty()
        || spelling.contains('<')
        || spelling.contains("::")
        || spelling.starts_with('*')
        || spelling.starts_with('&')
        || spelling.starts_with('[')
        || spelling.starts_with('(')
    {
        return spelling.to_string();
    }
    let mut resolved: Option<String> = None;
    for td in llbc.iter_type_decls() {
        let name = td.item_meta.name_path();
        let leaf = name.rsplit("::").next().unwrap_or(name.as_str());
        if spelling != leaf {
            continue;
        }
        // A fieldless enum is its discriminant integer, not a ClassDef.
        // Unique-leaf remap to the declared tag width so getattr of
        // `Result::Err.__pos_0` is Integer (`tyref_to_value_type`).
        if let Some(int_ty) = fieldless_enum_payload_int_ty(td, llbc) {
            match resolved.as_ref() {
                Some(prev) if prev != &int_ty => return spelling.to_string(),
                Some(_) => {}
                None => resolved = Some(int_ty),
            }
            continue;
        }
        // A variant payload naming an outer Rust-layout wrapper over a
        // transparent integer carrier must use the same bottom lltype as the
        // live value. Otherwise the payload ClassDef interns the intermediate
        // wrapper and later emits a getfield on an `IntegerRepr` base
        // (`rint.py` `IntegerRepr`). A directly transparent newtype keeps its
        // ordinary field row for enum-payload projection.
        if !td.is_repr_transparent()
            && let TypeDeclKind::Struct(fields) = &td.kind
            && let Some(inner) = transparent_integer_newtype_inner_field(
                td,
                fields,
                llbc,
                &struct_fields.gc_struct_ids,
            )
        {
            let int_ty = tyref_to_ast_string(inner, llbc);
            match resolved.as_ref() {
                Some(prev) if prev != &int_ty => return spelling.to_string(),
                Some(_) => {}
                None => resolved = Some(int_ty),
            }
            continue;
        }
        let canon = strip_crate_prefix(&name);
        let identity = class_identity_spelling(&name, tombstoned);
        // Foreign `Opaque` std path / `newtype_oparg!` wrappers have no
        // harvested field row. Remap the unique TypeDecl leaf onto the
        // crate-stripped path so intern is `path::PathBuf` /
        // `bytecode::oparg::ConstIdx` (`rpath.py` `_posix_rnormpath`
        // `s_Str0`; `annotator/model.py` `SomeInteger`).
        if decl_is_str0_or_oparg(&name) {
            match resolved.as_ref() {
                Some(prev) if prev != &canon => return spelling.to_string(),
                Some(_) => {}
                None => resolved = Some(canon),
            }
            continue;
        }
        // `listdef.py` `ListDef`: intern stays the CAST leaf so
        // `project_struct_field_type` still hits `SomeList`.
        if crate::front::semantic::is_list_family_spelling(&identity) {
            continue;
        }
        let key = if !canon.is_empty() && struct_fields.fields.contains_key(&canon) {
            canon
        } else if struct_fields.fields.contains_key(&name) {
            name
        } else if !identity.is_empty() {
            identity
        } else {
            continue;
        };
        match resolved.as_ref() {
            Some(prev) if prev != &key => return spelling.to_string(),
            Some(_) => {}
            None => resolved = Some(key),
        }
    }
    resolved.unwrap_or_else(|| spelling.to_string())
}

/// TypeDecl whose crate-stripped path is rpath `s_Str0` or a
/// `newtype_oparg!` wrapper. `std::path::PathBuf` is `Opaque` in the
/// interpreter LLBC (`opacity: Foreign`); intern is the TypeDecl path,
/// not a ClassDef.
fn decl_is_str0_or_oparg(name_path: &str) -> bool {
    let canon = strip_crate_prefix(name_path);
    is_os_path_family_root(&canon) || is_oparg_newtype_spelling(&canon)
}

/// Some Opaque TypeDecl with this leaf is `s_Str0` / `newtype_oparg!`.
/// A lookalike (`other::PathBuf`) must not mint `Instance(PathBuf)`
/// under that leaf (`bookkeeper.py` `getuniqueclassdef`); intern is
/// `SomeString` (`rpath.py` `_posix_rnormpath`).
fn opaque_leaf_interns_as_str0_or_oparg(llbc: &Llbc, leaf: &str) -> bool {
    llbc.iter_type_decls().any(|td| {
        matches!(td.kind, TypeDeclKind::Opaque)
            && td.item_meta.name_path().rsplit("::").next() == Some(leaf)
            && decl_is_str0_or_oparg(td.item_meta.name_path_str())
    })
}

/// True when exactly one TypeDecl in `llbc` has this last path segment.
/// Declarations are compared by full `name_path`, so one declaration
/// seen once counts once (`bookkeeper.py` `getuniqueclassdef`).
fn type_decl_leaf_is_unique(llbc: &Llbc, leaf: &str) -> bool {
    let mut seen: Option<&str> = None;
    for td in llbc.iter_type_decls() {
        let name = td.item_meta.name_path_str();
        if name.rsplit("::").next() != Some(leaf) {
            continue;
        }
        match seen {
            None => seen = Some(name),
            Some(prev) if prev != name => return false,
            Some(_) => {}
        }
    }
    seen.is_some()
}

/// Publish an empty struct row for a `TypeDeclKind::Opaque` payload the
/// interned variant names. `derive_program_metadata` harvests Opaque
/// TypeDecls after the named field-row special cases; this pass still
/// or-inserts for interned variant payload spellings that run later.
/// An empty registry entry is the same registered-struct arm a Struct
/// TypeDecl already takes; the payload stays one GC word (`InstanceRepr`).
/// Intern identity is [`class_identity_spelling`]: CAST unique leaf and
/// crate-stripped intern key intern as one ClassDef (`bookkeeper.py`
/// `getuniqueclassdef`).
fn intern_opaque_payload_spelling(
    llbc: &Llbc,
    spelling: &str,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    tombstoned: &std::collections::HashSet<String>,
) {
    let spelling = spelling.trim();
    if spelling.is_empty()
        || spelling.contains("??")
        || is_primitive_payload_type(spelling)
        || spelling.contains('<')
        || spelling.starts_with('*')
        || spelling.starts_with('&')
        || spelling.starts_with('[')
        || spelling.starts_with('(')
    {
        return;
    }
    for td in llbc.iter_type_decls() {
        if !matches!(td.kind, TypeDeclKind::Opaque) {
            continue;
        }
        let name = td.item_meta.name_path_str();
        let leaf = name.rsplit("::").next().unwrap_or(name);
        let canon = strip_crate_prefix(&name);
        let identity = class_identity_spelling(&name, tombstoned);
        if spelling != name
            && spelling != leaf
            && spelling != canon
            && spelling != identity.as_str()
        {
            continue;
        }
        // `rpath.py` `_posix_rnormpath` `s_Str0` / `newtype_oparg!`
        // wrappers intern as string / integer, not a ClassDef. Publishing
        // the CAST leaf as an empty field row made
        // `classdef_for_known_struct_root("PathBuf")` mint
        // `Instance(PathBuf)` that cannot union with `SomeString`.
        if decl_is_str0_or_oparg(&name) {
            return;
        }
        // `listdef.py` `ListDef`: intern stays the CAST leaf.
        if crate::front::semantic::is_list_family_spelling(&identity) {
            return;
        }
        let sid = majit_ir::descr::StructId::from_canonical(&identity);
        let layout_kind = type_decl_layout_kind(td, llbc, &[]);
        // A shared last segment is not a class object (`bookkeeper.py`
        // `getuniqueclassdef`). `name` / `canon` / `identity` stay
        // unambiguous; the leaf alias is published only while injective
        // (`record_struct_id` collapses two ids for one spelling).
        let leaf_unique = type_decl_leaf_is_unique(llbc, leaf);
        for key in [name, canon.as_str(), identity.as_str(), leaf] {
            if key.is_empty() {
                continue;
            }
            struct_fields
                .fields
                .entry(key.to_string())
                .or_insert_with(Vec::new);
            if key == leaf && !leaf_unique {
                continue;
            }
            struct_fields
                .class_identity
                .entry(key.to_string())
                .or_insert_with(|| {
                    Some(crate::front::semantic::ClassIdentity {
                        id: sid,
                        spelling: identity.clone(),
                        layout_kind,
                    })
                });
        }
        return;
    }
}

/// Opaque TypeDecl ids that appear as a `*mut` / `*const` / `NonNull`
/// pointee. By-value Opaque stays unharvested: empty field rows plus a
/// StructId would make `compute_struct_size` treat a std `Condvar` as a
/// known struct with no layout.
fn opaque_raw_ptr_pointee_ids(llbc: &Llbc) -> std::collections::HashSet<u64> {
    let mut ids = std::collections::HashSet::new();
    let mut seen_dedup = std::collections::HashSet::new();
    for td in llbc.iter_type_decls() {
        match &td.kind {
            TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
                for f in fields {
                    collect_opaque_raw_ptr_from_ty(llbc, &f.ty, &mut ids, &mut seen_dedup);
                }
            }
            TypeDeclKind::Enum(variants) => {
                for v in variants {
                    for f in &v.fields {
                        collect_opaque_raw_ptr_from_ty(llbc, &f.ty, &mut ids, &mut seen_dedup);
                    }
                }
            }
            TypeDeclKind::Alias(body) => {
                let node = body.get("aliased_ty").unwrap_or(body);
                collect_opaque_raw_ptr_from_node(llbc, node, &mut ids, &mut seen_dedup, 0);
            }
            TypeDeclKind::Opaque | TypeDeclKind::Unknown => {}
        }
    }
    for fd in llbc.iter_fun_decls() {
        for ty in fd
            .signature
            .inputs
            .iter()
            .chain(std::iter::once(&fd.signature.output))
        {
            collect_opaque_raw_ptr_from_ty(llbc, ty, &mut ids, &mut seen_dedup);
        }
    }
    ids
}

fn collect_opaque_raw_ptr_from_ty(
    llbc: &Llbc,
    ty: &TyRef,
    ids: &mut std::collections::HashSet<u64>,
    seen_dedup: &mut std::collections::HashSet<u64>,
) {
    let Some(node) = tyref_node(ty, llbc) else {
        return;
    };
    collect_opaque_raw_ptr_from_node(llbc, node, ids, seen_dedup, 0);
}

fn record_opaque_raw_ptr_pointee(
    llbc: &Llbc,
    node: &serde_json::Value,
    ids: &mut std::collections::HashSet<u64>,
) {
    let Some(node) = type_node_peel_aliases(node, llbc) else {
        return;
    };
    let Some(id) = adt_node_def_id(node) else {
        return;
    };
    if llbc
        .type_by_id(id)
        .is_some_and(|td| matches!(td.kind, TypeDeclKind::Opaque))
    {
        ids.insert(id);
    }
}

fn collect_opaque_raw_ptr_from_node(
    llbc: &Llbc,
    node: &serde_json::Value,
    ids: &mut std::collections::HashSet<u64>,
    seen_dedup: &mut std::collections::HashSet<u64>,
    depth: usize,
) {
    if depth > 24 {
        return;
    }
    match node {
        serde_json::Value::Array(items) => {
            for item in items {
                collect_opaque_raw_ptr_from_node(llbc, item, ids, seen_dedup, depth + 1);
            }
        }
        serde_json::Value::Object(obj) => {
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                if seen_dedup.insert(id)
                    && let Some(body) = llbc.dedup_body(id)
                {
                    // A Deduplicated body is a hash-cons root. Restart
                    // depth so a first visit through nested generics that
                    // hits the cutoff cannot hide an Opaque pointee from a
                    // later shallower occurrence. `seen_dedup` is the
                    // cycle guard.
                    collect_opaque_raw_ptr_from_node(llbc, body, ids, seen_dedup, 0);
                }
                return;
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                collect_opaque_raw_ptr_from_node(llbc, &arr[1], ids, seen_dedup, depth + 1);
                return;
            }
            if let Some(pointee) = obj
                .get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
            {
                record_opaque_raw_ptr_pointee(llbc, pointee, ids);
            }
            if let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object)
                && type_decl_ref_adt_id(adt)
                    .and_then(|id| llbc.type_by_id(id))
                    .is_some_and(|td| {
                        td.item_meta.name_path_str() == "core::ptr::non_null::NonNull"
                    })
                && let Some(pointee) = type_decl_ref_generics(adt, llbc)
                    .and_then(|g| g.get("types"))
                    .and_then(serde_json::Value::as_array)
                    .and_then(|types| types.first())
            {
                record_opaque_raw_ptr_pointee(llbc, pointee, ids);
            }
            for value in obj.values() {
                collect_opaque_raw_ptr_from_node(llbc, value, ids, seen_dedup, depth + 1);
            }
        }
        _ => {}
    }
}

/// Harvest Opaque TypeDecls that are raw-pointer pointees as declared ADTs.
///
/// `lltype.py` `Struct._first_struct` / `llannotation.py`
/// `lltype_to_annotation` of `lltype.Ptr` of a raw Opaque. A pointee
/// with no harvested layout is unknown; string intern then takes the
/// non-classed fallback and a nullable `*mut` residual intern's a
/// classdef-less `SomeInstance` whose `bool` is const-True. Bare-leaf
/// dual-publish is skipped so a colliding std leaf cannot poison a
/// StructId (`compute_struct_size` of `Condvar`).
fn register_remaining_opaque_type_decls(
    llbc: &Llbc,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    known_struct_names: &mut std::collections::HashSet<String>,
) {
    let pointees = opaque_raw_ptr_pointee_ids(llbc);
    for td in llbc.iter_type_decls() {
        if !matches!(td.kind, TypeDeclKind::Opaque) {
            continue;
        }
        if !pointees.contains(&td.def_id) {
            continue;
        }
        if type_decl_is_builtin_adt(td) || td.published_struct_copy {
            continue;
        }
        let name = td.item_meta.name_path();
        if name.is_empty() || name.contains('<') {
            continue;
        }
        let canonical_name = strip_crate_prefix(&name);
        if struct_ids.contains_key(&name) || struct_ids.contains_key(&canonical_name) {
            continue;
        }
        struct_fields
            .fields
            .entry(name.clone())
            .or_insert_with(Vec::new);
        struct_fields
            .fields
            .entry(canonical_name.clone())
            .or_insert_with(Vec::new);
        let sid = majit_ir::descr::StructId::from_canonical(&canonical_name);
        record_struct_id(
            struct_ids,
            &mut struct_fields.class_identity,
            name.clone(),
            sid,
            &canonical_name,
            crate::front::semantic::LayoutKind::Record,
        );
        record_struct_id(
            struct_ids,
            &mut struct_fields.class_identity,
            canonical_name.clone(),
            sid,
            &canonical_name,
            crate::front::semantic::LayoutKind::Record,
        );
        known_struct_names.insert(name);
        known_struct_names.insert(canonical_name);
    }
}

/// Whether this payload enum uses the explicit `[tag@0 | payload@WORD]`
/// shell. Same decision as the `TypeDeclKind::Enum` arm of
/// `derive_program_metadata`: `Result`/`Option`, or a recorded tag whose
/// Charon payload sits on the tag bytes (`payload_seats_on_tag`).
fn enum_uses_explicit_sum_shell(
    name: &str,
    variants: &[VariantDecl],
    enum_layout: Option<&TypeLayout>,
    base_has_discriminant: bool,
) -> bool {
    let tag_offset = enum_layout
        .and_then(|layout| layout.discriminant_offset())
        .unwrap_or(0);
    let tag_size = enum_layout
        .and_then(|layout| layout.discriminant_int_type())
        .map_or(8, int_type_byte_width);
    let payload_seats_on_tag = match enum_layout {
        // Charon recorded no layout for this decl. Variant offsets then
        // fall back to packing from byte 0, the inherited discriminant.
        None => true,
        Some(layout) => variants.iter().enumerate().any(|(vidx, variant)| {
            (0..variant.fields.len()).any(|i| {
                layout
                    .field_offset(vidx, i)
                    .is_some_and(|off| off >= tag_offset && off < tag_offset + tag_size)
            })
        }),
    };
    name == "core::result::Result"
        || name == "core::option::Option"
        || (base_has_discriminant && payload_seats_on_tag)
}

/// Occupying instance variant STRUCT offsets: inherited tag plus payload.
///
/// `rclass.py` `InstanceRepr._setup_repr` is `MkStruct(name, ('super',
/// base), *llfields)`; `heaptracker.py` `all_fielddescrs` flattens
/// through that embedded `super` first. Offsets come from the same
/// Charon `TypeLayout::field_offset` / explicit-shell word the template
/// path already writes.
fn enum_variant_instance_field_offsets(
    vidx: usize,
    variant: &VariantDecl,
    occupying: &[crate::front::semantic::FieldRow],
    enum_layout: Option<&TypeLayout>,
    explicit_sum_shell: bool,
    llbc: &Llbc,
    subst: &[serde_json::Value],
) -> crate::front::semantic::ExactFieldMap {
    let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
    let tag_off = if explicit_sum_shell {
        0
    } else {
        enum_layout
            .and_then(|layout| layout.discriminant_offset())
            .unwrap_or(0)
    };
    field_offsets.insert("__discriminant".to_string(), tag_off);
    let occupying_names: std::collections::HashSet<&str> =
        occupying.iter().map(|row| row.name.as_str()).collect();
    let word = sum_shell_word();
    let mut shell_word = 0u64;
    for (i, field) in variant.fields.iter().enumerate() {
        let fname = field_decl_name(i, field);
        let field_ty = subst_field_tyref_if_typevar(&field.ty, subst, llbc);
        if tyref_pair_field_kind(&field_ty, llbc).is_some() {
            let len = pair_len_field_name(&fname);
            if !occupying_names.contains(fname.as_str()) && !occupying_names.contains(len.as_str())
            {
                continue;
            }
            let (ptr_off, len_off) = if explicit_sum_shell {
                shell_word += 2;
                (
                    Some(sum_shell_field_offset(word, shell_word - 1)),
                    Some(sum_shell_field_offset(word, shell_word)),
                )
            } else {
                let words = crate::vec_layout::slice_probe();
                let off = enum_layout.and_then(|layout| layout.field_offset(vidx, i));
                (
                    off.map(|off| off + words.ptr_offset as u64),
                    off.map(|off| off + words.len_offset as u64),
                )
            };
            if let Some(off) = ptr_off {
                field_offsets.insert(fname, off);
            }
            if let Some(off) = len_off {
                field_offsets.insert(len, off);
            }
            continue;
        }
        if !occupying_names.contains(fname.as_str()) {
            continue;
        }
        let field_offset = if explicit_sum_shell {
            shell_word += 1;
            Some(sum_shell_field_offset(word, shell_word))
        } else {
            match enum_layout.and_then(|layout| layout.field_offset(vidx, i)) {
                Some(off) => Some(off),
                None => {
                    // Occupying payload with no Charon chosen offset:
                    // the same word packing the explicit shell writes
                    // (`rclass.py` `InstanceRepr._setup_repr` seats
                    // subclass fields after the embedded super tag).
                    shell_word += 1;
                    Some(sum_shell_field_offset(word, shell_word))
                }
            }
        };
        if let Some(off) = field_offset {
            // Pair offsets used the substituted TyRef. Non-pair width
            // stays the declared field (`symbolic.py` `get_field_token`
            // of that STRUCT field). A TypeVar has no recorded size, so
            // occupying stays the interned InstanceRepr word
            // (`rclass.py` `_setup_repr`).
            if tyref_is_tagged_option_of_word_int(&field_ty, llbc)
                || (explicit_sum_shell && tyref_is_charon_tagged_option_of_raw_ptr(&field_ty, llbc))
            {
                field_offsets.set_type_size(&fname, word);
            } else {
                record_declared_field_size(&mut field_offsets, &fname, &field.ty, llbc);
            }
            field_offsets.insert(fname, off);
        }
    }
    field_offsets
}

/// True when `ty` is a known type. A `TypeVar` node, or a `TraitType`
/// projection that `resolve_trait_assoc_type` could not bind, is not
/// (`assoc_value_for_matching_impl`). The check is on the Charon node
/// after `strip_ty_indirections`, not on a rendered `??` spelling.
fn type_arg_node_is_concrete(ty: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 24 {
        return false;
    }
    let node = strip_ty_indirections(ty, llbc).unwrap_or(ty);
    if node.get("TypeVar").is_some() {
        return false;
    }
    if let Some(arr) = trait_type_projection_args(node) {
        return resolve_trait_assoc_type_value(&arr[0], &arr[1], llbc)
            .is_some_and(|bound| type_arg_node_is_concrete(bound, llbc, depth + 1));
    }
    true
}

/// True when every type argument of the instantiation ADT is a known
/// type. No arguments is concrete. `()` / `f32` are concrete; a `TypeVar`
/// or a `TraitType` that `resolve_trait_assoc_type` could not bind is not.
fn enum_instantiation_type_args_are_concrete(
    inst_adt: Option<&serde_json::Map<String, serde_json::Value>>,
    llbc: &Llbc,
) -> bool {
    let Some(adt) = inst_adt else {
        return true;
    };
    let Some(types) = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
    else {
        return true;
    };
    types
        .iter()
        .all(|ty| type_arg_node_is_concrete(ty, llbc, 0))
}

/// Type-argument `Ref` wrappers intern already peeled for the vsid.
/// `render_adt_type_args` strips `&T` except raw storage, so
/// `Option<&T>` shares intern's `Option<T>` identity.
/// `ref_enum_instantiation_of_adt` sees the ref-wrapped head as a
/// niche (`tyref_is_niche_option`) and returns `None`. Recover intern's
/// harvested ADT by peeling those wrappers.
fn peel_adt_type_arg_refs(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let generics = type_decl_ref_generics(adt, llbc)?.as_object()?;
    let types = generics.get("types")?.as_array()?;
    let mut peeled_types: Vec<serde_json::Value> = Vec::with_capacity(types.len());
    let mut changed = false;
    for t in types {
        match strip_ty_wrappers(t, llbc) {
            Some(peeled) if peeled != t => {
                changed = true;
                peeled_types.push(peeled.clone());
            }
            Some(peeled) => peeled_types.push(peeled.clone()),
            None => peeled_types.push(t.clone()),
        }
    }
    if !changed {
        return None;
    }
    let mut out = adt.clone();
    let mut g = out
        .get("generics")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_else(|| generics.clone());
    g.insert("types".to_string(), serde_json::Value::Array(peeled_types));
    out.insert("generics".to_string(), serde_json::Value::Object(g));
    Some(out)
}

/// Register the instance variant STRUCT the first time lowering stamps its
/// id (`rclass.py` `getinstancerepr` / `descr.py` `get_size_descr`).
///
/// Occupying rows come from the substituted payload; unit / Void-only
/// variants are tag-only. The conversion is
/// [`crate::layout::struct_layout_from_rows_and_exact`], the same
/// `from_type_strings` + `apply_exact_layout` `program_struct_layouts`
/// uses. Occupying `FieldRow`s are computed here; they are the covering
/// rows `spelling_covering_exact` would look up in `struct_fields`.
/// Production `finish()` then `set_struct_layout` may already have a
/// TypeVar-template-derived row for this vsid; this write replaces it
/// (`getinstancerepr` on first meeting). Repeat stamps recompute the
/// same occupying offsets. Assembler fills `fielddescrof_memo` after
/// that graph's body force, so no memo entry for vsid exists yet.
fn ensure_enum_variant_instance_layout(
    llbc: &Llbc,
    td: &TypeDecl,
    vidx: usize,
    inst_args: &[String],
    inst_adt: Option<&serde_json::Map<String, serde_json::Value>>,
    instantiated: Option<&TyRef>,
    vsid: majit_ir::descr::StructId,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Result<(), LowerError> {
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return Ok(());
    };
    let Some(variant) = variants.get(vidx) else {
        return Ok(());
    };
    // A TypeVar or unbound TraitType projection is not a known class:
    // `getuniqueclassdef` exists only for concrete classes.
    if !enum_instantiation_type_args_are_concrete(inst_adt, llbc) {
        return Ok(());
    }
    let name = td.item_meta.name_path();
    let target = layout_target();
    let enum_layout = td.layout_for_target(llbc, &target)?;
    let fieldless = type_decl_is_fieldless_enum(td, llbc);
    let discr_ty = enum_layout
        .as_ref()
        .and_then(|layout| layout.discriminant_int_type())
        .unwrap_or("i64");
    let tag_recorded_but_unspellable = enum_layout
        .as_ref()
        .and_then(|layout| layout.discriminant_int_type())
        .is_none()
        && enum_layout
            .as_ref()
            .is_some_and(|layout| layout.has_branch_discriminant());
    let base_has_discriminant = !fieldless && !tag_recorded_but_unspellable;
    let explicit_sum_shell =
        enum_uses_explicit_sum_shell(&name, variants, enum_layout.as_ref(), base_has_discriminant);
    let discr_ty = if explicit_sum_shell {
        sum_shell_discriminant_type(Some(discr_ty))
    } else {
        discr_ty
    };
    let single_field = variant.fields.len() == 1;
    let subst = inst_adt
        .map(|h| adt_map_type_args(h, llbc))
        .unwrap_or_default();
    let spelling = format!(
        "{}::{}",
        decl_path_for_tombstone(&name, tombstoned),
        variant.name
    );
    // Intern substitutes from `{"Adt": harvested}` (`RefEnumInst.instantiated`)
    // after `tyref_node` + `strip_ty_wrappers`, dotted-expands only when
    // `ref_enum_instantiation_of_adt` is Some, and owns the variant as
    // `{canon}{suffix}::{variant}`. A caller that still has `Option<&T>`
    // in `inst_adt` fails that gate (niche) while `concrete_adt_struct_id`
    // has already peeled the `&` onto intern's `Option<T>` vsid.
    let peeled_adt = inst_adt.and_then(|adt| peel_adt_type_arg_refs(adt, llbc));
    let intern_inst = inst_adt
        .and_then(|adt| ref_enum_instantiation_of_adt(adt, llbc, gc_struct_ids, tombstoned))
        .or_else(|| {
            instantiated
                .and_then(|ty| tyref_adt_map(ty, llbc))
                .and_then(|adt| ref_enum_instantiation_of_adt(adt, llbc, gc_struct_ids, tombstoned))
        })
        .or_else(|| {
            let peeled = peeled_adt.as_ref()?;
            let inst = ref_enum_instantiation_of_adt(peeled, llbc, gc_struct_ids, tombstoned)?;
            let identity = format!(
                "{}{}::{}",
                strip_crate_prefix(&td.item_meta.name_path_str()),
                inst.suffix,
                variant.name
            );
            let intern_sid = majit_ir::descr::StructId::from_canonical_spelling(&identity);
            (intern_sid == vsid).then_some(inst)
        });
    let intern_owner_node = intern_inst.as_ref().and_then(|inst| {
        tyref_node(&inst.instantiated, llbc).and_then(|node| strip_ty_wrappers(node, llbc))
    });
    let helper_owner = match intern_inst.as_ref() {
        Some(inst) => format!(
            "{}{}::{}",
            strip_crate_prefix(&td.item_meta.name_path_str()),
            inst.suffix,
            variant.name
        ),
        None => spelling.clone(),
    };
    let mut occupying: Vec<crate::front::semantic::FieldRow> = Vec::new();
    let mut inline_logical: Vec<String> = Vec::new();
    let mut inline_offsets: Vec<(String, u64)> = Vec::new();
    let mut inline_size_align: Option<(u64, u64)> = None;
    for (i, field) in variant.fields.iter().enumerate() {
        let field_ty = subst_field_tyref_if_typevar(&field.ty, &subst, llbc);
        if tyref_pair_field_kind(&field_ty, llbc).is_some() {
            if !single_field {
                occupying.clear();
                break;
            }
            let fname = field_decl_name(i, field);
            occupying.push(field_decl_row(i, field, "usize"));
            occupying.push(crate::front::semantic::FieldRow::named(
                pair_len_field_name(&fname),
                "usize",
            ));
            continue;
        }
        // Occupying intern is the field layout spelling: a transparent
        // GC handle is `*mut {Deref::Target}` (`lltype.Ptr` /
        // `descr.py` `get_type_flag` FLAG_POINTER). `tyref_to_ast_string`
        // of that TypeDecl is the wrapper class name; the unknown-name
        // arm then uses the recorded TYPE size, and a host-extraction
        // size wider than the target word re-banks it FLAG_STRUCT.
        // Instantiated fields still go through `substitute_field_type`,
        // which peels the same handle.
        // A fieldless enum type argument is its tag, as
        // `tyref_to_field_layout_string` spells a declared field of it.
        // The enum's name would take the unknown-name pointer arm, and the
        // GC would trace the stored tag.
        let concrete = if inst_args.is_empty() {
            tyref_to_field_layout_string(
                &field.ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                None,
            )
        } else if let Some(tag) = fieldless_enum_field_layout_spelling(&field_ty, llbc) {
            tag
        } else {
            substitute_field_type(
                &field.ty,
                inst_args,
                &subst,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                tombstoned,
            )
        };
        // Intern dotted-expands only RefEnumInst rows. A non-generic
        // variant still getattr `__pos_0` (`BuiltinEncoder::Utf16Or32`).
        if intern_inst.is_some() {
            let payload_ty = intern_owner_node
                .and_then(|owner| substitute_spill_typevars(&field.ty, owner, llbc))
                .unwrap_or_else(|| clone_tyref(&field.ty));
            let fname = field_decl_name(i, field);
            match inline_by_value_variant_layout(
                &payload_ty,
                &fname,
                &helper_owner,
                i,
                field,
                &concrete,
                single_field,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            ) {
                InlineByValueVariantLayoutResult::Ready(layout) => {
                    // Intern's FieldRow list is the logical `fname` plus
                    // the dotted leaves (`register_ref_enum_instantiation_rows`).
                    // ExactLayout omits `fname`; `from_type_strings` still
                    // lists it so residual `getattr(STRUCT, fname)` hits the
                    // layout (`from_type_strings_keeps_nested_struct_field_rows`).
                    // Dotted names are the `heaptracker.all_fielddescrs`
                    // leaves of the inlined `lltypesystem/lltype.py` Struct.
                    inline_logical.push(layout.logical_row.name.clone());
                    occupying.push(layout.logical_row);
                    for (row, off) in layout.dotted {
                        inline_offsets.push((row.name.clone(), off));
                        occupying.push(row);
                    }
                    inline_size_align = Some((layout.size, layout.align));
                    continue;
                }
                InlineByValueVariantLayoutResult::ExpansionFailed if !single_field => {
                    occupying.clear();
                    break;
                }
                InlineByValueVariantLayoutResult::NotByValueStruct
                | InlineByValueVariantLayoutResult::ExpansionFailed => {}
            }
        }
        if !enum_variant_row_occupies_storage(&concrete) {
            // Sole unresolved associated-type projection is one GC word
            // (`InstanceRepr`), the same intern rows publish
            // (`register_ref_enum_instantiation_rows`). Skipping it here
            // wrote a discriminant-only instance layout and `fielddescrof`
            // then missed `__pos_0` (`borrow::Cow<str>::Owned`).
            if single_field && lltype::type_arg_is_whole_unresolved_projection(concrete.trim()) {
                occupying.push(field_decl_row(i, field, concrete));
            }
            continue;
        }
        // This per-instance layout replaces the template's layout when
        // lowering stamps the concrete variant. It describes the translated
        // sum shell, not the Rust payload's tag+pointer representation.
        let concrete = if explicit_sum_shell {
            positional_nullable_pointer_type(&concrete).unwrap_or(concrete)
        } else {
            concrete
        };
        occupying.push(field_decl_row(i, field, concrete));
    }
    if occupying.is_empty() {
        let payload_unresolved = variant.fields.iter().any(|field| {
            let field_ty = subst_field_tyref_if_typevar(&field.ty, &subst, llbc);
            !is_unit_type(&field_ty, llbc)
                && !tyref_is_void_zst(&field_ty, llbc)
                && !tyref_is_type_parameter(&field_ty, llbc)
                && tyref_pair_field_kind(&field_ty, llbc).is_none()
        });
        if payload_unresolved {
            return Ok(());
        }
    }
    let tag_off = if explicit_sum_shell {
        0
    } else {
        enum_layout
            .as_ref()
            .and_then(|layout| layout.discriminant_offset())
            .unwrap_or(0)
    };
    let mut field_offsets = if occupying.is_empty() {
        let mut offsets = crate::front::semantic::ExactFieldMap::default();
        offsets.insert("__discriminant".to_string(), tag_off);
        offsets
    } else {
        enum_variant_instance_field_offsets(
            vidx,
            variant,
            &occupying,
            enum_layout.as_ref(),
            explicit_sum_shell,
            llbc,
            &subst,
        )
    };
    for name in &inline_logical {
        field_offsets.remove(name);
    }
    for (name, off) in inline_offsets {
        field_offsets.insert(name, off);
    }
    let enum_size = enum_layout.as_ref().and_then(|layout| layout.size);
    let word = sum_shell_word();
    let (mut size, mut align) = if occupying.is_empty() {
        (
            enum_size.or_else(|| Some(sum_shell_size(&field_offsets))),
            enum_layout
                .as_ref()
                .and_then(|layout| layout.align)
                .or(Some(word)),
        )
    } else if explicit_sum_shell {
        // Offsets are the explicit shell (tag at 0, payload at WORD). Size
        // comes from the field types (`from_type_strings` / `get_type_flag`):
        // a `Vec<u8>` payload is the three-word inline value, not one word.
        // `apply_exact_layout` keeps that size when exact size is None;
        // the field-end clamp below drops C-alignment padding (wasm32
        // i64 tag leftover) without truncating a Vec.
        (None, Some(word))
    } else if let Some(layout) = enum_layout.as_ref() {
        (
            Some(
                layout
                    .size
                    .or(enum_size)
                    .unwrap_or(0)
                    .max(sum_shell_size(&field_offsets)),
            ),
            layout.align.or(Some(word)),
        )
    } else {
        (
            Some(enum_size.unwrap_or(0).max(sum_shell_size(&field_offsets))),
            Some(word),
        )
    };
    if let Some((inline_size, inline_align)) = inline_size_align {
        size = Some(inline_size);
        align = Some(inline_align);
    }
    let mut rows = occupying;
    rows.insert(
        0,
        crate::front::semantic::FieldRow::named("__discriminant", discr_ty),
    );
    // This layout replaces the provider's row of the same vsid, so a pointer
    // to declared raw storage is the raw word here too (`provider_pair_fields`).
    let pairs: Vec<(String, String)> = rows
        .iter()
        .map(|row| {
            let ty = struct_fields.map_or(row.ty.as_str(), |registry| {
                registry.erase_raw_struct_pointer(&row.ty)
            });
            (row.name.clone(), ty.to_string())
        })
        .collect();
    let mut layout = crate::layout::struct_layout_from_rows_and_exact_with(
        &pairs,
        &field_offsets,
        size,
        &std::collections::HashSet::new(),
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
        // The variant's `rbase` is the enum: `InstanceRepr.
        // _setup_immutable_field_list` ranks its fields by the list the
        // enum declares. This layout replaces the provider's, so it has to
        // answer `STRUCT._immutable_field` itself.
        &program_immutable_field_ranks(td, llbc),
        raw_alloc_flavor_structs,
        &std::collections::HashMap::new(),
        true,
    );
    if let Some(host) = enum_layout
        .as_ref()
        .map(crate::front::host_layout::host_layout_from_type)
    {
        layout.host = Some(host);
    }
    if let Some(align) = align {
        layout.align = align as usize;
    }
    let field_end = layout
        .fields
        .iter()
        .map(|field| field.offset + field.size)
        .max()
        .unwrap_or(0);
    if explicit_sum_shell {
        // Field-end rounded to the STRUCT align (`lltype.py`
        // `Struct._compute_ll_sizes`). wasm32 WORD is 4, an i64 payload
        // is 8-aligned, so 12 rounds to 16 — the C-layout leftover of an
        // i64 tag is that same 16, not a 12-byte WORD-aligned shrink.
        let align =
            sum_shell_align_for(layout.fields.iter().map(|field| field.size as u64), word) as usize;
        let min = (word as usize).saturating_mul(2);
        let sized = (field_end + align - 1) & !(align - 1);
        layout.size = sized.max(min);
    } else if field_end > layout.size {
        let align = layout.align.max(1);
        layout.size = (field_end + align - 1) & !(align - 1);
    }
    layout.gckind = if struct_id_is_declared_gc(gc_struct_ids, vsid, &spelling) {
        crate::translator::rtyper::lltypesystem::lltype::GcKind::Gc
    } else {
        crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw
    };
    struct_layouts
        .borrow_mut()
        .insert(vsid, std::rc::Rc::new(layout));
    Ok(())
}

/// Unsubstituted generic arguments are a template body; diamonds keep the
/// spelling-derived owner_id rather than minting an instance STRUCT.
fn type_args_are_template(args: &[String]) -> bool {
    args.iter()
        .any(|arg| arg.contains("TypeVar") || arg.contains("??"))
}

/// Register the instance STRUCT for one enum variant of `ty` and return its
/// id. A TypeVar template declines so the caller keeps today's spelling id.
fn stamp_enum_variant_instance_layout(
    llbc: &Llbc,
    ty: &TyRef,
    variant_name: &str,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Result<Option<majit_ir::descr::StructId>, LowerError> {
    let Some(dest_adt) = tyref_adt_map(ty, llbc) else {
        return Ok(None);
    };
    let peeled = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| type_node_peel_aliases(n, llbc))
        .and_then(|n| n.as_object()?.get("Adt")?.as_object());
    let Some(inst_adt) = concrete_instantiation_adt(peeled, Some(dest_adt), llbc) else {
        return Ok(None);
    };
    let Some(def_id) = peeled
        .and_then(type_decl_ref_adt_id)
        .or_else(|| type_decl_ref_adt_id(inst_adt))
    else {
        return Ok(None);
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return Ok(None);
    };
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return Ok(None);
    };
    let Some(vidx) = variants.iter().position(|v| v.name == variant_name) else {
        return Ok(None);
    };
    let inst_args = render_adt_type_args(inst_adt, llbc, 0, tombstoned);
    if type_args_are_template(&inst_args) {
        return Ok(None);
    }
    let name_path = td.item_meta.name_path();
    let template = majit_ir::descr::StructId::from_canonical(&format!(
        "{}::{}",
        decl_path_for_tombstone(&name_path, tombstoned),
        variant_name
    ));
    let vsid = concrete_adt_struct_id(template, Some(inst_adt), llbc, tombstoned);
    ensure_enum_variant_instance_layout(
        llbc,
        td,
        vidx,
        &inst_args,
        Some(inst_adt),
        Some(ty),
        vsid,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_layouts,
        struct_fields,
    )?;
    Ok(Some(vsid))
}

/// Charon hash-conses a payload-free TyKind as a JSON string
/// (`{"Value":[id,"Never"]}`). The payload is a type-name string
/// (`Never` / `Infallible`); any other non-object value stays `??scalar`.
fn charon_unit_tykind_to_ast_string(v: &serde_json::Value) -> String {
    match v.as_str() {
        Some(s) => s.to_string(),
        None => "??scalar".to_string(),
    }
}

/// One concrete `rordereddict_entries::Entry` / `GcEntries` use found in a
/// signature or a local. `args` is the rendered spelling; `subst` is the
/// JSON `generics.types` list `repr_c_struct_field_offset` walks.
struct EntryInstantiation {
    args: Vec<String>,
    subst: Vec<serde_json::Value>,
}

struct EntryInstantiationScan<'a> {
    llbc: &'a Llbc,
    entry_ids: std::collections::BTreeSet<u64>,
    gc_entries_ids: std::collections::BTreeSet<u64>,
    /// `rordereddict::RDict` heads. `get_ll_dict` mints one DICTENTRY per
    /// `(K, V)`; the hasher is a third type argument. A
    /// `type T = RDict<K, V, S>` alias peels to this head.
    rdict_ids: std::collections::BTreeSet<u64>,
    seen_dedup: std::collections::HashSet<u64>,
    seen_suffix: std::collections::HashSet<String>,
    tombstoned: &'a std::collections::HashSet<String>,
    seen_inst: std::collections::HashSet<String>,
    found: Vec<EntryInstantiation>,
}

fn json_mentions_typevar(v: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 24 {
        return false;
    }
    match v {
        serde_json::Value::Object(m) => {
            if m.contains_key("TypeVar") {
                return true;
            }
            if let Some(id) = m.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                return llbc
                    .dedup_body(id)
                    .is_some_and(|body| json_mentions_typevar(body, llbc, depth + 1));
            }
            if let Some(arr) = m.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                return json_mentions_typevar(&arr[1], llbc, depth + 1);
            }
            m.values()
                .any(|child| json_mentions_typevar(child, llbc, depth + 1))
        }
        serde_json::Value::Array(items) => items
            .iter()
            .any(|child| json_mentions_typevar(child, llbc, depth + 1)),
        _ => false,
    }
}

fn tyref_mentions_typevar(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| json_mentions_typevar(node, llbc, 0))
}

fn type_decl_mentions_typevar(td: &TypeDecl, llbc: &Llbc) -> bool {
    match &td.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            fields.iter().any(|f| tyref_mentions_typevar(&f.ty, llbc))
        }
        TypeDeclKind::Enum(variants) => variants
            .iter()
            .any(|v| v.fields.iter().any(|f| tyref_mentions_typevar(&f.ty, llbc))),
        TypeDeclKind::Alias(body) => {
            json_mentions_typevar(body.get("aliased_ty").unwrap_or(body), llbc, 0)
        }
        TypeDeclKind::Opaque | TypeDeclKind::Unknown => false,
    }
}

impl EntryInstantiationScan<'_> {
    fn consider_substed_value(&mut self, ty: &serde_json::Value, subst: &[serde_json::Value]) {
        let mut json = ty.clone();
        crate::front::clause_spec::substitute_type_vars(&mut json, self.llbc, subst, &[]);
        self.consider(Some(&json));
    }

    fn consider_substed_ty(&mut self, ty: &TyRef, subst: &[serde_json::Value]) {
        self.consider_substed_value(&tyref_json(ty), subst);
    }

    fn consider_type_decl_fields(&mut self, td: &TypeDecl, subst: &[serde_json::Value]) {
        match &td.kind {
            TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
                for f in fields {
                    self.consider_substed_ty(&f.ty, subst);
                }
            }
            TypeDeclKind::Enum(variants) => {
                for v in variants {
                    for f in &v.fields {
                        self.consider_substed_ty(&f.ty, subst);
                    }
                }
            }
            TypeDeclKind::Alias(body) => {
                self.consider_substed_value(body.get("aliased_ty").unwrap_or(body), subst);
            }
            TypeDeclKind::Opaque | TypeDeclKind::Unknown => {}
        }
    }

    fn consider(&mut self, root: Option<&serde_json::Value>) {
        let Some(root) = root else {
            return;
        };
        let mut stack = vec![(root, 0usize)];
        while let Some((node, depth)) = stack.pop() {
            if depth > 24 {
                continue;
            }
            let Some(obj) = node.as_object() else {
                continue;
            };
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                if !self.seen_dedup.insert(id) {
                    continue;
                }
                if let Some(body) = self.llbc.dedup_body(id) {
                    stack.push((body, depth + 1));
                }
                continue;
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                stack.push((&arr[1], depth + 1));
                continue;
            }
            if let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) {
                if let Some(id) = type_decl_ref_adt_id(adt) {
                    let args = render_adt_type_args(adt, self.llbc, depth, self.tombstoned);
                    let subst = type_decl_ref_generics(adt, self.llbc)
                        .and_then(|g| g.get("types"))
                        .and_then(serde_json::Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    // `Entry` / `GcEntries` carry `(K, V)`. `RDict<K, V, S>`
                    // peels from a storage alias (`consider_type_decl_fields`
                    // `TypeDeclKind::Alias`) and keeps the hasher; only the
                    // first two arguments are the entry flavour (`get_ll_dict`).
                    let kv = if self.entry_ids.contains(&id) || self.gc_entries_ids.contains(&id) {
                        (!args.is_empty()
                            && args
                                .iter()
                                .all(|arg| !arg.is_empty() && !arg.contains("??")))
                        .then(|| (args.clone(), subst.clone()))
                    } else if self.rdict_ids.contains(&id) {
                        (args.len() >= 2
                            && args
                                .iter()
                                .take(2)
                                .all(|arg| !arg.is_empty() && !arg.contains("??")))
                        .then(|| {
                            (
                                args.iter().take(2).cloned().collect(),
                                subst.iter().take(2).cloned().collect(),
                            )
                        })
                    } else {
                        None
                    };
                    if let Some((args, subst)) = kv {
                        let suffix = args.join(",");
                        if self.seen_suffix.insert(suffix) {
                            self.found.push(EntryInstantiation { args, subst });
                        }
                    }
                    if args.iter().all(|arg| !arg.contains("??"))
                        && let Some(td) = self.llbc.type_by_id(id)
                    {
                        let path = td.item_meta.name_path_stripped().to_string();
                        let inst = if args.is_empty() {
                            path
                        } else {
                            format!("{path}<{}>", args.join(","))
                        };
                        if self.seen_inst.insert(inst) {
                            self.consider_type_decl_fields(td, &subst);
                        }
                    }
                }
                if let Some(types) = type_decl_ref_generics(adt, self.llbc)
                    .and_then(serde_json::Value::as_object)
                    .and_then(|generics| generics.get("types"))
                    .and_then(serde_json::Value::as_array)
                {
                    for ty in types {
                        stack.push((ty, depth + 1));
                    }
                }
                continue;
            }
            if let Some(inner) = obj
                .get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
                .or_else(|| {
                    obj.get("Ref")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| arr.get(1))
                })
                .or_else(|| {
                    obj.get("Array")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| arr.first())
                })
                .or_else(|| {
                    obj.get("Slice")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| arr.first())
                })
            {
                stack.push((inner, depth + 1));
            }
        }
    }
}

/// Publish every concrete `rordereddict_entries::Entry<K,V>` field row
/// and `repr(C)` layout.
///
/// Charon leaves the TypeDecl generic (`layout_for_target` stays
/// `OffsetOf`), so `derive_program_metadata` records `key` as a type
/// variable. FunDecl signatures stay generic. `get_ll_dict` mints one
/// `DICTENTRYARRAY` per `(K,V)`; `cpu.interiorfielddescrof` /
/// `get_interiorfield_descr` / `get_field_descr` /
/// `symbolic.get_field_token` then read that element's real offsets.
/// A concrete TypeDecl field (`RDict` / `OrderedDict` → `GcEntries` →
/// `[Entry;0]`) supplies the rows after substituting that ADT's type
/// arguments into its TypeDecl fields (`substitute_type_vars`). A
/// signature or local that names `type T = RDict<K, V, S>` peels that
/// alias (`TypeDeclKind::Alias` in `consider_type_decl_fields`) to the
/// `RDict` head; that head's first two type arguments are the entry
/// flavour (`get_ll_dict`). Offsets come from
/// [`repr_c_struct_field_offset`] (resolved layout, else
/// declaration order with [`instantiated_field_size_align`]). Qualified
/// spellings only; the unsuffixed template keeps its TypeVar rows.
/// Every TypeDecl spelling `rordereddict_entries::Entry` (a crate may
/// hold a published copy) names the same entry, so the scan matches all
/// of their ids; the result does not depend on TypeDecl order.
fn register_ordereddict_entry_rows(
    llbc: &Llbc,
    known_struct_names: &mut std::collections::HashSet<String>,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    tombstoned: &std::collections::HashSet<String>,
) {
    let mut entry: Option<(u64, String)> = None;
    let mut entry_is_copy = true;
    let mut entry_ids = std::collections::BTreeSet::new();
    let mut gc_entries_ids = std::collections::BTreeSet::new();
    let mut rdict_ids = std::collections::BTreeSet::new();
    for td in llbc.iter_type_decls() {
        let path = td.item_meta.name_path();
        if path.ends_with("rordereddict_entries::GcEntries") {
            gc_entries_ids.insert(td.def_id);
        }
        if path.ends_with("rordereddict::RDict") {
            rdict_ids.insert(td.def_id);
        }
        if path.ends_with("rordereddict_entries::Entry")
            && matches!(td.kind, TypeDeclKind::Struct(_))
        {
            entry_ids.insert(td.def_id);
            let better = match &entry {
                None => true,
                Some((id, _)) => {
                    (!td.published_struct_copy && entry_is_copy)
                        || (td.published_struct_copy == entry_is_copy && td.def_id < *id)
                }
            };
            if better {
                entry = Some((td.def_id, path));
                entry_is_copy = td.published_struct_copy;
            }
        }
    }
    let Some((entry_id, entry_path)) = entry else {
        return;
    };
    let mut scan = EntryInstantiationScan {
        llbc,
        entry_ids,
        gc_entries_ids,
        rdict_ids,
        seen_dedup: std::collections::HashSet::new(),
        seen_suffix: std::collections::HashSet::new(),
        tombstoned,
        seen_inst: std::collections::HashSet::new(),
        found: Vec::new(),
    };
    for fd in llbc.iter_local_fns() {
        for ty in fd
            .signature
            .inputs
            .iter()
            .chain(std::iter::once(&fd.signature.output))
        {
            scan.consider(tyref_node(ty, llbc));
        }
        if let Some(locals) = fd.unstructured_locals() {
            for local in &locals.locals {
                scan.consider(tyref_node(&local.ty, llbc));
            }
        }
    }
    for td in llbc.iter_type_decls() {
        if type_decl_is_builtin_adt(td) || type_decl_mentions_typevar(td, llbc) {
            continue;
        }
        scan.consider_type_decl_fields(td, &[]);
    }
    let Some(td) = llbc.type_by_id(entry_id) else {
        return;
    };
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return;
    };
    let canonical_path = strip_crate_prefix(&entry_path);
    let template_sid = majit_ir::descr::StructId::from_canonical(&canonical_path);
    scan.found.sort_by(|a, b| a.args.cmp(&b.args));
    for inst in scan.found {
        let args = inst.args;
        let subst = inst.subst;
        let mut rows = Vec::with_capacity(fields.len());
        let mut valid = false;
        let mut value = false;
        let mut hash = false;
        let mut concrete = true;
        for (index, field) in fields.iter().enumerate() {
            let fname = field_decl_name(index, field);
            let concrete_ty = entry_substituted_field_type(
                &field.ty,
                &args,
                &subst,
                llbc,
                gc_struct_ids,
                tombstoned,
            );
            if concrete_ty.contains("??") {
                concrete = false;
                break;
            }
            match fname.as_str() {
                "f_valid" => valid = true,
                "value" => value = true,
                "f_hash" => hash = true,
                _ => {}
            }
            rows.push(field_row_from_decl(index, field, concrete_ty, llbc));
        }
        if !concrete || !valid || !value || !hash {
            continue;
        }
        let args_joined = args.join(",");
        let suffix = format!("<{args_joined}>");
        let qualified = format!("{entry_path}{suffix}");
        let canonical_qualified = format!("{canonical_path}{suffix}");
        let sid = template_sid.instantiate(&suffix);
        struct_fields
            .fields
            .entry(qualified.clone())
            .or_insert(rows.clone());
        known_struct_names.insert(qualified.clone());
        record_struct_id(
            struct_ids,
            &mut struct_fields.class_identity,
            qualified,
            sid,
            &canonical_qualified,
            crate::front::semantic::LayoutKind::Record,
        );
        if canonical_path != entry_path {
            struct_fields
                .fields
                .entry(canonical_qualified.clone())
                .or_insert(rows);
            known_struct_names.insert(canonical_qualified.clone());
            record_struct_id(
                struct_ids,
                &mut struct_fields.class_identity,
                canonical_qualified.clone(),
                sid,
                &canonical_qualified,
                crate::front::semantic::LayoutKind::Record,
            );
        }
        if subst.is_empty() {
            continue;
        }
        let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
        for (index, field) in fields.iter().enumerate() {
            let fname = field_decl_name(index, field);
            if let Some(off) = repr_c_struct_field_offset(llbc, td, &subst, index) {
                if let Some((size, _)) =
                    instantiated_field_size_align(llbc, &tyref_json(&field.ty), &subst, &[], 0)
                {
                    field_offsets.set_type_size(&fname, size);
                }
                field_offsets.insert(fname, off);
            }
        }
        if field_offsets.is_empty() {
            continue;
        }
        let mut size_off = 0u64;
        let mut max_align = 1u64;
        let mut size_ok = true;
        for field in fields {
            match instantiated_field_size_align(llbc, &tyref_json(&field.ty), &subst, &[], 0) {
                Some((fs, fa)) => {
                    let fa = fa.max(1);
                    match align_up_bytes(size_off, fa).and_then(|o| o.checked_add(fs)) {
                        Some(next) => size_off = next,
                        None => {
                            size_ok = false;
                            break;
                        }
                    }
                    max_align = max_align.max(fa);
                }
                None => {
                    size_ok = false;
                    break;
                }
            }
        }
        let size = if size_ok {
            align_up_bytes(size_off, max_align)
        } else {
            None
        };
        exact_layouts
            .entry(sid)
            .or_insert(crate::front::semantic::ExactLayout {
                size,
                align: size_ok.then_some(max_align),
                field_offsets,
                host: None,
            });
    }
}

struct GenericStructInst {
    def_id: u64,
    suffix: String,
    args: Vec<String>,
    subst: Vec<serde_json::Value>,
    trait_refs: Vec<serde_json::Value>,
}

fn foreign_generic_adt_node<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<(u64, &'l serde_json::Map<String, serde_json::Value>)> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))?;
    let adt = node.get("Adt").and_then(|v| v.as_object())?;
    let def_id = type_decl_ref_adt_id(adt)?;
    Some((def_id, adt))
}

/// Record one distinct struct ADT node. The artefact repeats the same
/// node at every field, signature and local that names it, and the
/// cached list lives as long as the `Llbc`, so equal nodes are kept once.
/// Only a `Struct` declaration can yield an instantiation suffix
/// (`foreign_body_generic_struct_own_instantiation_suffix`).
fn push_foreign_generic_adt_node(
    ty: &TyRef,
    llbc: &Llbc,
    found: &mut std::collections::BTreeMap<
        (u64, String),
        serde_json::Map<String, serde_json::Value>,
    >,
    visited_dedup: &mut Vec<bool>,
) {
    if let Some(id) = match ty {
        TyRef::Dedup { id } => Some(*id as usize),
        TyRef::Inline { value: (id, _) } => Some(*id as usize),
        TyRef::Other(_) => None,
    } {
        if id >= visited_dedup.len() {
            visited_depth_resize_bool(visited_dedup, id + 1);
        }
        if visited_dedup[id] {
            return;
        }
        visited_dedup[id] = true;
    }
    let Some((def_id, adt)) = foreign_generic_adt_node(ty, llbc) else {
        return;
    };
    if !llbc
        .type_by_id(def_id)
        .is_some_and(|td| matches!(td.kind, TypeDeclKind::Struct(_)))
    {
        return;
    }
    let key = serde_json::to_string(adt).expect("an ADT node serializes");
    found.entry((def_id, key)).or_insert_with(|| adt.clone());
}

#[inline]
fn visited_depth_resize_bool(visited: &mut Vec<bool>, len: usize) {
    visited.resize(len, false);
}

fn collect_foreign_generic_adt_nodes_compute(
    llbc: &Llbc,
) -> Vec<(u64, serde_json::Map<String, serde_json::Value>)> {
    let mut found = std::collections::BTreeMap::new();
    let mut visited_dedup: Vec<bool> = Vec::new();
    for td in llbc.iter_type_decls() {
        match &td.kind {
            TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
                for f in fields {
                    push_foreign_generic_adt_node(&f.ty, llbc, &mut found, &mut visited_dedup);
                }
            }
            TypeDeclKind::Enum(variants) => {
                for v in variants {
                    for f in &v.fields {
                        push_foreign_generic_adt_node(&f.ty, llbc, &mut found, &mut visited_dedup);
                    }
                }
            }
            _ => {}
        }
    }
    let mut queue: Vec<(u64, Vec<Value>, Vec<Value>, Vec<Value>)> = Vec::new();
    let mut seen: std::collections::HashSet<(u64, String)> = std::collections::HashSet::new();
    for fd in llbc.iter_fun_decls() {
        for ty in fd
            .signature
            .inputs
            .iter()
            .chain(std::iter::once(&fd.signature.output))
        {
            push_foreign_generic_adt_node(ty, llbc, &mut found, &mut visited_dedup);
        }
        if let Some(u) = fd.unstructured_locals_and_terms() {
            for local in &u.locals.locals {
                push_foreign_generic_adt_node(&local.ty, llbc, &mut found, &mut visited_dedup);
            }
            if !u.body.is_empty() {
                let forward_blocks = forward_reachable_mask_terms(llbc, &u.body);
                intern_enqueue_generic_calls_terms(
                    llbc,
                    &u.body,
                    &forward_blocks,
                    &mut queue,
                    &mut seen,
                );
            }
        } else if let Some(locals) = fd.unstructured_locals() {
            for local in &locals.locals {
                push_foreign_generic_adt_node(&local.ty, llbc, &mut found, &mut visited_dedup);
            }
        }
    }
    while let Some((id, types, const_generics, trait_refs)) = queue.pop() {
        let Some(callee) = llbc.fn_by_id(id) else {
            continue;
        };
        let sig = crate::front::clause_spec::substituted_signature(
            &callee.signature,
            llbc,
            &types,
            &const_generics,
        );
        for ty in sig.inputs.iter().chain(std::iter::once(&sig.output)) {
            push_foreign_generic_adt_node(ty, llbc, &mut found, &mut visited_dedup);
        }
        if let Some((u, forward_blocks)) = crate::front::clause_spec::substituted_locals_and_terms(
            callee,
            llbc,
            &trait_refs,
            &types,
            &const_generics,
        ) {
            for local in &u.locals.locals {
                push_foreign_generic_adt_node(&local.ty, llbc, &mut found, &mut visited_dedup);
            }
            if !u.body.is_empty() {
                intern_enqueue_generic_calls_terms(
                    llbc,
                    &u.body,
                    &forward_blocks,
                    &mut queue,
                    &mut seen,
                );
            }
        }
    }
    found
        .into_iter()
        .map(|((def_id, _), adt)| (def_id, adt))
        .collect()
}

fn artefact_foreign_generic_adt_nodes(
    llbc: &Llbc,
) -> &Vec<(u64, serde_json::Map<String, serde_json::Value>)> {
    llbc_derived(llbc)
        .foreign_generic_adt_nodes
        .get_or_init(|| collect_foreign_generic_adt_nodes_compute(llbc))
}

/// Spell one cached ADT node with [`generic_struct_own_instantiation_suffix`]:
/// harvested-foreign first (`foreign_body_generic_struct_own_instantiation_suffix`),
/// then a local concrete struct. Tombstones stay on this spelling pass so the
/// artefact node list can be reused (`bookkeeper.py` `getuniqueclassdef`).
fn consider_generic_struct_adt(
    adt: &(u64, serde_json::Map<String, serde_json::Value>),
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    found: &mut std::collections::BTreeMap<
        (u64, String, Vec<String>),
        (Vec<serde_json::Value>, Vec<serde_json::Value>),
    >,
) {
    let (def_id, adt) = adt;
    let Some(td) = llbc.type_by_id(*def_id) else {
        return;
    };
    let name = td.item_meta.name_path_str();
    let Some(suffix) = generic_struct_own_instantiation_suffix(name, adt, llbc, tombstoned) else {
        return;
    };
    let args = render_adt_type_args(adt, llbc, 0, tombstoned);
    if args
        .iter()
        .any(|a| a.starts_with("TypeVar") || a.starts_with("??"))
    {
        return;
    }
    let subst = adt_map_type_args(adt, llbc);
    found
        .entry((*def_id, suffix, args))
        .or_insert((subst, adt_map_trait_refs(adt, llbc)));
}

/// Concrete, non-container, non-closure `Struct` instantiations from
/// TypeDecl fields, signatures, locals, and substituted generic-callee
/// copies (`specialize.py` `FunctionDesc.cachedgraph`). Local and
/// harvested-foreign ownership both contribute; the split policy is
/// applied later (`bookkeeper.py` `getuniqueclassdef`).
pub(in crate::front::mir) fn collect_generic_struct_instantiations(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<GenericStructInst> {
    let mut found = std::collections::BTreeMap::new();
    for adt in artefact_foreign_generic_adt_nodes(llbc) {
        consider_generic_struct_adt(adt, llbc, tombstoned, &mut found);
    }
    found
        .into_iter()
        .map(
            |((def_id, suffix, args), (subst, trait_refs))| GenericStructInst {
                def_id,
                suffix,
                args,
                subst,
                trait_refs,
            },
        )
        .collect()
}

/// Charon / `repr(C)` layout of one foreign generic instantiation
/// (`register_alias_instantiation_layouts` `layout_for_target`;
/// `register_ordereddict_entry_rows` `repr_c_struct_field_offset`).
/// `lltype.py` `Struct` / `descr.py` `get_field_descr` read that STRUCT.
///
/// A target layout entry (`has_layout_entry_for`) publishes Charon's
/// `TypeLayout` through [`exact_layout_from_charon`] (`symbolic.py`
/// `get_field_token` / `get_size`; slice fields store the length word
/// beside the pointer). `layout_for_target`'s sole foreign-triple
/// fallback is not that entry. Without one, declaration-order packing
/// is only `repr(C)` (`decl_repr_c_field_offsets`); size and align come
/// from that same walk (`llmemory.sizeof`): align is max(field aligns,
/// [`decl_repr_align_bytes`]), size is the end rounded up to align.
/// rustc may reorder `repr(Rust)` fields, so that walk is not a Rust size.
pub(in crate::front::mir) fn foreign_instantiation_exact_layout(
    llbc: &Llbc,
    td: &TypeDecl,
    subst: &[serde_json::Value],
    trait_refs: &[serde_json::Value],
) -> Option<crate::front::semantic::ExactLayout> {
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    if subst.is_empty() {
        return None;
    }
    let target = layout_target();
    if let Some(layout) = harvest_layout_for_target(td, llbc, &target) {
        return Some(exact_layout_from_charon(fields, &layout, llbc, subst));
    }
    if !decl_repr_c_field_offsets(td, &target) {
        return None;
    }
    declaration_order_instantiation_layout(llbc, td, fields, subst, trait_refs)
}

/// Bound type variables on `ty` become `subst` (`clause_spec::subst_tyref` /
/// `description.py` `FunctionDesc.specialize`). Empty `subst`, and a field
/// that mentions no type variable, keep the declared TyRef.
fn subst_field_tyref_if_typevar(ty: &TyRef, subst: &[serde_json::Value], llbc: &Llbc) -> TyRef {
    if !subst.is_empty() && tyref_mentions_typevar(ty, llbc) {
        crate::front::clause_spec::subst_tyref(ty, llbc, subst, &[])
    } else {
        ty.clone()
    }
}

/// Qualified unique-non-ZST inner spelling of a `#[repr(transparent)]`
/// field (`transparent_nonzst_field`). Peel aliases, then the same
/// layout string [`tyref_to_field_layout_string_with`] plus
/// [`field_row_struct_identity`] the non-generic harvest records.
/// `field_row_lltype` peels to this before the nested inline Struct arm
/// (`rordereddict.py` `get_ll_dict`; `lltype.py` `_interior_ptr._expose`).
fn transparent_inner_field_layout_spelling(
    field_ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let node = tyref_node(field_ty, llbc)?;
    // A generic alias field is the denoted type (`Bookkeeper.getdesc`).
    // An arity mismatch keeps the use-site node rather than an open body.
    let peeled = type_node_peel_aliases_subst(node, llbc)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_else(|| node.clone());
    let peeled_ty = TyRef::Other(peeled.into());
    let layout = tyref_to_field_layout_string_with(
        &peeled_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        ambiguous_leaves,
        struct_fields,
    );
    let inner = field_row_struct_identity(&peeled_ty, llbc, &layout).unwrap_or(layout);
    (!inner.is_empty()).then_some(inner)
}

/// `repr(C)` declaration-order offsets of one substituted instantiation.
/// Each field's recorded width is the substituted type's size
/// (`symbolic.py` `get_field_token` / `get_size`). Enclosing size/align
/// are this walk, not [`TypeDecl::size_align_for_target`].
///
/// Storage width is the field's own type: a fat pointer
/// ([`tyref_is_fat_pointer_storage`]) is two words and publishes
/// pointer+length offsets (`descr.py` `get_field_descr`); `&&[T]` is one
/// pointer word (`symbolic.py` `get_size`) and one offset. Use-site
/// `trait_refs` are substituted into clause-bound projections before
/// those shape checks (`rclass.py` `InstanceRepr._setup_repr`).
fn declaration_order_instantiation_layout(
    llbc: &Llbc,
    td: &TypeDecl,
    fields: &[FieldDecl],
    subst: &[serde_json::Value],
    trait_refs: &[serde_json::Value],
) -> Option<crate::front::semantic::ExactLayout> {
    let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
    let mut offset = 0u64;
    let mut max_align = 1u64;
    let target = layout_target();
    for (index, field) in fields.iter().enumerate() {
        let fname = field_decl_name(index, field);
        let ty = if trait_refs.is_empty() {
            field.ty.clone()
        } else {
            crate::front::clause_spec::subst_tyref_clauses(&field.ty, llbc, trait_refs)
        };
        let field_ty = subst_field_tyref_if_typevar(&ty, subst, llbc);
        let fat = tyref_is_fat_pointer_storage(&field_ty, llbc);
        let (fs, fa) = if fat {
            let word = crate::layout::target_word_size() as u64;
            (2 * word, word)
        } else {
            instantiated_field_size_align(llbc, &tyref_json(&field.ty), subst, trait_refs, 0)?
        };
        let fa = fa.max(1);
        max_align = max_align.max(fa);
        let off = align_up_bytes(offset, fa)?;
        if fat {
            record_exact_field_offset(&mut field_offsets, fname, &field_ty, off, llbc, Some(fs));
        } else {
            if fs > 0 {
                field_offsets.set_type_size(&fname, fs);
            }
            field_offsets.insert(fname, off);
        }
        offset = off.checked_add(fs)?;
    }
    if field_offsets.is_empty() {
        return None;
    }
    if let Some(n) = decl_repr_align_bytes(td, &target) {
        max_align = max_align.max(n);
    }
    let size = align_up_bytes(offset, max_align)?;
    Some(crate::front::semantic::ExactLayout {
        size: Some(size),
        align: Some(max_align),
        field_offsets,
        host: None,
    })
}

/// An existing field list is an unresolved TypeVar template when any
/// row still has a `??` spelling. `rclass.py`
/// `InstanceRepr._setup_repr` builds one field list per class from
/// resolved attribute reprs; an unresolved list is not that field
/// list (`heaptracker.py` `all_fielddescrs`).
pub(crate) fn field_rows_are_unresolved_template(
    rows: &[crate::front::semantic::FieldRow],
) -> bool {
    rows.iter().any(|row| row.ty.contains("??"))
}

fn generic_struct_def_is_harvested_foreign(llbc: &Llbc, def_id: u64) -> bool {
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    let path = td.item_meta.name_path_str();
    let crate_root = path.split("::").next().unwrap_or(path);
    llbc_harvested_foreign_body_crate_root(llbc, crate_root)
}

/// Memoize [`split_local_generic_struct_ids`] for the current local-crate
/// roots. Harvested-foreign classification follows
/// `llbc_harvested_foreign_body_crate_root`, so a later
/// `register_local_crate_roots` must not reuse a set computed under a
/// different root list (`bookkeeper.py` `getuniqueclassdef`).
pub(in crate::front::mir) fn cached_split_local_generic_struct_ids(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> std::sync::Arc<Vec<u64>> {
    let roots = crate::local_crates::local_crate_roots();
    let cache = &llbc_derived(llbc).split_local_generic_structs;
    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_roots, ids)) = guard.as_ref() {
            if cached_roots == &roots {
                return std::sync::Arc::clone(ids);
            }
        }
    }
    let ids = std::sync::Arc::new(split_local_generic_struct_ids(llbc, tombstoned));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((cached_roots, cached_ids)) = guard.as_ref() {
        if cached_roots == &roots {
            return std::sync::Arc::clone(cached_ids);
        }
    }
    *guard = Some((roots, std::sync::Arc::clone(&ids)));
    ids
}

/// Local generic structs with two or more distinct concrete suffixes.
/// A single observed suffix keeps the unsuffixed template
/// (`bookkeeper.py` `getuniqueclassdef`). Harvested-foreign structs are
/// omitted: they always split.
pub(in crate::front::mir) fn split_local_generic_struct_ids(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<u64> {
    let insts = collect_generic_struct_instantiations(llbc, tombstoned);
    let mut groups: Vec<(u64, Vec<String>)> = Vec::new();
    for inst in insts {
        if generic_struct_def_is_harvested_foreign(llbc, inst.def_id) {
            continue;
        }
        match groups.iter_mut().find(|(id, _)| *id == inst.def_id) {
            Some((_, suffixes)) => {
                if !suffixes.iter().any(|s| s == &inst.suffix) {
                    suffixes.push(inst.suffix);
                }
            }
            None => groups.push((inst.def_id, vec![inst.suffix])),
        }
    }
    groups
        .into_iter()
        .filter(|(_, suffixes)| suffixes.len() >= 2)
        .map(|(id, _)| id)
        .collect()
}

/// Per-instantiation STRUCT rows for a harvested-foreign generic struct
/// (`engine::Request<Utf8Drive>`) and for a local generic that splits
/// (`bookkeeper.py` `getuniqueclassdef`). Derive published the TypeVar
/// template; `adt_node_class_root_identity` paints a suffixed ClassDef.
/// `program_struct_layouts` keys by `struct_fields.fields`, so the
/// instance sid must have its own rows (`rclass.py`
/// `InstanceRepr._setup_repr`). Walk generic-callee substitutions
/// (`collect_ref_enum_instantiations` / `intern_enqueue_generic_calls`):
/// `Request<Utf8Drive>` is not on TypeDecl fields, signatures, or
/// template locals. A local declaration with one concrete suffix keeps
/// the unsuffixed template.
///
/// Reuse the interned sid when a key already maps to one
/// (`bookkeeper.py` `getuniqueclassdef`). Never replace a published
/// exact layout (`exact_layouts.entry(sid).or_insert`; `symbolic.py`
/// `get_field_token` / `get_size`). A unique Instantiated fill
/// (`bytecode::CodeObject<ConstantData>`) keeps that layout and still
/// publishes its rows and known-STRUCT name so `heaptracker.py`
/// `all_fielddescrs` can flatten a known-STRUCT field.
///
/// When the key already has rows, keep them unless they contain an
/// unresolved `??` template spelling. Resolved incoming `rows` (the
/// caller skips a list that still contains `??`) replace that template
/// list regardless of row count or field names: a template field may
/// resolve to a pair slice and emit `{field}` plus `{field}.len`
/// (`rclass.py` `InstanceRepr._setup_repr` builds one field list per
/// class from resolved attribute reprs). The first resolved list
/// stays. Known-STRUCT membership follows the stored rows.
pub(in crate::front::mir) fn register_foreign_generic_struct_instantiation_rows(
    llbc: &Llbc,
    known_struct_names: &mut std::collections::HashSet<String>,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) {
    let insts = collect_generic_struct_instantiations(llbc, tombstoned);
    let split_local = cached_split_local_generic_struct_ids(llbc, tombstoned);
    let gc_seeds: Vec<_> = gc_struct_ids.iter().copied().collect();
    let ambiguous_leaves = ambiguous_adt_leaves(llbc);
    for inst in insts {
        let Some(td) = llbc.type_by_id(inst.def_id) else {
            continue;
        };
        if td.published_struct_copy {
            continue;
        }
        let TypeDeclKind::Struct(fields) = &td.kind else {
            continue;
        };
        let foreign = generic_struct_def_is_harvested_foreign(llbc, inst.def_id);
        if !foreign && !split_local.iter().any(|id| *id == inst.def_id) {
            continue;
        }
        let path = td.item_meta.name_path();
        let identity = class_identity_spelling(&path, tombstoned);
        let keys = [
            majit_ir::descr::with_instantiation_suffix(&path, &inst.suffix),
            majit_ir::descr::with_instantiation_suffix(&identity, &inst.suffix),
        ];
        let existing_sid = keys.iter().find_map(|key| {
            key.contains("::")
                .then(|| struct_ids.get(key).copied().flatten())
                .flatten()
        });
        let mut rows = alias_instance_field_rows(
            fields,
            &inst.args,
            &inst.subst,
            &inst.trait_refs,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            tombstoned,
        );
        if !inst.args.is_empty() {
            let args: Vec<&str> = inst.args.iter().map(String::as_str).collect();
            for row in &mut rows {
                if row.ty.contains("??TypeVar") {
                    row.ty = substitute_typevar_markers(&row.ty, &args);
                }
            }
        }
        if rows.is_empty() || field_rows_are_unresolved_template(&rows) {
            continue;
        }
        let canonical = strip_crate_prefix(&path);
        let template_sid = majit_ir::descr::StructId::from_canonical(&canonical);
        // Reuse the existing StructId when `derive_program_metadata` already
        // interned this unique instantiation onto `template_sid`
        // (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`: one class object,
        // one StructId). Minting a second sid would collapse `struct_ids` and
        // `class_identity` to `None`.
        let sid = existing_sid.unwrap_or_else(|| template_sid.instantiate(&inst.suffix));
        if let Some(exact) =
            foreign_instantiation_exact_layout(llbc, td, &inst.subst, &inst.trait_refs)
        {
            exact_layouts.entry(sid).or_insert(exact);
        }
        let layout_kind = type_decl_layout_kind(td, llbc, &gc_seeds);
        // Instantiated STRUCT identity (`lltype.py` `Struct`).
        // `descr.py` `get_type_flag` FLAG_STRUCT / `get_field_descr`;
        // `heaptracker.py` `all_fielddescrs` inlines a known-STRUCT field.
        // A `repr(transparent)` wrapper is its unique non-ZST field
        // (`transparent_nonzst_field`), not a by-value ClassDef STRUCT.
        // Same membership as a non-generic transparent struct of the
        // concrete inner: peel via `note_transparent_inner`, stay off
        // `known_struct_names` so `Cell<usize>` / `Padding<[u8;112]>`
        // do not flatten (`x.value.value`, `x.__pos_0`).
        let known_struct = !td.is_repr_transparent();
        let is_exception_carrier = !llbc.exception_carrier().is_empty()
            && td.item_meta.name_path_str() == llbc.exception_carrier();
        let owner_ty = type_decl_adt_tyref(td.def_id);
        let handle_payload = transparent_handle_field_spelling(
            &owner_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        );
        let transparent_inner = if llbc.target_fun_decls().is_none()
            && td.is_repr_transparent()
            && !is_exception_carrier
            && handle_payload.is_none()
            && let Some((index, _)) = transparent_nonzst_field(td, llbc)
            && let Some(field) = fields.get(index)
        {
            let inner_ty = subst_field_tyref_if_typevar(&field.ty, &inst.subst, llbc);
            if tyref_mentions_typevar(&inner_ty, llbc) {
                None
            } else {
                transparent_inner_field_layout_spelling(
                    &inner_ty,
                    llbc,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    &ambiguous_leaves,
                    Some(&*struct_fields),
                )
            }
        } else {
            None
        };
        // Full crate path (fielddescrof owner) and the class-root
        // spelling (`adt_node_class_root_identity` /
        // `class_identity_spelling`). Not the bare leaf: `Request`
        // collides with `core::error::Request`.
        for key in keys {
            if !key.contains("::") {
                continue;
            }
            if struct_fields
                .fields
                .get(&key)
                .is_none_or(|existing| field_rows_are_unresolved_template(existing))
            {
                struct_fields.fields.insert(key.clone(), rows.clone());
            }
            if let Some(inner) = transparent_inner.as_ref() {
                struct_fields.note_transparent_inner(key.clone(), inner.clone());
            }
            if known_struct
                && struct_fields
                    .fields
                    .get(&key)
                    .is_some_and(|stored| !field_rows_are_unresolved_template(stored))
            {
                known_struct_names.insert(key.clone());
            }
            record_struct_id(
                struct_ids,
                &mut struct_fields.class_identity,
                key,
                sid,
                &format!("{}{}", canonical, inst.suffix),
                layout_kind,
            );
        }
    }
}

pub fn build_semantic_program_from_llbc(
    llbc: &Llbc,
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    build_semantic_program_from_llbc_with_static_addrs(llbc, crate::HostStaticAddrs::default())
}

pub fn build_semantic_program_from_llbc_with_static_addrs(
    llbc: &Llbc,
    static_addrs: crate::HostStaticAddrs<'_>,
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    // The linking pass belongs to a whole translation input, so the
    // multi-artefact entry point runs it once over all of them and the
    // per-artefact builder below does not repeat it. A caller handing over a
    // single artefact has named its whole input here, so link it here.
    link_transparent_scalar_types(std::slice::from_ref(llbc));
    let jitdriver_receiver_roots =
        crate::codewriter::jtransform::default_jitdriver_receiver_roots();
    build_semantic_program_from_llbc_with_static_addrs_filtered(
        llbc,
        &[],
        static_addrs,
        &jitdriver_receiver_roots,
        None,
        None,
        no_tombstoned_leaves(),
        crate::codewriter::call::StructLayoutTable::default(),
        &[],
    )
}

/// Sorted unique MIR-local indices for one block.
///
/// Same reasoning as [`PackedLocalRow`]: a dense `BitSet` row is sized by
/// the body's local count (or by the highest inserted index), and one row
/// per block makes the table `blocks * locals`. A live-in handful is a
/// handful of `u32`s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::front::mir) struct LocalSet {
    ids: Vec<u32>,
}

impl LocalSet {
    fn new() -> Self {
        Self { ids: Vec::new() }
    }

    fn contains(&self, local: usize) -> bool {
        let Ok(id) = u32::try_from(local) else {
            return false;
        };
        self.ids.binary_search(&id).is_ok()
    }

    fn count(&self) -> usize {
        self.ids.len()
    }

    fn insert(&mut self, local: usize) {
        let Ok(id) = u32::try_from(local) else {
            return;
        };
        if let Err(i) = self.ids.binary_search(&id) {
            self.ids.insert(i, id);
        }
    }

    fn remove(&mut self, local: usize) {
        let Ok(id) = u32::try_from(local) else {
            return;
        };
        if let Ok(i) = self.ids.binary_search(&id) {
            self.ids.remove(i);
        }
    }

    fn clear(&mut self) {
        self.ids.clear();
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.ids.iter().map(|&id| id as usize)
    }

    fn extend<I: IntoIterator<Item = usize>>(&mut self, iter: I) {
        for local in iter {
            self.insert(local);
        }
    }

    fn union_with(&mut self, other: &Self) {
        if other.ids.is_empty() {
            return;
        }
        if self.ids.is_empty() {
            self.ids = other.ids.clone();
            return;
        }
        let mut merged = Vec::with_capacity(self.ids.len() + other.ids.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ids.len() && j < other.ids.len() {
            match self.ids[i].cmp(&other.ids[j]) {
                std::cmp::Ordering::Less => {
                    merged.push(self.ids[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    merged.push(other.ids[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    merged.push(self.ids[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        merged.extend_from_slice(&self.ids[i..]);
        merged.extend_from_slice(&other.ids[j..]);
        self.ids = merged;
    }

    fn intersect_with(&mut self, other: &Self) {
        if self.ids.is_empty() {
            return;
        }
        if other.ids.is_empty() {
            self.ids.clear();
            return;
        }
        let mut kept = Vec::with_capacity(self.ids.len().min(other.ids.len()));
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ids.len() && j < other.ids.len() {
            match self.ids[i].cmp(&other.ids[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    kept.push(self.ids[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        self.ids = kept;
    }

    fn difference_with(&mut self, other: &Self) {
        if other.ids.is_empty() || self.ids.is_empty() {
            return;
        }
        let mut kept = Vec::with_capacity(self.ids.len());
        let mut j = 0usize;
        for &id in &self.ids {
            while j < other.ids.len() && other.ids[j] < id {
                j += 1;
            }
            if j < other.ids.len() && other.ids[j] == id {
                j += 1;
                continue;
            }
            kept.push(id);
        }
        self.ids = kept;
    }
}

pub(in crate::front::mir) fn empty_block_local_sets(n_blocks: usize) -> Vec<LocalSet> {
    vec![LocalSet::new(); n_blocks]
}

/// `{struct_name → [(field, rank)]}` from `_immutable_fields_<Struct>`
/// marker consts (`harvest_immutable_fields_from_llbcs`).
pub(crate) type ImmutableFieldsTable =
    std::collections::HashMap<String, Vec<(String, crate::model::ImmutableRank)>>;

/// One artefact's lowering state: the declaration tables every body of the
/// artefact lowers against, the hint sets harvested from it, its root-stack
/// analysis, its clause-specialization queue and the declarations that did
/// not lower. A [`CrateLowering`] borrows it together with the artefact.
pub(crate) struct CrateLoweringState {
    known_trait_names: std::collections::HashSet<String>,
    struct_field_attrs: std::collections::HashMap<String, Vec<(String, ValueType)>>,
    /// Copied by [`Self::finish`]; a body lowered after that still reads
    /// it, including Opaque scalar-word projections that resolve a
    /// declared name from the defining crate's harvest.
    struct_fields: crate::front::semantic::StructFieldRegistry,
    /// Live assembler layout table for this translation. Same `Rc` every
    /// crate of the translation receives (`rclass.py` `getinstancerepr`).
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    /// Taken by [`Self::finish`]; no body lowering reads them.
    exports: std::cell::RefCell<CrateExports>,
    tombstoned_leaves: std::collections::HashSet<String>,
    /// Gc structs and enums visible to every body of this artefact.
    gc_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    /// Declaration-ordered inlined variant-payload records. Exact-key lookup
    /// is sufficient (`tyref_by_value_struct_decl`); not a semantic side table.
    inline_variant_fields: Vec<lltype::InlineVariantField>,
    /// Harvested `_alloc_flavor_ = raw` structs. `get_type_flag` banks a
    /// pointer to one as an unsigned int word (`descr.py get_type_flag`).
    raw_alloc_flavor_structs: std::collections::HashSet<String>,
    /// `tyref_to_value_type_with` results for this crate's sets, indexed by hash-cons type id.
    value_type_by_id: std::cell::RefCell<Vec<Option<crate::model::ValueType>>>,
    /// [`string_return_class_of`] results of this crate lowering, indexed by `def_id`.
    string_return_classes: lltype::StringReturnClasses,
    /// Memoized `call_names_defining_crate_body` results indexed by `FunDecl::def_id`
    /// (`0` = unknown, `1` = false, `2` = true).
    defining_crate_body_by_fun_id: std::cell::RefCell<Vec<u8>>,
    /// This artefact's own `_exception_class_<Enum>` markers, cloned from
    /// the seeded program-wide set. Bodies do not read them. `finish`
    /// copies the vec; earlier crates stay out so
    /// `absorb_semantic_program` is the only merge (a repeated intern key
    /// panics there: the class was declared twice). The clones share the
    /// harvest's class objects. Paint and registration read the
    /// program-wide set on the artefact (`llbc_exception_class_hints`),
    /// seeded in dependency order.
    exception_class_hints: Vec<crate::front::llbc_hints::ExceptionClassHint>,
    /// `_immutable_fields_<Struct>` harvested once for this artefact
    /// (`harvest_immutable_fields_from_llbcs`). Overlay dests and the
    /// raw-storage classifier look the struct up by the same keys the
    /// GC-schema path uses (leaf and crate-stripped path).
    immutable_fields: ImmutableFieldsTable,
    dont_look_inside: std::collections::HashSet<String>,
    /// Harvested `specialize:memo` FunDecl keys (`llbc_hints`). Computed
    /// once with `dont_look_inside` from the same harvest / unioned bag.
    specialize_memo: std::collections::HashSet<String>,
    /// Harvested `#[majit_macros::always_inline]` marker set, keyed the
    /// same way `dont_look_inside` is. `inline.py always_inline(graph)`
    /// reads `graph.func._always_inline_`; erase splices those helpers
    /// before `analyze` so it sees the post-`auto_inline_graphs` shape
    /// `ShadowStackFrameworkGCTransformer.push_roots` / `pop_roots` run on.
    always_inline: std::collections::HashSet<String>,
    /// Harvested `oopspec:jit.*` paths from `func_hints` (the
    /// whole-program union when the provider filled that map). Residual
    /// `&Scalar` spills skip those callees: jtransform rewrites them to
    /// a box query (`jit.isconstant`) instead of the rustc pointer ABI.
    /// `ordereddict.lookup` still residual-executes the rustc trampoline.
    oopspec_fns: std::collections::HashSet<String>,
    elidable_residual: std::collections::HashSet<String>,
    not_rpython: std::collections::HashSet<String>,
    /// The `func._jit_*_` / `_elidable_function_` attributes of every
    /// funcobj in the translation input, keyed by
    /// `llbc_hints::fun_decl_hint_keys` (`{owner}::{leaf}` for impl
    /// methods). The header stamps a function's bag onto it as it is
    /// built, so the attributes exist whether or not its body is.
    func_hints: std::collections::HashMap<String, Vec<String>>,
    /// One root-stack analysis per artefact, so a callee shared by many
    /// brackets is analysed once (`GraphAnalyzer._analyzed_calls`).
    root_stack: RootStackState,
    spec: std::cell::RefCell<crate::front::clause_spec::SpecQueue>,
    /// Artefacts of this program, so an Opaque-imported generic can
    /// enqueue `FunctionDesc.cachedgraph` on the crate that holds its
    /// body. `None` on the `lower_all` path, which drops each crate's
    /// state after lowering.
    cross_crate: Option<std::rc::Rc<dyn crate::front::clause_spec::CrossCrateLookup>>,
    skipped: LoweringSkips,
    atomic_load_decls: std::cell::RefCell<
        Vec<crate::translator::rtyper::lltypesystem::module::ll_extaccessor::DeclinedFunDecl>,
    >,
    /// Per-crate memo of [`gc_root_registration::root_registration_effect`]
    /// (`GraphAnalyzer._analyzed_calls`).
    gc_root_effects: gc_root_registration::EffectMemo,
    /// `FunctionDesc.cachedgraph` for BindingKey look-inside copies.
    binding_graphs: std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>,
}

/// The declaration tables [`CrateLoweringState::finish`] hands to the
/// program.
#[derive(Default)]
struct CrateExports {
    known_struct_names: std::collections::HashSet<String>,
    enum_variant_by_discriminant:
        std::collections::HashMap<String, std::collections::HashMap<i64, String>>,
    struct_origins: std::collections::HashMap<String, String>,
    exact_layouts:
        std::collections::HashMap<majit_ir::descr::StructId, crate::front::semantic::ExactLayout>,
    struct_ids: std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
}

/// One artefact's lowering context: the artefact, the host addresses and
/// jitdriver roots its bodies lower against, and its [`CrateLoweringState`].
///
/// `build_semantic_program_from_llbc_with_static_addrs_filtered` lowers each
/// declaration through [`CrateLowering::lower_decl`] and each queued
/// specialization through [`CrateLowering::lower_spec`].
pub(crate) struct CrateLowering<'l> {
    llbc: &'l Llbc,
    static_addrs: crate::HostStaticAddrs<'l>,
    jitdriver_receiver_roots: &'l [String],
    state: &'l CrateLoweringState,
    root_stack: RootStackAnalyzer<'l>,
}

/// One lltype `Struct` per type (`lltype.py` `Struct`): a foreign
/// Opaque/Union identity row list
/// ([`register_ambiguous_opaque_or_union_identity`]) carries no
/// `_flds`, so the defining TypeDecl's rows replace it.
fn absorb_struct_field_rows(
    dst: &mut crate::front::semantic::FieldRows,
    key: String,
    rows: Vec<crate::front::semantic::FieldRow>,
) {
    use std::ops::Deref;
    match dst.deref().get(&key) {
        None => {
            dst.entry(key).or_insert(rows);
        }
        Some(existing) => {
            if existing.is_empty() && !rows.is_empty() {
                dst.insert(key, rows);
            }
        }
    }
}

/// Union harvested intern rows from an earlier crate. `or_insert` keeps
/// the first row (`absorb_struct_fields`).
fn absorb_struct_field_registry(
    dst: &mut crate::front::semantic::StructFieldRegistry,
    other: &crate::front::semantic::StructFieldRegistry,
) {
    for (key, fields) in other.fields.iter() {
        absorb_struct_field_rows(&mut dst.fields, key.clone(), fields.clone());
    }
    for root in &other.foreign_body_roots {
        dst.note_foreign_body_crate_root(root);
    }
    for (crate_root, stripped) in &other.foreign_callables {
        dst.note_foreign_body_callable(crate_root, stripped);
    }
    dst.gc_struct_ids
        .extend(other.gc_struct_ids.iter().copied());
}

impl CrateLoweringState {
    /// Previous crates' intern rows (`prior_struct_fields`) are read into this registry first.
    /// Instantiation keys (`register_std_cell_instantiation_rows`) read
    /// those rows (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
    pub(crate) fn new(
        llbc: &Llbc,
        cross_tombstoned_leaves: &std::collections::HashSet<String>,
        func_hints: std::collections::HashMap<String, Vec<String>>,
        skipped: LoweringSkips,
        gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
        program_raw_alloc_flavor_structs: &std::collections::HashSet<String>,
        module_filter: Option<&std::collections::HashSet<String>>,
        function_filter: Option<&std::collections::HashSet<String>>,
        struct_layouts: crate::codewriter::call::StructLayoutTable,
        prior_struct_fields: &[&crate::front::semantic::StructFieldRegistry],
    ) -> Self {
        // Fill `value_type_inputs` before the stack walk. `render_adt_type_args`
        // reads that OnceLock with `get` (it cannot `get_or_init`: harvest
        // re-enters through `is_unit_type`). Class-root spelling during
        // `ensure_stack_sensitive_fns` / `derive_program_metadata` then
        // sees the declared-GC set.
        let inputs = value_type_inputs(llbc);
        shadow_stack_erase::ensure_stack_sensitive_fns(llbc);
        let immutable_fields = artefact_immutable_fields(llbc).clone();
        let mut raw_alloc_flavor_structs = inputs.raw_alloc_flavor_structs.clone();
        // Flavor is a program-wide class property; a dependency's raw classes count here too.
        raw_alloc_flavor_structs.extend(program_raw_alloc_flavor_structs.iter().cloned());
        // Read the seeded set first. An unseeded artefact's first read
        // harvests once and caches those class objects; selecting own
        // paths from that vec keeps the same arcs. A harvest here would
        // build a second object. `finish` exports only this artefact's
        // markers. `absorb_semantic_program` rejects a repeated intern
        // key. Registration and paint use the program-wide set.
        let program_exception_class_hints = llbc_exception_class_hints(llbc);
        let exception_class_hints = crate::front::llbc_hints::own_exception_class_hints(
            llbc,
            program_exception_class_hints,
        );
        llbc.register_raw_alloc_flavor_paths(raw_alloc_flavor_structs.iter().cloned());
        // ── Pass 1: walk type_decls + trait_decls ─────────────────────
        let (
            mut known_struct_names,
            known_trait_names,
            mut struct_fields,
            mut enum_variant_by_discriminant,
            mut struct_origins,
            mut struct_field_attrs,
            mut exact_layouts,
            mut struct_ids,
        ) = derive_program_metadata(
            llbc,
            gc_struct_ids,
            &immutable_fields,
            &raw_alloc_flavor_structs,
            program_exception_class_hints,
        );
        let gc_seeds: Vec<_> = gc_struct_ids.iter().copied().collect();
        promote_cross_crate_stripped_keys(
            llbc,
            cross_tombstoned_leaves,
            &mut known_struct_names,
            &mut struct_fields,
            &mut struct_field_attrs,
            &mut exact_layouts,
            &mut struct_ids,
            &gc_seeds,
        );
        // Only leaves this pass withdrew. A crate-root decl
        // (`charon_corpus::ClassObject`) also stores an empty origin module,
        // and that empty string is not a withdrawal.
        let mut tombstoned_leaves = harden_duplicate_leaf_metadata(
            &mut struct_fields,
            &mut struct_origins,
            &mut enum_variant_by_discriminant,
            Some(&struct_ids),
        );
        // Cross-crate duplicate leaves must be in hand before the suffix
        // scan: `adt_head_instantiation_suffix` spells tombstoned-leaf
        // type arguments with `class_identity_spelling`, and a suffix
        // collected without those tombstones would intern `Layout` for
        // both `alloc::layout::Layout` and `typeobject::Layout`.
        tombstoned_leaves.extend(cross_tombstoned_leaves.iter().cloned());
        // Previous crates' intern rows belong in this registry before
        // any reader (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
        // An Opaque `RefCell<T>` here plus a T whose layout came from an
        // earlier crate publishes no instantiated key unless those rows
        // are already here.
        for prior in prior_struct_fields {
            absorb_struct_field_registry(&mut struct_fields, prior);
        }
        // Cell instantiation keys use this same set
        // (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`). Harvest ran
        // with an empty set, so a duplicated payload leaf would publish
        // `cell::RefCell<Payload>` while lowering requests
        // `cell::RefCell<module::Payload>`.
        register_std_cell_instantiation_rows(llbc, &mut struct_fields, &tombstoned_leaves);

        // Per-instantiation enum-variant pre-registration source (#100): a
        // reference-payload generic enum constructor (`Result<Tuple>::Ok`)
        // projects a per-instantiation variant class so its payload does not
        // union across instantiations.  Publish a discriminant-table entry
        // per such instantiation, keyed by the LEAF-suffixed `{leaf}{suffix}`
        // — the exact spelling the constructor carries as its owner tail
        // (`resolve_aggregate_adt`) — so the prologue pre-mint and the
        // constructor pass the identical string to `canonical_struct_name`
        // and resolve ONE variant classdef regardless of what
        // `STRUCT_ORIGIN_REGISTRY` maps the base to.  The cloned tag→variant
        // map is instantiation-invariant.  `pre_register_enum_variant_classes`
        // accepts the `<`-bearing key (its filter admits `::`-qualified OR
        // per-instantiation roots) and numbers the variant subclasses before
        // `assign_inheritance_ids`, so the split classes drain rather than
        // landing unnumbered (per-graph Skip).
        let ref_enum_insts = collect_ref_enum_instantiations(
            llbc,
            gc_struct_ids,
            module_filter,
            function_filter,
            &tombstoned_leaves,
        );
        for inst in &ref_enum_insts {
            let leaf = inst
                .name_path
                .rsplit("::")
                .next()
                .unwrap_or(&inst.name_path);
            // Mirror the discriminant map to the `{leaf}{suffix}` spelling only
            // while the bare leaf survived `harden_duplicate_leaf_metadata`.  A
            // suffixed key carries no `::`, so it escapes the `::`-keyed
            // dup-leaf pass; re-arming it for a leaf the hardening withdrew on
            // cross-decl ambiguity would resurrect the silent-winner alias.
            // Fail-closed — a withheld alias misses to the qualified key or
            // routes the suffixed receiver to a per-graph Skip.
            if !enum_variant_by_discriminant.contains_key(leaf) {
                continue;
            }
            if let Some(bare) = enum_variant_by_discriminant.get(&inst.name_path).cloned() {
                enum_variant_by_discriminant
                    .entry(format!("{leaf}{}", inst.suffix))
                    .or_insert(bare);
            }
        }
        // Per-instantiation SUFFIXED variant payload rows (#312 C4): give a
        // narrowing-only reference-payload receiver its concrete payload type
        // so the suffixed variant classdef does not stay `Impossible` → Skip.
        let mut inline_variant_fields = Vec::new();
        register_ref_enum_instantiation_rows(
            llbc,
            &ref_enum_insts,
            &enum_variant_by_discriminant,
            &mut struct_fields,
            &mut struct_ids,
            gc_struct_ids,
            program_exception_class_hints,
            &mut exact_layouts,
            &mut inline_variant_fields,
            &tombstoned_leaves,
            &raw_alloc_flavor_structs,
        );
        // Concrete `Entry<K,V>` rows and `repr(C)` layouts. The generic
        // decl's `key` is a type variable; `get_ll_dict` mints one
        // `DICTENTRYARRAY` per monomorph and `symbolic.get_field_token`
        // reads those offsets.
        register_ordereddict_entry_rows(
            llbc,
            &mut known_struct_names,
            &mut struct_fields,
            &mut struct_ids,
            &mut exact_layouts,
            gc_struct_ids,
            &tombstoned_leaves,
        );
        // Per-instantiation STRUCT rows for a harvested-foreign generic
        // struct (`engine::Request<Utf8Drive>`) and for a local generic
        // that splits (`bookkeeper.py` `getuniqueclassdef`). Derive
        // published the TypeVar template; `adt_node_class_root_identity`
        // paints a suffixed ClassDef. `program_struct_layouts` keys by
        // `struct_fields.fields`, so the instance sid must have its own
        // rows (`rclass.py` `InstanceRepr._setup_repr`). Walk generic-callee
        // substitutions (`collect_ref_enum_instantiations` /
        // `intern_enqueue_generic_calls`): `Request<Utf8Drive>` is not on
        // TypeDecl fields, signatures, or template locals.
        register_foreign_generic_struct_instantiation_rows(
            llbc,
            &mut known_struct_names,
            &mut struct_fields,
            &mut struct_ids,
            &mut exact_layouts,
            gc_struct_ids,
            &raw_alloc_flavor_structs,
            &tombstoned_leaves,
        );

        // Pass 2 paints each ADT as its bare leaf. A leaf `harden` withdrew
        // (`eval::Code` beside `module::struct::Code`) is not a class: the
        // paint has to name the declaration actually being lowered, or the
        // value seeds `SomeInstance(classdef=None)` and a later
        // `__discriminant` read raises `MissingRTypeAttribute`. The set is
        // the leaves the pass withdrew, not every empty origin: a crate-root
        // decl stores an empty module without being a duplicate. Leaves that
        // collide only across input LLBCs are absent from this file; the
        // caller computed that verdict before lowering.
        // FieldRead keys the instantiated STRUCT with this same set
        // (`resolve_adt_field` → `concrete_adt_struct_id`). Derive ran
        // with an empty set so a single-crate test still sees the
        // unsuffixed hasher; re-register so a withdrawn `RandomState` /
        // `PyObjectRef` leaf paints the identity FieldRead actually uses.
        register_alias_instantiation_layouts(
            llbc,
            layout_target(),
            &mut struct_fields,
            &mut struct_ids,
            &mut exact_layouts,
            &tombstoned_leaves,
            gc_struct_ids,
            &raw_alloc_flavor_structs,
            &mut struct_origins,
            &mut struct_field_attrs,
            &mut known_struct_names,
        );

        // ── Pass 2: lower every function body and build SemanticFunctions ─
        // `@jit.dont_look_inside` (`rlib/jit.py`) callees declare a
        // FUNC.RESULT that the legacy walker reads off the Call op's
        // `result_ty` (`legacy_resolve.rs infer_concrete_from_op`), but the
        // real path stubs the opaque body and otherwise drops the residual
        // call result to void.  Harvest the marker set once (same
        // `_jit_look_inside_` source as `func_hints`) so the per-fn push
        // can stamp the matching `return_type` token, keyed the same
        // way `fun_decl_hint_keys` looks it up.
        let harvested =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        let always_inline: std::collections::HashSet<String> = harvested
            .iter()
            .filter(|(_, hints)| hints.iter().any(|h| h == "always_inline"))
            .map(|(path, _)| path.clone())
            .collect();
        // `#[majit_macros::elidable]` callees (`llbc_hints.rs` maps the
        // `_elidable_function_` marker → `"elidable"`): the codewriter's
        // elidable effect already lowers the callsite to CALL_PURE and never
        // looks inside the body.  Harvest the elidable set from the same
        // vector so `stamp_return_token` can stamp the matching FUNC.RESULT
        // token. `JitPolicy._reject_function()` makes this unconditional.
        let elidable_residual: std::collections::HashSet<String> = harvested
            .iter()
            .filter(|(_, hints)| hints.iter().any(|h| h == "elidable"))
            .map(|(path, _)| path.clone())
            .collect();
        // `objectmodel.py @not_rpython` sets `func._not_rpython_`; the
        // flowspace refuses that function before executing its body
        // (`flowspace/objspace.py assert_rpythonic`).  Apply the same gate
        // before MIR lowering, which also prevents host-only carrier types (for
        // example rbigint.fromlong's i128 test surface) from becoming spurious
        // translated graph-coverage failures.
        let not_rpython: std::collections::HashSet<String> = harvested
            .iter()
            .filter(|(_, hints)| hints.iter().any(|h| h == "not_rpython"))
            .map(|(path, _)| path.clone())
            .collect();
        // The eager builder passes an empty map: it has no cross-crate
        // union. Leaving that empty drops every `_jit_*_` token, so a
        // loopy spec copy never receives `unroll_safe` and
        // `look_inside_graph` declines it. The local harvest is that
        // crate's whole bag. A caller that already unioned every crate
        // passes a non-empty map and keeps it.
        let func_hints = if func_hints.is_empty() {
            harvested
        } else {
            func_hints
        };
        // Residual tagged-`Option<*mut T>` CALL sites splice tag+payload
        // only when the callee is `dont_look_inside`. That marker lives
        // on the defining crate; `getcalldescr` types the call against
        // the home graph, so this set must be the unioned bag.
        let dont_look_inside = dont_look_inside_from_hints(&func_hints);
        let specialize_memo = specialize_memo_from_hints(&func_hints);
        let oopspec_fns = func_hints
            .iter()
            .filter(|(_, hints)| {
                hints.iter().any(|hint| {
                    hint.strip_prefix("oopspec:")
                        .is_some_and(|spec| spec.starts_with("jit."))
                })
            })
            .map(|(path, _)| path.clone())
            .collect();
        apply_artefact_body_crate_notes(llbc, &mut struct_fields);
        Self {
            known_trait_names,
            struct_field_attrs,
            struct_fields,
            struct_layouts,
            exports: std::cell::RefCell::new(CrateExports {
                known_struct_names,
                enum_variant_by_discriminant,
                struct_origins,
                exact_layouts,
                struct_ids,
            }),
            tombstoned_leaves,
            gc_struct_ids: gc_struct_ids.clone(),
            inline_variant_fields,
            raw_alloc_flavor_structs,
            value_type_by_id: std::cell::RefCell::new(Vec::new()),
            string_return_classes: std::cell::RefCell::new(Vec::new()),
            defining_crate_body_by_fun_id: std::cell::RefCell::new(Vec::new()),
            exception_class_hints,
            immutable_fields,
            dont_look_inside,
            specialize_memo,
            always_inline,
            oopspec_fns,
            elidable_residual,
            not_rpython,
            func_hints,
            root_stack: RootStackState::new(llbc),
            spec: std::cell::RefCell::new(crate::front::clause_spec::SpecQueue::new()),
            cross_crate: None,
            skipped,
            atomic_load_decls: std::cell::RefCell::new(Vec::new()),
            gc_root_effects: std::sync::Mutex::new(std::collections::HashMap::new()),
            binding_graphs: std::cell::RefCell::new(
                crate::front::repr_binding::BindingGraphCache::new(),
            ),
        }
    }

    /// Record body-carrying FunDecls from another loaded crate so an
    /// Opaque import is a regular call
    /// (`StructFieldRegistry::foreign_callables`).
    pub(crate) fn note_loaded_crate_bodies(&mut self, llbc: &Llbc) {
        apply_artefact_body_crate_notes(llbc, &mut self.struct_fields);
    }

    /// Union `other`'s harvested rows into this crate's registry. Later
    /// crates see earlier ones so an Opaque projection can name a field
    /// the defining crate registered. `or_insert` keeps the first row.
    #[cfg(test)]
    pub(crate) fn absorb_struct_fields(
        &mut self,
        other: &crate::front::semantic::StructFieldRegistry,
    ) {
        absorb_struct_field_registry(&mut self.struct_fields, other);
    }

    #[cfg(any(test, feature = "mir-frontend"))]
    pub(crate) fn struct_fields(&self) -> &crate::front::semantic::StructFieldRegistry {
        &self.struct_fields
    }

    /// Union `other`'s harvested raw-flavor structs so a later crate's
    /// `get_type_flag` sees earlier crates' `_alloc_flavor_ = raw` markers.
    #[cfg(any(test, feature = "mir-frontend"))]
    pub(crate) fn absorb_raw_alloc_flavor_structs(
        &mut self,
        other: &std::collections::HashSet<String>,
    ) {
        self.raw_alloc_flavor_structs.extend(other.iter().cloned());
    }

    #[cfg(any(test, feature = "mir-frontend"))]
    pub(crate) fn raw_alloc_flavor_structs(&self) -> &std::collections::HashSet<String> {
        &self.raw_alloc_flavor_structs
    }

    pub(crate) fn attach_cross_crate(
        &mut self,
        cross: std::rc::Rc<dyn crate::front::clause_spec::CrossCrateLookup>,
    ) {
        self.cross_crate = Some(cross);
        self.defining_crate_body_by_fun_id.borrow_mut().clear();
    }

    pub(crate) fn spec_queue(&self) -> &std::cell::RefCell<crate::front::clause_spec::SpecQueue> {
        &self.spec
    }

    pub(crate) fn binding_graphs(
        &self,
    ) -> &std::cell::RefCell<crate::front::repr_binding::BindingGraphCache> {
        &self.binding_graphs
    }

    pub(crate) fn dont_look_inside(&self) -> &std::collections::HashSet<String> {
        &self.dont_look_inside
    }

    pub(crate) fn cross_crate(&self) -> Option<&dyn crate::front::clause_spec::CrossCrateLookup> {
        self.cross_crate.as_deref()
    }
}

impl<'l> CrateLowering<'l> {
    pub(crate) fn new(
        llbc: &'l Llbc,
        static_addrs: crate::HostStaticAddrs<'l>,
        jitdriver_receiver_roots: &'l [String],
        state: &'l CrateLoweringState,
    ) -> Self {
        Self {
            llbc,
            static_addrs,
            jitdriver_receiver_roots,
            state,
            root_stack: RootStackAnalyzer::new(llbc, &state.root_stack),
        }
    }

    /// Lower every declaration the filters admit, then every clause
    /// specialization those bodies queued. BindingKey callees are
    /// scheduled during those lowers (`addpendingblock`). Specs and the
    /// binding worklist drain in one fixed point (`complete_pending_blocks`
    /// / `pycall`): a rebuilt caller can enqueue a new spec.
    pub(crate) fn lower_all(
        &self,
        module_filter: Option<&std::collections::HashSet<String>>,
        function_filter: Option<&std::collections::HashSet<String>>,
    ) -> Vec<crate::front::semantic::SemanticFunction> {
        let mut functions = Vec::new();
        let mut cache_keys: Vec<(usize, crate::front::repr_binding::BindingCacheKey)> = Vec::new();
        for fd in self.llbc.iter_local_fns() {
            if let Some(function) = self.lower_decl(fd, module_filter, function_filter) {
                cache_keys.push((
                    functions.len(),
                    crate::front::repr_binding::BindingCacheKey::harvest(
                        fd.def_id,
                        crate::front::repr_binding::BindingKey::all_one(),
                    ),
                ));
                functions.push(function);
            }
        }
        loop {
            while let Some(req) = self.pop_spec() {
                let cache_key = crate::front::repr_binding::BindingCacheKey {
                    fn_id: req.fn_id,
                    leaf: req.leaf.clone(),
                    bindings: req.bindings.clone(),
                };
                if let Some(function) = self.lower_spec(req) {
                    // Residual `dont_look_inside` copies keep the header
                    // `declare_spec` stamped (`policy.py` look_inside_graph).
                    // The processblock graph is not that header.
                    if !function.hints.iter().any(|hint| hint == "dont_look_inside") {
                        cache_keys.push((functions.len(), cache_key));
                    }
                    functions.push(function);
                }
            }
            if let Err(error) = self.drain_binding_graphs() {
                match error {
                    DeclBuildError::NoBody => {}
                    DeclBuildError::Lower { name, error } => {
                        self.state
                            .skipped
                            .borrow_mut()
                            .push((name, error.to_string()));
                    }
                }
            }
            if self.state.spec.borrow().is_empty()
                && !self.state.binding_graphs.borrow().has_pending()
            {
                break;
            }
        }
        {
            let mut drop_failed = vec![false; functions.len()];
            {
                let mut cache = self.state.binding_graphs.borrow_mut();
                for (idx, key) in &cache_keys {
                    if cache.is_failed(key) {
                        drop_failed[*idx] = true;
                        continue;
                    }
                    let Some(graph) = cache.take_finished_graph(key) else {
                        continue;
                    };
                    // `FunctionDesc.cachedgraph` is the processblock graph.
                    // `GraphStamp::apply` copies the header onto it after
                    // drain (`stamp_declared` / `policy.py` look_inside_graph).
                    let stamp = GraphStamp::from_graph(functions[*idx].graph());
                    let graph = stamp.apply(graph);
                    *functions[*idx].graph_mut() = graph;
                }
            }
            for (function, drop) in functions.iter().zip(drop_failed.iter()) {
                if *drop {
                    self.state
                        .skipped
                        .borrow_mut()
                        .push((function.name.clone(), "reflow rebuild failed".to_string()));
                }
            }
            functions
                .into_iter()
                .zip(drop_failed)
                .filter_map(|(function, drop)| (!drop).then_some(function))
                .collect()
        }
    }

    /// Lower one declaration of this artefact. `None` when a gate refuses it
    /// or its body does not lower; the latter is recorded in `skipped`.
    pub(crate) fn lower_decl(
        &self,
        fd: &'l FunDecl,
        module_filter: Option<&std::collections::HashSet<String>>,
        function_filter: Option<&std::collections::HashSet<String>>,
    ) -> Option<crate::front::semantic::SemanticFunction> {
        if !self.admit_decl(fd, module_filter, function_filter) {
            return None;
        }
        if self.declare_llexternal(fd) {
            return None;
        }
        match self.build_decl(fd) {
            Ok(function) => Some(function),
            Err(error) => {
                self.record_decl_failure(fd, error);
                None
            }
        }
    }

    /// Whether `fd` declares a funcobj of this program: the membership
    /// gates [`Self::lower_decl`] applies before building anything.
    pub(crate) fn admit_decl(
        &self,
        fd: &FunDecl,
        module_filter: Option<&std::collections::HashSet<String>>,
        function_filter: Option<&std::collections::HashSet<String>>,
    ) -> bool {
        // Charon emits static / const initialiser bodies (e.g. the
        // body that builds `static NONE_SINGLETON`) as ordinary
        // `FunDecl` entries whose `src` is `GlobalInitializer` of the
        // backing `GlobalDecl` id.  These bodies are not call targets
        // at the JIT level — skip them so they never surface as
        // call-registry entries the rest of the pipeline does not
        // model.  (Their unwind paths lower via `set_raise`,
        // `model.rs`; the flowspace adapter converts only the
        // reachable block closure, so an unreachable unwind block's
        // orphan etype/evalue slots no longer reject the graph — this
        // skip is about call-target modelling, not adapter safety.)
        if fd.is_global_initializer().is_some() {
            return false;
        }
        // `llop.threadlocalref_addr` is projected at every call site by
        // path (`host_rthread_threadlocalref_llop` Addr) before the
        // callee body is walked.  An `--include`d Unstructured body
        // (`THREADLOCALS.with`) is not a graph.
        if host_rthread_threadlocalref_llop(&fd.item_meta.name_path())
            == Some(ThreadLocalRefLlop::Addr)
        {
            return false;
        }
        let (module_path, name) = decl_module_path_and_name(fd);
        if !should_lower_module(module_filter, &module_path) {
            return false;
        }
        if !should_lower_function(function_filter, &name, fd.item_meta.name_path_stripped()) {
            return false;
        }
        // `rlib/jit.py` `ConditionalCallEntry` is an ExtRegistry object, not
        // a graph (`HOST_ENV` `jit_conditional_call`). Harvesting the
        // residual `conditional_call*` FunDecl makes every instantiation
        // share one `FunctionGraph` whose `mergeinputargs` slot=1 unions
        // distinct fn-ptr `Ptr` TOs. `isconstant` is also HOST_ENV and
        // stays admitted. Recognition is the callable's real path
        // (`majit_rlib::jit::<leaf>` / local-crate-stripped `jit::<leaf>`).
        if fun_decl_is_jit_conditional_call(fd) {
            return false;
        }
        // A foreign generic template is not a graph of this artefact, and a
        // nullary generic has no input annotation from which to select a
        // graph (`description.py` `FunctionDesc.pycall` / `specialize.py`
        // `specialize_argtype`). Spec copies are declared from the caller's
        // concrete generic arguments. A local generic with inputs stays:
        // this artefact's own `cachedgraph` (`execute_opcode_step` with a
        // clause) is the dispatcher the codewriter looks up.
        //
        // Keeping a nullary template would lower its unsubstituted trait
        // clauses as a graph even though every reachable call has already
        // queued the concrete `FunctionDesc.cachedgraph` copy.
        if crate::front::clause_spec::decl_is_generic(fd)
            && (!fd.item_meta.is_local || fd.signature.inputs.is_empty())
        {
            return false;
        }
        // Harvest keys impl methods `{owner}::{leaf}` (`fun_decl_hint_keys`);
        // `decl_fn_path` is the non-injective `<Impl>::leaf`.
        !crate::front::llbc_hints::fun_decl_has_harvested_hint(
            self.llbc,
            fd,
            &self.state.not_rpython,
        )
    }

    /// Whether `fd` is declared as an `rffi.llexternal` word reader
    /// ([`WORD_LOAD_LLEXTERNALS`]): a function object with no graph, whose
    /// signature is recorded for the call registry's external.
    ///
    /// [`WORD_LOAD_LLEXTERNALS`]: crate::translator::rtyper::lltypesystem::module::ll_extaccessor::WORD_LOAD_LLEXTERNALS
    pub(crate) fn declare_llexternal(&self, fd: &FunDecl) -> bool {
        use crate::translator::rtyper::lltypesystem::module::ll_extaccessor::WORD_LOAD_LLEXTERNALS;
        let name_path = fd.item_meta.name_path_str();
        let declared = WORD_LOAD_LLEXTERNALS
            .iter()
            .any(|row| row.segments.iter().copied().eq(name_path.split("::")));
        if declared {
            self.state
                .atomic_load_decls
                .borrow_mut()
                .push(declined_atomic_load_fun_decl(
                    self.llbc,
                    fd,
                    "rffi.llexternal declaration".to_string(),
                    Some(&self.state.struct_fields),
                ));
        }
        declared
    }

    /// Record why the body of `fd` produced no graph.
    pub(crate) fn record_decl_failure(&self, fd: &FunDecl, error: DeclBuildError) {
        match error {
            DeclBuildError::NoBody => {
                // A declaration with no unstructured body never becomes a
                // `SemanticFunction`, so it never reaches `function_graphs` and
                // every callsite resolves it as an unregistered path.  The
                // lowering errors below are already surfaced by `skipped`; this
                // arm was the one membership drop that left no trace at all.
                let (module_path, name) = decl_module_path_and_name(fd);
                crate::decline::record_named(
                    crate::decline::gate::SEMANTIC_FN_LOOP,
                    "declaration-has-no-unstructured-body",
                    &decl_fn_path(&module_path, &name),
                );
            }
            DeclBuildError::Lower { name, error } => {
                self.state
                    .skipped
                    .borrow_mut()
                    .push((name, error.to_string()));
            }
        }
    }

    /// Build the function `fd` declares: its header from the declaration,
    /// then its body. The membership gates are [`Self::lower_decl`]'s.
    pub(crate) fn build_decl(
        &self,
        fd: &'l FunDecl,
    ) -> Result<crate::front::semantic::SemanticFunction, DeclBuildError> {
        let mut header = self.decl_header(fd);
        let graph = self.build_decl_body(fd)?;
        // After `FUNC.RESULT` is chosen. Adding the path to the harvested
        // `dont_look_inside` set would restamp that token.
        header.residualize_unresolved_trait_const(&graph);
        Ok(header.into_function(graph))
    }

    /// The declaration facts of the funcobj `fd` declares.
    pub(crate) fn decl_header(&self, fd: &FunDecl) -> SemanticFunctionHeader {
        let CrateLoweringState {
            known_trait_names,
            dont_look_inside,
            elidable_residual,
            func_hints,
            ..
        } = self.state;
        let (module_path, name) = decl_module_path_and_name(fd);
        let fn_path = decl_fn_path(&module_path, &name);
        // A monomorphized copy registers under its instance leaf, as a
        // clause-specialized copy does below; `fn_path` stays the template's
        // for the policy and hint lookups every instance shares.
        let name = instance_leaf(self.llbc, fd).unwrap_or(name);
        // `return_type` stays `None` for ordinary fns: the Charon
        // dedup-table resolution cannot yet map a
        // `TyRef::Deduplicated{id}` to its primitive name, and the
        // codewriter's call-signature validator skips the check when the
        // declared type is None, which is the right behaviour while the
        // resolution gap is open — TyRef labels (`ty#170`) would
        // otherwise be classified as `Type::Ref` and trip a spurious
        // mismatch panic against a real `Type::Int` callee result.  The
        // header stamps the `dont_look_inside` exception: an opaque
        // callee's FUNC.RESULT token is the only signal the rtyper stub
        // has to shell its residual-call result to the same register
        // kind the legacy walker derives, so it is filled in even though
        // the general resolution gap remains open.
        // Surface the impl-method owner on the SemanticFunction so
        // `lib.rs`'s `analyze_pipeline_from_module_paths` and the
        // `extract_inherent_impl_methods` / `extract_trait_impls`
        // consumers see the same `self_ty_root` the MIR driver records.
        // Without this, every impl method built by the MIR driver looks
        // like a free function to the canonical registration loop and
        // the impl-key return-type / hint registrations get dropped.
        SemanticFunctionHeader::new(
            self.llbc,
            fd,
            name,
            module_path,
            &fd.signature,
            known_trait_names,
            dont_look_inside,
            elidable_residual,
            func_hints,
            self.static_addrs.error_carrier,
            &self.state.gc_struct_ids,
            &self.state.raw_alloc_flavor_structs,
            &self.state.tombstoned_leaves,
            &fn_path,
            Some(&self.state.struct_fields),
            Some(&self.state.string_return_classes),
        )
    }

    /// What the funcobj `fd` declares, built from the declaration alone —
    /// `pygraph.py PyGraph.__init__` reads the code object, not the flowed
    /// body: the startblock the body lowering starts from and the
    /// `FUNC.RESULT` it stamps, under the header's `stamp`. `None` without
    /// an `Unstructured` body.
    #[cfg(any(test, feature = "mir-frontend"))]
    pub(crate) fn decl_header_graph(
        &self,
        fd: &FunDecl,
        stamp: &GraphStamp,
    ) -> Option<crate::model::FunctionGraph> {
        // Same substituted locals `build_decl_body` / `declare_spec` stamp
        // (`substituted_unstructured` / `FunctionDesc.cachedgraph`).
        // `FunDecl::unstructured_locals` is the template `Option<v0>`:
        // `tyref_is_void_zst` then paints Instantiated `self` Void while
        // the body Input is the GCREF word, and `stamp_declared` cannot
        // keep both.
        let body = unstructured_body_for_decl(self.llbc, fd)?;
        let locals = &body.locals;
        let mut graph = crate::model::FunctionGraph::new(graph_name_of(self.llbc, fd));
        let residual = fun_decl_is_dont_look_inside(self.llbc, fd, &self.state.dont_look_inside);
        let cells = gc_mut_ref_param_locals(
            &body,
            self.llbc,
            &self.state.tombstoned_leaves,
            &self.state.gc_struct_ids,
            residual,
            &self.state.raw_alloc_flavor_structs,
            Some(&self.state.struct_fields),
            trait_impl_id_for_fundecl(fd),
        );
        let option_cells = gc_mut_ref_option_param_locals(
            &body,
            self.llbc,
            &self.state.tombstoned_leaves,
            &self.state.gc_struct_ids,
            residual,
            &self.state.raw_alloc_flavor_structs,
            Some(&self.state.struct_fields),
            trait_impl_id_for_fundecl(fd),
        );
        let block_u8 = bytes_block_chars_view_locals(&body, self.llbc);
        pygraph_initial_block(
            &mut graph,
            locals,
            self.llbc,
            fd.generics.as_ref(),
            trait_impl_id_for_fundecl(fd),
            &self.state.tombstoned_leaves,
            &cells,
            &option_cells,
            &self.state.gc_struct_ids,
            fundecl_keeps_zst_self(
                self.llbc,
                fd,
                Some(locals),
                &self.state.tombstoned_leaves,
                &self.state.gc_struct_ids,
                &self.state.raw_alloc_flavor_structs,
                Some(&self.state.struct_fields),
            ),
            &self.state.raw_alloc_flavor_structs,
            &block_u8,
            self.static_addrs.error_carrier,
            residual,
            Some(&self.state.struct_fields),
            residual,
        );
        // Local 0 is the return place after substitution, as
        // `spec_header_graph` reads it. The template signature still
        // names the generic Result.
        let output = locals
            .locals
            .first()
            .map(|local| &local.ty)
            .unwrap_or(&fd.signature.output);
        if declared_result_is_unit(output, self.llbc, self.static_addrs.error_carrier)
            && !integer_repr_hash_hash_inout(self.llbc, fd, locals)
        {
            graph.return_type = Some("()".to_string());
        }
        Some(stamp.apply(graph))
    }

    /// Lower the body of `fd`, unstamped: the funcobj's header stamps it
    /// ([`SemanticFunctionHeader::graph_stamp`]).
    pub(crate) fn build_decl_body(
        &self,
        fd: &FunDecl,
    ) -> Result<crate::model::FunctionGraph, DeclBuildError> {
        let key = crate::front::repr_binding::BindingCacheKey::harvest(
            fd.def_id,
            crate::front::repr_binding::BindingKey::all_one(),
        );
        let finished = {
            let mut cache = self.state.binding_graphs.borrow_mut();
            if let Some(graph) = cache.take_finished_graph(&key) {
                return Ok(graph);
            }
            cache.is_finished(&key)
        };
        let llbc = self.llbc;
        // `FunDecl::body` is raw JSON and `unstructured()` re-parses it on
        // every call, so hold the one projection this build needs: it is
        // both the "has a lowerable body" gate and the input the lowering
        // below reads.
        let body = prepare_fun_decl_unstructured(
            llbc,
            fd,
            &self.state.root_stack,
            &self.state.always_inline,
        )?;
        if finished {
            // The entry already holds this graph's return binding and an
            // earlier build took its graph: lower the body again instead
            // of keeping a second copy in the cache.
            return self.lower_decl_unstructured(fd, &body, key.bindings.clone(), key.leaf.clone());
        }
        // A single function whose body the driver does not yet handle
        // should not abort the whole-program build.  Capture
        // per-function errors into a side bucket and continue; they are
        // surfaced via `MAJIT_MIR_FRONTEND_DEBUG=1` for triage, but
        // production keeps going with a degraded SemanticProgram —
        // failing-loud on the single broken function rather than
        // erroring out at program-build time.
        {
            let mut cache = self.state.binding_graphs.borrow_mut();
            if !cache.get(&key).is_some_and(|entry| entry.in_progress) {
                cache.insert_in_progress(key.clone(), None);
            }
        }
        let graph =
            match self.lower_decl_unstructured(fd, &body, key.bindings.clone(), key.leaf.clone()) {
                Ok(graph) => graph,
                Err(error) => {
                    self.state.binding_graphs.borrow_mut().mark_failed(&key);
                    return Err(error);
                }
            };
        self.state.binding_graphs.borrow_mut().store_finished(
            key,
            graph.return_binding.clone(),
            None,
            graph.impossible_union,
        );
        Ok(graph)
    }

    fn lower_decl_unstructured(
        &self,
        fd: &FunDecl,
        body: &Unstructured,
        bindings: crate::front::repr_binding::BindingKey,
        cache_leaf: String,
    ) -> Result<crate::model::FunctionGraph, DeclBuildError> {
        let CrateLoweringState {
            struct_field_attrs,
            struct_fields,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            value_type_by_id,
            inline_variant_fields,
            dont_look_inside,
            specialize_memo,
            oopspec_fns,
            spec,
            ..
        } = self.state;
        let Self {
            llbc,
            static_addrs,
            jitdriver_receiver_roots,
            ref root_stack,
            ..
        } = *self;
        let accum = AccumulatorFacts::build(llbc, body);
        let builder_mode = accum.has_builder;
        match lower_unstructured_with_defining_crate_cache(
            llbc,
            fd,
            body,
            static_addrs,
            jitdriver_receiver_roots,
            struct_field_attrs,
            struct_fields,
            self.state.struct_layouts.clone(),
            dont_look_inside,
            specialize_memo,
            oopspec_fns,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            inline_variant_fields,
            builder_mode,
            &accum,
            root_stack,
            Some(spec),
            false,
            None,
            Some(value_type_by_id),
            Some(&self.state.string_return_classes),
            Some(&self.state.defining_crate_body_by_fun_id),
            self.state.cross_crate(),
            Some(&self.state.gc_root_effects),
            &self.state.func_hints,
            bindings,
            Some(&self.state.binding_graphs),
            cache_leaf,
            None,
        ) {
            Ok(g) => Ok(finish_lowered_fun_decl_graph(g, fd, llbc)),
            Err(error) => Err(DeclBuildError::Lower {
                name: instance_leaf(llbc, fd).unwrap_or_else(|| decl_module_path_and_name(fd).1),
                error,
            }),
        }
    }

    /// Post-fixpoint graph from `FunctionDesc.cachedgraph`.
    pub(crate) fn finished_binding_graph(
        &self,
        key: &crate::front::repr_binding::BindingCacheKey,
    ) -> Option<crate::model::FunctionGraph> {
        self.state
            .binding_graphs
            .borrow_mut()
            .take_finished_graph(key)
    }

    /// Persistent no-graph (`find_all_graphs` residual) after a failed
    /// rebuild (`RPythonAnnotator.processblock`).
    pub(crate) fn binding_graph_is_failed(
        &self,
        key: &crate::front::repr_binding::BindingCacheKey,
    ) -> bool {
        self.state.binding_graphs.borrow().is_failed(key)
    }

    pub(crate) fn has_pending_bindings(&self) -> bool {
        self.state.binding_graphs.borrow().has_pending()
    }

    /// `addpendingblock` positions this cache recorded for another crate.
    pub(crate) fn take_foreign_pending(
        &self,
    ) -> Vec<(usize, crate::front::repr_binding::BindingCacheKey)> {
        self.state
            .binding_graphs
            .borrow_mut()
            .take_foreign_pending()
    }

    pub(crate) fn enqueue_binding_pending(&self, key: crate::front::repr_binding::BindingCacheKey) {
        self.state.binding_graphs.borrow_mut().enqueue_pending(key);
    }

    /// Drain the annotator worklist (`complete_pending_blocks`).
    /// A generic pending entry rebuilds from its substituted spec body
    /// (`SpecRequest` / `spec_body`); a harvest entry rebuilds the
    /// FunDecl.
    pub(crate) fn drain_binding_graphs(&self) -> Result<(), DeclBuildError> {
        crate::front::repr_binding::drain_binding_worklist(
            &self.state.binding_graphs,
            |key, spec| {
                if let Some(spec) = spec {
                    let req = crate::front::clause_spec::SpecRequest {
                        fn_id: key.fn_id,
                        leaf: spec.leaf,
                        trait_refs: spec.trait_refs,
                        types: spec.types,
                        const_generics: spec.const_generics,
                        bindings: key.bindings.clone(),
                    };
                    let Some(declared) = self.declare_spec(req) else {
                        return Ok::<_, DeclBuildError>(None);
                    };
                    return Ok(self.build_spec_body(&declared.body));
                }
                let Some(fd) = fun_decl_by_def_id(self.llbc, key.fn_id) else {
                    self.state.skipped.borrow_mut().push((
                        format!("fn_id={}", key.fn_id),
                        format!("pending FunDecl {} missing", key.fn_id),
                    ));
                    return Ok(None);
                };
                match prepare_fun_decl_unstructured(
                    self.llbc,
                    fd,
                    &self.state.root_stack,
                    &self.state.always_inline,
                ) {
                    Ok(body) => {
                        match self.lower_decl_unstructured(fd, &body, key.bindings, key.leaf) {
                            Ok(graph) => Ok(Some(graph)),
                            Err(DeclBuildError::Lower { name, error }) => {
                                self.state
                                    .skipped
                                    .borrow_mut()
                                    .push((name, error.to_string()));
                                Ok(None)
                            }
                            Err(DeclBuildError::NoBody) => Ok(None),
                        }
                    }
                    Err(DeclBuildError::Lower { name, error }) => {
                        self.state
                            .skipped
                            .borrow_mut()
                            .push((name, error.to_string()));
                        Ok(None)
                    }
                    Err(DeclBuildError::NoBody) => Ok(None),
                }
            },
        )
    }

    /// Pop the next queued clause specialization.
    pub(crate) fn pop_spec(&self) -> Option<crate::front::clause_spec::SpecRequest> {
        self.state.spec.borrow_mut().pop()
    }

    /// Lower one clause specialization. `None` when its body does not
    /// substitute or lower; either is recorded in `skipped`.
    ///
    /// A `dont_look_inside` copy whose body does not lower still keeps
    /// the header `declare_spec` stamped from `substituted_signature`
    /// (`policy.py` `look_inside_graph` residualizes; the body is not
    /// a jitcode subject). That header is not `funcobj.graph`:
    /// `GraphAnalyzer.analyze` walks a present graph, and a header-only
    /// body walks to false. A missing graph is AttributeError →
    /// `top_result()` (`graphanalyze.py`). The copy is not an
    /// `rffi.llexternal`, so it is a failed build (`LazyGraph::deferred`
    /// producing none), not `LazyGraph::external`.
    pub(in crate::front::mir) fn lower_spec(
        &self,
        req: crate::front::clause_spec::SpecRequest,
    ) -> Option<crate::front::semantic::SemanticFunction> {
        let mut spec = self.declare_spec(req)?;
        let built = if spec.dont_look_inside {
            self.build_spec_body_recording(&spec.body, false)
        } else {
            self.build_spec_body(&spec.body)
        };
        match built {
            Some(graph) => {
                spec.header.residualize_unresolved_trait_const(&graph);
                let graph = spec.header.graph_stamp().apply(graph);
                Some(spec.into_semantic(crate::model::LazyGraph::built(graph)))
            }
            None if spec.dont_look_inside => {
                let header = self.spec_header_graph(&spec);
                Some(spec.into_semantic(crate::model::LazyGraph::deferred(header, || None)))
            }
            None => None,
        }
    }

    /// Declare one clause specialization: the graph
    /// `FunctionDesc.cachedgraph(key)` names before it builds it, with the
    /// substituted body it is built from. `None`, recorded in `skipped`,
    /// when the body does not substitute.
    pub(crate) fn declare_spec(
        &self,
        req: crate::front::clause_spec::SpecRequest,
    ) -> Option<DeclaredSpec> {
        let CrateLoweringState {
            known_trait_names,
            dont_look_inside,
            elidable_residual,
            func_hints,
            skipped,
            ..
        } = self.state;
        let llbc = self.llbc;
        let fd = llbc.fn_by_id(req.fn_id)?;
        let signature = crate::front::clause_spec::substituted_signature(
            &fd.signature,
            llbc,
            &req.types,
            &req.const_generics,
        );
        // `Arg::<T>::get` is the identity of its `OpArg` argument
        // (`oparg_arg_get_alias` at call sites). The spec copy still
        // lands in the GraphStore because `enqueue_spec` runs before
        // the alias, so the FunDecl body itself is that identity
        // (`instruction.rs` `Arg::get`; `identity_unstructured` of
        // input 1). Fieldless-enum T keeps the original body.
        let mut body =
            maybe_oparg_arg_get_identity_body(llbc, fd, &signature.inputs, &signature.output)
                .or_else(|| {
                    crate::front::clause_spec::substituted_unstructured(
                        fd,
                        llbc,
                        &req.trait_refs,
                        &req.types,
                        &req.const_generics,
                    )
                });
        if body.is_none() && fun_decl_is_reflexive_from(llbc, fd) {
            // `impl<T> From<T> for T` is `fn from(t: T) -> T { t }`.
            // core extracts as Opaque; `FunctionDesc.getuniquegraph`
            // still builds that identity (`description.py` `specialize`,
            // `bookkeeper.py` `getdesc`).
            if let Some(src) = fd.signature.inputs.first() {
                let ty = crate::front::clause_spec::subst_tyref(
                    src,
                    llbc,
                    &req.types,
                    &req.const_generics,
                );
                body = crate::front::clause_spec::identity_unstructured(&ty);
            }
        }
        if fun_decl_is_widening_int_from(llbc, fd)
            && let Some(src) = fd.signature.inputs.first()
        {
            body = crate::front::clause_spec::opaque_call_unstructured(
                fd.def_id,
                src,
                &fd.signature.output,
            );
        }
        if to_string_instantiation_is_string_str(llbc, fd, &req.types, &req.const_generics) {
            // `<T as ToString>::to_string` of a string-family T is
            // `str(s)`: `unaryop.py` `SomeObject.str` annotates a fresh
            // `SomeString()`; `rmodel.py` `Repr.rtype_str` emits
            // `gendirectcall(self.ll_str, v)` (`rstr.py`
            // `AbstractStringRepr.ll_str`). alloc extracts as Opaque; a
            // fn-item value is `FunctionDesc.getuniquegraph` of that
            // instantiation. The body is one Call of this FunDecl on
            // arg0; `lower_call` lowers that to `UnaryOp "str"` and
            // returns before `enqueue_spec`, so the copy does not
            // re-enter `declare_spec`.
            if let Some(src) = fd.signature.inputs.first() {
                let arg_ty = crate::front::clause_spec::subst_tyref(
                    src,
                    llbc,
                    &req.types,
                    &req.const_generics,
                );
                let dest_ty = crate::front::clause_spec::subst_tyref(
                    &fd.signature.output,
                    llbc,
                    &req.types,
                    &req.const_generics,
                );
                body = crate::front::clause_spec::opaque_call_unstructured(
                    fd.def_id, &arg_ty, &dest_ty,
                );
            }
        }
        let Some(body) = body else {
            skipped
                .borrow_mut()
                .push((req.leaf, "no substituted unstructured body".into()));
            return None;
        };
        // `FunctionDesc.cachedgraph` is the same graph `make_jitcodes`
        // reads. `ShadowStackFrameworkGCTransformer.push_roots` runs on
        // that graph after `inline.auto_inline_graphs`, so the copy is
        // prepared the same way as the template
        // (`prepare_fun_decl_unstructured`).
        let body = prepare_unstructured_body(
            llbc,
            fd,
            body,
            &self.state.root_stack,
            &self.state.always_inline,
        );
        let signature = crate::front::clause_spec::substituted_signature(
            &fd.signature,
            llbc,
            &req.types,
            &req.const_generics,
        );
        let stripped = fd.item_meta.name_path_stripped();
        let (module_path, bare_leaf) = match stripped.rsplit_once("::") {
            Some((module, leaf)) => (module.to_string(), leaf.to_string()),
            None => (String::new(), stripped.to_string()),
        };
        let policy_fn_path = if module_path.is_empty() {
            bare_leaf
        } else {
            format!("{module_path}::{bare_leaf}")
        };
        let leaf = req.leaf.clone();
        let mut spec_name = req.leaf;
        spec_name.push_str(&crate::front::repr_binding::binding_leaf_postfix(
            &req.bindings,
        ));
        let mut header = SemanticFunctionHeader::new(
            llbc,
            fd,
            spec_name,
            module_path,
            &signature,
            known_trait_names,
            dont_look_inside,
            elidable_residual,
            func_hints,
            self.static_addrs.error_carrier,
            &self.state.gc_struct_ids,
            &self.state.raw_alloc_flavor_structs,
            &self.state.tombstoned_leaves,
            &policy_fn_path,
            Some(&self.state.struct_fields),
            Some(&self.state.string_return_classes),
        );
        header.identity = graph_identity_of_fun_decl_with_instance_args(
            llbc,
            fd,
            crate::front::clause_spec::instance_arg_spellings(
                &req.types,
                &req.const_generics,
                llbc,
            ),
            req.types.len(),
        );
        let segments = spec_segments(llbc, fd, &header.name);
        Some(DeclaredSpec {
            body: std::rc::Rc::new(SpecBody {
                name: header.name.clone(),
                spec: crate::front::repr_binding::SpecIdentity {
                    leaf,
                    trait_refs: req.trait_refs,
                    types: req.types,
                    const_generics: req.const_generics,
                },
                segments,
                body,
                fn_id: fd.def_id,
                bindings: req.bindings,
            }),
            header,
            dont_look_inside: crate::front::llbc_hints::fun_decl_has_harvested_hint(
                llbc,
                fd,
                dont_look_inside,
            ),
        })
    }

    /// The header graph of the declared clause specialization `spec`: its
    /// startblock over the substituted locals and its header fields.
    pub(crate) fn spec_header_graph(&self, spec: &DeclaredSpec) -> crate::model::FunctionGraph {
        let fd = self
            .llbc
            .fn_by_id(spec.body.fn_id)
            .expect("a declared specialization names its FunDecl");
        let mut graph = crate::model::FunctionGraph::new(
            spec_segments(self.llbc, fd, &spec.body.name).join("::"),
        );
        let residual = fun_decl_is_dont_look_inside(self.llbc, fd, &self.state.dont_look_inside);
        let cells = gc_mut_ref_param_locals(
            &spec.body.body,
            self.llbc,
            &self.state.tombstoned_leaves,
            &self.state.gc_struct_ids,
            residual,
            &self.state.raw_alloc_flavor_structs,
            Some(&self.state.struct_fields),
            trait_impl_id_for_fundecl(fd),
        );
        let option_cells = gc_mut_ref_option_param_locals(
            &spec.body.body,
            self.llbc,
            &self.state.tombstoned_leaves,
            &self.state.gc_struct_ids,
            residual,
            &self.state.raw_alloc_flavor_structs,
            Some(&self.state.struct_fields),
            trait_impl_id_for_fundecl(fd),
        );
        let block_u8 = bytes_block_chars_view_locals(&spec.body.body, self.llbc);
        pygraph_initial_block(
            &mut graph,
            &spec.body.body.locals,
            self.llbc,
            fd.generics.as_ref(),
            trait_impl_id_for_fundecl(fd),
            &self.state.tombstoned_leaves,
            &cells,
            &option_cells,
            &self.state.gc_struct_ids,
            fundecl_keeps_zst_self(
                self.llbc,
                fd,
                None,
                &self.state.tombstoned_leaves,
                &self.state.gc_struct_ids,
                &self.state.raw_alloc_flavor_structs,
                Some(&self.state.struct_fields),
            ),
            &self.state.raw_alloc_flavor_structs,
            &block_u8,
            self.static_addrs.error_carrier,
            residual,
            Some(&self.state.struct_fields),
            residual,
        );
        // Local 0 is the return place. A clause-spec body is the FunDecl
        // with type arguments substituted, so that local is the instantiated
        // output. The template signature still names the generic Result.
        let output = spec
            .body
            .body
            .locals
            .locals
            .first()
            .map(|local| &local.ty)
            .unwrap_or(&fd.signature.output);
        if declared_result_is_unit(output, self.llbc, self.static_addrs.error_carrier)
            && !integer_repr_hash_hash_inout(self.llbc, fd, &spec.body.body.locals)
        {
            graph.return_type = Some("()".to_string());
        }
        crate::front::repr_binding::apply_binding_key_to_graph_inputs(
            &mut graph,
            &spec.body.bindings,
        );
        // Header graphs sit in GraphStore before the body is lowered.
        // Identity / FunDecl id must match the later body graph so
        // `default_specialize` keys the same funcobj.
        finish_lowered_fun_decl_graph(spec.header.graph_stamp().apply(graph), fd, self.llbc)
    }

    /// Lower the substituted body of a declared clause specialization.
    /// `None`, recorded in `skipped`, when it does not lower.
    pub(crate) fn build_spec_body(&self, spec: &SpecBody) -> Option<crate::model::FunctionGraph> {
        self.build_spec_body_recording(spec, true)
    }

    fn build_spec_body_recording(
        &self,
        spec: &SpecBody,
        record_skip: bool,
    ) -> Option<crate::model::FunctionGraph> {
        let CrateLoweringState {
            struct_field_attrs,
            struct_fields,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            value_type_by_id,
            inline_variant_fields,
            dont_look_inside,
            specialize_memo,
            oopspec_fns,
            spec: spec_queue,
            skipped,
            ..
        } = self.state;
        let Self {
            llbc,
            static_addrs,
            jitdriver_receiver_roots,
            ref root_stack,
            ..
        } = *self;
        let fd = llbc
            .fn_by_id(spec.fn_id)
            .expect("a declared specialization names its FunDecl");
        let body = &spec.body;
        let accum = AccumulatorFacts::build(llbc, body);
        let builder_mode = accum.has_builder;
        // Graph names stay on `spec_segments` so `.jitstats` /
        // snapshots do not move. Call resolution uses `spec.segments`.
        let graph_name = spec_segments(llbc, fd, &spec.name).join("::");
        let cache_key = crate::front::repr_binding::BindingCacheKey {
            fn_id: spec.fn_id,
            leaf: spec.spec.leaf.clone(),
            bindings: spec.bindings.clone(),
        };
        if let Some(cached) = self
            .state
            .binding_graphs
            .borrow_mut()
            .take_finished_graph(&cache_key)
        {
            return Some(cached);
        }
        let mut graph = match lower_unstructured_with_defining_crate_cache(
            llbc,
            fd,
            body,
            static_addrs,
            jitdriver_receiver_roots,
            struct_field_attrs,
            struct_fields,
            self.state.struct_layouts.clone(),
            dont_look_inside,
            specialize_memo,
            oopspec_fns,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            inline_variant_fields,
            builder_mode,
            &accum,
            root_stack,
            Some(spec_queue),
            true,
            Some(graph_name.clone()),
            Some(value_type_by_id),
            Some(&self.state.string_return_classes),
            Some(&self.state.defining_crate_body_by_fun_id),
            self.state.cross_crate(),
            Some(&self.state.gc_root_effects),
            &self.state.func_hints,
            spec.bindings.clone(),
            Some(&self.state.binding_graphs),
            spec.spec.leaf.clone(),
            Some((
                spec.spec.types.as_slice(),
                spec.spec.const_generics.as_slice(),
            )),
        ) {
            Ok(g) => finish_lowered_fun_decl_graph(g, fd, llbc),
            Err(e) => {
                if record_skip {
                    skipped
                        .borrow_mut()
                        .push((spec.name.clone(), e.to_string()));
                }
                return None;
            }
        };
        graph.name = graph_name;
        {
            let mut cache = self.state.binding_graphs.borrow_mut();
            cache.insert_in_progress(cache_key.clone(), Some(spec.spec.clone()));
            cache.store_finished(
                cache_key,
                graph.return_binding.clone(),
                None,
                graph.impossible_union,
            );
        }
        Some(graph)
    }
}

/// A clause specialization as declared: the header of its generic
/// funcobj under the specialized signature, the path its call sites name,
/// and the substituted body its graph is built from.
pub(crate) struct DeclaredSpec {
    pub(crate) header: SemanticFunctionHeader,
    pub(crate) body: std::rc::Rc<SpecBody>,
    dont_look_inside: bool,
}

/// What a clause specialization's graph is built from.
pub(crate) struct SpecBody {
    name: String,
    /// Specialize key besides BindingKey (`FunctionDesc.cachedgraph`).
    pub(crate) spec: crate::front::repr_binding::SpecIdentity,
    segments: Vec<String>,
    body: majit_charon_reader::ullbc::Unstructured,
    pub(crate) fn_id: u64,
    pub(crate) bindings: crate::front::repr_binding::BindingKey,
}

impl DeclaredSpec {
    /// Assemble the `SemanticFunction` around the specialization's graph
    /// handle. `FunctionDesc.cachedgraph` returns the specialized graph of
    /// the same function object, so the copy keeps `_jit_look_inside_`:
    /// `look_inside_graph` reads that hint off the callee.
    pub(crate) fn into_semantic(
        self,
        graph: crate::model::LazyGraph,
    ) -> crate::front::semantic::SemanticFunction {
        let mut lowered = self.header.into_semantic(graph);
        if self.dont_look_inside && !lowered.hints.iter().any(|hint| hint == "dont_look_inside") {
            lowered.hints.push("dont_look_inside".to_string());
        }
        lowered
    }
}

impl DeclaredSpec {
    /// The funcobj under the path the specialization's call sites name,
    /// with the stamps its registration carries. Harvest is the display
    /// spelling; identity is `header.call_segments` from this spec's own
    /// FunDecl (`Bookkeeper.getdesc`).
    #[cfg(any(test, feature = "mir-frontend"))]
    pub(crate) fn into_declared(
        self,
        graph: crate::model::LazyGraph,
    ) -> Vec<crate::codewriter::call::DeclaredFuncObj> {
        let harvest = crate::parse::CallPath::from_segments(self.body.segments.iter().cloned());
        let unique = if self.header.call_segments.is_empty() {
            None
        } else {
            Some(crate::parse::CallPath::from_segments(
                self.header.call_segments.iter().cloned(),
            ))
        };
        let lowered = self.into_semantic(graph);
        let graph = lowered.lazy_graph().clone();
        let transform = crate::codewriter::call::GraphTransform {
            return_type: lowered.return_type,
            return_class_root: lowered.return_class_root,
            return_can_be_none: lowered.return_can_be_none,
            return_result_layout: graph.header().return_result_layout,
            hints: lowered.hints,
        };
        let mut declared = vec![crate::codewriter::call::DeclaredFuncObj {
            path: harvest.clone(),
            graph: graph.clone(),
            transform: transform.clone(),
        }];
        if let Some(unique) = unique {
            if unique != harvest {
                declared.push(crate::codewriter::call::DeclaredFuncObj {
                    path: unique,
                    graph,
                    transform,
                });
            }
        }
        declared
    }
}

impl CrateLoweringState {
    #[cfg(test)]
    pub(crate) fn dont_look_inside_contains(&self, key: &str) -> bool {
        self.dont_look_inside.contains(key)
    }

    /// The program.
    ///
    /// The program takes the tables only it reads. `known_trait_names`,
    /// `struct_field_attrs`, and `struct_fields` are copied: a body
    /// lowered after this still reads them.
    pub(crate) fn finish(
        &self,
        functions: Vec<crate::front::semantic::SemanticFunction>,
    ) -> crate::front::semantic::SemanticProgram {
        let known_trait_names = self.known_trait_names.clone();
        let struct_field_attrs = self.struct_field_attrs.clone();
        let struct_fields = self.struct_fields.clone();
        let CrateExports {
            known_struct_names,
            enum_variant_by_discriminant,
            struct_origins,
            exact_layouts,
            struct_ids,
        } = self.exports.take();
        let atomic_load_decls = self.atomic_load_decls.take();
        crate::front::semantic::SemanticProgram {
            functions,
            harvested_hints: std::collections::HashMap::new(),
            known_struct_names,
            known_trait_names,
            struct_fields,
            // Immutable-field tracking depends on `#[majit_macros::immutable]`
            // attribute serialization that Charon does not currently surface
            // (the `attributes` array carries DocComment / Outer but not our
            // proc-macro hints).
            immutable_fields: std::collections::HashMap::new(),
            freeze_classes: std::collections::HashMap::new(),
            raw_alloc_flavor_structs: self.raw_alloc_flavor_structs.clone(),
            elidable_result_tuples: std::collections::HashSet::new(),
            exception_class_hints: self.exception_class_hints.clone(),
            enum_variant_by_discriminant,
            struct_origins,
            struct_field_attrs,
            exact_layouts,
            struct_ids,
            // Populated post-build in `build_semantic_program_via_active_frontend`
            // (it iterates the full LLBC set).
            unsafe_fn_stubs: Vec::new(),
            fun_decl_identity_aliases: Vec::new(),
            foreign_opaque_method_externals: Vec::new(),
            atomic_load_decls,
            fnptr_field_families: Vec::new(),
            inherited_trait_defaults: Vec::new(),
            struct_layouts: self.struct_layouts.clone(),
            residual_fn_catalog: Vec::new(),
        }
    }
}

fn build_semantic_program_from_llbc_with_static_addrs_filtered(
    llbc: &Llbc,
    loaded_llbcs: &[&Llbc],
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    module_filter: Option<&std::collections::HashSet<String>>,
    function_filter: Option<&std::collections::HashSet<String>>,
    cross_tombstoned_leaves: &std::collections::HashSet<String>,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    prior_struct_fields: &[&crate::front::semantic::StructFieldRegistry],
) -> Result<crate::front::semantic::SemanticProgram, LowerError> {
    let skips = LoweringSkips::default();
    let gc_struct_ids = harvest_declared_gc_facts(llbc).gc_struct_ids();
    let mut state = CrateLoweringState::new(
        llbc,
        cross_tombstoned_leaves,
        std::collections::HashMap::new(),
        skips.clone(),
        &gc_struct_ids,
        &std::collections::HashSet::new(),
        module_filter,
        function_filter,
        struct_layouts,
        prior_struct_fields,
    );
    for loaded in loaded_llbcs {
        state.note_loaded_crate_bodies(loaded);
    }
    let functions = CrateLowering::new(llbc, static_addrs, jitdriver_receiver_roots, &state)
        .lower_all(module_filter, function_filter);
    let program = state.finish(functions);
    report_lowering_skips(&skips);
    Ok(program)
}

/// The declarations whose body did not lower, across every crate, in the
/// order they were built. A body is built when something first asks for it,
/// so the log is complete only once the pipeline has built every body it
/// will; [`report_lowering_skips`] reads it then.
pub(crate) type LoweringSkips = std::rc::Rc<std::cell::RefCell<Vec<(String, String)>>>;

/// Report the logged lowering skips.
pub(crate) fn report_lowering_skips(skips: &LoweringSkips) {
    let skipped = skips.borrow();
    // Coverage gate. Every `skipped` entry is a function whose MIR shape
    // the driver could not lower — already after the reverse-postorder
    // retry in `lower_fun_decl`. The tracked gaps are exactly the shapes
    // `is_known_lowering_gap` recognises; its arms are the only statement
    // of that set that cannot go stale. One of them, an "uninitialised local
    // read" that even RPO could not bind, needs a genuine loop-carried def.
    // PRE-EXISTING-ADAPTATION: unlike flowcontext.py
    // FlowContext.record_block, this whole-program boundary does not
    // propagate unsupported lowering. Both tracked and untracked failures
    // omit a body; surviving callers need a valid residual target/ABI.
    // The `regressions` bucket includes EVERY non-tracked skip, not only
    // result-exception-lowering declines. #346 retires this fallback after
    // ordinary lowering handles the reachable closure; check.py remains
    // necessary but is not a proof that every omitted body is safe.
    if !skipped.is_empty() {
        let (tracked, regressions): (Vec<_>, Vec<_>) = skipped
            .iter()
            .partition(|(_, msg)| is_known_lowering_gap(msg));
        if std::env::var("MAJIT_MIR_FRONTEND_DEBUG").is_ok() && !tracked.is_empty() {
            eprintln!(
                "[mir-frontend] {} function(s) skipped via a shape \
                 `is_known_lowering_gap` recognises; the per-function \
                 message below names which one, and all degrade to a \
                 residual call:",
                tracked.len()
            );
            for (name, msg) in tracked.iter().take(20) {
                eprintln!("  {name}: {msg}");
            }
        }
        if !regressions.is_empty() {
            let mut detail = String::new();
            for (name, msg) in &regressions {
                detail.push_str(&format!("\n  - {name}: {msg}"));
            }
            // Report untracked body omissions too. No corresponding
            // exception-to-residual catch exists in upstream
            // ExceptionTransformer.transform_completely.
            eprintln!(
                "[mir-coverage] {} function(s) with an unrecognised MIR shape \
                 omitted; callers require a registered ABI-compatible residual; \
                 shape-coverage gap:{detail}",
                regressions.len()
            );
        }
    }
}

/// Why [`CrateLowering::build_decl`] produced no function.
pub(crate) enum DeclBuildError {
    /// The declaration carries no `Unstructured` body.
    NoBody,
    /// The body did not lower.
    Lower { name: String, error: LowerError },
}

/// FunDecl the annotator pending id names. Charon corpora index
/// `fun_decls` by `def_id`; a fixture may store the same id at another
/// slot, so a miss walks `iter_fun_decls`.
fn fun_decl_by_def_id(llbc: &Llbc, fn_id: u64) -> Option<&FunDecl> {
    llbc.fn_by_id(fn_id)
        .or_else(|| llbc.iter_fun_decls().find(|fd| fd.def_id == fn_id))
}

/// Harvest-quality Unstructured body: identity rewrite, unreachable
/// drop, root-close / vec-drop elaboration, then shadow-stack erase.
fn prepare_fun_decl_unstructured(
    llbc: &Llbc,
    fd: &FunDecl,
    root_stack: &RootStackState,
    always_inline: &std::collections::HashSet<String>,
) -> Result<Unstructured, DeclBuildError> {
    let Some(body) = unstructured_body_for_decl(llbc, fd) else {
        return Err(DeclBuildError::NoBody);
    };
    Ok(prepare_unstructured_body(
        llbc,
        fd,
        body,
        root_stack,
        always_inline,
    ))
}

/// [`prepare_fun_decl_unstructured`] over an already-projected body.
/// `FunctionDesc.cachedgraph` copies use this so a specialized graph
/// loses its root bracket the same way the template does.
fn prepare_unstructured_body(
    llbc: &Llbc,
    fd: &FunDecl,
    mut body: Unstructured,
    root_stack: &RootStackState,
    always_inline: &std::collections::HashSet<String>,
) -> Unstructured {
    clear_unreachable_blocks(llbc, &mut body);
    elaborate_drops(llbc, &mut body);
    shadow_stack_erase::erase_or_keep_with_root_stack(fd, body, llbc, root_stack, &|cfd| {
        crate::front::llbc_hints::fun_decl_has_harvested_hint(llbc, cfd, always_inline)
    })
}

/// A declaration's crate-stripped module path and bare leaf name. Each
/// SemanticFunction is keyed by the leaf plus a separate `module_path` so
/// `lib.rs`'s `register_function_graph_alias` walks
/// `{bare, crate::*, pyre_*::*}` correctly and the portal lookup in
/// `register_configured_jitdrivers` (`["eval_loop_jit"]`) resolves.
fn fun_decl_name_path_is_host_env(fd: &FunDecl) -> bool {
    let path = fd.item_meta.name_path_str();
    let segments: Vec<String> = path
        .split("::")
        .filter(|segment| !segment.is_empty())
        .map(str::to_string)
        .collect();
    if crate::flowspace::model::host_env_callable(&segments).is_some() {
        return true;
    }
    let dotted: Vec<String> = path
        .replace("::", ".")
        .split('.')
        .filter(|segment| !segment.is_empty())
        .map(str::to_string)
        .collect();
    crate::flowspace::model::host_env_callable(&dotted).is_some()
}

pub(crate) fn decl_module_path_and_name(fd: &FunDecl) -> (String, String) {
    let stripped = fd.item_meta.name_path_stripped();
    match stripped.rsplit_once("::") {
        Some((module, leaf)) => (module.to_string(), leaf.to_string()),
        None => (String::new(), stripped.to_string()),
    }
}

/// FunDecl `name_path` segments, including the crate root.
/// `name_path_stripped` / `spec_segments` drop that root, so a two-segment
/// `jit::leaf` harvest is a bare leaf and misses [`is_host_env_jit_path`].
fn fun_decl_name_path_segs(fd: &FunDecl) -> Vec<String> {
    fd.item_meta
        .name_path_str()
        .split("::")
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn fun_decl_matches_jit_path(fd: &FunDecl, pred: fn(&[String]) -> bool) -> bool {
    let segs = fun_decl_name_path_segs(fd);
    pred(&segs)
        || crate::local_crates::strip_alias_crate_prefix(&segs)
            .as_deref()
            .is_some_and(pred)
}

/// `rlib/jit.py` `ConditionalCallEntry` named by the FunDecl's real
/// path (`majit_rlib::jit::<leaf>`), or the local-crate-stripped
/// `jit::<leaf>` when `majit_rlib` is a seeded local crate.
fn fun_decl_is_jit_conditional_call(fd: &FunDecl) -> bool {
    fun_decl_matches_jit_path(fd, crate::flowspace::model::is_jit_conditional_call_path)
}

/// `rlib/jit.py` oopspec / hint / marker FunDecl (`isconstant`,
/// `isvirtual`, `we_are_jitted`, `hint`, `promote`, …). `jtransform.py`
/// `rewrite_op_direct_call` names these before `guess_call_kind` mints
/// a residual fnaddr. `Vec::new` / `Box::new` are HOST_ENV too, but
/// they are not this module.
fn fun_decl_is_host_env_jit(fd: &FunDecl) -> bool {
    fun_decl_matches_jit_path(fd, crate::flowspace::model::is_host_env_jit_path)
}

/// Harvest the crate root of a FunDecl whose body is present so
/// `free_function_alias_paths` / `canonical_dedup_key` treat a foreign
/// Transparent FunDecl the same way they treat a local one
/// (`bookkeeper.py` `Bookkeeper.getdesc` → `description.py`
/// `FunctionDesc.getuniquegraph` / `cachedgraph` → `translator.py`
/// `TranslationContext.buildflowgraph`). An Opaque FunDecl is
/// `extfunc.py` / `lloperation.py` and stays residual. Tables live on
/// the translation's `StructFieldRegistry`.
fn artefact_body_crate_notes(llbc: &Llbc) -> &(Vec<String>, Vec<(String, String)>) {
    llbc_derived(llbc).body_crate_notes.get_or_init(|| {
        let mut fields = crate::front::semantic::StructFieldRegistry::default();
        for fd in llbc.iter_local_fns() {
            note_body_crate_root_into(fd, &mut fields);
        }
        (fields.foreign_body_roots, fields.foreign_callables)
    })
}

fn apply_artefact_body_crate_notes(
    llbc: &Llbc,
    fields: &mut crate::front::semantic::StructFieldRegistry,
) {
    let (roots, callables) = artefact_body_crate_notes(llbc);
    for root in roots {
        fields.note_foreign_body_crate_root(root);
    }
    for (crate_root, stripped) in callables {
        fields.note_foreign_body_callable(crate_root, stripped);
    }
}

fn note_body_crate_root_into(
    fd: &FunDecl,
    fields: &mut crate::front::semantic::StructFieldRegistry,
) {
    if !fd.has_unstructured_body() {
        return;
    }
    let Some(NameSeg::Ident { ident: (root, _) }) = fd.item_meta.name.first() else {
        return;
    };
    fields.note_foreign_body_crate_root(root);
    let stripped = fd.item_meta.name_path_stripped().to_string();
    fields.note_foreign_body_callable(root, &stripped);
}

/// True when this FunDecl has an Unstructured body here, or another
/// loaded crate recorded one on [`StructFieldRegistry::foreign_callables`].
/// An Opaque FunDecl of another local crate is an import of a graph
/// that crate's artefact carries (`is_crate_alias_root`). An Opaque
/// FunDecl of the artefact's own crate has no graph (`extfunc.py`). A
/// harvested foreign callable is the same (`foreign_callables`).
pub(in crate::front::mir) fn fun_decl_has_body_in_loaded_crate(
    fd: &FunDecl,
    fields: Option<&crate::front::semantic::StructFieldRegistry>,
    llbc: &Llbc,
) -> bool {
    if fd.has_unstructured_body() {
        return true;
    }
    let Some(NameSeg::Ident { ident: (root, _) }) = fd.item_meta.name.first() else {
        return false;
    };
    // Charon names this artefact's items with `crate_name()`; a `"crate"`
    // root is the same artefact. Neither has a graph here.
    if crate::local_crates::is_crate_alias_root(root)
        && root != llbc.crate_name()
        && root != "crate"
    {
        return true;
    }
    let stripped = fd.item_meta.name_path_stripped().to_string();
    fields.is_some_and(|fields| {
        fields
            .foreign_callables
            .iter()
            .any(|(crate_root, path)| crate_root == root && path == &stripped)
    })
}

fn decl_fn_path(module_path: &str, name: &str) -> String {
    if module_path.is_empty() {
        name.to_string()
    } else {
        format!("{module_path}::{name}")
    }
}

/// Declaration facts of one function or clause specialization: every
/// `SemanticFunction` field but the body, plus the `graph.func` fields
/// [`SemanticFunctionHeader::into_function`] stamps onto the lowered graph.
/// Built from the declaration alone, before the body lowers.
pub(crate) struct SemanticFunctionHeader {
    name: String,
    return_type: Option<String>,
    residual_return_type: Option<String>,
    return_is_result: bool,
    return_result_layout: Option<(usize, bool)>,
    return_class_root: Option<String>,
    return_is_str: bool,
    return_interior_type: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    return_container_root: Option<String>,
    return_can_be_none: bool,
    self_ty_root: Option<String>,
    trait_impl_id: Option<u64>,
    trait_impl_identity: Option<String>,
    fun_decl_id: u64,
    module_path: String,
    hints: Vec<String>,
    trait_root: Option<String>,
    trait_qualified: Option<String>,
    returns_objectptr: bool,
    source_identity: String,
    funcobj_identity: String,
    call_segments: Vec<String>,
    harvest_segments: Vec<String>,
    module: Option<String>,
    is_closure_body: bool,
    identity: crate::model::GraphIdentity,
}

impl SemanticFunctionHeader {
    /// `name` is the bare leaf or the specialized leaf; `signature` is the
    /// declaration signature or the substituted copy. `policy_fn_path` is
    /// `module_path::<bare leaf>`, the key the hint sets use; `fn_path`
    /// stays the spec name. Both lowering loops build their header here.
    fn new(
        llbc: &Llbc,
        fd: &FunDecl,
        name: String,
        module_path: String,
        signature: &majit_charon_reader::ullbc::Signature,
        known_trait_names: &std::collections::HashSet<String>,
        dont_look_inside: &std::collections::HashSet<String>,
        elidable_residual: &std::collections::HashSet<String>,
        func_hints: &std::collections::HashMap<String, Vec<String>>,
        error_carrier: crate::ErrorCarrierSpec<'_>,
        gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
        raw_alloc_flavor_structs: &std::collections::HashSet<String>,
        tombstoned_leaves: &std::collections::HashSet<String>,
        policy_fn_path: &str,
        struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
        string_return_classes: Option<&lltype::StringReturnClasses>,
    ) -> Self {
        let self_ty_root = impl_method_owner_for_fundecl(llbc, fd).map(|(owner, _)| owner);
        let policy_leaf = policy_fn_path.rsplit("::").next().unwrap_or(policy_fn_path);
        let owner_hint_key = self_ty_root
            .as_ref()
            .map(|owner| format!("{owner}::{policy_leaf}"));
        let trait_impl_id = trait_impl_id_for_fundecl(fd);
        let trait_impl_identity = trait_impl_id
            .and_then(|id| crate::front::clause_spec::render_trait_impl(llbc, id))
            .or_else(|| {
                // Inherent non-ADT Self: the same identity `spec_segments`
                // stamps, so `CallControl.graphs_from` / `Bookkeeper.getdesc`
                // keep one graph per function object when `name_path` shares
                // `<Impl>`. `name` is the spelled leaf, so a translator
                // spec (`spec_leaf`) does not take this path.
                self_ty_root
                    .is_none()
                    .then(|| inherent_impl_callee_identity(llbc, fd, &name))
                    .flatten()
            });
        let fn_path = if module_path.is_empty() {
            name.clone()
        } else {
            format!("{module_path}::{name}")
        };
        // `GraphKey` is `(source_identity, name)`. A trait-impl whose
        // identity string failed to render must not share the inherent's
        // key or `GraphStore::insert` keeps the first body and owner-leaf
        // last-win cannot replace it (`CallControl.graphs_from` /
        // `Bookkeeper.getdesc` key on the function object).
        let source_identity = match (&self_ty_root, &trait_impl_identity, trait_impl_id) {
            (Some(owner), Some(identity), _) => {
                format!("{module_path}::{owner}::<impl {identity}>::{name}")
            }
            (Some(owner), None, Some(impl_id)) => {
                format!("{module_path}::{owner}::<Impl#{impl_id}>::{name}")
            }
            (Some(owner), None, None) => format!("{module_path}::{owner}::{name}"),
            // A non-ADT `Self` still has a trait-impl identity (trait ref
            // + Self type); keep it in the graph key so two
            // `cmp::impls::<Impl>::le` bodies do not share one
            // `FunctionDesc`.
            (None, Some(identity), _) => format!("{fn_path}::<impl {identity}>"),
            (None, None, Some(impl_id)) => format!("{fn_path}::<Impl#{impl_id}>"),
            (None, None, None) => fn_path.clone(),
        };
        let funcobj_identity = scope_owner_identity(llbc, fd);
        let call_segments = identity_segments(llbc, fd, &name);
        let harvest_segments = spec_segments(llbc, fd, &name);
        // Trait-impl methods carry the trait leaf so registration calls
        // `register_trait_method`. Inherent impls leave `trait_root` empty.
        // Trait-default bodies match the parent ident against `known_trait_names`.
        let trait_qualified = trait_impl_trait_path_for_fundecl(llbc, fd);
        let trait_root = trait_qualified
            .as_ref()
            .and_then(|p| p.rsplit("::").next())
            .map(str::to_string)
            .or_else(|| trait_default_owner_for_fundecl(fd, known_trait_names));
        let returns_objectptr = output_type_is_objectptr(&signature.output, llbc);
        // `dont_look_inside` / `elidable` callees and every trait-method
        // member of an indirect-call row stamp FUNC.RESULT.
        // A `repr(transparent)` scalar wrapper is that word.
        // Aggregate `"ref"` results stay unstamped. A unit `()` is the
        // empty-tuple ADT and is stamped void so
        // `finalize_rewritten_graph_to_jitcode`'s `declared=='v' && cfg=='r'`
        // gate can run `widen_unit_return_to_void` (`call.py FUNC.RESULT`,
        // `jtransform.py rewrite_call`).
        // A declaration of the `BuiltinCodeFn` pointer type is a member of
        // that indirect-call family, so it stamps the pointer type's RESULT
        // for the same reason a trait-method member does.
        // Harvest keys the owner-qualified path when `name_path` is the
        // non-injective `<Impl>::leaf` spelling (`llbc_hints`
        // `fun_decl_hint_keys`). A spec copy's own path is not in the
        // harvested sets; the declaration's tokens sit on `policy_fn_path`
        // and on `{self_ty_root}::{bare leaf}`.
        let harvested_hint = |set: &std::collections::HashSet<String>| {
            owner_hint_key
                .as_deref()
                .is_some_and(|key| set.contains(key))
                || set.contains(&fn_path)
                || set.contains(policy_fn_path)
        };
        let stamp_return_token = harvested_hint(dont_look_inside)
            || harvested_hint(elidable_residual)
            || trait_root.is_some()
            || fun_decl_is_builtin_code_fn(fd, llbc);
        // A spec copy's own path is not in the harvested sets. Copy the
        // declaration's residual markers onto this graph so registration and
        // `look_inside_graph` keep the same status. `_jit_unroll_safe_` and
        // the other `_jit_*_` tokens are keyed by `policy_fn_path`, not by
        // the `__spec_` leaf. A loopy copy without `unroll_safe` is declined
        // and the call residualizes at a symbolic fnaddr.
        let mut hints = Vec::new();
        if policy_fn_path != fn_path {
            if harvested_hint(dont_look_inside) {
                hints.push("dont_look_inside".to_string());
            }
            if harvested_hint(elidable_residual) {
                hints.push("elidable".to_string());
            }
        }
        let signature_token = dont_look_inside_return_token(
            &signature.output,
            llbc,
            error_carrier,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        let residual_return_type = signature_token.clone();
        let return_is_result = crate::front::result_exc::tyref_is_result(&signature.output, llbc)
            && crate::front::result_exc::result_exc_projected_ok(
                &signature.output,
                llbc,
                error_carrier,
            )
            .is_none();
        let return_result_layout = tyref_call_result_layout(&signature.output, llbc, error_carrier);
        let mut return_is_str =
            dont_look_inside_return_is_str(&signature.output, llbc, error_carrier);
        let return_container_root = dont_look_inside_return_container_root(
            &signature.output,
            llbc,
            error_carrier,
            gc_struct_ids,
            struct_fields,
        );
        // `dont_look_inside_return_token` spells a raw address word as
        // `i64` (`history.py` `getkind` of `Ptr`): a primitive scalar
        // pointer, or a declared-Raw ADT pointer
        // (`raw_ptr_node_is_declared_raw` / `declared_raw_adt_node`), and
        // a pair-slice as `u64`. `scalar_result_token` matches those
        // spellings, including `"()"` so a `fn(...) -> ()` graph declares
        // `FUNC.RESULT = Void`. A looked-inside `IntArray::as_slice` /
        // `fsencode_bytes_w` lowers to a GcArray (`rlist.py` `ll_items`,
        // `rstr.py` `Array(Char)`); CFG kind is `ref`. `llmemory.py` `GCREF` is
        // `Ptr(GcOpaqueType)` so `getkind` is `'ref'`; stamp that token on
        // look-inside graphs too (`call.py` `FUNC.RESULT`). Ordinary
        // looked-inside aggregate graphs keep FUNC.RESULT unstamped so
        // `func_result_kind` follows the CFG (`flatten.py` `make_return`).
        // Residual and trait-method callees take `stamp_return_token` and
        // keep the token, so a stub matches the call result.
        // A clause-spec copy may substitute a signature whose output
        // no longer looks like the empty-tuple ADT; the FunDecl's own
        // output is still unit. Either one is `FUNC.RESULT = void`.
        // A unit-return function whose unique `&mut` IntegerRepr argument
        // is in-out of that word (`rint.py` `IntegerRepr`): FUNC.RESULT is
        // that word. Residual stays the unit token so a body that does
        // not lower still residualizes as Void. `declared_graph_result_type`
        // prefers `return_type`, so residual `"()"` does not paint Void
        // over a looked-inside graph (and `bind_unit_return_annotation`
        // does not bind s_None over the hasher word).
        let mut_integer_newtype_inout =
            sig_mut_integer_newtype_inout(llbc, &signature.output, &signature.inputs)
                || sig_mut_integer_newtype_inout(llbc, &fd.signature.output, &fd.signature.inputs);
        let return_type = if mut_integer_newtype_inout {
            Some("i64".to_string())
        } else if is_unit_type(&signature.output, llbc) || is_unit_type(&fd.signature.output, llbc)
        {
            Some("()".to_string())
        } else if stamp_return_token {
            signature_token
        } else if signature_token.as_deref().is_some_and(scalar_result_token)
            && !output_is_raw_address_word(
                &signature.output,
                llbc,
                error_carrier,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )
            && !output_is_pair_slice(&signature.output, llbc, error_carrier)
            && dont_look_inside_return_container_root(
                &signature.output,
                llbc,
                error_carrier,
                gc_struct_ids,
                struct_fields,
            )
            .is_none()
        {
            signature_token
        } else if signature_token.as_deref()
            == Some(crate::translator::rtyper::cutover::GCREF_RETURN_TYPE)
        {
            signature_token
        } else if signature_token
            .as_deref()
            .is_some_and(|s| s.starts_with("raw:") && s.len() > 4)
        {
            // `history.py` `getkind` of a raw `Ptr` is `'int'`. Stamp
            // FUNC.RESULT on look-inside graphs too (`call.py`
            // `RESULT == FUNC.RESULT`) so a frontend Ref dest rewrites
            // to `inline_call_*_i`.
            signature_token
        } else {
            None
        };
        let return_class_root = dont_look_inside_return_class_root(
            &signature.output,
            llbc,
            error_carrier,
            tombstoned_leaves,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        let return_payload = crate::front::result_exc::result_exc_projected_ok(
            &signature.output,
            llbc,
            error_carrier,
        );
        let return_interior_type = gcarray_item_pointer_concretetype(
            return_payload.as_ref().unwrap_or(&signature.output),
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        let return_can_be_none = dont_look_inside_return_can_be_none(
            &signature.output,
            llbc,
            error_carrier,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        );
        // `GraphStamp::apply` overwrites `finish()`'s `return_is_str`.
        // `rstr.py` `StringRepr.lowleveltype` is `Ptr(STR)` whether or
        // not the JIT enters (`policy.py` `JitPolicy.look_inside_graph`
        // never changes representation). An entered function returns STR
        // from its jitcode. An unentered function has no jitcode, so this
        // stamp is the caller's view only. Residual native ABI is still
        // rust-heap `String`; `handle_residual_call` converts once
        // (`lowlevel_string.rs` `jit_ll_str_from_rust_string`). Keep
        // `return_class_root` as the rust-heap header so that conversion
        // can tell native `String` from an already-STR `Utf8Str*` residual.
        if !return_is_str
            && fun_decl_string_return_is_ll_str_identity(
                llbc,
                fd,
                error_carrier,
                dont_look_inside,
                string_return_classes,
            )
        {
            return_is_str = true;
        }
        // The funcobj's own `_jit_*_` attributes: `graph.func` carries them
        // to `look_inside_graph` and the BFS, so the first registration
        // already sees `unroll_safe`. A spec copy misses `fn_path` in the
        // harvested map; the declaration's tokens are under `policy_fn_path`.
        if harvested_hint(dont_look_inside) && !hints.iter().any(|hint| hint == "dont_look_inside")
        {
            hints.push("dont_look_inside".to_string());
        }
        let own_hints = owner_hint_key
            .as_ref()
            .and_then(|key| func_hints.get(key))
            .or_else(|| func_hints.get(&fn_path))
            .or_else(|| func_hints.get(policy_fn_path));
        if let Some(own) = own_hints {
            for hint in own {
                if hint != "register_external" && !hints.contains(hint) {
                    hints.push(hint.clone());
                }
            }
        }
        if crate::front::llbc_hints::harvested_registered_external(fd, func_hints) {
            hints.push("register_external".to_string());
        }
        SemanticFunctionHeader {
            name,
            return_type,
            residual_return_type,
            return_is_result,
            return_result_layout,
            return_class_root,
            return_is_str,
            return_interior_type,
            return_container_root,
            return_can_be_none,
            self_ty_root,
            trait_impl_id,
            trait_impl_identity,
            fun_decl_id: fd.def_id,
            module_path,
            hints,
            trait_root,
            trait_qualified,
            returns_objectptr,
            source_identity,
            funcobj_identity,
            call_segments,
            harvest_segments,
            module: fundecl_module(fd),
            is_closure_body: fun_decl_is_closure_body(llbc, fd),
            identity: graph_identity_of_fun_decl(llbc, fd),
        }
    }

    /// A `Clause` has no single `TraitConst` value.
    ///
    /// `resolved_trait_const_op` folds a selected impl's const to the
    /// literal `history.getkind` banks as `int`. A clause stays the
    /// `__trait_const` string, and `emit_constant` types that call `ref`.
    /// `CallControl.getcalldescr` raises when the word is passed for a
    /// `usize` parameter. Stamp `dont_look_inside` (`rlib/jit.py`
    /// `dont_look_inside` sets `_jit_look_inside_ = False`) so
    /// `policy.py` `look_inside_graph` keeps the template out of the
    /// jitcode closure. A copy that folded the const has no sentinel and
    /// stays look-inside. An explicit `jit_look_inside` wins.
    ///
    /// The eager `build_decl` path stamps the header, and `GraphStamp::apply`
    /// copies it onto the body. The on-demand path snapshots the header
    /// before the body exists (`GraphBodyProvider`), so that body is stamped
    /// by `stamp_unresolved_trait_const_residual` after it is lowered.
    fn residualize_unresolved_trait_const(&mut self, graph: &crate::model::FunctionGraph) {
        if unresolved_trait_const_needs_residual(&self.hints, graph) {
            self.hints.push("dont_look_inside".to_string());
        }
    }

    /// Stamp the header onto the lowered body and assemble the
    /// `SemanticFunction`.
    fn into_function(
        self,
        graph: crate::model::FunctionGraph,
    ) -> crate::front::semantic::SemanticFunction {
        let graph = self.graph_stamp().apply(graph);
        self.into_semantic(crate::model::LazyGraph::built(graph))
    }

    /// What the header stamps onto the funcobj's lowered body.
    pub(crate) fn graph_stamp(&self) -> GraphStamp {
        GraphStamp {
            owner_root: self.self_ty_root.clone(),
            source_identity: self.source_identity.clone(),
            funcobj_identity: self.funcobj_identity.clone(),
            func_identity_path: if self.call_segments.is_empty() {
                None
            } else {
                Some(std::rc::Rc::new(crate::parse::CallPath::from_segments(
                    self.call_segments.iter().cloned(),
                )))
            },
            fun_decl_id: self.fun_decl_id,
            identity: self.identity.clone(),
            module: self.module.clone(),
            hints: self.hints.clone(),
            return_type: self.return_type.clone(),
            residual_return_type: self.residual_return_type.clone(),
            return_is_result: self.return_is_result,
            return_result_layout: self.return_result_layout,
            return_class_root: self.return_class_root.clone(),
            return_is_str: self.return_is_str,
            return_interior_type: self.return_interior_type.clone(),
            return_container_root: self.return_container_root.clone(),
            return_can_be_none: self.return_can_be_none,
            is_closure_body: self.is_closure_body,
        }
    }

    /// Assemble the `SemanticFunction` around the funcobj's graph handle.
    pub(crate) fn into_semantic(
        self,
        graph: crate::model::LazyGraph,
    ) -> crate::front::semantic::SemanticFunction {
        crate::front::semantic::SemanticFunction {
            name: self.name,
            graph,
            return_type: self.return_type,
            return_class_root: self.return_class_root,
            return_can_be_none: self.return_can_be_none,
            self_ty_root: self.self_ty_root,
            trait_impl_id: self.trait_impl_id,
            trait_impl_identity: self.trait_impl_identity,
            fun_decl_id: Some(self.fun_decl_id),
            funcobj_identity: Some(self.funcobj_identity),
            call_segments: self.call_segments,
            harvest_segments: self.harvest_segments,
            harvest_aliases: Vec::new(),
            module_path: self.module_path,
            hints: self.hints,
            trait_root: self.trait_root,
            trait_qualified: self.trait_qualified,
            returns_objectptr: self.returns_objectptr,
        }
    }
}

/// `policy.py` `look_inside_graph` reads `_jit_look_inside_` first, so an
/// explicit hint already decides and a later `dont_look_inside` must not
/// override it.
fn look_inside_hint_is_set(hint: &str) -> bool {
    hint == "dont_look_inside" || hint.starts_with("jit_look_inside")
}

/// The lowered body still passes the unresolved `TraitConst` sentinel and
/// no `_jit_look_inside_` hint has already decided.
fn unresolved_trait_const_needs_residual(hints: &[String], graph: &FunctionGraph) -> bool {
    graph_calls_unresolved_trait_const(graph)
        && graph.func.jit_look_inside.is_none()
        && !hints.iter().any(|hint| look_inside_hint_is_set(hint))
}

/// Stamp `residualize_unresolved_trait_const` onto a body whose header
/// was snapshotted before the body existed. `policy.py`
/// `look_inside_graph` reads the hint off the built graph.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn stamp_unresolved_trait_const_residual(graph: &mut FunctionGraph) {
    if unresolved_trait_const_needs_residual(&graph.hints, graph) {
        graph.push_hint("dont_look_inside");
    }
}

/// The body still passes the unresolved `TraitConst` sentinel
/// (`emit_constant`'s `Call(["__str_const", "__trait_const"])`).
fn graph_calls_unresolved_trait_const(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                return false;
            };
            segments.len() == 2 && segments[0] == "__str_const" && segments[1] == "__trait_const"
        })
    })
}

/// The header facts a funcobj's lowered body carries: `graph.func` and the
/// identity [`crate::model::FunctionGraph::graph_key`] reads.
pub(crate) struct GraphStamp {
    owner_root: Option<String>,
    source_identity: String,
    funcobj_identity: String,
    func_identity_path: Option<std::rc::Rc<crate::parse::CallPath>>,
    fun_decl_id: u64,
    identity: crate::model::GraphIdentity,
    module: Option<String>,
    hints: Vec<String>,
    /// `funcptr._obj.TO.RESULT` from the LLBC signature. `GraphTransform`
    /// stamps the same token at registration; the graph itself has to
    /// carry it so `declared_result_type_for_*` can read Void for `()`.
    return_type: Option<String>,
    residual_return_type: Option<String>,
    return_is_result: bool,
    /// Physical ABI of `FUNC.RESULT` when it is a narrow integer
    /// (`descr.py get_call_descr`). Stored beside `return_type` because
    /// a fieldless enum residual token is `"i64"`.
    return_result_layout: Option<(usize, bool)>,
    return_class_root: Option<String>,
    return_is_str: bool,
    return_interior_type: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    return_container_root: Option<String>,
    return_can_be_none: bool,
    is_closure_body: bool,
}

impl GraphStamp {
    /// Header stamp already applied to a published declaration graph
    /// (`into_function` / `lower_spec`). Reconstructs it so a later
    /// processblock graph can take the same `apply`.
    pub(crate) fn from_graph(graph: &crate::model::FunctionGraph) -> Self {
        Self {
            owner_root: graph.owner_root.clone(),
            source_identity: graph.source_identity.clone().unwrap_or_default(),
            funcobj_identity: graph.funcobj_identity.clone().unwrap_or_default(),
            func_identity_path: graph.func_identity_path.clone(),
            fun_decl_id: graph.fun_decl_id.unwrap_or(0),
            identity: graph.identity.clone(),
            module: graph.func.module.clone(),
            hints: graph.hints.clone(),
            return_type: graph.return_type.clone(),
            residual_return_type: graph.residual_return_type.clone(),
            return_is_result: graph.return_is_result,
            return_result_layout: graph.return_result_layout,
            return_class_root: graph.return_class_root.clone(),
            return_is_str: graph.return_is_str,
            return_interior_type: graph
                .block(graph.returnblock)
                .inputargs
                .first()
                .and_then(|var| var.concretetype()),
            return_container_root: graph.return_container_root.clone(),
            return_can_be_none: graph.return_can_be_none,
            is_closure_body: graph.func.is_closure_body,
        }
    }

    pub(crate) fn apply(&self, graph: crate::model::FunctionGraph) -> crate::model::FunctionGraph {
        let graph = match &self.owner_root {
            Some(owner) => graph.with_owner_root(owner.clone()),
            None => graph,
        };
        let mut graph = graph
            .with_source_identity(self.source_identity.clone())
            .with_funcobj_identity(self.funcobj_identity.clone())
            .with_graph_identity(self.identity.clone())
            .with_fun_decl_id(self.fun_decl_id);
        if let Some(path) = self.func_identity_path.clone() {
            graph.func_identity_path = Some(path);
        }
        graph.func.module = self.module.clone();
        if !self.hints.is_empty() {
            crate::front::llbc_hints::merge_hints_into_graph(&mut graph, &self.hints);
        }
        // A unit `()` graph is already stamped void by
        // `declared_result_is_unit`. Keep that over a later
        // non-void header token (a spec copy whose substituted output is
        // coloured Ref).
        if graph.return_type.as_deref() != Some("()") {
            if let Some(rt) = &self.return_type {
                graph.return_type = Some(rt.clone());
            }
        }
        graph.residual_return_type = self.residual_return_type.clone();
        graph.return_is_result = self.return_is_result;
        graph.return_result_layout = self.return_result_layout;
        graph.return_class_root = self.return_class_root.clone();
        graph.return_is_str = self.return_is_str;
        if let Some(ty) = &self.return_interior_type
            && let Some(var) = graph.block(graph.returnblock).inputargs.first()
        {
            var.set_concretetype(Some(ty.clone()));
        }
        graph.return_container_root = self.return_container_root.clone();
        graph.return_can_be_none = self.return_can_be_none;
        graph.func.is_closure_body = self.is_closure_body;
        graph
    }
}

fn should_lower_module(
    module_filter: Option<&std::collections::HashSet<String>>,
    module_path: &str,
) -> bool {
    let Some(module_filter) = module_filter else {
        return true;
    };
    if module_filter.iter().any(|root| {
        module_path == root
            || module_path
                .strip_prefix(root)
                .is_some_and(|rest| rest.starts_with("::"))
    }) {
        return true;
    }
    // A fixture's `module_paths` names the interpreter/JIT roots it wants
    // to analyze.  Keep shared helper crates/modules available because
    // opcode graphs routinely call into `pyre_object`, `error`,
    // `baseobjspace`, etc.; only skip unrequested built-in extension modules
    // under `pyre_interpreter::module::*`, whose large dispatch/register
    // bodies are not part of the JIT portal closure.
    !(module_path == "module" || module_path.starts_with("module::"))
}

/// Leaf-name allowlist companion to [`should_lower_module`].
///
/// `None` lowers every name the module gate admitted — the production
/// pipeline's shape, where the entry-point closure rather than a name list
/// decides what matters.
/// An entry is either a leaf name, which admits that leaf in every admitted
/// module, or the crate-relative path `name_path_stripped` spells, which
/// admits only that path.
fn should_lower_function(
    function_filter: Option<&std::collections::HashSet<String>>,
    name: &str,
    path: &str,
) -> bool {
    function_filter.is_none_or(|names| names.contains(name) || names.contains(path))
}

/// The `__pos_N` rows and attribute shells of the positional aggregate
/// `shape` (`Tuple<A,B>` / `Array<T;N>`), read off its spelling: one field
/// per item, as `rtuple.py TupleRepr` lays out `TUPLE_TYPE`. `None` for a
/// name that spells no shape, and for the empty tuple.
///
/// RPython makes one distinct `GcStruct('tupleN', item0, item1, ...)` per
/// [`SomeTuple`] representation when the rtyper first asks for its repr
/// (`rtuple.py`). Charon has no `TypeDecl` row for Rust's built-in
/// tuple/array aggregate, and `front::mir` spells the complete
/// `Tuple<T,...>` / `Array<T;N>` shape on the synthetic constructor and its
/// `__pos_N` fields, so every lookup that names a shape derives it from the
/// spelling. Each full shape has its own [`StructId`]
/// (`positional_shape_id`): item type and arity are part of its low-level
/// allocation identity.
pub(crate) fn positional_shape_metadata(
    shape: &str,
) -> Option<(
    Vec<crate::front::semantic::FieldRow>,
    Vec<(String, ValueType)>,
)> {
    if !majit_ir::descr::is_shaped_tuple_name(shape)
        && !majit_ir::descr::is_shaped_array_name(shape)
    {
        return None;
    }
    let items = if let Some(inner) = shape
        .strip_prefix("Tuple<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        split_top_level_type_args(inner)
    } else {
        let (item, len) = shaped_array_parts(shape)?;
        vec![item; len]
    };
    if items.is_empty() && majit_ir::descr::is_shaped_tuple_name(shape) {
        return None;
    }
    {
        // A pair-slice item is its pointer word under `__pos_N` and its
        // length word under `pair_len_field_name`.
        let pair_items: Vec<bool> = items
            .iter()
            .map(|ty| {
                majit_ir::descr::is_shaped_tuple_name(shape)
                    && (spelling_pair_field_kind(ty).is_some()
                        || majit_ir::descr::is_shared_u8_slice_spelling(ty))
            })
            .collect();
        let attrs: Vec<(String, ValueType)> = items
            .iter()
            .enumerate()
            .flat_map(|(index, ty)| {
                let name = format!("__pos_{index}");
                if pair_items[index] {
                    let len = pair_len_field_name(&name);
                    return vec![(name, ValueType::Unsigned), (len, ValueType::Unsigned)];
                }
                vec![(name, tuple_field_value_type(ty))]
            })
            .collect();
        // `TupleRepr` stores an instance-valued item as one GC pointer.  The
        // type renderer strips Rust references for nominal class lookup, so a
        // shaped tuple can arrive as `Tuple<Union,Union>` even when its two
        // SSA items are refs.  Do not then reinterpret those rows as two
        // embedded 16-byte structs: the FORCE attribute already records the
        // translated item repr as `Ref`, and the low-level tuple field must
        // use that same pointer repr.  Scalar/float/string rows keep their
        // existing specialized spelling. An inline `[T; N]` item is that
        // array's bytes (`positional_field_type`), not a pointer to it.
        let rows: Vec<crate::front::semantic::FieldRow> = items
            .iter()
            .enumerate()
            .flat_map(|(index, ty)| {
                let name = format!("__pos_{index}");
                if pair_items[index] {
                    let len = pair_len_field_name(&name);
                    return vec![
                        crate::front::semantic::FieldRow::positional(name, "usize"),
                        crate::front::semantic::FieldRow::named(len, "usize"),
                    ];
                }
                vec![crate::front::semantic::FieldRow::positional(
                    name,
                    shape_item_field_type(ty),
                )]
            })
            .collect();
        Some((rows, attrs))
    }
}

/// Item `ValueType` of one `__pos_N` on a shaped tuple/array.
///
/// `StructFieldRegistry::lookup_fields` strips `Tuple<String>` to `Tuple`,
/// so a FieldRead intern may stay `Ref(None)`. The full shape still names
/// the item (`rtuple.py` `TupleRepr`); leftover `str` / `add` read that.
pub(crate) fn positional_item_value_type(owner: &str, field_name: &str) -> Option<ValueType> {
    let (_, attrs) = positional_shape_metadata(owner)?;
    attrs
        .into_iter()
        .find(|(name, _)| name == field_name)
        .map(|(_, ty)| ty)
}

/// [`positional_shape_metadata`]'s rows, made once per shape for the
/// process: a pure function of the spelling, so the memo cannot change
/// what any reader sees.
pub(crate) fn positional_shape_rows(
    shape: &str,
) -> Option<&'static Vec<crate::front::semantic::FieldRow>> {
    type Rows = &'static Vec<crate::front::semantic::FieldRow>;
    static ROWS: std::sync::LazyLock<
        parking_lot::Mutex<std::collections::HashMap<String, Option<Rows>>>,
    > = std::sync::LazyLock::new(Default::default);
    if !majit_ir::descr::is_shaped_tuple_name(shape)
        && !majit_ir::descr::is_shaped_array_name(shape)
    {
        return None;
    }
    *ROWS.lock().entry(shape.to_string()).or_insert_with(|| {
        positional_shape_metadata(shape).map(|(rows, _)| &*Box::leak(Box::new(rows)))
    })
}

/// One-field GC cell `MutRef<T>` (`value: T`). The spelling is the layout,
/// the same way [`positional_shape_rows`] is: the cell is not a Charon struct,
/// so nothing registers it ahead of the first `new`.
pub(crate) fn mut_ref_shape_rows(
    name: &str,
) -> Option<&'static Vec<crate::front::semantic::FieldRow>> {
    type Rows = &'static Vec<crate::front::semantic::FieldRow>;
    static ROWS: std::sync::LazyLock<
        parking_lot::Mutex<std::collections::HashMap<String, Option<Rows>>>,
    > = std::sync::LazyLock::new(Default::default);
    if !is_mut_ref_cell_name(name) || !name.ends_with('>') {
        return None;
    }
    let inner = &name["MutRef<".len()..name.len() - 1];
    if inner.is_empty() {
        return None;
    }
    let inner = inner.to_string();
    *ROWS.lock().entry(name.to_string()).or_insert_with(|| {
        Some(&*Box::leak(Box::new(vec![
            crate::front::semantic::FieldRow::named("value", inner),
        ])))
    })
}

/// Target WORD for the explicit sum shell (`llmemory.GCREF` /
/// `lltype.Signed` storage of an `InstanceRepr` field).
///
/// `rclass.py` `InstanceRepr._setup_repr` is `MkStruct` of WORD-sized
/// slots; `symbolic.get_field_token` returns that WORD.
pub(crate) fn sum_shell_word() -> u64 {
    crate::layout::target_word_size() as u64
}

/// Byte offset of 1-based shell word `shell_word` after the tag at 0.
///
/// Payload 0 sits at WORD (`rclass.py` `InstanceRepr._setup_repr` seats
/// subclass fields after the embedded super tag).
pub(crate) fn sum_shell_field_offset(word: u64, shell_word: u64) -> u64 {
    word.saturating_mul(shell_word)
}

/// Recorded tag width for an explicit-shell discriminant intern.
///
/// `isize` / `usize` follow WORD. `int_type_byte_width` is the same
/// width for those spellings; it is a different function because the
/// shell-admission check also sizes `i8`..`u64` and the unspelled default.
fn sum_shell_tag_width(int_ty: &str) -> u64 {
    match int_ty {
        "i8" | "u8" => 1,
        "i16" | "u16" => 2,
        "i32" | "u32" => 4,
        "i64" | "u64" => 8,
        "isize" | "usize" => sum_shell_word(),
        _ => 8,
    }
}

/// Explicit-shell tag lltype is WORD (`lltype.Signed`).
///
/// A recorded `i64` tag is eight bytes. On wasm32 that is wider than
/// WORD and would overlap the payload at WORD (`rclass.py`
/// `InstanceRepr._setup_repr`). Host WORD is 8, so `i64` stays `i64`.
pub(crate) fn sum_shell_discriminant_type<'a>(discr_ty: Option<&'a str>) -> &'a str {
    let ty = discr_ty.unwrap_or("i64");
    if sum_shell_tag_width(ty) > sum_shell_word() {
        "isize"
    } else {
        ty
    }
}

/// STRUCT alignment of the explicit shell (`lltype.py`
/// `Struct._compute_ll_sizes`): max of each field's scalar align, at
/// least WORD. An i64 payload is 8-aligned; a GCREF payload is WORD.
pub(crate) fn sum_shell_align_for(field_sizes: impl IntoIterator<Item = u64>, word: u64) -> u64 {
    field_sizes
        .into_iter()
        .map(|size| size.min(8).max(1))
        .max()
        .unwrap_or(word)
        .max(word)
        .max(1)
}

/// Byte size of the explicit shell from recorded offsets and TYPE sizes.
///
/// `symbolic.get_size` / `llmemory.sizeof` of the `InstanceRepr` GcStruct
/// is the end of the last field, rounded up to the STRUCT align
/// (`rclass.py` `InstanceRepr._setup_repr`, `lltype.py`
/// `Struct._compute_ll_sizes`). A payload wider than WORD (i64 on wasm32,
/// inline `Vec`) is that TYPE size, not one more WORD after its offset.
/// Missing TYPE size falls back to WORD.
pub(crate) fn sum_shell_size_from_exact(
    field_offsets: &crate::front::semantic::ExactFieldMap,
    word: u64,
) -> u64 {
    let min = word.saturating_mul(2);
    let align = sum_shell_align_for(
        field_offsets
            .iter()
            .map(|(name, _)| field_offsets.type_size(name).unwrap_or(word)),
        word,
    );
    field_offsets
        .iter()
        .map(|(name, off)| {
            let own = field_offsets.type_size(name).unwrap_or(word);
            off.saturating_add(own)
        })
        .max()
        .map_or(min, |end| end.max(min).next_multiple_of(align))
}

/// Byte width of a Rust integer spelling, for the enum tag `TypeLayout`
/// records beside its offset (`discriminant_int_type`).  Anything unspelled
/// answers a machine word, which is the conservative direction: it widens the
/// tag's byte range and so decides more enums need the explicit sum shell.
fn int_type_byte_width(int_ty: &str) -> u64 {
    int_type_byte_width_for(int_ty, crate::layout::target_word_size() as u64)
}

fn int_type_byte_width_for(int_ty: &str, word: u64) -> u64 {
    match int_ty {
        "i8" | "u8" => 1,
        "i16" | "u16" => 2,
        "i32" | "u32" => 4,
        "i64" | "u64" => 8,
        "isize" | "usize" => word,
        _ => 8,
    }
}

#[cfg(test)]
mod int_type_byte_width_tests {
    #[test]
    fn int_type_byte_width_usize_is_the_target_word() {
        for word in [4u64, 8] {
            assert_eq!(super::int_type_byte_width_for("usize", word), word);
            assert_eq!(super::int_type_byte_width_for("isize", word), word);
            assert_eq!(super::int_type_byte_width_for("u64", word), 8);
            assert_eq!(super::int_type_byte_width_for("i64", word), 8);
            assert_eq!(super::int_type_byte_width_for("i32", word), 4);
        }
    }
}

fn sum_shell_size(field_offsets: &crate::front::semantic::ExactFieldMap) -> u64 {
    sum_shell_size_from_exact(field_offsets, sum_shell_word())
}

/// Split `A,B<C,D>,[E;2]` at top-level commas only.
pub(crate) fn split_top_level_type_args(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut prev = '\0';
    for (index, ch) in input.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            // The `>` of a `->` return arrow closes nothing; treating it as a
            // closer drops the depth a level early and splits a `Fn(A) -> B`
            // argument at the next top-level comma.
            '>' if prev == '-' => {}
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let item = input[start..index].trim();
                if !item.is_empty() {
                    out.push(item);
                }
                start = index + ch.len_utf8();
            }
            _ => {}
        }
        prev = ch;
    }
    let tail = input[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Split a shaped fixed-array owner (`Array<T;N>`) into its item spelling and
/// concrete length. The last semicolon is the outer array separator, so nested
/// array item spellings (`Array<[T;M];N>`) remain intact.
/// Split `Array<T;N>` or `[T; N]` into the item spelling and the length.
/// The last semicolon is the outer separator, so a nested item
/// (`Array<[T;M];N>`) stays intact. A slice `[T]` has no semicolon and
/// is not a shaped array.
pub(crate) fn shaped_array_parts(shape: &str) -> Option<(&str, usize)> {
    let shape = shape.trim();
    let inner = if let Some(rest) = shape.strip_prefix("Array<") {
        rest.strip_suffix('>')?
    } else {
        let rest = shape.strip_prefix('[')?;
        rest.strip_suffix(']')?
    };
    let (item, len) = inner.rsplit_once(';')?;
    let item = item.trim();
    if item.is_empty() {
        return None;
    }
    Some((item, len.trim().parse().ok()?))
}

fn positional_nullable_pointer_type(ty: &str) -> Option<String> {
    if !crate::front::result_exc::option_of_thin_raw_ptr_spelling(ty) {
        return None;
    }
    let payload = crate::front::result_exc::option_spelling_payload(ty)?.trim();
    if payload.rsplit("::").next() == Some("PyObjectRef") {
        Some("*mut PyObject".to_string())
    } else {
        Some(payload.to_string())
    }
}

/// Low-level field spelling of one positional `__pos_N` item.
///
/// `TupleRepr` stores an instance as one GC pointer, so a nominal item is
/// prefixed with `&`. An inline `[T; N]` is the array payload itself:
/// `get_type_flag` sizes `[u8; 4]` as four bytes, and prefixing `&` would
/// turn that item into a word-sized reference.
/// An `Option` of a one-word-item `Vec` is a boxed instance too; other
/// `Option`s stay inline.
pub(crate) fn positional_field_type(ty: &str) -> String {
    let ty = ty.trim();
    // The producer of a TupleRepr or explicit sum shell stores its
    // nullable SSA pointer, not the host Rust Option tag and payload
    // (`rtuple.py TupleRepr`, `rclass.py InstanceRepr.convert_const`).
    // Publish that pointer as the field type; declared Rust fields
    // bypass this projection and retain their native Option layout.
    if let Some(payload) = positional_nullable_pointer_type(ty) {
        return payload;
    }
    // A function pointer, nullable or not, is its own address word.
    if majit_ir::descr::is_fn_ptr_spelling(ty) || majit_ir::descr::is_option_of_fn_ptr_spelling(ty)
    {
        return ty.to_string();
    }
    let value_type = tuple_field_value_type(ty);
    let inline_array = ty.starts_with('[') && ty.ends_with(']');
    if matches!(value_type, ValueType::Ref(_))
        && !inline_array
        && !ty.starts_with('&')
        && !ty.starts_with("*mut ")
        && !ty.starts_with("*const ")
        && !ty.starts_with("Box<")
        && !ty.starts_with("Arc<")
        && !ty.starts_with("Rc<")
        && !crate::vec_layout::field_layout_is_inline_vec(ty)
        && !(ty.starts_with("Option<") && !option_wraps_one_word_vec(ty))
        && !is_rust_heap_string_root(ty)
        && !is_os_path_family_root(ty)
        && !is_os_path_family_root(&majit_ir::descr::canonical_struct_name(ty))
    {
        format!("&{ty}")
    } else {
        ty.to_string()
    }
}

/// [`positional_field_type`] of an item of a shaped tuple or array.
///
/// `Option<usize>` is a boxed instance here, one GC pointer: the two-word
/// host layout belongs to a declared Rust field. `*mut u8` is
/// `rffi.CCHARP` ([`tuple_field_value_type`]); `*const u8` is the spelling
/// `get_type_flag` reads as that address, where a declared `*mut u8` field
/// can be an erased GC pointer.
fn shape_item_field_type(ty: &str) -> String {
    let ty = ty.trim();
    if crate::front::result_exc::option_of_word_integer_spelling(ty) {
        format!("&{ty}")
    } else if ty == "*mut u8" {
        "*const u8".to_string()
    } else {
        positional_field_type(ty)
    }
}

/// `Option<Vec<one-word>>` held by a tuple is a boxed instance: one GC
/// pointer item (`rtuple.py` `TUPLE_TYPE`), not the inline header word.
fn option_wraps_one_word_vec(ty: &str) -> bool {
    crate::front::result_exc::option_spelling_payload(ty).is_some_and(|payload| {
        majit_ir::rvec::rust_vec_item_kind_for_spelling(payload, crate::layout::target_word_size())
            .is_some()
    })
}

pub(crate) fn tuple_field_value_type(type_name: &str) -> ValueType {
    let type_name = type_name.trim();
    // `rtuple.py` `TupleRepr` stores each item's own low-level repr. A
    // mutable GC-reference carrier is the one-field cell, not its pointee.
    if is_mut_ref_cell_name(type_name) {
        return ValueType::Ref(Some(type_name.to_string()));
    }
    // A `Vec<T>` is `Ptr(Struct(raw) "RustVec")` (`rrustvec.rs
    // rust_vec_lltype`); `getkind` of a raw pointer is `'int'`. Same
    // header recognizer as `Bookkeeper::project_rust_vec`; item kind
    // only selects `ll_vec_*`.
    if majit_ir::rvec::vec_item_spelling(type_name).is_some() {
        return ValueType::Int;
    }
    // `history.py` `getkind` of a raw `Ptr` whose pointee is a primitive
    // is `'int'`. `Tuple<*mut usize, …>` intern's `__pos_0` from
    // this spelling (`rtuple.py` `TupleRepr`); a `Ref` seed makes
    // `raw_load` see `SomeInstance` (`ann_direct_ptradd` needs a pointer,
    // `rffi.py` `ptradd`). A raw `*u8` is `rffi.CCHARP` (int-banked).
    if type_name == "*mut u8" || type_name == "*const u8" {
        return ValueType::Unsigned;
    }
    if let Some(raw) = spelling_raw_scalar_address_value_type(type_name) {
        return raw;
    }
    // `Ptr(FuncType)` is a raw pointer: the address word `get_type_flag`
    // stores, null for `None`.
    if majit_ir::descr::is_fn_ptr_spelling(type_name)
        || majit_ir::descr::is_option_of_fn_ptr_spelling(type_name)
    {
        return ValueType::Int;
    }
    match type_name {
        "()" => ValueType::Void,
        "f64" => ValueType::Float,
        // 128-bit fields are twice the machine word, so they carry their own
        // kind rather than collapsing into `Int` like the word-sized integers.
        "i128" => ValueType::Int128,
        "u128" => ValueType::UInt128,
        "f32" => ValueType::SingleFloat,
        "bool" | "char" | "i8" | "i16" | "i32" | "i64" | "isize" => ValueType::Int,
        // A `u*` element shells to an unsigned `SomeInteger`
        // (`valuetype_to_someshell(Unsigned)`), so an `r_uint` tuple element
        // reconciles with the FORCE_ATTRIBUTES seed instead of walling
        // `r_uint ∪ int`. Same register kind as `Int` (`getkind` = 'int').
        "u8" | "u16" | "u32" | "u64" | "usize" => ValueType::Unsigned,
        // A str-family element shells to `SomeString`
        // (`valuetype_to_someshell(Str)`) rather than the classdef-less
        // `Ref(None)` instance that walled `str ∪ Instance(classdef-less)`.
        // `Str` is register kind 'ref'/`GcRef` downstream, identical to `Ref`.
        // A Rust-heap `String` is a Vec-shaped header, not rstr `STR`.
        s if is_rust_heap_string_root(s) => ValueType::Ref(Some(s.into())),
        // `rpath.py` `_posix_rnormpath` `s_Str0`: the same owned-header
        // `Ref` paint as rust-heap `String` so `ll_strconcat` does not
        // consume `{cap, ptr, len}`.
        s if is_os_path_family_root(s)
            || is_os_path_family_root(&majit_ir::descr::canonical_struct_name(s)) =>
        {
            let root = if is_os_path_family_root(s) {
                s.to_string()
            } else {
                majit_ir::descr::canonical_struct_name(s)
            };
            ValueType::Ref(Some(root))
        }
        // Bare `&str` / `&'a str` is one `Ptr(STR)` word (`rstr.py` `STR`).
        // `tuple_field_value_type("str")` already maps the peeled leaf;
        // format_args tuples keep the borrow (`Tuple<&str>`).
        s if crate::fat_ptr_layout::spelling_is_w1_str_ref(s) => ValueType::Str,
        s if is_rstr_str_family_spelling(s) => ValueType::Str,
        _ => {
            if majit_ir::descr::is_shared_u8_slice_spelling(type_name)
                || majit_ir::descr::is_option_of_u8_window_spelling(type_name)
                || crate::fat_ptr_layout::spelling_slice_repr(type_name)
                    == Some(crate::fat_ptr_layout::SliceRepr::AddressPair)
            {
                // Two-word fat window `{data: Address, len: Signed}`.
                // `getkind` of that raw struct is int; the descr size is
                // two words (`get_type_flag`).
                ValueType::Int
            } else {
                ValueType::Ref(None)
            }
        }
    }
}

/// `getkind` of a raw `Ptr` whose pointee is a primitive or `c_void`
/// (`rffi.VOIDP`), keyed off the rendered spelling
/// [`tuple_field_value_type`] sees.
///
/// Same bank [`raw_scalar_address_value_type`] reads off a `TyRef`. A
/// pointer to a pointer or an ADT stays `None`. `*mut u8` / `*const u8`
/// are `rffi.CCHARP` (Unsigned) in [`tuple_field_value_type`] before this
/// helper; `i8` is the Signed address word.
fn spelling_raw_scalar_address_value_type(type_name: &str) -> Option<ValueType> {
    let type_name = type_name.trim();
    let pointee = type_name
        .strip_prefix("*mut ")
        .or_else(|| type_name.strip_prefix("*const "))?;
    if pointee.starts_with("*mut ") || pointee.starts_with("*const ") || pointee.starts_with('&') {
        return None;
    }
    match pointee {
        "bool" | "char" | "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64"
        | "usize" | "f32" | "f64" => Some(ValueType::Int),
        _ if crate::annotator::bookkeeper::is_c_void_leaf_spelling(pointee) => Some(ValueType::Int),
        _ => None,
    }
}

/// Lowlevel field spelling the annotator publishes.
///
/// `rbigint.py` stores `_digits` as `GcArray(Signed)`. Rust stores that
/// array behind `*mut TypedItemsBlock`; the implementation pointer drops
/// the list annotation. `tupleobject.py` `FixedSizeListRepr` stores
/// `wrappeditems` as the immutable list itself (`GcArray(OBJECTPTR)`,
/// `ll_fixed_length` / `ll_fixed_items`). Rust spells the same storage
/// `*mut ItemsBlock`. Exact Charon layout still supplies the pointer-sized
/// offset; this spelling is the lowleveltype those operations key on.
/// Registry row for a Charon field: the positional origin is
/// `FieldDecl::name == None`, not the minted `__pos_N` spelling.
fn field_decl_row(
    index: usize,
    field: &FieldDecl,
    ty: impl Into<String>,
) -> crate::front::semantic::FieldRow {
    match &field.name {
        Some(name) => crate::front::semantic::FieldRow::named(name.clone(), ty),
        None => crate::front::semantic::FieldRow::positional(
            majit_charon_reader::ullbc::positional_field_name(index),
            ty,
        ),
    }
}

/// Registry row plus the Atomic* fact `tyref_atomic_arg` sees before
/// harvest spells the field as its inner scalar.
fn field_row_from_decl(
    index: usize,
    field: &FieldDecl,
    ty: impl Into<String>,
    llbc: &Llbc,
) -> crate::front::semantic::FieldRow {
    let declared = tyref_node(&field.ty, llbc).and_then(|node| strip_ty_indirections(node, llbc));
    let native_vec =
        if declared.is_some_and(|node| node.get("Ref").is_some() || node.get("RawPtr").is_some()) {
            None
        } else if views::tyref_rust_vec_item_kind(&field.ty, llbc).is_some() {
            Some(false)
        } else if views::tyref_option_of_rust_vec_item_kind(&field.ty, llbc).is_some() {
            Some(true)
        } else {
            None
        };
    field_decl_row(index, field, ty)
        .with_native_vec(native_vec)
        .with_atomic(lltype::tyref_atomic_arg(&field.ty, llbc).is_some())
        .with_fieldless_enum(
            lltype::tyref_is_fieldless_enum_free(&field.ty, llbc)
                || lltype::tyref_is_borrowed_fieldless_enum_free(&field.ty, llbc),
        )
        .with_rustc_pointer_niche(lltype::tyref_is_rustc_pointer_niche(&field.ty, llbc))
}

fn field_decl_name(index: usize, field: &FieldDecl) -> String {
    field
        .name
        .clone()
        .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(index))
}

/// Discriminant + payload rows of a host-tagged `Option<*mut T>` field,
/// or of a tagged `Option` of a word-sized integer. The integer payload
/// leaf follows the storage TYPE (`descr.py get_type_flag`): `isize`
/// when signed, `usize` when unsigned.
fn tagged_raw_option_field_rows(
    index: usize,
    field: &FieldDecl,
    fname: &str,
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<Vec<crate::front::semantic::FieldRow>> {
    let disc = tagged_raw_option_disc_field_name(fname);
    if let Some(payload_ty) = tyref_tagged_raw_option_payload_spelling(ty, llbc) {
        return Some(vec![
            crate::front::semantic::FieldRow::named(disc, "isize"),
            field_decl_row(index, field, payload_ty),
        ]);
    }
    if let Some(payload_vt) = tyref_tagged_option_word_int_payload_ty(ty, llbc) {
        let payload_spelling = if payload_vt == ValueType::Int {
            "isize"
        } else {
            "usize"
        };
        return Some(vec![
            crate::front::semantic::FieldRow::named(disc, "isize"),
            field_decl_row(index, field, payload_spelling),
        ]);
    }
    None
}

fn record_tagged_raw_option_field_offsets(
    field_offsets: &mut crate::front::semantic::ExactFieldMap,
    fname: &str,
    off: u64,
) {
    let word = crate::layout::target_word_size() as u64;
    let disc = tagged_raw_option_disc_field_name(fname);
    field_offsets.insert(disc.clone(), off);
    field_offsets.set_type_size(&disc, word);
    field_offsets.insert(fname.to_string(), off + word);
    field_offsets.set_type_size(fname, word);
}

/// ARRAY identity of an `_arrayfld` tail item. `[u64]` is not
/// length-prefixed (`nolength_from_array_type_id`); word integers use
/// `GcArray<i64>` (`LIST_INT_ITEMS_ARRAY`).
pub(in crate::front::mir) fn flexible_gcarray_array_type_id(item: &str) -> String {
    let item = item.trim();
    match item {
        "i64" | "u64" | "isize" | "usize" => LIST_INT_ITEMS_ARRAY.to_string(),
        "f64" => LIST_FLOAT_ITEMS_ARRAY.to_string(),
        _ if object_pointer_spelling(item)
            || item == "PyObjectRef"
            || item.ends_with("::PyObjectRef") =>
        {
            OBJECT_REF_GCARRAY_TYPE_ID.to_string()
        }
        _ => slice_array_type_id(&format!("[{item}]")).unwrap_or_else(|| format!("[{item}]")),
    }
}

fn published_struct_field_layout(
    type_path: &str,
    field_name: &str,
    field_ty: &TyRef,
    owner_is_closure_env: bool,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> String {
    let leaf = type_path.rsplit("::").next().unwrap_or(type_path);
    let is_rbigint = type_path == "rbigint::RBigInt" || type_path.ends_with("::rbigint::RBigInt");
    let is_tuple_object = leaf == "W_TupleObject"
        && (type_path == "tupleobject::W_TupleObject"
            || type_path.ends_with("::tupleobject::W_TupleObject"));
    if is_rbigint && field_name == "_digits" {
        "[i64]".to_string()
    } else if is_tuple_object && field_name == "wrappeditems" {
        // `rlist.py` `FixedSizeListRepr`: the tuple's `wrappeditems` is
        // `Ptr(GcArray(OBJECTPTR))`. `getitem` is `getarrayitem_gc`.
        "[*mut PyObject]".to_string()
    } else if owner_is_closure_env
        && let Some(pointee) = closure_env_shared_word_pointee(field_ty, llbc)
    {
        // The closure captures the scalar / fn-pointer value already used
        // by its field reads and writes, not a pointer to the Rust local.
        // `rpython/rtyper/lltypesystem/lltype.py Struct` stores Signed/Unsigned;
        // `FunctionsPBCRepr.lowleveltype` stores the PBC;
        // `rpython/jit/backend/llsupport/descr.py get_field_descr` /
        // `get_type_flag` derive FLAG_SIGNED/FLAG_UNSIGNED from that field.
        annotation_struct_field_type(
            &TyRef::Other(pointee.into()),
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            ambiguous_leaves,
            struct_fields,
        )
    } else if closure_env_field_is_cell_address(owner_is_closure_env, field_ty, llbc).is_some() {
        // Char-varsize cell (`rdtoa.py` `strtod` `end_ptr`,
        // `RAW_SCALAR_CELL_OWNER` Array(Char)). CCHARP `*const u8` is
        // FLAG_UNSIGNED (`descr.py` `get_type_flag` of a raw Ptr).
        "*const u8".to_string()
    } else if let Some(spelling) =
        closure_env_shared_primitive_layout_spelling(owner_is_closure_env, field_ty, llbc)
    {
        // Shared `&P` capture of a primitive or fn pointer. Same word
        // [`adt_field_read_value_type`] reads (`getfield_gc_i`).
        // `get_type_flag` of `&P` is FLAG_POINTER, which makes
        // `do_setfield_gc` refuse the int store.
        spelling
    } else {
        // `FloatArray.block` / `IntArray.block` stay `*mut TypedItemsBlock`.
        // That spelling projects as `SomePtr(GcArray(ITEM))` of the
        // storage word; the wrapper's ITEM (`GcArray(Float)` vs
        // `GcArray(Signed)`) is the `as_slice` narrowing
        // (`numeric_array_slice_view_owner`), not a second published
        // slice row (`rlist.py` `get_itemarray_lowleveltype` is per-repr,
        // but Rust shares one `TypedItemsBlock` word type). Publishing
        // `[f64]` here made the field `SomeList` and `setattr("block")`
        // saw `List ∪ Ptr`.
        annotation_struct_field_type(
            field_ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            ambiguous_leaves,
            struct_fields,
        )
    }
}

/// Canonical `*mut Vec<…>` spelling of a one-word-item Vec header pointer.
///
/// `Some` when `ty` is a `Vec` / `VecDeque` / `[T]` (`tyref_rust_vec_layout`)
/// whose item kind is Int, Ref, or Float. `None` otherwise, including an
/// item kind the projector does not name — callers then take
/// [`annotation_struct_field_type`] / [`tyref_to_field_layout_string`].
pub(in crate::front::mir) fn rust_vec_header_ptr_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    tyref_rust_vec_layout(ty, llbc)?;
    match tyref_rust_vec_item_kind(ty, llbc) {
        Some(majit_ir::rvec::VecItemKind::Int) => {
            let item =
                tyref_rust_vec_item_spelling(ty, llbc).unwrap_or_else(|| "usize".to_string());
            Some(format!("*mut Vec<{item}>"))
        }
        // `llmemory.GCREF` / `lltype.Ptr(GcOpaqueType)`. `*mut u8` is
        // `rffi.CCHARP` (`vec_item_kind_for_spelling` Int); intern of
        // that spelling is `SomeRustVec` of Integer items and cannot
        // setbind `for_kind(Ref)` (`rlist.py` `ll_alloc_and_set` of a
        // pointer item).
        Some(majit_ir::rvec::VecItemKind::Ref) => Some("*mut Vec<GCREF>".to_string()),
        Some(majit_ir::rvec::VecItemKind::Float) => Some("*mut Vec<f64>".to_string()),
        None => None,
    }
}

/// Type string `Bookkeeper::project_struct_field_type` consumes for a
/// declared field. A stored `*mut Vec<T>` / `&Vec<T>` of one-word items is a
/// canonical header-pointer spelling `project_rust_vec` accepts. An integer
/// item keeps its own spelling (`usize` / `u64` versus `isize` / `i64`) so
/// that projector can set `SomeInteger.unsigned`. [`tyref_to_field_layout_string`]
/// writes `isize`, which annotates as `SomeInteger` and then `len` of the
/// field raises `'int' has no length`.
pub(in crate::front::mir) fn annotation_struct_field_type(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> String {
    match tyref_rust_vec_item_kind(ty, llbc) {
        Some(majit_ir::rvec::VecItemKind::Int) => {
            let item =
                tyref_rust_vec_item_spelling(ty, llbc).unwrap_or_else(|| "usize".to_string());
            format!("*mut Vec<{item}>")
        }
        // Same GCREF header as `rust_vec_header_ptr_spelling`. `*mut u8`
        // is CCHARP / Address (`vec_item_kind_for_spelling` Int).
        Some(majit_ir::rvec::VecItemKind::Ref) => "*mut Vec<GCREF>".to_string(),
        Some(majit_ir::rvec::VecItemKind::Float) => "*mut Vec<f64>".to_string(),
        None => {
            // `bookkeeper.py` `getuniqueclassdef` is one ClassDef per class,
            // not per leaf. A leaf in `ambiguous_leaves` is painted with the
            // qualified identity `adt_ast_head` / `tombstoned_owner_spelling`
            // already use; a unique leaf stays the TypeDecl leaf.
            let layout = tyref_to_field_layout_string_with(
                ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                ambiguous_leaves,
                struct_fields,
            );
            field_row_struct_identity(ty, llbc, &layout)
                .or_else(|| {
                    opaque_raw_flavor_pointee_identity(ty, llbc, raw_alloc_flavor_structs, &layout)
                })
                .unwrap_or(layout)
        }
    }
}

/// A fixed-list GcArray: `[ *mut PyObject ]` (published)
/// [`published_struct_field_layout`]) or `FixedObjectArray`. Both are
/// `ll_fixed_length` / `arraylen_gc` under [`OBJECT_REF_GCARRAY_TYPE_ID`].
/// An `ItemsBlock` header pointer is the resizable list's `ll_items` and
/// is not this type.
pub(crate) fn type_spelling_is_fixed_object_array(spelling: &str) -> bool {
    let normalized = peel_ref_prefix(spelling);
    if normalized.starts_with('[')
        && slice_array_type_id(normalized).as_deref() == Some(OBJECT_REF_GCARRAY_TYPE_ID)
    {
        return true;
    }
    let mut bare = normalized;
    loop {
        let next = bare
            .strip_prefix("*const ")
            .or_else(|| bare.strip_prefix("*mut "))
            .or_else(|| bare.strip_prefix("&mut "))
            .or_else(|| bare.strip_prefix('&'))
            .map(str::trim_start);
        match next {
            Some(rest) if rest != bare => bare = rest,
            _ => break,
        }
    }
    bare.rsplit("::").next().unwrap_or(bare) == "FixedObjectArray"
}

/// Physical `GcArray(Signed|Float)` owner (`TypedItemsBlock`). A rust helper
/// returning `*mut TypedItemsBlock` may kind-collapse the Variable to
/// OBJECTPTR while the Call's `result_ty` still names that block.
pub(crate) fn type_spelling_is_typed_items_block(spelling: &str) -> bool {
    let normalized = peel_ref_prefix(spelling);
    let mut bare = normalized;
    loop {
        let next = bare
            .strip_prefix("*const ")
            .or_else(|| bare.strip_prefix("*mut "))
            .or_else(|| bare.strip_prefix("&mut "))
            .or_else(|| bare.strip_prefix('&'))
            .map(str::trim_start);
        match next {
            Some(rest) if rest != bare => bare = rest,
            _ => break,
        }
    }
    bare.rsplit("::").next().unwrap_or(bare) == "TypedItemsBlock"
}

/// Derive whole-program type-metadata fields of `SemanticProgram` from
/// Charon's `type_decls` + `trait_decls` tables.
///
/// Returns `(known_struct_names, known_trait_names, struct_fields,
/// enum_variant_by_discriminant, struct_origins, struct_field_attrs,
/// exact_layouts)`.
/// Names are taken from `item_meta.name_path()`; struct field rows
/// resolve their type string via [`tyref_to_ast_string`] (Charon-resolved
/// types: references stripped, raw pointers kept, `Vec<T>` / `[T;N]`
/// generics, named structs by leaf).  `struct_origins` maps a bare
/// struct leaf to its defining module path with the crate prefix
/// stripped (so the value matches the runtime def-path convention).
/// `struct_field_attrs` maps the crate-stripped qualified struct name to
/// its declaration-ordered `(field, ValueType)` register classes.
/// Record a `name → StructId` mapping in the resolver table, collapsing
/// to `None` (ambiguous) if the same name already mapped to a different
/// identity — i.e. two distinct type definitions share that spelling
/// (only possible for a bare leaf across modules).
fn record_layout_struct_id(
    table: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    name: String,
    id: majit_ir::descr::StructId,
) {
    table
        .entry(name)
        .and_modify(|slot| {
            if *slot != Some(id) {
                *slot = None;
            }
        })
        .or_insert(Some(id));
}

fn record_struct_id(
    table: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    class_identity: &mut crate::front::semantic::TrackedMap<
        Option<crate::front::semantic::ClassIdentity>,
    >,
    name: String,
    id: majit_ir::descr::StructId,
    identity_spelling: &str,
    layout_kind: crate::front::semantic::LayoutKind,
) {
    record_layout_struct_id(table, name.clone(), id);
    // rlist.py ListRepr / listdef.py ListDef: field rows of the `{buf,len}`
    // layout stay; class identity does not. `Bookkeeper.getdesc` never
    // keys a list as a class object.
    if crate::front::semantic::is_list_family_spelling(&name)
        || crate::front::semantic::is_list_family_spelling(identity_spelling)
    {
        return;
    }
    // One producer: the same harvest spelling `class_identity_spelling` /
    // `enum_ctor_class_identity` uses as the declaration's `struct_fields`
    // key. Two ids for one spelling collapse to `None`, matching
    // `Bookkeeper.getdesc` (two class objects never merge).
    class_identity
        .entry(name)
        .and_modify(|slot| {
            match slot {
                Some(ci) if ci.id == id => {
                    // Unique Instantiated fill of a harvested-foreign
                    // template (`bytecode::CodeObject<ConstantData>`)
                    // is the one class object (`bookkeeper.py`
                    // `getuniqueclassdef`). A later Instantiated TypeDecl
                    // copy must not downgrade that spelling.
                    if identity_spelling.contains('<') && !ci.spelling.contains('<') {
                        ci.spelling = identity_spelling.to_string();
                    }
                    // `layout_kind` stays on the existing identity
                    // (`rclass.py` `getinstancerepr`; `descr.py`
                    // `get_field_descr` of one STRUCT). A later fill
                    // with a different kind must not change it.
                }
                Some(_) => *slot = None,
                None => {}
            }
        })
        .or_insert_with(|| {
            Some(crate::front::semantic::ClassIdentity::new(
                id,
                identity_spelling,
                layout_kind,
            ))
        });
}

fn record_declared_field_size(
    offsets: &mut crate::front::semantic::ExactFieldMap,
    name: &str,
    ty: &TyRef,
    llbc: &Llbc,
) {
    if let Some(size) = field_declared_type_size(ty, llbc) {
        offsets.set_type_size(name, size);
    }
}

fn record_exact_field_offset(
    field_offsets: &mut crate::front::semantic::ExactFieldMap,
    fname: String,
    ty: &TyRef,
    off: u64,
    llbc: &Llbc,
    explicit_size: Option<u64>,
) {
    if tyref_pair_field_kind(ty, llbc).is_some() {
        let words = crate::vec_layout::slice_probe();
        field_offsets.insert(pair_len_field_name(&fname), off + words.len_offset as u64);
        field_offsets.insert(fname, off + words.ptr_offset as u64);
    } else if tyref_is_charon_tagged_option_of_raw_ptr(ty, llbc)
        || tyref_is_tagged_option_of_word_int(ty, llbc)
    {
        record_tagged_raw_option_field_offsets(field_offsets, &fname, off);
    } else {
        if let Some(size) = explicit_size.filter(|&s| s > 0) {
            field_offsets.set_type_size(&fname, size);
        } else {
            record_declared_field_size(field_offsets, &fname, ty, llbc);
        }
        field_offsets.insert(fname, off);
    }
}

fn exact_layout_from_charon(
    fields: &[majit_charon_reader::ullbc::FieldDecl],
    layout: &majit_charon_reader::ullbc::TypeLayout,
    llbc: &Llbc,
    subst: &[serde_json::Value],
) -> crate::front::semantic::ExactLayout {
    let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
    for (i, f) in fields.iter().enumerate() {
        let fname = f
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
        let Some(off) = layout.struct_field_offset(i) else {
            continue;
        };
        let field_ty = subst_field_tyref_if_typevar(&f.ty, subst, llbc);
        record_exact_field_offset(&mut field_offsets, fname, &field_ty, off, llbc, None);
    }
    crate::front::semantic::ExactLayout {
        size: layout.size,
        align: layout.align,
        field_offsets,
        host: Some(crate::front::host_layout::host_layout_from_type(layout)),
    }
}

/// The `Adt` node a type-alias body names, after hash-cons / nested-alias peels.
///
/// A generic alias in that body is the denoted class with the body's
/// arguments (`Bookkeeper.getdesc`, [`type_node_peel_aliases_subst`]).
/// A non-generic alias borrows that `Adt` map. A substitution owns it.
fn alias_target_adt<'a>(
    body: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<std::borrow::Cow<'a, serde_json::Map<String, serde_json::Value>>> {
    let ty = body.get("aliased_ty").unwrap_or(body);
    match type_node_peel_aliases_subst(ty, llbc)? {
        std::borrow::Cow::Borrowed(peeled) => {
            let adt = peeled.as_object()?.get("Adt")?.as_object()?;
            Some(std::borrow::Cow::Borrowed(adt))
        }
        std::borrow::Cow::Owned(mut peeled) => {
            let adt = peeled.as_object_mut()?.remove("Adt")?;
            match adt {
                serde_json::Value::Object(map) => Some(std::borrow::Cow::Owned(map)),
                _ => None,
            }
        }
    }
}

/// A type alias to a generic struct is rustc's layout of one monomorphization.
/// Register that layout under the instantiated STRUCT identity so
/// `get_field_descr(STRUCT, fieldname)` does not reuse another instance's
/// offsets. The alias TypeDecl is not itself a Struct.
///
/// Field rows belong to this instance: the template FieldDecl names with
/// the alias type arguments substituted (`substitute_field_type`). The
/// same substitution feeds [`exact_layout_from_charon`] so a Charon
/// `P<T> { items: &[T] }` alias with `T = u64` records `items.len`
/// (`descr.py` `get_field_descr`). The template STRUCT's registry rows
/// stay on the template.
///
/// `tombstoned` must be the same set FieldRead uses
/// (`CrateLoweringState.tombstoned_leaves`): `render_adt_type_args`
/// paints a withdrawn leaf as a qualified path, and that spelling is
/// part of the STRUCT identity (`concrete_adt_struct_id`). The template
/// identity is `decl_path_for_tombstone` of the aliased struct, matching
/// `tyref_adt_layout_id`.
///
/// Alias name / canonical / leaf are extra keys of this same sid
/// (`descr.py` has no alias identity). `struct_origins`,
/// `struct_field_attrs`, `known_struct_names`, and the leaf-collision
/// guard stay attached to it.
fn register_alias_instantiation_layouts(
    llbc: &Llbc,
    target: &str,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_origins: &mut std::collections::HashMap<String, String>,
    struct_field_attrs: &mut std::collections::HashMap<String, Vec<(String, ValueType)>>,
    known_struct_names: &mut std::collections::HashSet<String>,
) {
    for td in llbc.iter_type_decls() {
        let TypeDeclKind::Alias(body) = &td.kind else {
            continue;
        };
        let Some(fields) = type_decl_struct_fields(td, llbc) else {
            continue;
        };
        if fields.is_empty() {
            continue;
        }
        let Some(layout) = harvest_layout_for_target(td, llbc, target) else {
            continue;
        };
        let Some(adt) = alias_target_adt(body, llbc) else {
            continue;
        };
        let adt = adt.as_ref();
        let Some(target_id) = type_decl_ref_adt_id(adt) else {
            continue;
        };
        let Some(target_td) = llbc.type_by_id(target_id) else {
            continue;
        };
        let TypeDeclKind::Struct(_) = &target_td.kind else {
            continue;
        };
        let args = render_adt_type_args(adt, llbc, 0, tombstoned);
        let subst = adt_map_type_args(adt, llbc);
        let target_path = target_td.item_meta.name_path();
        let canonical = strip_crate_prefix(&target_path);
        let identity_path = decl_path_for_tombstone(&target_path, tombstoned);
        let template = majit_ir::descr::StructId::from_canonical(&identity_path);
        let sid = concrete_adt_struct_id(template, Some(adt), llbc, tombstoned);
        if sid != template {
            let exact = exact_layout_from_charon(fields, &layout, llbc, &subst);
            if !exact.field_offsets.is_empty() {
                exact_layouts.entry(sid).or_insert(exact);
            }
        }
        let rows = alias_instance_field_rows(
            fields,
            &args,
            &subst,
            &adt_map_trait_refs(adt, llbc),
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            tombstoned,
        );
        if !rows.is_empty() && sid != template {
            let suffix = format!("<{}>", args.join(","));
            let leaf = target_path.rsplit("::").next().unwrap_or(&target_path);
            for key in [
                format!("{leaf}{suffix}"),
                format!("{canonical}{suffix}"),
                format!("{identity_path}{suffix}"),
            ] {
                struct_fields
                    .fields
                    .entry(key.clone())
                    .or_insert_with(|| rows.clone());
                record_layout_struct_id(struct_ids, key, sid);
            }
        }
        publish_alias_spelling_keys(
            td,
            sid,
            &rows,
            sid != template,
            struct_fields,
            struct_ids,
            struct_origins,
            struct_field_attrs,
            known_struct_names,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        );
    }
}

/// Bind the alias TypeDecl's name spellings to `sid` without minting a
/// second STRUCT. A later tombstoned re-register uses `or_insert` so it
/// does not poison the alias key onto a second sid.
fn publish_alias_spelling_keys(
    td: &TypeDecl,
    sid: majit_ir::descr::StructId,
    rows: &[crate::front::semantic::FieldRow],
    bind_instance_rows: bool,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    struct_origins: &mut std::collections::HashMap<String, String>,
    struct_field_attrs: &mut std::collections::HashMap<String, Vec<(String, ValueType)>>,
    known_struct_names: &mut std::collections::HashSet<String>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) {
    let name = td.item_meta.name_path();
    let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
    let canonical_name = strip_crate_prefix(&name);
    if bind_instance_rows && !rows.is_empty() {
        struct_fields
            .fields
            .entry(name.clone())
            .or_insert_with(|| rows.to_vec());
        struct_fields
            .fields
            .entry(canonical_name.clone())
            .or_insert_with(|| rows.to_vec());
    }
    struct_ids.entry(name.clone()).or_insert(Some(sid));
    struct_ids
        .entry(canonical_name.clone())
        .or_insert(Some(sid));
    // A later Struct/Enum with the same leaf keeps that leaf. Poisoning the
    // resolver slot would drop both layouts; skip the alias leaf instead.
    let leaf_free = match struct_ids.get(&leaf) {
        None => true,
        Some(existing) => *existing == Some(sid),
    };
    if leaf_free {
        if bind_instance_rows && !rows.is_empty() {
            struct_fields
                .fields
                .entry(leaf.clone())
                .or_insert_with(|| rows.to_vec());
        }
        struct_ids.entry(leaf.clone()).or_insert(Some(sid));
        known_struct_names.insert(leaf.clone());
    }
    let segs: Vec<&str> = name.split("::").collect();
    let module = if segs.len() >= 2 {
        segs[1..segs.len() - 1].join("::")
    } else {
        String::new()
    };
    struct_origins.entry(leaf).or_insert(module);
    if bind_instance_rows && let Some(fields) = type_decl_struct_fields(td, llbc) {
        let attr_rows: Vec<(String, ValueType)> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let fname = field_decl_name(i, f);
                let attr_ty = tyref_to_attr_value_type_for_struct_field(
                    &f.ty,
                    td,
                    llbc,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    Some(&*struct_fields),
                );
                (fname, attr_ty)
            })
            .collect();
        struct_field_attrs
            .entry(canonical_name.clone())
            .or_insert(attr_rows);
    }
    known_struct_names.insert(name);
    known_struct_names.insert(canonical_name);
}

/// Field rows of one alias monomorphization: template field names with
/// this instance's type arguments substituted into type-variable
/// positions (`substitute_field_type`). Use-site trait refs are
/// substituted into clause-bound projections first, before the pair /
/// tagged-option shape checks, as `instantiated_field_size_align` does
/// (`rclass.py` `InstanceRepr._setup_repr` derives field storage from
/// the resolved attribute repr). Pair-slice fields split into pointer
/// and length words the same way the defining TypeDecl does. A declared
/// `&[T]` is tested after substitution (`views.rs` `pair_field_parts` /
/// `tyref_pair_field_kind`): `T = u64` is a word item and publishes
/// `items.len`.
fn alias_instance_field_rows(
    fields: &[majit_charon_reader::ullbc::FieldDecl],
    args: &[String],
    subst: &[serde_json::Value],
    trait_refs: &[serde_json::Value],
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<crate::front::semantic::FieldRow> {
    fields
        .iter()
        .enumerate()
        .flat_map(|(i, f)| {
            let fname = field_decl_name(i, f);
            let ty = if trait_refs.is_empty() {
                f.ty.clone()
            } else {
                crate::front::clause_spec::subst_tyref_clauses(&f.ty, llbc, trait_refs)
            };
            let pair_ty = subst_field_tyref_if_typevar(&ty, subst, llbc);
            if tyref_pair_field_kind(&pair_ty, llbc).is_some() {
                let len = pair_len_field_name(&fname);
                return vec![
                    field_decl_row(i, f, "usize"),
                    crate::front::semantic::FieldRow::named(len, "usize"),
                ];
            }
            if let Some(rows) = tagged_raw_option_field_rows(i, f, &fname, &ty, llbc) {
                return rows;
            }
            vec![field_row_from_decl(
                i,
                f,
                substitute_field_type(
                    &ty,
                    args,
                    subst,
                    llbc,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    tombstoned,
                ),
                llbc,
            )]
        })
        .collect()
}

/// Crate-stripped leaves shared by two or more distinct type declarations
/// in this LLBC (Struct, Enum, Opaque, or Union). RPython keys ClassDef
/// by the class object (`bookkeeper.py` `getuniqueclassdef(cls)`), so two
/// declarations can never share one; the string-carrier intern is injective
/// only while a leaf names one declaration. Alias / Unknown / builtin ADTs
/// are not identities.
fn ambiguous_adt_leaves(llbc: &Llbc) -> std::collections::HashSet<String> {
    let mut by_leaf: std::collections::HashMap<
        String,
        std::collections::HashSet<majit_ir::descr::StructId>,
    > = std::collections::HashMap::new();
    for td in llbc.iter_type_decls() {
        if type_decl_is_builtin_adt(td) {
            continue;
        }
        if matches!(td.kind, TypeDeclKind::Alias(_) | TypeDeclKind::Unknown) {
            continue;
        }
        let name = td.item_meta.name_path();
        let leaf = name
            .rsplit("::")
            .next()
            .unwrap_or(name.as_str())
            .to_string();
        let sid = majit_ir::descr::StructId::from_canonical(&strip_crate_prefix(&name));
        by_leaf.entry(leaf).or_default().insert(sid);
    }
    by_leaf
        .into_iter()
        .filter(|(_, ids)| ids.len() >= 2)
        .map(|(leaf, _)| leaf)
        .collect()
}

/// Identity rows for an Opaque or Union whose crate-stripped leaf is
/// ambiguous. Empty rows are enough for [`harden_duplicate_leaf_metadata`]
/// to see two identities; a resolved Charon layout also publishes one
/// `__pos_N` Unsigned word per field slot (or per pointer-word of `size`)
/// so a parameter ClassDef getattr-resolves the same positional aggregate
/// a constructor setattr would have installed (`rclass.py`
/// `InstanceRepr.getfieldrepr`). Unique Opaque types are not registered:
/// intern stays the leaf (`Vec`, core enums).
fn register_ambiguous_opaque_or_union_identity(
    td: &TypeDecl,
    llbc: &Llbc,
    target: &str,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    struct_origins: &mut std::collections::HashMap<String, String>,
    struct_field_attrs: &mut std::collections::HashMap<String, Vec<(String, ValueType)>>,
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    known_struct_names: &mut std::collections::HashSet<String>,
) {
    let name = td.item_meta.name_path();
    let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
    let canonical_name = strip_crate_prefix(&name);
    let sid = majit_ir::descr::StructId::from_canonical(&canonical_name);
    let (rows, attr_rows, field_offsets) = opaque_or_union_positional_rows(td, llbc, target);
    struct_fields.fields.insert(name.clone(), rows.clone());
    struct_fields
        .fields
        .insert(canonical_name.clone(), rows.clone());
    record_struct_id(
        struct_ids,
        &mut struct_fields.class_identity,
        name.clone(),
        sid,
        &canonical_name,
        crate::front::semantic::LayoutKind::Record,
    );
    record_struct_id(
        struct_ids,
        &mut struct_fields.class_identity,
        canonical_name.clone(),
        sid,
        &canonical_name,
        crate::front::semantic::LayoutKind::Record,
    );
    record_struct_id(
        struct_ids,
        &mut struct_fields.class_identity,
        leaf.clone(),
        sid,
        &canonical_name,
        crate::front::semantic::LayoutKind::Record,
    );
    let segs: Vec<&str> = name.split("::").collect();
    let module = if segs.len() >= 2 {
        segs[1..segs.len() - 1].join("::")
    } else {
        String::new()
    };
    struct_origins.entry(leaf.clone()).or_insert(module);
    struct_field_attrs
        .entry(canonical_name.clone())
        .or_insert(attr_rows);
    if !field_offsets.is_empty()
        && let Some(layout) = harvest_layout_for_target(td, llbc, target)
    {
        exact_layouts.insert(
            sid,
            crate::front::semantic::ExactLayout {
                size: layout.size,
                align: layout.align,
                field_offsets: crate::front::semantic::ExactFieldMap::from_offsets(field_offsets),
                host: Some(crate::front::host_layout::host_layout_from_type(&layout)),
            },
        );
    }
    known_struct_names.insert(name);
    known_struct_names.insert(canonical_name);
    known_struct_names.insert(leaf);
}

fn opaque_or_union_positional_rows(
    td: &TypeDecl,
    llbc: &Llbc,
    target: &str,
) -> (
    Vec<crate::front::semantic::FieldRow>,
    Vec<(String, ValueType)>,
    std::collections::HashMap<String, u64>,
) {
    let word = u64::from(llbc.target_pointer_size().unwrap_or(8));
    let layout = harvest_layout_for_target(td, llbc, target);
    let mut offsets: Vec<u64> = layout
        .as_ref()
        .and_then(|layout| {
            let variant = layout.variant_layouts.first()?;
            (!variant.field_offsets.is_empty()).then(|| variant.field_offsets.clone())
        })
        .unwrap_or_default();
    if offsets.is_empty() {
        let size = layout
            .as_ref()
            .and_then(|layout| layout.size)
            .or_else(|| harvest_size_align_for_target(td, llbc, target).and_then(|(size, _)| size))
            .unwrap_or(0);
        if size > 0 && word > 0 {
            offsets = (0..size.div_ceil(word)).map(|i| i * word).collect();
        }
    }
    let mut field_offsets = std::collections::HashMap::new();
    let mut rows = Vec::with_capacity(offsets.len());
    let mut attrs = Vec::with_capacity(offsets.len());
    for (i, off) in offsets.into_iter().enumerate() {
        let fname = majit_charon_reader::ullbc::positional_field_name(i);
        field_offsets.insert(fname.clone(), off);
        rows.push(crate::front::semantic::FieldRow::positional(
            fname.clone(),
            "usize",
        ));
        attrs.push((fname, ValueType::Unsigned));
    }
    (rows, attrs, field_offsets)
}

/// Record every spelling of an ADT that is lltype raw storage
/// (`rffi.py` `CStruct` / `adt_def_is_raw_storage`). Flavor-raw
/// classes (`rclass.py` `getgcflavor`) and Rust-repr aggregates
/// (`rclass.py` `getinstancerepr`) stay instances.
fn note_raw_word_owner(
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    td: &TypeDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) {
    if !type_decl_is_raw_word_owner(
        td,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
    ) {
        return;
    }
    let name = td.item_meta.name_path();
    let leaf = name
        .rsplit("::")
        .next()
        .unwrap_or(name.as_str())
        .to_string();
    // A transparent scalar is the inner word, not a C struct.
    // `raw_struct_ptr_annotation` must not mint SomePtr for it
    // (`derive_subject_inputcells` seeds that word).
    if struct_fields.transparent_scalar_kind(&name).is_some() {
        return;
    }
    struct_fields
        .raw_word_owners
        .insert(strip_crate_prefix(&name));
    struct_fields.raw_word_owners.insert(leaf);
    struct_fields.raw_word_owners.insert(name);
}

/// `TO._gckind == 'raw'` of the struct or enum `td` declares, the fact
/// `history.py` `getkind` and `descr.py` `get_type_flag` read off a `Ptr`.
///
/// `StructFieldRegistry.raw_word_owners` and `Llbc::is_raw_pointee_path`
/// both hold this answer, so the annotation of a pointer and its spelling in
/// a graph have one register kind.
pub(in crate::front::mir) fn type_decl_is_raw_word_owner(
    td: &TypeDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    // Closure envs that only capture Copy words are raw storage, but they
    // are not C structs. `raw_struct_ptr_annotation` must not mint SomePtr
    // for them (`tyref_input_class_root`; RPython forbids closures).
    if type_decl_is_closure_env(td) {
        return false;
    }
    // `RootScope` is the `save_point` address word (`history.py` `getkind`
    // of a raw `Ptr` / `llmemory.Address`). A depending crate sees an
    // Opaque copy, and PhantomData can look like a second field, so the
    // storage walk may miss it; the name is the residual ABI.
    gc_root_scope_type_path(td.item_meta.name_path_str())
        || adt_def_is_raw_storage(
            td.def_id,
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            &mut Vec::new(),
        )
}

/// Record every spelling of a declared-`Gc` ADT so annotation lookup
/// from a field-type string hits the same `StructId` harvest seeded.
/// `lltype.py` `GcArray` is a declared type constructor; a two-field
/// `{integer, [T; 0]}` without this fact stays a `Struct` with `_arrayfld`.
fn note_declared_gc_owner(
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    td: &TypeDecl,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) {
    let name = td.item_meta.name_path_str();
    let stripped = strip_crate_prefix(&name);
    let sid = struct_id_for_type_decl(td);
    if !struct_id_is_declared_gc(gc_struct_ids, sid, &stripped) {
        return;
    }
    let leaf = name.rsplit("::").next().unwrap_or(name).to_string();
    struct_fields.gc_struct_ids.insert(sid);
    struct_fields
        .gc_struct_ids
        .insert(majit_ir::descr::StructId::from_canonical(&name));
    struct_fields
        .gc_struct_ids
        .insert(majit_ir::descr::StructId::from_canonical(&stripped));
    struct_fields
        .gc_struct_ids
        .insert(majit_ir::descr::StructId::from_canonical(&leaf));
}

/// One declaring class's contribution to an inherited exception attr.
///
/// `row_ty` / `attr_ty` / `raw_owned` are the row registration already
/// publishes for that declaration. `s_value` is
/// `Bookkeeper::project_struct_field_type` of `row_ty`, the annotation
/// `Attribute.merge` unions.
struct ExceptionClassAttrDecl {
    variant_name: String,
    field_index: usize,
    is_positional: bool,
    is_atomic: bool,
    /// `tyref_to_ast_string` of the declared type.
    declared: String,
    row_ty: String,
    attr_ty: ValueType,
    raw_owned: Option<crate::front::semantic::RawOwnedField>,
    s_value: crate::annotator::model::SomeValue,
    one_word: bool,
    kind: ExceptionClassAttrKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExceptionClassAttrKind {
    /// By-value `String` → `"str"` / `ValueType::Str`.
    Str,
    /// By-value `Vec<String>` → [`RPY_LIST_OF_STR`].
    ListOfStr,
    /// By-value raw-flavor struct → `*mut T` plus `raw_owned`.
    RawOwned,
    Ordinary,
}

struct ExceptionClassAttrGroup {
    owner: String,
    field: String,
    decls: Vec<ExceptionClassAttrDecl>,
}

fn exception_class_attr_types_panic(
    class_name: &str,
    field_name: &str,
    decls: &[&ExceptionClassAttrDecl],
) -> ! {
    let mut spellings = Vec::new();
    for decl in decls {
        if !spellings.iter().any(|spelling| spelling == &decl.declared) {
            spellings.push(decl.declared.as_str());
        }
    }
    panic!(
        "exception class {class_name}.{field_name}: field type {}",
        spellings.join(" ∪ ")
    )
}

fn exception_class_annotation_is_uninformative(
    annotation: &crate::annotator::model::SomeValue,
) -> bool {
    match annotation {
        crate::annotator::model::SomeValue::Impossible => true,
        // No `ClassDef`: `unionof` cannot see the pointee (`SomeInstance`
        // with `classdef=None`). Two different names compare equal.
        crate::annotator::model::SomeValue::Instance(instance) => instance.classdef.is_none(),
        _ => false,
    }
}

fn exception_class_annotation_is_list_of_str(
    annotation: &crate::annotator::model::SomeValue,
) -> bool {
    let crate::annotator::model::SomeValue::List(list) = annotation else {
        return false;
    };
    let item = list.listdef.listitem_rc();
    let item = item.borrow();
    !item.resized
        && !item.mutated
        && matches!(item.s_value, crate::annotator::model::SomeValue::String(_))
}

/// Byte size of `lltype` at `signed_size`. `Signed` / `Unsigned` use
/// that size (`primitive_byte_size_for`), not the pointer word.
fn exception_class_integer_byte_size(
    lltype: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    signed_size: usize,
) -> Option<usize> {
    let signed = i64::try_from(signed_size).ok()?;
    let word = i64::try_from(crate::layout::target_word_size()).ok()?;
    let bytes = crate::translator::rtyper::lltypesystem::llmemory::primitive_byte_size_for(
        lltype, word, signed,
    )
    .ok()?;
    usize::try_from(bytes).ok()
}

/// `(spelling, ValueType, collapsed lltype)` of a `SomeInteger`.
///
/// `SomeInteger.rtyper_makerepr` is `build_number(None, knowntype)`.
/// `array_of_lltype_identity_for` is that lltype after `r_longlong is
/// r_int` when `Signed` is 8 bytes. The spelling is the uncollapsed
/// name when `scalar_lltype_for` still projects it onto the collapsed
/// type (`r_longlong` stays `i64`), otherwise `lltype_item_spelling`.
fn exception_class_integer_storage(
    annotation: &crate::annotator::model::SomeValue,
    signed_size: usize,
) -> Option<(
    String,
    ValueType,
    crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
)> {
    use crate::annotator::model::SomeValue;
    let SomeValue::Integer(int) = annotation else {
        return None;
    };
    let built = crate::translator::rtyper::lltypesystem::lltype::build_number_for(
        None,
        int.base.knowntype,
        signed_size,
    )
    .ok()?;
    let lltype = crate::codewriter::call::array_of_lltype_identity_for(&built, signed_size);
    // `r_longlong` stays `i64` (`lltype_item_spelling` of the uncollapsed
    // Number) when `scalar_lltype_for` still projects that spelling onto
    // the collapsed type. `signed_long_long_for(4)` is that Number.
    let uncollapsed = crate::codewriter::call::lltype_item_spelling(
        &crate::translator::rtyper::lltypesystem::lltype::build_number_for(
            None,
            int.base.knowntype,
            4,
        )
        .ok()?,
    )?;
    let spelling = if crate::annotator::bookkeeper::scalar_lltype_for(&uncollapsed, signed_size)
        .as_ref()
        == Some(&lltype)
    {
        uncollapsed
    } else {
        crate::codewriter::call::lltype_item_spelling(&lltype)?
    };
    let value_type = crate::codewriter::annotation_state::somevalue_to_valuetype(annotation);
    Some((spelling, value_type, lltype))
}

/// Storage spelling of a generalized annotation.
///
/// A `SomeInteger` follows [`exception_class_integer_storage`]
/// (`build_number` of the knowntype). `int` is `isize`, `r_uint` is
/// `usize`, `r_longlong` is `i64`, `r_ulonglong` is `u64`.
fn exception_class_annotation_repr(
    annotation: &crate::annotator::model::SomeValue,
    signed_size: usize,
) -> Option<(String, ValueType)> {
    use crate::annotator::model::SomeValue;
    match annotation {
        SomeValue::Integer(_) => exception_class_integer_storage(annotation, signed_size)
            .map(|(spelling, value_type, _)| (spelling, value_type)),
        SomeValue::Bool(_) => Some(("bool".to_string(), ValueType::Bool)),
        SomeValue::Float(_) => Some(("f64".to_string(), ValueType::Float)),
        SomeValue::SingleFloat(_) => Some(("f32".to_string(), ValueType::SingleFloat)),
        SomeValue::String(_) => Some(("str".to_string(), ValueType::Str)),
        SomeValue::Char(_) | SomeValue::UnicodeCodePoint(_) => {
            Some(("char".to_string(), ValueType::Int))
        }
        SomeValue::List(_) if exception_class_annotation_is_list_of_str(annotation) => Some((
            RPY_LIST_OF_STR.to_string(),
            ValueType::Ref(Some(RPY_LIST_OF_STR.to_string())),
        )),
        _ => None,
    }
}

fn exception_class_declared_attr(
    variant_name: &str,
    field_index: usize,
    field: &FieldDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    bk: &std::rc::Rc<crate::annotator::bookkeeper::Bookkeeper>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
) -> ExceptionClassAttrDecl {
    let by_value_string = tyref_is_by_value_alloc_string(&field.ty, llbc);
    let by_value_list_of_str = tyref_is_by_value_vec_string(&field.ty, llbc);
    let raw_owned_attr = if by_value_string || by_value_list_of_str {
        None
    } else {
        exception_class_raw_owned_attr(
            &field.ty,
            llbc,
            no_tombstoned_leaves(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
            ambiguous_leaves,
            Some(struct_fields),
        )
    };
    let kind = if by_value_string {
        ExceptionClassAttrKind::Str
    } else if by_value_list_of_str {
        ExceptionClassAttrKind::ListOfStr
    } else if raw_owned_attr.is_some() {
        ExceptionClassAttrKind::RawOwned
    } else {
        ExceptionClassAttrKind::Ordinary
    };
    // A by-value `alloc::string::String` is the rstr attr. `"str"` is the
    // spelling `project_struct_field_type` maps to `s_str0()`. The register
    // bank is `ValueType::Str`. A borrow or raw pointer keeps the address.
    //
    // A by-value `Vec<String>` is an unresized list of str
    // (`ArgErrMissing.__init__` stores `missing` as that list). The row
    // spelling is [`RPY_LIST_OF_STR`]: one pointer word,
    // `SomeList(s_str0())`. It is not published as `Vec<String>`.
    //
    // A by-value raw-flavor struct is the one-word `*mut T` row
    // (`PyCode._signature` / `BuiltinCode.sig`). `raw_owned` records the
    // moved value so the store boxes it; a field declared as `*mut T` does
    // not.
    let (row_ty, attr_ty, raw_owned) = if by_value_string {
        ("str".to_string(), ValueType::Str, None)
    } else if by_value_list_of_str {
        (
            RPY_LIST_OF_STR.to_string(),
            ValueType::Ref(Some(RPY_LIST_OF_STR.to_string())),
            None,
        )
    } else if let Some(raw) = raw_owned_attr {
        let raw_owned = crate::front::semantic::RawOwnedField {
            type_path: raw.type_path,
            size: raw.size,
            align: raw.align,
        };
        (
            raw.spelling,
            ValueType::Ref(Some(raw.class_root)),
            Some(raw_owned),
        )
    } else {
        (
            annotation_struct_field_type(
                &field.ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                ambiguous_leaves,
                Some(struct_fields),
            ),
            tyref_to_attr_value_type_with(
                &field.ty,
                llbc,
                no_tombstoned_leaves(),
                gc_struct_ids,
                raw_alloc_flavor_structs,
                Some(struct_fields),
            ),
            None,
        )
    };
    let s_value = bk.project_struct_field_type(&row_ty);
    ExceptionClassAttrDecl {
        variant_name: variant_name.to_string(),
        field_index,
        is_positional: field.name.is_none(),
        is_atomic: tyref_atomic_arg(&field.ty, llbc).is_some(),
        declared: tyref_to_ast_string(&field.ty, llbc),
        row_ty,
        attr_ty,
        raw_owned,
        s_value,
        one_word: exception_class_attr_is_one_word(
            &field.ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            Some(struct_fields),
        ),
        kind,
    }
}

fn exception_class_order_owner<'a>(
    owner: &str,
    decls: &'a [ExceptionClassAttrDecl],
) -> Vec<&'a ExceptionClassAttrDecl> {
    let mut ordered = Vec::with_capacity(decls.len());
    if let Some(owner_decl) = decls.iter().find(|decl| decl.variant_name == owner) {
        ordered.push(owner_decl);
    }
    for decl in decls {
        if decl.variant_name != owner {
            ordered.push(decl);
        }
    }
    ordered
}

fn exception_class_owner_field_row(
    owner: &ExceptionClassAttrDecl,
    field_name: &str,
    row_ty: String,
    raw_owned: Option<crate::front::semantic::RawOwnedField>,
) -> crate::front::semantic::FieldRow {
    let mut row = if owner.is_positional {
        crate::front::semantic::FieldRow::positional(
            majit_charon_reader::ullbc::positional_field_name(owner.field_index),
            row_ty,
        )
    } else {
        crate::front::semantic::FieldRow::named(field_name, row_ty)
    };
    row = row.with_atomic(owner.is_atomic);
    if let Some(raw_owned) = raw_owned {
        row = row.with_raw_owned(raw_owned);
    }
    row
}

fn exception_class_publish_owner(
    owner: &ExceptionClassAttrDecl,
    field_name: &str,
) -> (crate::front::semantic::FieldRow, (String, ValueType)) {
    let row = exception_class_owner_field_row(
        owner,
        field_name,
        owner.row_ty.clone(),
        owner.raw_owned.clone(),
    );
    (row, (field_name.to_string(), owner.attr_ty.clone()))
}

fn exception_class_rows_agree(decls: &[&ExceptionClassAttrDecl]) -> bool {
    let owner = decls[0];
    decls.iter().all(|decl| {
        decl.row_ty == owner.row_ty
            && decl.attr_ty == owner.attr_ty
            && decl.raw_owned == owner.raw_owned
    })
}

fn exception_class_flags_agree(
    decls: &[&ExceptionClassAttrDecl],
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let owner_flag =
        crate::codewriter::call::get_type_flag(&decls[0].row_ty, raw_alloc_flavor_structs);
    decls.iter().all(|decl| {
        crate::codewriter::call::get_type_flag(&decl.row_ty, raw_alloc_flavor_structs) == owner_flag
    })
}

/// `ClassDef._generalize_attr` / `Attribute.merge` for one inherited name.
///
/// The owner's declaration is first (`getallsubdefs` yields the owner,
/// then subclasses). `unionof` merges the projected `s_value`s. A
/// `UnionError` is the `AnnotatorError`. The row is registered on the
/// owner only.
fn exception_class_generalized_owner_row(
    class_name: &str,
    field_name: &str,
    owner_variant: &str,
    decls: &[ExceptionClassAttrDecl],
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    signed_size: usize,
) -> (crate::front::semantic::FieldRow, (String, ValueType)) {
    let ordered = exception_class_order_owner(owner_variant, decls);
    if ordered.is_empty() || ordered[0].variant_name != owner_variant {
        panic!(
            "exception class {class_name}.{field_name}: {owner_variant} owns the field but has no declaration"
        );
    }
    let distinct = ordered
        .iter()
        .any(|decl| decl.declared != ordered[0].declared);
    // A single declaration that is not one word keeps the placement
    // panic. Differing declarations name both types.
    if !ordered[0].one_word && !distinct {
        panic!(
            "exception class {class_name}.{field_name}: field type {} is not a one-word attr",
            ordered[0].declared
        );
    }
    if ordered.iter().any(|decl| !decl.one_word) && distinct {
        exception_class_attr_types_panic(class_name, field_name, &ordered);
    }
    // `SomeImpossibleValue` is bottom (`impossible ∪ X = X`). A
    // declaration this bookkeeper cannot project must not disappear
    // into the other side's annotation.
    if ordered
        .iter()
        .any(|decl| exception_class_annotation_is_uninformative(&decl.s_value))
        && distinct
    {
        exception_class_attr_types_panic(class_name, field_name, &ordered);
    }
    let acc = match crate::annotator::model::unionof(ordered.iter().map(|decl| &decl.s_value)) {
        Ok(acc) => acc,
        Err(_) => exception_class_attr_types_panic(class_name, field_name, &ordered),
    };
    let owner = ordered[0];
    if ordered.iter().any(|decl| decl.raw_owned != owner.raw_owned) {
        exception_class_attr_types_panic(class_name, field_name, &ordered);
    }
    match owner.kind {
        ExceptionClassAttrKind::Str => {
            if !matches!(acc, crate::annotator::model::SomeValue::String(_)) {
                exception_class_attr_types_panic(class_name, field_name, &ordered);
            }
        }
        ExceptionClassAttrKind::ListOfStr => {
            if !exception_class_annotation_is_list_of_str(&acc) {
                exception_class_attr_types_panic(class_name, field_name, &ordered);
            }
        }
        ExceptionClassAttrKind::RawOwned | ExceptionClassAttrKind::Ordinary => {}
    }
    if exception_class_rows_agree(&ordered) {
        return exception_class_publish_owner(owner, field_name);
    }
    match owner.kind {
        // The by-value row is the representation of that annotation.
        ExceptionClassAttrKind::Str | ExceptionClassAttrKind::ListOfStr => {
            exception_class_publish_owner(owner, field_name)
        }
        ExceptionClassAttrKind::RawOwned => {
            if exception_class_flags_agree(&ordered, raw_alloc_flavor_structs) {
                exception_class_publish_owner(owner, field_name)
            } else {
                exception_class_attr_types_panic(class_name, field_name, &ordered);
            }
        }
        ExceptionClassAttrKind::Ordinary => {
            // Same `get_type_flag` and an unwidened `unionof`
            // (`compute_restype` of equal knowntypes) keep the owner's
            // row. A wider integer takes the declaration whose
            // `scalar_lltype_for` and `get_type_flag` size are
            // `build_number` of the unioned knowntype
            // (`array_of_lltype_identity_for`), or that spelling when
            // none matches.
            let widened = ordered.iter().any(|decl| decl.s_value != acc);
            if exception_class_flags_agree(&ordered, raw_alloc_flavor_structs) && !widened {
                return exception_class_publish_owner(owner, field_name);
            }
            if let Some((canon_ty, canon_vt, lltype)) =
                exception_class_integer_storage(&acc, signed_size)
            {
                if let Some(size) = exception_class_integer_byte_size(&lltype, signed_size) {
                    let projects = |row_ty: &str, attr_ty: &ValueType| {
                        let (_, _, flag_size) = crate::codewriter::call::get_type_flag(
                            row_ty,
                            raw_alloc_flavor_structs,
                        );
                        attr_ty == &canon_vt
                            && crate::annotator::bookkeeper::scalar_lltype_for(row_ty, signed_size)
                                .as_ref()
                                == Some(&lltype)
                            && flag_size == size
                    };
                    if projects(&owner.row_ty, &owner.attr_ty) {
                        return exception_class_publish_owner(owner, field_name);
                    }
                    if let Some(decl) = ordered
                        .iter()
                        .find(|decl| projects(&decl.row_ty, &decl.attr_ty))
                    {
                        return (
                            exception_class_owner_field_row(
                                owner,
                                field_name,
                                decl.row_ty.clone(),
                                None,
                            ),
                            (field_name.to_string(), decl.attr_ty.clone()),
                        );
                    }
                }
                return (
                    exception_class_owner_field_row(owner, field_name, canon_ty, None),
                    (field_name.to_string(), canon_vt),
                );
            }
            let Some((canon_ty, canon_vt)) = exception_class_annotation_repr(&acc, signed_size)
            else {
                exception_class_attr_types_panic(class_name, field_name, &ordered);
            };
            let target =
                crate::codewriter::call::get_type_flag(&canon_ty, raw_alloc_flavor_structs);
            if crate::codewriter::call::get_type_flag(&owner.row_ty, raw_alloc_flavor_structs)
                == target
                && owner.attr_ty == canon_vt
            {
                return exception_class_publish_owner(owner, field_name);
            }
            if let Some(decl) = ordered.iter().find(|decl| {
                crate::codewriter::call::get_type_flag(&decl.row_ty, raw_alloc_flavor_structs)
                    == target
                    && decl.attr_ty == canon_vt
            }) {
                return (
                    exception_class_owner_field_row(owner, field_name, decl.row_ty.clone(), None),
                    (field_name.to_string(), decl.attr_ty.clone()),
                );
            }
            (
                exception_class_owner_field_row(owner, field_name, canon_ty, None),
                (field_name.to_string(), canon_vt),
            )
        }
    }
}

/// Record the Charon TypeDecl identity of `core::option::Option` /
/// `core::result::Result` (`tyref_is_option` / `tyref_is_result`
/// `adt_path_of`). The intern later refuses a ClassDef for those
/// declarations; a nullable `Option<P>` is `noneify` of P, and a tagged
/// Option/Result is a low-level struct value.
fn note_core_option_or_result_struct(
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    td: &TypeDecl,
) {
    let name = td.item_meta.name_path();
    let ids = match name.as_str() {
        "core::option::Option" => &mut struct_fields.option_struct_ids,
        "core::result::Result" => &mut struct_fields.result_struct_ids,
        _ => return,
    };
    let stripped = strip_crate_prefix(&name);
    ids.insert(struct_id_for_type_decl(td));
    ids.insert(majit_ir::descr::StructId::from_canonical(&name));
    if stripped != name {
        ids.insert(majit_ir::descr::StructId::from_canonical(&stripped));
    }
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return;
    };
    for v in variants {
        ids.insert(majit_ir::descr::StructId::from_canonical(&format!(
            "{stripped}::{}",
            v.name
        )));
        ids.insert(majit_ir::descr::StructId::from_canonical(&format!(
            "{name}::{}",
            v.name
        )));
    }
}

#[expect(
    clippy::type_complexity,
    reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
)]
/// Variant fields of a marked exception-class enum, on the minted classes.
///
/// Farthest declaring ancestor, same walk as registration
/// ([`crate::front::llbc_hints::exception_class_field_owner`],
/// `ClassDef.get_owner`). `ClassDef._generalize_attr` keeps one attribute
/// on that owner: `Attribute.merge` unions every declaring class's value
/// annotation (`unionof` of the `s_value`s) and the subclass copies are
/// not registered. A `UnionError`, or a result that is not one translated
/// word (`exception_class_attr_is_one_word`), panics with the owner class,
/// the field, and both declared types. The owner's row is that generalized
/// annotation and the representation derived from it. A by-value `String`,
/// `Vec<String>`, or raw-flavor struct keeps that row kind only when the
/// union is still that kind; `raw_owned` stays on the owner row. An empty
/// variant and a variant whose fields are all inherited get no rows. The
/// base class gets none.
fn register_exception_class_variant_fields(
    td: &TypeDecl,
    hint: &crate::front::llbc_hints::ExceptionClassHint,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_field_attrs: &mut std::collections::HashMap<String, Vec<(String, ValueType)>>,
) {
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return;
    };
    let enum_name = crate::front::llbc_hints::exception_class_leaf(&hint.enum_path);
    let links = crate::front::llbc_hints::parse_exception_class_overrides(
        enum_name,
        &hint.overrides,
        &hint.variants,
    );
    let mut published: Vec<(String, Vec<String>)> = Vec::with_capacity(variants.len());
    for variant in variants {
        let names = variant
            .fields
            .iter()
            .enumerate()
            .map(|(index, field)| field_decl_name(index, field))
            .collect();
        published.push((variant.name.clone(), names));
    }
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    let mut groups: Vec<ExceptionClassAttrGroup> = Vec::new();
    let declares = |published: &[(String, Vec<String>)], variant_name: &str, fname: &str| {
        published.iter().any(|(published_name, names)| {
            published_name == variant_name && names.iter().any(|candidate| candidate == fname)
        })
    };
    for variant_name in &hint.variants {
        let Some(variant) = variants
            .iter()
            .find(|variant| variant.name == *variant_name)
        else {
            continue;
        };
        for (index, field) in variant.fields.iter().enumerate() {
            let fname = field_decl_name(index, field);
            let owner = crate::front::llbc_hints::exception_class_field_owner(
                &links,
                variant_name,
                |name| declares(&published, name, &fname),
            );
            let decl = exception_class_declared_attr(
                variant_name,
                index,
                field,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                ambiguous_leaves,
                &bk,
                struct_fields,
            );
            if let Some(group) = groups
                .iter_mut()
                .find(|group| group.owner == owner && group.field == fname)
            {
                group.decls.push(decl);
            } else {
                groups.push(ExceptionClassAttrGroup {
                    owner: owner.to_string(),
                    field: fname,
                    decls: vec![decl],
                });
            }
        }
    }
    for variant_name in &hint.variants {
        let Some(variant) = variants
            .iter()
            .find(|variant| variant.name == *variant_name)
        else {
            continue;
        };
        let class_name =
            crate::front::llbc_hints::exception_class_key(&hint.enum_path, Some(variant_name));
        let mut rows = Vec::new();
        let mut attrs = Vec::new();
        for (index, field) in variant.fields.iter().enumerate() {
            let fname = field_decl_name(index, field);
            let owner = crate::front::llbc_hints::exception_class_field_owner(
                &links,
                variant_name,
                |name| declares(&published, name, &fname),
            );
            if owner != variant_name.as_str() {
                continue;
            }
            let group = groups
                .iter()
                .find(|group| group.owner == owner && group.field == fname)
                .unwrap_or_else(|| {
                    panic!(
                        "exception class {class_name}.{fname}: {owner} owns the field but has no declaration"
                    )
                });
            let (row, attr) = exception_class_generalized_owner_row(
                &class_name,
                &fname,
                owner,
                &group.decls,
                raw_alloc_flavor_structs,
                crate::layout::target_signed_size(),
            );
            rows.push(row);
            attrs.push(attr);
        }
        if rows.is_empty() {
            continue;
        }
        struct_fields.fields.insert(class_name.clone(), rows);
        struct_field_attrs.insert(class_name, attrs);
    }
}

/// FORCE attr work recorded while intern rows are still being harvested.
/// `classdesc.py` `ClassDesc._init_classdef` attaches attributes after the
/// class exists (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
/// `row_fields` is the intern harvest's field list, so the second pass
/// annotates those same slots against the completed registry.
struct PendingStructFieldAttrs {
    canonical_name: String,
    intern_spelling: String,
    owner_def_id: u64,
    layout_def_id: u64,
    handle_field_index: Option<usize>,
    handle_attr: Option<ValueType>,
    row_fields: Vec<(String, TyRef)>,
}

fn struct_decl_field_attr_rows(
    row_fields: &[(String, TyRef)],
    owner: &TypeDecl,
    layout_td: &TypeDecl,
    handle_field_index: Option<usize>,
    handle_attr: Option<ValueType>,
    canonical_name: &str,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
) -> Vec<(String, ValueType)> {
    row_fields
        .iter()
        .enumerate()
        .flat_map(|(i, (fname, ty))| {
            if tyref_is_void_zst(ty, llbc)
                && (tyref_default_is_unit(ty, llbc)
                    || !tyref_keeps_empty_class_instance(ty, llbc, no_tombstoned_leaves()))
            {
                return Vec::new();
            }
            if tyref_pair_field_kind(ty, llbc).is_some() {
                let len = pair_len_field_name(fname);
                return vec![
                    (fname.clone(), ValueType::Unsigned),
                    (len, ValueType::Unsigned),
                ];
            }
            if tyref_is_charon_tagged_option_of_raw_ptr(ty, llbc) {
                let disc = tagged_raw_option_disc_field_name(fname);
                return vec![
                    (disc, ValueType::Int),
                    (fname.clone(), ValueType::Ref(None)),
                ];
            }
            if let Some(payload_ty) = tyref_tagged_option_word_int_payload_ty(ty, llbc) {
                let disc = tagged_raw_option_disc_field_name(fname);
                return vec![(disc, ValueType::Int), (fname.clone(), payload_ty)];
            }
            let handle_ty = if handle_field_index == Some(i) {
                handle_attr.clone()
            } else {
                None
            };
            let attr_ty = handle_ty.unwrap_or_else(|| {
                let attr_owner = if handle_field_index == Some(i) {
                    owner
                } else {
                    layout_td
                };
                tyref_to_attr_value_type_for_struct_field(
                    ty,
                    attr_owner,
                    llbc,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    Some(struct_fields),
                )
            });
            vec![(
                fname.clone(),
                crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
                    canonical_name,
                    fname,
                    attr_ty,
                ),
            )]
        })
        .collect()
}

fn enum_variant_payload_attr_rows(
    variant: &VariantDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
) -> Vec<(String, ValueType)> {
    let mut vattrs = Vec::new();
    for (i, f) in variant.fields.iter().enumerate() {
        if tyref_is_void_zst(&f.ty, llbc)
            && !tyref_keeps_empty_class_instance(&f.ty, llbc, no_tombstoned_leaves())
        {
            continue;
        }
        let fname = field_decl_name(i, f);
        if tyref_pair_field_kind(&f.ty, llbc).is_some() {
            let len = pair_len_field_name(&fname);
            vattrs.push((fname, ValueType::Unsigned));
            vattrs.push((len, ValueType::Unsigned));
            continue;
        }
        if !enum_variant_field_occupies_storage(&f.ty, llbc)
            && !tyref_keeps_empty_class_instance(&f.ty, llbc, no_tombstoned_leaves())
        {
            if tyref_is_type_parameter(&f.ty, llbc) {
                vattrs.push((fname, ValueType::Unknown));
            }
            continue;
        }
        let attr_ty = if tyref_is_bytecode_arg_marker(&f.ty, llbc) {
            ValueType::Int
        } else {
            tyref_to_attr_value_type_with(
                &f.ty,
                llbc,
                no_tombstoned_leaves(),
                gc_struct_ids,
                raw_alloc_flavor_structs,
                Some(struct_fields),
            )
        };
        vattrs.push((fname, attr_ty));
    }
    vattrs
}

/// Enumeration over TypeDecls: TargetResolved numbers, no layout for
/// UnresolvedEverywhere and AbsentOnTarget. PresentUnresolvedOnTarget panics.
pub(in crate::front::mir) fn harvest_layout_for_target(
    td: &TypeDecl,
    llbc: &Llbc,
    target: &str,
) -> Option<TypeLayout> {
    match td.layout_for_target(llbc, target) {
        Ok(layout) => layout,
        Err(LayoutUseError::AbsentOnTarget { .. }) => None,
    }
}

pub(in crate::front::mir) fn harvest_size_align_for_target(
    td: &TypeDecl,
    llbc: &Llbc,
    target: &str,
) -> Option<(Option<u64>, Option<u64>)> {
    match td.size_align_for_target(llbc, target) {
        Ok(size_align) => size_align,
        Err(LayoutUseError::AbsentOnTarget { .. }) => None,
    }
}

pub(in crate::front::mir) fn derive_program_metadata(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    exception_class_hints: &[crate::front::llbc_hints::ExceptionClassHint],
) -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
    crate::front::semantic::StructFieldRegistry,
    std::collections::HashMap<String, std::collections::HashMap<i64, String>>,
    std::collections::HashMap<String, String>,
    std::collections::HashMap<String, Vec<(String, ValueType)>>,
    std::collections::HashMap<majit_ir::descr::StructId, crate::front::semantic::ExactLayout>,
    std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
) {
    // Charon resolves layout per target. Native / empty `TARGET` may
    // take the sole entry. A cross-target request reads this artefact's
    // own sidecar. Enumeration maps AbsentOnTarget to no layout;
    // PresentUnresolvedOnTarget panics.
    let target = layout_target();
    let mut known_struct_names = std::collections::HashSet::new();
    let mut known_trait_names = std::collections::HashSet::new();
    let mut struct_fields = crate::front::semantic::StructFieldRegistry::default();
    let mut enum_variant_by_discriminant: std::collections::HashMap<
        String,
        std::collections::HashMap<i64, String>,
    > = std::collections::HashMap::new();
    let mut struct_origins: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut exact_layouts: std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    > = std::collections::HashMap::new();
    // name (any spelling) → canonical StructId; `None` marks a bare leaf
    // two distinct modules share.  Inserts go through `record_struct_id`
    // below so a cross-module bare-leaf clash collapses to `None`.
    let mut struct_ids: std::collections::HashMap<String, Option<majit_ir::descr::StructId>> =
        std::collections::HashMap::new();
    let mut struct_field_attrs: std::collections::HashMap<String, Vec<(String, ValueType)>> =
        std::collections::HashMap::new();
    let ambiguous_leaves = ambiguous_adt_leaves(llbc);
    let mut pending_struct_attrs: Vec<PendingStructFieldAttrs> = Vec::new();
    let mut pending_enum_attrs: Vec<(String, u64, usize)> = Vec::new();
    let gc_seeds: Vec<_> = gc_struct_ids.iter().copied().collect();

    for (path, kind) in discover_transparent_scalar_kinds(llbc) {
        struct_fields
            .transparent_scalar_kinds
            .entry(path)
            .or_insert_with(|| transparent_scalar_value_type(kind));
    }

    for td in llbc.iter_type_decls() {
        if type_decl_is_builtin_adt(td) {
            continue;
        }
        // TypeDecl identity of core Option/Result is independent of the
        // copy-vs-original field-row registration below.
        note_core_option_or_result_struct(&mut struct_fields, td);
        // A copied import is not a second registration of the defining
        // crate's class. First-writer field rows and later exact layouts
        // would otherwise overwrite that class.
        if td.published_struct_copy {
            continue;
        }
        // The handle is the `RBigInt` it roots; it is not a ClassDef.
        if rbigint_gc_root::is_root_path(td.item_meta.name_path_str()) {
            continue;
        }
        if matches!(td.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_)) {
            note_raw_word_owner(
                &mut struct_fields,
                td,
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
            );
            note_declared_gc_owner(&mut struct_fields, td, gc_struct_ids);
        }
        let name = td.item_meta.name_path();
        match &td.kind {
            TypeDeclKind::Struct(fields) => {
                // Charon can report an outer Rust-layout wrapper whose sole
                // carrier is a transparent integer newtype. That outer value
                // has no STRUCT in RPython: `IntegerRepr.lowleveltype` is the
                // bottom scalar. Omitting only the outer row prevents SROA
                // from rematerialising it as `New` plus field operations; a
                // directly transparent newtype keeps its payload-projection
                // metadata.
                if !td.is_repr_transparent()
                    && transparent_integer_newtype_inner_field(td, fields, llbc, gc_struct_ids)
                        .is_some()
                {
                    continue;
                }
                // Register the qualified path *and* the bare leaf name
                // so downstream lookups (`canonical_call_target`'s
                // bare-leaf fallback) resolve either spelling.
                let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
                // A transparent GC handle's sole payload is a pointer to
                // `Deref::Target` (`PyError.0` is `*mut PyErrorObject`).
                // The declared field type is `PyObjectRef` (`*mut PyObject`);
                // projecting that class has no common annotator base with
                // the handle, which subclasses the object class.
                let owner_ty = type_decl_adt_tyref(td.def_id);
                let handle_payload = transparent_handle_field_spelling(
                    &owner_ty,
                    llbc,
                    no_tombstoned_leaves(),
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                );
                let handle_field_index = handle_payload
                    .as_ref()
                    .and_then(|_| transparent_nonzst_field(td, llbc).map(|(i, _)| i));
                let handle_attr = handle_payload.as_ref().and_then(|_| {
                    transparent_deref_target_class(
                        &owner_ty,
                        llbc,
                        no_tombstoned_leaves(),
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                    )
                    .map(|root| ValueType::Ref(Some(root)))
                });
                // A by-value transparent newtype is the inner struct
                // (`ModuleDictStorage` / `RDict`; `celldict.py` `erase({})`).
                // Flatten those leaves onto this class so getattr of
                // `num_live_items` resolves (`rordereddict.rtype_len`).
                let inner_fields = handle_payload
                    .is_none()
                    .then(|| transparent_by_value_inner_fields(td, llbc))
                    .flatten();
                let row_fields: &[FieldDecl] = inner_fields
                    .map(|(_, inner)| inner)
                    .unwrap_or(fields.as_slice());
                let layout_td = inner_fields.map(|(inner, _)| inner).unwrap_or(td);
                let declared_ranks = type_decl_immutable_fields(td, immutable_fields);
                // A pair-slice field is its pointer word under the field's
                // own name and its length word under `pair_len_field_name`.
                let rows: Vec<crate::front::semantic::FieldRow> = row_fields
                    .iter()
                    .enumerate()
                    .flat_map(|(i, f)| {
                        // `lltype.py Struct._names_without_voids` has no
                        // storage field for a zero-sized marker. Keep the
                        // original index for subsequent positional names.
                        if tyref_is_void_zst(&f.ty, llbc)
                            && (tyref_default_is_unit(&f.ty, llbc)
                                || !tyref_keeps_empty_class_instance(
                                    &f.ty,
                                    llbc,
                                    no_tombstoned_leaves(),
                                ))
                        {
                            return Vec::new();
                        }
                        let fname = field_decl_name(i, f);
                        if tyref_pair_field_kind(&f.ty, llbc).is_some() {
                            let len = pair_len_field_name(&fname);
                            return vec![
                                field_decl_row(i, f, "usize"),
                                crate::front::semantic::FieldRow::named(len, "usize"),
                            ];
                        }
                        if let Some(rows) = tagged_raw_option_field_rows(i, f, &fname, &f.ty, llbc)
                        {
                            return rows;
                        }
                        let layout = match (handle_field_index == Some(i), handle_payload.as_ref())
                        {
                            (true, Some(spelling)) => spelling.clone(),
                            _ => published_struct_field_layout(
                                &name,
                                &fname,
                                &f.ty,
                                type_decl_is_closure_env(td),
                                llbc,
                                gc_struct_ids,
                                raw_alloc_flavor_structs,
                                &ambiguous_leaves,
                                Some(&struct_fields),
                            ),
                        };
                        let field_ty =
                            crate::virtualizable_decl::overlay_virtualizable_llfield_layout(
                                &strip_crate_prefix(&name),
                                &fname,
                                layout,
                            );
                        vec![field_row_from_decl(i, f, field_ty, llbc)]
                    })
                    .map(|row| {
                        let rank = declared_ranks
                            .into_iter()
                            .flatten()
                            .find(|(field, _)| *field == row.name)
                            .map(|(_, rank)| *rank);
                        row.with_immutable(rank)
                    })
                    .collect();
                let canonical_name = strip_crate_prefix(&name);
                // By-value `#[repr(transparent)]` is the unique non-ZST
                // field's layout (`transparent_nonzst_field`). Record the
                // *inner* spelling — `tyref_to_field_layout_string_with` of
                // the wrapper keeps a `ValueType::Ref` handle leaf
                // (`PyError`). Qualify the inner the same way
                // `field_row_struct_identity` qualifies a pointer field
                // (`*mut PyObject` → `*mut pyobject::PyObject`) so
                // `field_row_lltype` of the wrapper intern's the same
                // pointer as a bare inner field. Skip a Deref handle: its
                // harvest row is already the payload pointer
                // (`transparent_handle_field_spelling`). Skip a generic
                // wrapper (`UnsafeCell<T>`): its template field is the
                // type parameter, so only an instantiation knows the
                // inner. `field_row_lltype` peels before the nested
                // inline Struct arm (`rordereddict.py` `get_ll_dict`;
                // `lltype.py` `_interior_ptr._expose` of a Ptr field).
                // A layout sidecar (`target_fun_decls().is_some()`) strips
                // `trait_impls`, so `handle_payload` cannot detect `impl Deref`
                // handles (`PyError`, `FrameAnchor`, `ExecutionContextRef`)
                // there; only the host artefact records `transparent_inners`.
                // Never peel the exception carrier handle either
                // (`alias_exception_carrier_handle`).
                let is_exception_carrier = !llbc.exception_carrier().is_empty()
                    && td.item_meta.name_path_str() == llbc.exception_carrier();
                if llbc.target_fun_decls().is_none()
                    && td.is_repr_transparent()
                    && !is_exception_carrier
                    && handle_payload.is_none()
                    && let Some((index, _)) = transparent_nonzst_field(td, llbc)
                    && let Some(field) = fields.get(index)
                    && !tyref_mentions_typevar(&field.ty, llbc)
                    && let Some(inner) = transparent_inner_field_layout_spelling(
                        &field.ty,
                        llbc,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                        &ambiguous_leaves,
                        Some(&struct_fields),
                    )
                    && inner != name
                    && inner != canonical_name
                    && inner != leaf
                {
                    struct_fields.note_transparent_inner(name.clone(), inner.clone());
                    if canonical_name != name && canonical_name.contains("::") {
                        struct_fields.note_transparent_inner(canonical_name.clone(), inner);
                    }
                }
                // Intern of the template lookup (`bytecode::CodeObject`)
                // is the unique Instantiated class root. Instantiated
                // own-args (`Request<[u8]>`) stay on their own key;
                // unique-fill is None when instantiations differ.
                let intern_spelling = unique_foreign_generic_struct_instantiation_suffix(
                    td.item_meta.name_path_str(),
                    llbc,
                    no_tombstoned_leaves(),
                )
                .map(|suffix| {
                    majit_ir::descr::canonical_struct_name(&format!("{canonical_name}{suffix}"))
                })
                .filter(|root| root.contains('<'))
                .unwrap_or_else(|| canonical_name.clone());
                struct_fields.fields.insert(name.clone(), rows.clone());
                struct_fields
                    .fields
                    .insert(canonical_name.clone(), rows.clone());
                // Dual-register that Instantiated intern key onto this
                // TypeDecl's StructId. Operand `class_root` can name a
                // different type (`FrameAnchor` → `pyframe::PyFrame`)
                // and must not share the key.
                if intern_spelling != name
                    && intern_spelling != canonical_name
                    && intern_spelling != leaf
                {
                    struct_fields
                        .fields
                        .insert(intern_spelling.clone(), rows.clone());
                }
                struct_fields.fields.insert(leaf.clone(), rows);
                // Object identity for this struct type, minted from the
                // crate-stripped qualified path — the spelling the descr
                // layer keys `LLType::Struct` on and the runtime macro
                // publishes.  Every name spelling (full-crate, stripped,
                // bare leaf) resolves to it through the resolver table.
                let layout_kind = type_decl_layout_kind(layout_td, llbc, &gc_seeds);
                let sid = majit_ir::descr::StructId::from_canonical(&canonical_name);
                record_struct_id(
                    &mut struct_ids,
                    &mut struct_fields.class_identity,
                    name.clone(),
                    sid,
                    &intern_spelling,
                    layout_kind,
                );
                record_struct_id(
                    &mut struct_ids,
                    &mut struct_fields.class_identity,
                    canonical_name.clone(),
                    sid,
                    &intern_spelling,
                    layout_kind,
                );
                record_struct_id(
                    &mut struct_ids,
                    &mut struct_fields.class_identity,
                    leaf.clone(),
                    sid,
                    &intern_spelling,
                    layout_kind,
                );
                if intern_spelling != name
                    && intern_spelling != canonical_name
                    && intern_spelling != leaf
                {
                    record_struct_id(
                        &mut struct_ids,
                        &mut struct_fields.class_identity,
                        intern_spelling.clone(),
                        sid,
                        &intern_spelling,
                        layout_kind,
                    );
                }
                // Exact field byte offsets from Charon's resolved layout
                // (the true Rust layout, not the heuristic).  Field index
                // `i` matches the declaration order Charon offsets by.
                // Absent layout (opaque type) leaves the type unrecorded;
                // the heuristic provider covers it.  Keyed by the identity
                // token — one entry per type definition.
                if let Some(layout) = harvest_layout_for_target(layout_td, llbc, &target) {
                    exact_layouts.insert(
                        sid,
                        exact_layout_from_charon(row_fields, &layout, llbc, &[]),
                    );
                }
                // `bytecode::UnverifiedCodeObject` is `repr(Rust)` and Charon
                // leaves its offsets unresolved. A real layout, even an empty
                // one from a later extraction, wins; the probe fills only
                // a missing entry. Host `offset_of` is not applied when
                // the target word disagrees with this process.
                let unresolved = exact_layouts
                    .get(&sid)
                    .is_none_or(|exact| exact.field_offsets.is_empty());
                if unresolved
                    && let Some(exact) = crate::codeobject_layout::exact_layout_for(&canonical_name)
                {
                    // Instantiation STRUCT identity is
                    // `concrete_adt_struct_id`: template plus the intern
                    // `<…>` suffix. `get_field_descr` / `llmemory.offsetof`
                    // read that STRUCT; it has the probed host layout.
                    if let Some(args) = majit_ir::descr::generic_args_span(&intern_spelling) {
                        exact_layouts
                            .entry(sid.instantiate(args))
                            .or_insert_with(|| exact.clone());
                    }
                    exact_layouts.insert(sid, exact);
                }
                // `bare leaf → crate-relative module`: drop the crate
                // prefix (first segment) and the leaf (last segment) so
                // the value matches the runtime def-path
                // (`intobject::W_IntObject` ← `pyre_object::intobject::
                // W_IntObject`).  First-write-wins on duplicate leaves
                // defined in distinct modules; the loser's qualified
                // `name` key still resolves through the dual-publish.
                let segs: Vec<&str> = name.split("::").collect();
                let module = if segs.len() >= 2 {
                    segs[1..segs.len() - 1].join("::")
                } else {
                    String::new()
                };
                struct_origins.entry(leaf.clone()).or_insert(module);
                // Register-class rows for `FORCE_ATTRIBUTES_INTO_CLASSES`,
                // keyed by the crate-stripped defining path. This is the
                // closest Rust-side stand-in for RPython's class-object key:
                // same-leaf structs in distinct modules stay distinct, and
                // the spelling matches the def-path convention used by
                // `STRUCT_ORIGIN_REGISTRY`. Intern rows of every TypeDecl
                // are in the registry first (`bookkeeper.py`
                // `Bookkeeper.getuniqueclassdef`); attrs are filled after
                // this loop (`ClassDesc._init_classdef`). Instantiated intern
                // (`bytecode::CodeObject<ConstantData>`) is the same class
                // object (`rclass.py` `_immutable_fields_`).
                pending_struct_attrs.push(PendingStructFieldAttrs {
                    canonical_name: canonical_name.clone(),
                    intern_spelling: intern_spelling.clone(),
                    owner_def_id: td.def_id,
                    layout_def_id: layout_td.def_id,
                    handle_field_index,
                    handle_attr,
                    row_fields: row_fields
                        .iter()
                        .enumerate()
                        .map(|(i, f)| (field_decl_name(i, f), f.ty.clone()))
                        .collect(),
                });
                if intern_spelling != name
                    && intern_spelling != canonical_name
                    && intern_spelling != leaf
                {
                    known_struct_names.insert(intern_spelling);
                }
                known_struct_names.insert(name);
                known_struct_names.insert(canonical_name);
                known_struct_names.insert(leaf);
            }
            TypeDeclKind::Enum(variants) => {
                // Enums register under their type name *and* under each
                // variant path (`Strategy::Empty`, `Strategy::IntKeyed`,
                // …) so a synthetic Aggregate(SyntheticTransparentCtor)
                // can be matched downstream.
                let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
                // The crate-stripped `module::Enum` spelling — the
                // canonical key `canonical_struct_name(enum_leaf)` resolves
                // to (`STRUCT_ORIGIN_REGISTRY` prepends the same
                // crate-stripped module path).  The annotator interns the
                // base and its variants under this spelling
                // (`intern_enum_variant_host`), so registering rows /
                // attrs here lets `project_struct_rows` and the FORCE
                // table find them on the one class object the narrowing
                // and the constructor share.
                let canon_base = strip_crate_prefix(&name);
                // Register the bare-leaf → crate-relative module origin, the
                // same way the struct arm does above.  `intern_enum_variant_host`
                // relies on `canonical_struct_name(leaf)` resolving to the
                // `module::Enum` spelling so the constructor side (owner tail =
                // bare leaf) and the discriminant-narrowing side (the base
                // classdef's canonical name) normalise to one cache key; without
                // the origin the bare leaf passes through unchanged and the two
                // sides mint sibling classdefs for one Rust enum.  First-write-
                // wins on duplicate leaves; `harden_duplicate_leaf_metadata`
                // empties the entry when distinct modules collide.
                let module = canon_base
                    .rsplit_once("::")
                    .map(|(m, _)| m.to_string())
                    .unwrap_or_default();
                struct_origins.entry(leaf.clone()).or_insert(module);
                known_struct_names.insert(name.clone());
                known_struct_names.insert(leaf.clone());
                let marked_hint =
                    exception_class_hint_for_paths(exception_class_hints, &name, &canon_base);
                // Variant field rows belong to the defining crate
                // (`ItemMeta::is_local`). A later crate's copy spells a
                // nested ADT as its leaf (`charon_adt_to_ast_string`'s
                // Path arm) where the defining crate records the
                // crate-stripped path (`field_row_struct_identity`).
                // `absorb_struct_fields` keeps the row already stored,
                // so the copy inserts none and the defining rows stay.
                if let Some(hint) = marked_hint
                    && td.item_meta.is_local
                {
                    register_exception_class_variant_fields(
                        td,
                        hint,
                        llbc,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                        &ambiguous_leaves,
                        &mut struct_fields,
                        &mut struct_field_attrs,
                    );
                }
                let marked = marked_hint.is_some();
                // Register the enum base class in `struct_fields` with
                // only the synthetic `__discriminant` tag — the sum-type
                // base carries the discriminant, each variant subclass
                // carries its OWN payload fields (`rclass.py:499-518`,
                // registered below under `{enum}::{variant}` keys and
                // projected onto the variant classdef by
                // `getuniqueclassdef_for_enum_variant`).
                // `Rvalue::Discriminant` lowers to
                // `FieldRead("__discriminant")` on the base; a payload
                // projection resolves on the narrowed `SomeInstance(variant)`
                // receiver (`enum_variant_narrowing_knowntypedata`) and
                // reads at the variant-qualified runtime offset
                // (`resolve_adt_field` owner_root = `{enum_leaf}::{variant}`).
                // `__discriminant` width.  For a FIELDLESS enum the tag IS
                // the whole value, so model it at the enum's true byte size
                // — the heuristic layout then sizes an inline field of this
                // enum exactly (`W_ListObject.strategy` = 1 byte for a
                // `repr(u8)` `ListStrategy`), so a discriminant read of the
                // field reads only the tag, not 7 trailing padding bytes.  A
                // data-carrying enum's `layout.size` includes the variant
                // payload, which is not the tag width, so keep the wide
                // `i64` model there (the tag still sits in the low bytes; a
                // switch key compares equal under the wide read).
                // The fieldless tag is modeled at an UNSIGNED width (u8/u16/u32).
                // This is correct only while every variant discriminant is
                // non-negative: a signed-repr / negative-discriminant enum would
                // zero-extend the tag on read (e.g. `-1` → `255`) while Charon's
                // variant key stays the negative `discriminant_i64()`, so the
                // JIT switch/guard would take the wrong arm. All fieldless enums
                // lowered here today (ListStrategy / ArrayKind / DictViewKind /
                // StrategyKind / ExcKind …) use the default non-negative
                // discriminants, so unsigned is exact. A negative-discriminant
                // enum would need a signed width here AND a sign-extending field
                // read; revisit if one is introduced.
                // A FIELDLESS (C-like) enum is modeled by-value as its
                // discriminant integer (`tyref_to_value_type` colors it
                // `Int`; `Rvalue::Discriminant` / `discriminant_value` alias
                // that int; the constructor folds to `ConstInt`), so it has
                // no `SomeInstance` base and needs no `__discriminant`-only
                // base ClassDef.  Skip the base + variant-subclass
                // registration entirely for it (only the payload-enum sum
                // type needs the base tag carrier + per-variant subclasses).
                // The inline-field read (`self.strategy`) sizes off the
                // enum's OWN Charon layout (`inline_fieldless_enum_field_tag0`
                // / the container field descr), not this registration, and
                // `enum_variant_by_discriminant` (kept below) supplies the
                // switch-arm discr→name mapping — both independent of the
                // base ClassDef.
                let fieldless = type_decl_is_fieldless_enum(td, llbc);
                let enum_layout = harvest_layout_for_target(td, llbc, &target);
                let base_sid = majit_ir::descr::StructId::from_canonical(&canon_base);
                // The tag is an int-bank value, but its physical width is
                // not necessarily a machine word. Charon records the exact
                // `Branch.int_ty`; using `i64` for a u8/u16/u32 tag reads
                // adjacent payload bytes and can select an unreachable switch
                // arm.  `i64` remains the model only where NO tag width was
                // recorded at all.  A tag that was recorded and declined is a
                // width no field type spells (`I128`/`U128`), and modelling it
                // as `i64` would name half of it: register no base at all
                // there, so a discriminant read declines instead of resolving
                // to a descriptor that reads eight of sixteen bytes.
                let discr_ty = enum_layout
                    .as_ref()
                    .and_then(|layout| layout.discriminant_int_type());
                let tag_recorded_but_unspellable = discr_ty.is_none()
                    && enum_layout
                        .as_ref()
                        .is_some_and(|layout| layout.has_branch_discriminant());
                let base_has_discriminant = !fieldless && !tag_recorded_but_unspellable;
                let explicit_sum_shell = enum_uses_explicit_sum_shell(
                    &name,
                    variants,
                    enum_layout.as_ref(),
                    base_has_discriminant,
                );
                if !fieldless && !tag_recorded_but_unspellable {
                    if !marked {
                        let discr_ty = if explicit_sum_shell {
                            sum_shell_discriminant_type(discr_ty).to_string()
                        } else {
                            discr_ty.unwrap_or("i64").to_string()
                        };
                        let rows: Vec<(String, String)> =
                            vec![("__discriminant".to_string(), discr_ty)];
                        struct_fields.fields.insert(name.clone(), rows.clone());
                        struct_fields.fields.insert(leaf.clone(), rows.clone());
                        struct_fields.fields.insert(canon_base.clone(), rows);
                    }
                    // Object identity for the enum base, minted from the
                    // crate-stripped `module::Enum`. A marked exception
                    // class skips the `__discriminant` field rows (the
                    // base class gets none) and still records intern
                    // identity so `intern_class_key` resolves the leaf
                    // alias (`Bookkeeper.getdesc`).
                    record_struct_id(
                        &mut struct_ids,
                        &mut struct_fields.class_identity,
                        name.clone(),
                        base_sid,
                        &canon_base,
                        crate::front::semantic::LayoutKind::Enum,
                    );
                    record_struct_id(
                        &mut struct_ids,
                        &mut struct_fields.class_identity,
                        leaf.clone(),
                        base_sid,
                        &canon_base,
                        crate::front::semantic::LayoutKind::Enum,
                    );
                    record_struct_id(
                        &mut struct_ids,
                        &mut struct_fields.class_identity,
                        canon_base.clone(),
                        base_sid,
                        &canon_base,
                        crate::front::semantic::LayoutKind::Enum,
                    );
                }
                // Per-variant field rows + exact offsets under
                // `{enum}::{variant}` keys — the RPython sum-type subclass
                // layout where each variant carries its OWN fields, the base
                // only the discriminant (`rclass.py:499-518`).  These feed the
                // variant subclasses (their `getuniqueclassdef_for_enum_variant`
                // attr projection) and the per-variant runtime offsets.
                // Dual-published under the qualified and bare-leaf spellings
                // because `resolve_adt_field` emits `owner_root` =
                // `{enum_leaf}::{variant}`.  No cross-variant dedup: each
                // variant owns its field namespace.
                // `Result<T, E>` and `Option<T>` are not materialised as
                // Rust's native enums in translated code.  The inverse
                // exception transform removes ordinary `?` paths; a
                // hand-written `match` that remains, and every
                // runtime-discriminant pair `emit_tagged_pair_aggregate`
                // synthesises (`checked_neg`, `usize::try_from`,
                // `i64::try_from(&RBigInt)`), are represented by the explicit
                // rtyper shell emitted below:
                // `{ __discriminant: Signed, __pos_0: payload }`.  Rust's
                // niche layout commonly places both the implicit tag and the
                // payload at offset 0, but applying that host layout to this
                // explicit shell makes the payload store overwrite the tag
                // and every following switch take its unreachable default.
                // RPython's low-level representation is the explicit fields
                // the graph declares, so give that synthetic struct its own
                // non-overlapping layout instead of borrowing Rust's enum
                // layout.
                //
                // `Option` needs it for the same reason and did not have it:
                // `Option<i64>` registered `__discriminant` and
                // `Some.__pos_0` both at offset 0 of an 8-byte parent, so a
                // descent into any body holding a `checked_neg` read `-v` as
                // the tag and aborted on the match's unreachable arm.  A
                // pointer-niche `Option` is diverted to a bare nullable
                // pointer before any constructor is emitted
                // (`tyref_is_niche_option_ptr`) and never allocates, and the
                // base tag stays at offset 0 either way, so the shell only
                // moves the payload of an Option this front end actually
                // builds.
                //
                // Those two names were the cases this shell was first written
                // for, but the condition they share is physical rather than
                // nominal: whenever the host layout seats a variant's payload
                // field on the tag's own bytes, the constructor's payload store
                // overwrites the tag it just wrote.  Asking the layout catches
                // every such enum instead of the two that were noticed.
                //
                // `pyre_interpreter::pyopcode::StepResult` — what every opcode
                // handler returns — is one of them.  Charon gave `CloseLoop`'s
                // payload field and `Return.__pos_0` offset 0, the tag's own
                // offset, so `close_loop`'s jitcode stamped discriminant 2 and
                // then overwrote it with the payload; `execute_jump_backward`
                // read the null back as tag 0 and reported `Continue`, and the
                // portal took its `Continue` arm on every back edge.  A walk of
                // the portal could therefore never reach `loop_header`, and no
                // portal trace could close.
                // The shell is needed exactly when the base registered a
                // `__discriminant` row that the variant subclass inherits at
                // byte 0 (`rclass.py:499-518`): the payload must then start
                // after it.  `tag_recorded_but_unspellable` registers no base
                // row at all, so a payload at 0 there aliases nothing.
                // An unrecorded tag width reads as a machine word: the wider
                // guess only moves more enums onto the explicit shell, which
                // is the representation that cannot alias in the first place.
                // Register the enum BASE in `exact_layouts`: a single
                // `__discriminant` field at the tag's real byte position
                // (`discriminator.Branch.offset` via `discriminant_offset`).
                // `Rvalue::Discriminant` lowers to a `FieldRead("__discriminant")`
                // keyed to the base identity, so a niche/non-zero tag resolves
                // at its true offset instead of the heuristic 0.  A tag at
                // offset 0 (the common case) registers 0, matching the
                // heuristic exactly; a single-variant type has no `Branch`
                // tag (`discriminant_offset` → `None`) and also registers 0.
                // Fieldless enums skip this (int-valued, no base ClassDef).
                let host = enum_layout
                    .as_ref()
                    .map(crate::front::host_layout::host_layout_from_type);
                if !fieldless && !marked {
                    if explicit_sum_shell {
                        let mut base_offsets = crate::front::semantic::ExactFieldMap::default();
                        base_offsets.insert("__discriminant".to_string(), 0);
                        let word = sum_shell_word();
                        exact_layouts.insert(
                            base_sid,
                            crate::front::semantic::ExactLayout {
                                size: Some(sum_shell_size(&base_offsets)),
                                align: Some(word),
                                field_offsets: base_offsets,
                                host: host.clone(),
                            },
                        );
                    } else if let Some(l) = enum_layout.as_ref() {
                        let mut base_offsets = crate::front::semantic::ExactFieldMap::default();
                        base_offsets.insert(
                            "__discriminant".to_string(),
                            l.discriminant_offset().unwrap_or(0),
                        );
                        let base_exact = crate::front::semantic::ExactLayout {
                            size: l.size,
                            align: l.align,
                            field_offsets: base_offsets,
                            host: host.clone(),
                        };
                        exact_layouts.insert(base_sid, base_exact);
                    }
                }
                // Per-variant subclasses carry each variant's OWN payload
                // fields; a fieldless enum has none, so it needs no variant
                // subclass registration.  Only the payload-enum sum type
                // reaches here. A marked exception class projects its
                // fields onto the minted variant classes instead.
                if !fieldless && !marked {
                    for (vidx, v) in variants.iter().enumerate() {
                        let variant_qual = format!("{name}::{}", v.name);
                        let variant_leaf = format!("{leaf}::{}", v.name);
                        let variant_canon = format!("{canon_base}::{}", v.name);
                        let mut vrows: Vec<crate::front::semantic::FieldRow> =
                            Vec::with_capacity(v.fields.len());
                        let mut voffsets = crate::front::semantic::ExactFieldMap::default();
                        // `rclass.InstanceRepr._setup_repr` declares a subclass as
                        // `MkStruct(name, ('super', rbase.object_type), *llfields)`, so
                        // `heaptracker.all_fielddescrs` walks the embedded base FIRST and
                        // an inherited field keeps the same index in the subclass as in
                        // the base.  A shelled variant inherits exactly one field — the
                        // base's synthetic `__discriminant` at byte 0 — so register it as
                        // this subclass's own first row.  Without it the payload row takes
                        // slot 0, the same slot the tag's own descr claims, and a virtual's
                        // payload store replaces the tag store it is keyed against.
                        // A payload-less variant is skipped: a lone `__discriminant` row is
                        // the sentinel `StructFieldRegistry::is_enum_base` reads to tell a
                        // base from a subclass. `_names_without_voids` drops a Void /
                        // uninhabited payload (`Option<Never>`), so that variant has no
                        // stored field. A named empty class is still an instance
                        // (`InstanceRepr`) and counts as stored. Prepend the tag only after
                        // occupying payload rows are known, so a TypeVar/Void-only variant
                        // does not become that sentinel.
                        // The shell's next free payload word.
                        let word = sum_shell_word();
                        let mut shell_word = 0u64;
                        for (i, f) in v.fields.iter().enumerate() {
                            // `_names_without_voids` drops a Void / uninhabited
                            // payload. A named empty class stays an instance
                            // (`InstanceRepr`). Shell-word accounting still
                            // advances so later fields keep the offsets they
                            // would have had.
                            if tyref_is_void_zst(&f.ty, llbc)
                                && !tyref_keeps_empty_class_instance(
                                    &f.ty,
                                    llbc,
                                    no_tombstoned_leaves(),
                                )
                            {
                                if explicit_sum_shell {
                                    shell_word += 1;
                                }
                                continue;
                            }
                            let fname = field_decl_name(i, f);
                            // A pair-slice payload is its pointer and length
                            // words, the length under `pair_len_field_name`.
                            if tyref_pair_field_kind(&f.ty, llbc).is_some() {
                                let len = pair_len_field_name(&fname);
                                let (ptr_off, len_off) = if explicit_sum_shell {
                                    shell_word += 2;
                                    (
                                        Some(sum_shell_field_offset(word, shell_word - 1)),
                                        Some(sum_shell_field_offset(word, shell_word)),
                                    )
                                } else {
                                    let words = crate::vec_layout::slice_probe();
                                    let off =
                                        enum_layout.as_ref().and_then(|l| l.field_offset(vidx, i));
                                    (
                                        off.map(|off| off + words.ptr_offset as u64),
                                        off.map(|off| off + words.len_offset as u64),
                                    )
                                };
                                if let Some(off) = ptr_off {
                                    voffsets.insert(fname.clone(), off);
                                }
                                if let Some(off) = len_off {
                                    voffsets.insert(len.clone(), off);
                                }
                                vrows.push(field_decl_row(i, f, "usize"));
                                vrows.push(crate::front::semantic::FieldRow::named(len, "usize"));
                                continue;
                            }
                            if !enum_variant_field_occupies_storage(&f.ty, llbc)
                                && !tyref_keeps_empty_class_instance(
                                    &f.ty,
                                    llbc,
                                    no_tombstoned_leaves(),
                                )
                            {
                                // FORCE still names a type-parameter field so
                                // `Option<T>::Some.0` annotates from writes.
                                // The STRUCT itself has no Void/TypeVar slot
                                // (`heaptracker.all_fielddescrs` / `lltype.Void`).
                                continue;
                            }
                            // A bytecode-arg marker reads as a `u32` at runtime
                            // and annotates as an integer — keep the row string
                            // and the FORCE attr type in agreement so the
                            // projection refines the same shell.
                            let row_ty = if tyref_is_bytecode_arg_marker(&f.ty, llbc) {
                                "u32".to_string()
                            } else {
                                annotation_struct_field_type(
                                    &f.ty,
                                    llbc,
                                    gc_struct_ids,
                                    raw_alloc_flavor_structs,
                                    &ambiguous_leaves,
                                    Some(&struct_fields),
                                )
                            };
                            let field_offset = if explicit_sum_shell {
                                shell_word += 1;
                                Some(sum_shell_field_offset(word, shell_word))
                            } else {
                                enum_layout.as_ref().and_then(|l| l.field_offset(vidx, i))
                            };
                            if let Some(off) = field_offset {
                                if explicit_sum_shell
                                    && positional_nullable_pointer_type(&row_ty).is_some()
                                {
                                    voffsets.set_type_size(&fname, word);
                                } else if tyref_is_tagged_option_of_word_int(&f.ty, llbc) {
                                    voffsets.set_type_size(&fname, word);
                                } else {
                                    record_declared_field_size(&mut voffsets, &fname, &f.ty, llbc);
                                }
                                voffsets.insert(fname.clone(), off);
                            }
                            // `rtuple.py TupleRepr` / `rclass.py InstanceRepr`
                            // lowleveltype of an instance-typed item is
                            // `Ptr(GcStruct)`. The explicit sum shell is `New`
                            // + `setfield` of that pointer, so intern `__pos_N`
                            // through `positional_field_type` the same way a
                            // Tuple row is interned.
                            let row_ty = if explicit_sum_shell {
                                positional_field_type(&row_ty)
                            } else {
                                row_ty
                            };
                            vrows.push(field_row_from_decl(i, f, row_ty, llbc));
                        }
                        // Occupying rows are known: a payload counts as stored
                        // when `_names_without_voids` would keep it, including a
                        // named empty class (`InstanceRepr`). TypeVar/Void-only
                        // variants emit no occupying row and stay off the
                        // `is_enum_base` sentinel.
                        let has_stored_payload = v.fields.iter().any(|f| {
                            !tyref_is_void_zst(&f.ty, llbc)
                                || tyref_keeps_empty_class_instance(
                                    &f.ty,
                                    llbc,
                                    no_tombstoned_leaves(),
                                )
                        }) && !vrows.is_empty();
                        if explicit_sum_shell && has_stored_payload {
                            vrows.insert(
                                0,
                                crate::front::semantic::FieldRow::named(
                                    "__discriminant",
                                    sum_shell_discriminant_type(discr_ty),
                                ),
                            );
                            voffsets.insert("__discriminant".to_string(), 0);
                        }
                        struct_fields
                            .fields
                            .insert(variant_qual.clone(), vrows.clone());
                        struct_fields
                            .fields
                            .insert(variant_leaf.clone(), vrows.clone());
                        struct_fields.fields.insert(variant_canon.clone(), vrows);
                        // Object identity for the variant subclass. A non-generic
                        // enum's `instantiate` is a no-op (`concrete_adt_struct_id`
                        // empty-args arm), so those layouts stay on today's id.
                        let vsid = concrete_adt_struct_id(
                            majit_ir::descr::StructId::from_canonical(&variant_canon),
                            None,
                            llbc,
                            no_tombstoned_leaves(),
                        );
                        record_struct_id(
                            &mut struct_ids,
                            &mut struct_fields.class_identity,
                            variant_qual.clone(),
                            vsid,
                            &variant_canon,
                            crate::front::semantic::LayoutKind::Enum,
                        );
                        record_struct_id(
                            &mut struct_ids,
                            &mut struct_fields.class_identity,
                            variant_leaf.clone(),
                            vsid,
                            &variant_canon,
                            crate::front::semantic::LayoutKind::Enum,
                        );
                        record_struct_id(
                            &mut struct_ids,
                            &mut struct_fields.class_identity,
                            variant_canon.clone(),
                            vsid,
                            &variant_canon,
                            crate::front::semantic::LayoutKind::Enum,
                        );
                        if explicit_sum_shell {
                            let exact = crate::front::semantic::ExactLayout {
                                size: Some(sum_shell_size(&voffsets)),
                                align: Some(word),
                                field_offsets: voffsets,
                                host: host.clone(),
                            };
                            exact_layouts.insert(vsid, exact);
                        } else if let Some(l) = enum_layout.as_ref() {
                            let exact = crate::front::semantic::ExactLayout {
                                size: l.size,
                                align: l.align,
                                field_offsets: voffsets,
                                host: host.clone(),
                            };
                            exact_layouts.insert(vsid, exact);
                        }
                        // Variant payload attrs for `FORCE_ATTRIBUTES_INTO_CLASSES`,
                        // keyed by the canonical `module::Enum::Variant` — the
                        // key `_init_classdef` derives for the variant classdef
                        // whether the narrowing or the constructor minted it, so
                        // the payload attrs are forced onto the one variant
                        // class.  Mirrors the struct arm above: filled after
                        // every TypeDecl has published intern rows.
                        pending_enum_attrs.push((variant_canon, td.def_id, vidx));
                    }
                }
                // discriminant → variant name, published under both the
                // qualified path and the bare leaf so the opcode-dispatch
                // extractor can resolve by either spelling. A marked
                // exception class has no tag and no `{enum}::{variant}` row.
                if !marked {
                    let mut by_discr: std::collections::HashMap<i64, String> =
                        std::collections::HashMap::new();
                    for v in variants {
                        let variant_path = format!("{name}::{}", v.name);
                        known_struct_names.insert(variant_path.clone());
                        if let Some(d) = v.discriminant_i64() {
                            by_discr.insert(d, v.name.clone());
                        }
                    }
                    // A zero-variant enum (`enum Infallible {}`) has an empty
                    // discriminant map: that emptiness *is* the uninhabited
                    // declaration. Publish it under the same keys a payload
                    // enum uses, plus the crate-stripped path Charon's field
                    // printer emits (`convert::Infallible`), so annotator
                    // lookup is a registered fact rather than a leaf name.
                    if variants.is_empty() {
                        let empty: std::collections::HashMap<i64, String> =
                            std::collections::HashMap::new();
                        enum_variant_by_discriminant.insert(name.clone(), empty.clone());
                        if canon_base != name && canon_base != leaf {
                            enum_variant_by_discriminant.insert(canon_base.clone(), empty.clone());
                        }
                        enum_variant_by_discriminant.insert(leaf, empty);
                    } else if !by_discr.is_empty() {
                        enum_variant_by_discriminant.insert(name.clone(), by_discr.clone());
                        enum_variant_by_discriminant.insert(leaf, by_discr);
                    }
                }
            }
            TypeDeclKind::Alias(_) => {
                // Published after the loop by `register_alias_instantiation_layouts`
                // under the aliased struct's instance STRUCT, with the alias
                // name as another key of that same sid.
            }
            TypeDeclKind::Unknown => {}
            TypeDeclKind::Union(_) | TypeDeclKind::Opaque => {
                // Foreign std `PathBuf` / `OsString` and `newtype_oparg!`
                // wrappers are `Opaque` (`opacity: Foreign`). They have
                // no field rows; harvest the TypeDecl leaf origin so a
                // CAST intern leaf resolves through
                // `canonical_struct_name` (`rpath.py` `_posix_rnormpath`
                // `s_Str0`; `annotator/model.py` `SomeInteger`).
                if matches!(td.kind, TypeDeclKind::Opaque) && decl_is_str0_or_oparg(&name) {
                    let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
                    let segs: Vec<&str> = name.split("::").collect();
                    let module = if segs.len() >= 2 {
                        segs[1..segs.len() - 1].join("::")
                    } else {
                        String::new()
                    };
                    struct_origins.entry(leaf).or_insert(module);
                }
                // Opaque / Union still occupy a declaration identity: a leaf
                // they share with a Struct (`Layout`) must enter the census so
                // intern stays injective (`bookkeeper.py` `getuniqueclassdef`).
                // `s_Str0` / `newtype_oparg!` intern through the TypeDecl
                // origin, not a ClassDef — a colliding lookalike leaf
                // (`other::PathBuf`) must not publish `PathBuf` as one.
                let leaf = name.rsplit("::").next().unwrap_or(&name);
                if ambiguous_leaves.contains(leaf)
                    && !(matches!(td.kind, TypeDeclKind::Opaque)
                        && opaque_leaf_interns_as_str0_or_oparg(llbc, leaf))
                {
                    register_ambiguous_opaque_or_union_identity(
                        td,
                        llbc,
                        &target,
                        &mut struct_fields,
                        &mut struct_ids,
                        &mut struct_origins,
                        &mut struct_field_attrs,
                        &mut exact_layouts,
                        &mut known_struct_names,
                    );
                }
            }
        }
    }
    register_alias_instantiation_layouts(
        llbc,
        &target,
        &mut struct_fields,
        &mut struct_ids,
        &mut exact_layouts,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        &mut struct_origins,
        &mut struct_field_attrs,
        &mut known_struct_names,
    );

    // RustPython compiler-core declares this exact source type as
    // `pub struct Constants<C: Constant>(Box<[C]>)`.  It is a dependency
    // `Opaque` declaration in `pyre-interpreter.ullbc`, so Charon cannot
    // provide the field row even though MIR contains the statically resolved
    // `Deref`/`Index` impl calls.  Supply the literal upstream row for the one
    // concrete interpreter instantiation (`C = ConstantData`) so the typed
    // `Constants.__pos_0` FieldRead annotates as a list.  State remains on the
    // wrapper object itself; this is metadata for its real field, not a side
    // table or replacement container.
    let compiler_constants_path = "rustpython_compiler_core::bytecode::Constants";
    if llbc
        .iter_type_decls()
        .any(|td| td.item_meta.name_path_str() == compiler_constants_path)
    {
        let rows = vec![crate::front::semantic::FieldRow::positional(
            "__pos_0",
            "Box<[ConstantData]>",
        )];
        for key in [compiler_constants_path, "bytecode::Constants"] {
            struct_fields.fields.insert(key.to_string(), rows.clone());
            known_struct_names.insert(key.to_string());
        }
        struct_fields
            .fields
            .entry("Constants".to_string())
            .or_insert_with(|| rows.clone());
        known_struct_names.insert("Constants".to_string());
        let sid = majit_ir::descr::StructId::from_canonical("bytecode::Constants");
        for key in [compiler_constants_path, "bytecode::Constants", "Constants"] {
            record_struct_id(
                &mut struct_ids,
                &mut struct_fields.class_identity,
                key.to_string(),
                sid,
                "bytecode::Constants",
                crate::front::semantic::LayoutKind::Record,
            );
        }
        struct_origins
            .entry("Constants".to_string())
            .or_insert_with(|| "bytecode".to_string());
        struct_field_attrs.insert(
            "bytecode::Constants".to_string(),
            vec![("__pos_0".to_string(), ValueType::Ref(None))],
        );
    }

    // `num_complex::Complex<T>` is dependency-opaque in the interpreter
    // snapshot, but compiler-core's `ConstantData::Complex` payload stores
    // the concrete `Complex<f64>` and `load_const_value` reads its public
    // `re`/`im` fields.  Restore the literal upstream `#[repr(C)] struct
    // Complex<T> { pub re: T, pub im: T }` rows for that one instantiation.
    // As with `Constants` above, this describes fields on the real value; it
    // introduces no parallel storage.  Gate it on the exact dependency type
    // declaration so an unrelated same-named local type cannot acquire this
    // shape.
    let num_complex_path = "num_complex::Complex";
    let num_complex_canon = strip_crate_prefix(num_complex_path);
    if llbc
        .iter_type_decls()
        .any(|td| td.item_meta.name_path_str() == num_complex_path)
    {
        let rows = vec![
            ("re".to_string(), "f64".to_string()),
            ("im".to_string(), "f64".to_string()),
        ];
        for key in [num_complex_path, "Complex"] {
            struct_fields.fields.insert(key.to_string(), rows.clone());
            known_struct_names.insert(key.to_string());
        }
        let sid = majit_ir::descr::StructId::from_canonical(&num_complex_canon);
        for key in [num_complex_path, "Complex"] {
            record_struct_id(
                &mut struct_ids,
                &mut struct_fields.class_identity,
                key.to_string(),
                sid,
                &num_complex_canon,
                crate::front::semantic::LayoutKind::Record,
            );
        }
        struct_origins.insert("Complex".to_string(), "num_complex".to_string());
        struct_field_attrs.insert(
            num_complex_canon,
            vec![
                ("re".to_string(), ValueType::Float),
                ("im".to_string(), ValueType::Float),
            ],
        );
    }

    // `alloc::vec::Vec<T>` is Opaque in the interpreter snapshot. Field
    // reads of `buf` / `len` name the Vec value; `fielddescrof` then adds
    // the component offset (`vec_part`). Record both names at byte 0 so
    // the layout lookup hits before `getattr` panics, matching the
    // previous Unresolved mint of offset 0 plus `vec_part`. Field rows
    // stay; `record_struct_id` skips class identity (`rlist.py`
    // `ListRepr` / `listdef.py` `ListDef`).
    let alloc_vec_path = "alloc::vec::Vec";
    if llbc
        .iter_type_decls()
        .any(|td| td.item_meta.name_path_str() == alloc_vec_path)
    {
        let rows = vec![
            crate::front::semantic::FieldRow::named("buf", "*mut u8"),
            crate::front::semantic::FieldRow::named("len", "usize"),
        ];
        for key in [alloc_vec_path, "Vec"] {
            struct_fields.fields.insert(key.to_string(), rows.clone());
            known_struct_names.insert(key.to_string());
        }
        let sid = majit_ir::descr::StructId::from_canonical(alloc_vec_path);
        for key in [alloc_vec_path, "Vec"] {
            record_struct_id(
                &mut struct_ids,
                &mut struct_fields.class_identity,
                key.to_string(),
                sid,
                alloc_vec_path,
                crate::front::semantic::LayoutKind::Record,
            );
        }
        let word = crate::layout::target_word_size() as u64;
        let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
        field_offsets.insert("buf".to_string(), 0);
        field_offsets.insert("len".to_string(), 0);
        exact_layouts.insert(
            sid,
            crate::front::semantic::ExactLayout {
                size: Some(3 * word),
                align: Some(word),
                field_offsets,
                host: None,
            },
        );
    }

    // `core::alloc::layout::Layout` is Opaque. It is the two-word
    // `{size, align}` aggregate (`from_size_align.rs`); Charon has no
    // field rows. `__pos_0` is size at 0, `__pos_1` is align at one word.
    let layout_path = "core::alloc::layout::Layout";
    if llbc
        .iter_type_decls()
        .any(|td| td.item_meta.name_path_str() == layout_path)
    {
        let rows = vec![
            crate::front::semantic::FieldRow::positional("__pos_0", "usize"),
            crate::front::semantic::FieldRow::positional("__pos_1", "usize"),
        ];
        for key in [layout_path, "alloc::layout::Layout", "Layout"] {
            struct_fields.fields.insert(key.to_string(), rows.clone());
            known_struct_names.insert(key.to_string());
        }
        let sid = majit_ir::descr::StructId::from_canonical("alloc::layout::Layout");
        for key in [layout_path, "alloc::layout::Layout", "Layout"] {
            record_struct_id(
                &mut struct_ids,
                &mut struct_fields.class_identity,
                key.to_string(),
                sid,
                "alloc::layout::Layout",
                crate::front::semantic::LayoutKind::Record,
            );
        }
        let word = crate::layout::target_word_size() as u64;
        let mut field_offsets = crate::front::semantic::ExactFieldMap::default();
        field_offsets.insert("__pos_0".to_string(), 0);
        field_offsets.insert("__pos_1".to_string(), word);
        exact_layouts.insert(
            sid,
            crate::front::semantic::ExactLayout {
                size: Some(2 * word),
                align: Some(word),
                field_offsets,
                host: None,
            },
        );
    }

    // Opaque TypeDecls are declared ADTs (`lltype.py` `OpaqueType` /
    // `Struct._first_struct`). Harvest them after the named field-row
    // special cases so Constants / Vec / Layout keep their sids.
    // Empty field rows plus a StructId is enough for `get_struct_layout`
    // and `owner_layout_is_declared_with` (`llannotation.py`
    // `lltype_to_annotation` of `lltype.Ptr` of a raw Opaque).
    register_remaining_opaque_type_decls(
        llbc,
        &mut struct_fields,
        &mut struct_ids,
        &mut known_struct_names,
    );

    for td in llbc.iter_trait_decls() {
        let name = td.item_meta.name_path();
        let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
        known_trait_names.insert(name);
        known_trait_names.insert(leaf);
    }

    struct_fields
        .gc_struct_ids
        .extend(gc_struct_ids.iter().copied());
    struct_fields.exact_layout_ids = exact_layouts.keys().copied().collect();
    struct_fields.exact_layout_ids.sort_unstable();

    // FORCE attributes after every TypeDecl has published intern rows.
    // `bookkeeper.py` `Bookkeeper.getuniqueclassdef` returns one ClassDef
    // regardless of discovery order; `classdesc.py` `ClassDesc._init_classdef`
    // attaches attributes against that class. Reading `std_cell_layout_present`
    // while the harvest loop is still inserting rows would paint
    // `RefCell<f64>` as Float or as the cell class depending on TypeDecl order.
    for pending in pending_struct_attrs {
        let Some(owner) = llbc.type_by_id(pending.owner_def_id) else {
            continue;
        };
        let Some(layout_td) = llbc.type_by_id(pending.layout_def_id) else {
            continue;
        };
        let attr_rows = struct_decl_field_attr_rows(
            &pending.row_fields,
            owner,
            layout_td,
            pending.handle_field_index,
            pending.handle_attr,
            &pending.canonical_name,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            &struct_fields,
        );
        if pending.intern_spelling != pending.canonical_name {
            struct_field_attrs.insert(pending.intern_spelling, attr_rows.clone());
        }
        struct_field_attrs.insert(pending.canonical_name, attr_rows);
    }
    for (variant_canon, enum_def_id, variant_index) in pending_enum_attrs {
        let Some(td) = llbc.type_by_id(enum_def_id) else {
            continue;
        };
        let TypeDeclKind::Enum(variants) = &td.kind else {
            continue;
        };
        let Some(variant) = variants.get(variant_index) else {
            continue;
        };
        let vattrs = enum_variant_payload_attr_rows(
            variant,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            &struct_fields,
        );
        struct_field_attrs.insert(variant_canon, vattrs);
    }

    (
        known_struct_names,
        known_trait_names,
        struct_fields,
        enum_variant_by_discriminant,
        struct_origins,
        struct_field_attrs,
        exact_layouts,
        struct_ids,
    )
}

/// Seeds and field-0 edges used to derive `Struct._gckind`.
///
/// A type is `Gc` when an impl of majit-gc's `GcType` names it as `Self`,
/// when it is field 0 (by value) of a `Gc` type, or when its own field 0
/// is a `Gc` type. The last two clauses are a fixpoint:
/// `Struct._note_inlined_into` allows a `GcStruct` only as the first
/// field of another `GcStruct`. The trait is identified by the
/// declaration's crate and name (`majit_gc` + `GcType`), not by a list
/// of payload type names. The facts are folded into
/// [`crate::call::StructLayout::gckind`]; they are not a lookup table.
/// rstr `STR` (`is_rstr_str_family_spelling`) is GC at the pointee
/// (`pointee_is_raw_word`) without a `GcType` seed: putting it in
/// `gc_struct_ids` would make `registered_gc_ptr_class_root_with` of
/// `&Utf8Str` a nullable instance. [`Self::field0_parent_ids`] is the
/// inverse of the field-0 edges, kept next to them: a named struct in
/// that set is an rclass instance root (`getinstancerepr` → OBJECT).
#[derive(Default)]
pub(crate) struct DeclaredGcFacts {
    seeds: Vec<majit_ir::descr::StructId>,
    field0: Vec<(majit_ir::descr::StructId, majit_ir::descr::StructId)>,
    /// StructIds that some owner inlines as by-value field 0.
    /// Inverse of `field0` (owner → parent). Filled in [`Self::record_field0`].
    field0_parents: std::collections::HashSet<majit_ir::descr::StructId>,
}

impl DeclaredGcFacts {
    pub(crate) fn absorb(&mut self, other: Self) {
        self.seeds.extend(other.seeds);
        self.field0.extend(other.field0);
        self.field0_parents.extend(other.field0_parents);
    }

    /// Record a by-value field-0 parent (`struct_field0_type_id`).
    pub(crate) fn record_field0(
        &mut self,
        owner: majit_ir::descr::StructId,
        parent: majit_ir::descr::StructId,
    ) {
        self.field0.push((owner, parent));
        self.field0_parents.insert(parent);
    }

    /// StructIds that appear as by-value field 0 of some struct.
    pub(crate) fn field0_parent_ids(
        &self,
    ) -> &std::collections::HashSet<majit_ir::descr::StructId> {
        &self.field0_parents
    }

    /// `StructId`s on the `GcType` field-0 chain.
    ///
    /// (a) a majit-gc `GcType` impl, (b) field 0 of a `Gc` type, (c) a
    /// type whose field 0 is `Gc`. (b) and (c) run to a fixpoint over
    /// the field-0 edges. A type absent from this set is `Raw`
    /// ([`declared_gckind`]).
    pub(crate) fn gc_struct_ids(&self) -> std::collections::HashSet<majit_ir::descr::StructId> {
        let mut children: std::collections::HashMap<
            majit_ir::descr::StructId,
            Vec<majit_ir::descr::StructId>,
        > = std::collections::HashMap::new();
        let mut parents: std::collections::HashMap<
            majit_ir::descr::StructId,
            Vec<majit_ir::descr::StructId>,
        > = std::collections::HashMap::new();
        for (owner, field0) in &self.field0 {
            children.entry(*owner).or_default().push(*field0);
            parents.entry(*field0).or_default().push(*owner);
        }
        let mut gc = std::collections::HashSet::new();
        let mut work = self.seeds.clone();
        while let Some(id) = work.pop() {
            if !gc.insert(id) {
                continue;
            }
            if let Some(inner) = children.get(&id) {
                work.extend(inner.iter().copied());
            }
            if let Some(owners) = parents.get(&id) {
                work.extend(owners.iter().copied());
            }
        }
        gc
    }
}

/// Whether `sid` is a declared GC struct: the exact identity, or the generic
/// template `name` instantiates.
///
/// Harvest seeds the template `StructId` of a generic `GcType` impl.
/// `struct_id_for_name` instantiates names that carry `<...>`, so a layout
/// key misses the seed unless this fallback runs. `history.py` `getkind` of
/// `Ptr(TO)` follows `TO._gckind`.
pub(crate) fn struct_id_is_declared_gc(
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    sid: majit_ir::descr::StructId,
    name: &str,
) -> bool {
    gc_struct_ids.contains(&sid)
        || majit_ir::descr::struct_template_id_for_name(name)
            .is_some_and(|template| gc_struct_ids.contains(&template))
}

/// Declared-`Gc` membership from a field-type spelling. Harvest stores
/// the crate-stripped `StructId` plus each name spelling; a hand-built
/// fixture seeds the keys it inserted. The template peel covers a
/// generic use (`GcEntries<K, V>`) of a harvested `GcEntries` seed.
pub(crate) fn spelling_is_declared_gc(
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    spelling: &str,
) -> bool {
    let name = spelling.trim();
    if name.is_empty() {
        return false;
    }
    let sid = majit_ir::descr::StructId::from_canonical_spelling(name);
    if struct_id_is_declared_gc(gc_struct_ids, sid, name) {
        return true;
    }
    let template = majit_ir::descr::strip_generic_args(name);
    let stripped = strip_crate_prefix(template.as_ref());
    let leaf = stripped.rsplit("::").next().unwrap_or(stripped.as_str());
    [template.as_ref(), stripped.as_str(), leaf]
        .into_iter()
        .any(|cand| gc_struct_ids.contains(&majit_ir::descr::StructId::from_canonical(cand)))
}

/// Declared-`Gc` membership of a path spelling, keyed by the declaration's
/// path identity. Unlike [`spelling_is_declared_gc`], a qualified spelling
/// does not fall back to its bare leaf: harvest seeds the leaf of every GC
/// declaration, so a non-GC `Struct` sharing a GC type's leaf would read
/// as GC through it.
pub(crate) fn spelling_path_is_declared_gc(
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    spelling: &str,
) -> bool {
    let name = crate::front::typestr::peel_pointer_prefix(spelling.trim())
        .unwrap_or(spelling.trim())
        .trim();
    if name.is_empty() {
        return false;
    }
    let sid = majit_ir::descr::StructId::from_canonical_spelling(name);
    if struct_id_is_declared_gc(gc_struct_ids, sid, name) {
        return true;
    }
    let template = majit_ir::descr::strip_generic_args(name);
    if gc_struct_ids.contains(&majit_ir::descr::StructId::from_canonical(
        template.as_ref(),
    )) {
        return true;
    }
    // Peel a crate prefix only while a module path remains: the harvest
    // key of `pyre_object::m::Entry` is `m::Entry`, and peeling that
    // again would reach the bare leaf.
    let stripped = strip_crate_prefix(template.as_ref());
    stripped.contains("::")
        && gc_struct_ids.contains(&majit_ir::descr::StructId::from_canonical(&stripped))
}

/// Whether `sid` is a `#[repr(transparent)]` struct: the exact identity,
/// or the generic template `name` instantiates.
///
/// Folded into [`crate::call::StructLayout::repr_transparent`] at layout
/// registration. `raw_struct_ptr_from_layout` reads that field.
pub(crate) fn struct_id_is_repr_transparent(
    ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    sid: majit_ir::descr::StructId,
    name: &str,
) -> bool {
    ids.contains(&sid)
        || majit_ir::descr::struct_template_id_for_name(name)
            .is_some_and(|template| ids.contains(&template))
}

/// Whether `sid` is a by-value field-0 parent of some registered struct.
///
/// Same identity-or-template fallback as [`struct_id_is_declared_gc`].
/// `gc_struct_ptr_lltype_from_layout` returns `None` for these so
/// `getinstancerepr` maps the instance root to `OBJECT`.
pub(crate) fn struct_id_is_field0_parent(
    ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    sid: majit_ir::descr::StructId,
    name: &str,
) -> bool {
    ids.contains(&sid)
        || majit_ir::descr::struct_template_id_for_name(name)
            .is_some_and(|template| ids.contains(&template))
}

/// StructIds whose LLBC declaration records `#[repr(transparent)]`.
///
/// `TypeDecl::is_repr_transparent` is the Charon layout fact. Folded
/// into `StructLayout::repr_transparent`; not a lookup table.
pub(crate) fn harvest_repr_transparent_struct_ids(
    llbc: &Llbc,
) -> std::collections::HashSet<majit_ir::descr::StructId> {
    let mut out = std::collections::HashSet::new();
    for td in llbc.iter_type_decls() {
        if type_decl_is_builtin_adt(td) {
            continue;
        }
        if td.published_struct_copy {
            continue;
        }
        if !matches!(td.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_)) {
            continue;
        }
        if td.is_repr_transparent() {
            out.insert(struct_id_for_type_decl(td));
        }
    }
    out
}

/// Declared `Struct._gckind`: a `GcType` seed (or its field-0 parent) is
/// `Gc`, every other identity is `Raw`. `history.py getkind` of `Ptr(TO)`
/// reads `TO._gckind`; the rtyper stamps that from `layout.gckind`.
pub(crate) fn declared_gckind(
    sid: majit_ir::descr::StructId,
    name: &str,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> crate::translator::rtyper::lltypesystem::lltype::GcKind {
    use crate::translator::rtyper::lltypesystem::lltype::GcKind;
    if struct_id_is_declared_gc(gc_struct_ids, sid, name) {
        GcKind::Gc
    } else {
        GcKind::Raw
    }
}

pub(in crate::front::mir) fn struct_id_for_type_decl(td: &TypeDecl) -> majit_ir::descr::StructId {
    majit_ir::descr::StructId::from_canonical(td.item_meta.name_path_stripped())
}

/// Representation category of one Rust nominal aggregate.
///
/// A struct is [`LayoutKind::ObjectHeaded`] iff repeatedly following its
/// by-value struct field 0 (`lltype.Struct._first_struct` inlined-parent
/// relation) reaches a struct whose field 0 is named `ob_type`. Field-0
/// names other than `ob_type` are irrelevant: `base`, `ob_header`, `ob`,
/// and the rest are all followed. Enums return [`LayoutKind::Enum`];
/// everything else returns [`LayoutKind::Record`].
pub(in crate::front::mir) fn type_decl_layout_kind<'a>(
    td: &'a TypeDecl,
    llbc: &'a Llbc,
    gc_seeds: &[majit_ir::descr::StructId],
) -> crate::front::semantic::LayoutKind {
    use crate::front::semantic::LayoutKind;
    if matches!(td.kind, TypeDeclKind::Enum(_)) {
        return LayoutKind::Enum;
    }
    let mut current = td;
    loop {
        let TypeDeclKind::Struct(fields) = &current.kind else {
            return LayoutKind::Record;
        };
        if fields.first().and_then(|f| f.name.as_deref()) == Some("ob_type") {
            return LayoutKind::ObjectHeaded;
        }
        let Some(next) = struct_field0_type_decl(llbc, current, gc_seeds) else {
            return LayoutKind::Record;
        };
        current = next;
    }
}

/// `true` when `path` is majit-gc's `GcType` declaration.
///
/// The crate is the first `name_path` segment and the name is the last,
/// so `majit_gc::header::GcType` and a root re-export's
/// `majit_gc::GcType` both match. `other_crate::GcType` does not.
fn trait_path_is_majit_gc_gctype(path: &str) -> bool {
    let crate_name = path.split("::").next();
    let name = path.rsplit("::").next();
    crate_name == Some("majit_gc") && name == Some("GcType")
}

/// By-value field 0 of a struct, when that field is a container that is
/// itself a struct.
///
/// `lltype.py` `Struct._first_struct` returns the first field only when
/// `isinstance(FIRSTTYPE, Struct)` and `self._gckind == FIRSTTYPE._gckind`.
/// That is the only parent relation (`castable`, `_upcast`). An Enum is
/// never a parent. A `repr(transparent)` newtype whose sole non-ZST field
/// is a scalar is not a container (`tyref_is_container_type`): the value
/// paint peels it to its inner word, so it is not a Struct in lltype terms.
/// A reference or raw pointer is not the inlined parent either
/// (`Struct.__init__` inlines a container only as the first field). `Ref`
/// and `RawPtr` stay in place here; only an `Adt` node yields an id.
fn struct_field0_type_decl<'a>(
    llbc: &'a Llbc,
    td: &TypeDecl,
    gc_seeds: &[majit_ir::descr::StructId],
) -> Option<&'a TypeDecl> {
    if td.published_struct_copy {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let field = fields.first()?;
    if !tyref_is_container_type(&field.ty, llbc) {
        return None;
    }
    let node = strip_ty_indirections(tyref_node(&field.ty, llbc)?, llbc)?;
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return None;
    }
    let inner = llbc.type_by_id(adt_node_def_id(node)?)?;
    if inner.published_struct_copy {
        return None;
    }
    match &inner.kind {
        TypeDeclKind::Struct(_) => {
            let inner_id = struct_id_for_type_decl(inner);
            // `lltype.py Struct._first_struct`: first field is an inlined
            // parent only when `self._gckind == FIRSTTYPE._gckind`. A
            // by-value integer tuple is Raw unless it is a `GcType` seed.
            if type_decl_is_by_value_integer_newtype(inner, llbc)
                && !gc_seeds.iter().any(|seed| *seed == inner_id)
            {
                return None;
            }
            Some(inner)
        }
        _ => None,
    }
}

/// `StructId` of [`struct_field0_type_decl`].
fn struct_field0_type_id(
    llbc: &Llbc,
    td: &TypeDecl,
    gc_seeds: &[majit_ir::descr::StructId],
) -> Option<majit_ir::descr::StructId> {
    struct_field0_type_decl(llbc, td, gc_seeds).map(struct_id_for_type_decl)
}

pub(crate) fn harvest_declared_gc_facts(llbc: &Llbc) -> DeclaredGcFacts {
    let mut facts = DeclaredGcFacts::default();
    for row in llbc.trait_impls_raw() {
        let Some(impl_trait) = row.get("impl_trait") else {
            continue;
        };
        let Some(trait_id) = impl_trait.get("id").and_then(serde_json::Value::as_u64) else {
            continue;
        };
        let Some(decl) = llbc.trait_by_id(trait_id) else {
            continue;
        };
        if !trait_path_is_majit_gc_gctype(decl.item_meta.name_path_str()) {
            continue;
        }
        let Some(self_ty) = impl_trait
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
        else {
            continue;
        };
        let Some(def_id) = resolve_tyexpr_to_adt_def_id_free(llbc, self_ty) else {
            continue;
        };
        let Some(td) = llbc.type_by_id(def_id) else {
            continue;
        };
        facts.seeds.push(struct_id_for_type_decl(td));
    }
    // A closure env is a compiler-synthesized aggregate (`src: Closure`).
    // The source cannot declare `GcType` on it. RPython has no closure;
    // the nearest shape is `rtuple.py TupleRepr` = `Ptr(GcStruct)`.
    for td in llbc.iter_type_decls() {
        if type_decl_is_closure_env(td) {
            facts.seeds.push(struct_id_for_type_decl(td));
        }
    }
    // A user `Drop` is a destructor (`rclass.py getgcflavor` default
    // `'gc'`; `rpython/memory/gctransform` finalizers). Transparent
    // wrappers and `_alloc_flavor_ = raw` structs stay raw.
    let flavor_raw =
        crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc));
    for td in llbc.iter_type_decls() {
        // rutf8.py Utf8StringBuilder._s holds a STRINGBUILDERPTR, not
        // an inlined integer. An instance storing that GC reference needs
        // a GC layout even when its host representation is stack allocated.
        let holds_builder = matches!(&td.kind, TypeDeclKind::Struct(fields)
            if fields.iter().any(|field| tyref_is_string_builder(&field.ty, llbc)));
        if holds_builder || type_decl_is_drop_gc_instance(td, llbc, &flavor_raw) {
            facts.seeds.push(struct_id_for_type_decl(td));
        }
    }
    for td in llbc.iter_type_decls() {
        if type_decl_is_builtin_adt(td) {
            continue;
        }
        let Some(field0) = struct_field0_type_id(llbc, td, &facts.seeds) else {
            continue;
        };
        facts.record_field0(struct_id_for_type_decl(td), field0);
    }
    facts
}

/// Declared `GcKind` of every struct and enum in `llbcs`, keyed by the
/// crate-stripped type path. `Gc` follows [`DeclaredGcFacts::gc_struct_ids`]
/// (the field-0 fixpoint). Every other analysed struct or enum is `Raw`.
#[cfg(test)]

pub(crate) fn declared_gckind_by_name(
    llbcs: &[Llbc],
) -> std::collections::HashMap<String, crate::translator::rtyper::lltypesystem::lltype::GcKind> {
    let mut facts = DeclaredGcFacts::default();
    for llbc in llbcs {
        facts.absorb(harvest_declared_gc_facts(llbc));
    }
    let gc = facts.gc_struct_ids();
    let mut out = std::collections::HashMap::new();
    for llbc in llbcs {
        for td in llbc.iter_type_decls() {
            if type_decl_is_builtin_adt(td) {
                continue;
            }
            if td.published_struct_copy {
                continue;
            }
            if !matches!(td.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_)) {
                continue;
            }
            let canon = td.item_meta.name_path_stripped().to_string();
            let kind = declared_gckind(struct_id_for_type_decl(td), &canon, &gc);
            out.insert(canon, kind);
        }
    }
    out
}

/// Per-LLBC fragment of the duplicate-leaf verdict. The streaming frontend
/// discovers one of these per artefact (the same pre-link shape as
/// [`discover_foldable_const_lits`]), merges them, and only then lowers.
#[derive(Default)]
pub(crate) struct DuplicateLeafFacts {
    struct_fields: crate::front::semantic::StructFieldRegistry,
    enum_variant_by_discriminant:
        std::collections::HashMap<String, std::collections::HashMap<i64, String>>,
    struct_origins: std::collections::HashMap<String, String>,
    struct_ids: std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    /// Crate-stripped path → defining crate, for a struct/enum TypeDecl
    /// whose full path starts with this artefact's crate name. `a::Foo`
    /// and `b::Foo` both land on `Foo`, and `StructId::from_canonical`
    /// mints one id from that spelling, so the identity table sees one
    /// declaration. An alias TypeDecl names its `target_path` and is not
    /// an entry here (`publish_alias_spelling_keys` still records the
    /// spelling in `struct_ids`).
    defined_at: std::collections::HashMap<String, String>,
    /// Leaves withdrawn because one stripped path was defined in two crates.
    cross_crate_leaves: std::collections::HashSet<String>,
    /// Those stripped paths themselves (`same::Code` from `a::same::Code`
    /// and `b::same::Code`). A leaf tombstone still paints the
    /// crate-stripped spelling; a path in this set keeps the crate.
    cross_crate_stripped: std::collections::HashSet<String>,
}

impl DuplicateLeafFacts {
    pub(crate) fn discover(
        llbc: &Llbc,
        program_raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ) -> Self {
        let inputs = value_type_inputs(llbc);
        let mut raw_alloc_flavor_structs = inputs.raw_alloc_flavor_structs.clone();
        // `_alloc_flavor_` is a class property (`rclass.py` `getgcflavor`,
        // `ClassDesc.get_param`), one set for the program. This artefact's
        // markers are harvested above; callers pass the same set
        // `CrateLoweringState` lowers with, which already holds markers
        // from the defining artefact when this one is a layout copy.
        raw_alloc_flavor_structs.extend(program_raw_alloc_flavor_structs.iter().cloned());
        let (_, _, struct_fields, enum_variant_by_discriminant, struct_origins, _, _, struct_ids) =
            derive_program_metadata(
                llbc,
                &harvest_declared_gc_facts(llbc).gc_struct_ids(),
                no_immutable_fields(),
                &raw_alloc_flavor_structs,
                llbc_exception_class_hints(llbc),
            );
        let crate_name = llbc.crate_name().to_string();
        let prefix = format!("{crate_name}::");
        let mut defined_at = std::collections::HashMap::new();
        // Count real struct/enum TypeDecl definitions only. An alias
        // TypeDecl names the aliased TypeDecl (`alias_target_adt` →
        // `target_path`); `publish_alias_spelling_keys` records that
        // spelling in `struct_ids`, but it is not a second definition
        // (`descr.py get_field_descr` caches per STRUCT; `lltype` has
        // one STRUCT per class).
        for td in llbc.iter_type_decls() {
            if td.published_struct_copy || type_decl_is_builtin_adt(td) {
                continue;
            }
            if !matches!(td.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_)) {
                continue;
            }
            let name = td.item_meta.name_path();
            if let Some(rest) = name.strip_prefix(&prefix) {
                defined_at.insert(rest.to_string(), crate_name.clone());
            }
        }
        // Opaque std structs (`alloc::layout::Layout`) never enter
        // `struct_ids`: `type_decl_struct_fields` is `None`, so
        // `harden_duplicate_leaf_metadata` cannot see them next to a
        // same-leaf workspace struct (`typeobject::Layout`). Record
        // those Opaque paths so the merged verdict still withdraws the
        // shared leaf.
        //
        // A non-opaque TypeDecl that does not belong to this artefact
        // (`pyre_object::pyobject::PyType` copied into the interpreter
        // LLBC) is not a second definition. Recording it under this
        // artefact's crate would false-cross-crate the leaf, promote
        // intern keys onto the full crate path, and leave
        // `struct_id_for_name("pyobject::PyType")` empty.
        for td in llbc.iter_type_decls() {
            if type_decl_is_builtin_adt(td) || td.published_struct_copy {
                continue;
            }
            // An alias TypeDecl is a spelling of the aliased STRUCT, not a
            // second definition. The crate-prefix branch would otherwise
            // count `b::function::Handle = a::function::Handle` as crate
            // `b` defining `function::Handle`.
            if matches!(td.kind, TypeDeclKind::Alias(_)) {
                continue;
            }
            let name = td.item_meta.name_path_str();
            let (stripped, def_crate) = if let Some(rest) = name.strip_prefix(&prefix) {
                (rest.to_string(), crate_name.clone())
            } else if matches!(td.kind, TypeDeclKind::Opaque) {
                let def_crate = name
                    .split("::")
                    .next()
                    .unwrap_or(crate_name.as_str())
                    .to_string();
                (strip_crate_prefix(name), def_crate)
            } else {
                continue;
            };
            if stripped.is_empty() {
                continue;
            }
            defined_at.entry(stripped).or_insert(def_crate);
        }
        Self {
            struct_fields,
            enum_variant_by_discriminant,
            struct_origins,
            struct_ids,
            defined_at,
            cross_crate_leaves: std::collections::HashSet::new(),
            cross_crate_stripped: std::collections::HashSet::new(),
        }
    }

    pub(crate) fn absorb(&mut self, other: Self) {
        for (key, fields) in other.struct_fields.fields {
            self.struct_fields.fields.entry(key).or_insert(fields);
        }
        self.struct_fields
            .raw_word_owners
            .extend(other.struct_fields.raw_word_owners);
        self.struct_fields
            .gc_struct_ids
            .extend(other.struct_fields.gc_struct_ids);
        for (key, kind) in other.struct_fields.transparent_scalar_kinds {
            self.struct_fields
                .transparent_scalar_kinds
                .entry(key)
                .or_insert(kind);
        }
        for (key, inner) in other.struct_fields.transparent_inners {
            self.struct_fields.note_transparent_inner(key, inner);
        }
        self.struct_fields
            .option_struct_ids
            .extend(other.struct_fields.option_struct_ids);
        self.struct_fields
            .result_struct_ids
            .extend(other.struct_fields.result_struct_ids);
        for (enum_key, by_discr) in other.enum_variant_by_discriminant {
            self.enum_variant_by_discriminant
                .entry(enum_key)
                .or_insert(by_discr);
        }
        for (leaf, module) in other.struct_origins {
            self.struct_origins.entry(leaf).or_insert(module);
        }
        for (key, id) in other.struct_ids {
            self.struct_ids
                .entry(key)
                .and_modify(|slot| {
                    if *slot != id {
                        *slot = None;
                    }
                })
                .or_insert(id);
        }
        // Same stripped path, two defining crates: the identity table
        // minted both from that path, so harden sees one declaration.
        // A copy of the same full path inside another artefact does not
        // match that artefact's crate prefix, so it is not a second
        // definition.
        self.cross_crate_leaves.extend(other.cross_crate_leaves);
        self.cross_crate_stripped.extend(other.cross_crate_stripped);
        for (stripped, crate_name) in other.defined_at {
            if let Some(prev) = self.defined_at.get(&stripped)
                && prev != &crate_name
            {
                let leaf = stripped.rsplit("::").next().unwrap_or(stripped.as_str());
                self.cross_crate_leaves.insert(leaf.to_string());
                self.cross_crate_stripped.insert(stripped.clone());
            }
            self.defined_at.entry(stripped).or_insert(crate_name);
        }
    }

    /// Leaves whose origin [`harden_duplicate_leaf_metadata`] withdraws on
    /// this merged fragment. An empty origin module is not enough: a
    /// crate-root declaration stores one without being a duplicate.
    pub(crate) fn tombstoned_leaves(mut self) -> std::collections::HashSet<String> {
        let mut leaves = harden_duplicate_leaf_metadata(
            &mut self.struct_fields,
            &mut self.struct_origins,
            &mut self.enum_variant_by_discriminant,
            Some(&self.struct_ids),
        );
        leaves.extend(self.cross_crate_leaves);
        // Colliding stripped paths travel with the leaf set so every paint
        // site can tell `same::Code` (keep the crate) from a single-crate
        // tombstone (keep the stripped spelling). A one-segment path is
        // already the leaf.
        leaves.extend(
            self.cross_crate_stripped
                .into_iter()
                .filter(|path| path.contains("::")),
        );
        // Distinct crate-stripped paths that share a leaf
        // (`layout::Layout` beside `typeobject::Layout`) are two
        // declarations even when one is Opaque and never entered
        // `struct_fields`. Grouping `defined_at` by leaf catches that
        // pair; `harden_duplicate_leaf_metadata` only sees field-registry
        // keys. Two published structs already withdrew the leaf there
        // (`argument::Arguments` beside `nodes::Arguments`); repeating
        // that leaf here would rewrite CAST intern suffixes that stay
        // on the TypeDecl leaf (`intern_adt_type_decl_identity` is the
        // ROW). Qualify only an Opaque-missed collision.
        let mut stripped_by_leaf: std::collections::HashMap<&str, Vec<&str>> =
            std::collections::HashMap::new();
        for stripped in self.defined_at.keys() {
            let leaf = stripped.rsplit("::").next().unwrap_or(stripped.as_str());
            stripped_by_leaf
                .entry(leaf)
                .or_default()
                .push(stripped.as_str());
        }
        for (leaf, paths) in stripped_by_leaf {
            if paths.len() < 2 {
                continue;
            }
            let published = paths
                .iter()
                .filter(|path| self.struct_fields.fields.contains_key(**path))
                .count();
            if published < 2 {
                leaves.insert(leaf.to_string());
            }
        }
        leaves
    }
}

/// Crate-stripped path, or the full declaration path when that stripped
/// spelling is a cross-crate collision carried in `tombstoned`.
fn decl_path_for_tombstone(
    name_path: &str,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    let stripped = strip_crate_prefix(name_path);
    if stripped.contains("::") && tombstoned.contains(&stripped) {
        name_path.to_string()
    } else {
        stripped
    }
}

/// Move rows whose crate-stripped key collides across crates onto the
/// full declaration path. The stripped key is dropped so a later
/// `or_insert` merge cannot keep one crate's layout for both.
fn promote_cross_crate_stripped_keys(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    known_struct_names: &mut std::collections::HashSet<String>,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_field_attrs: &mut std::collections::HashMap<String, Vec<(String, ValueType)>>,
    exact_layouts: &mut std::collections::HashMap<
        majit_ir::descr::StructId,
        crate::front::semantic::ExactLayout,
    >,
    struct_ids: &mut std::collections::HashMap<String, Option<majit_ir::descr::StructId>>,
    gc_seeds: &[majit_ir::descr::StructId],
) {
    if tombstoned.is_empty() {
        return;
    }
    for td in llbc.iter_type_decls() {
        let name = td.item_meta.name_path();
        let stripped = strip_crate_prefix(&name);
        if !stripped.contains("::") || !tombstoned.contains(&stripped) || stripped == name {
            continue;
        }
        let old_sid = majit_ir::descr::StructId::from_canonical(&stripped);
        let new_sid = majit_ir::descr::StructId::from_canonical(&name);
        let layout_kind = type_decl_layout_kind(td, llbc, gc_seeds);
        if let Some(layout) = exact_layouts.remove(&old_sid) {
            exact_layouts.insert(new_sid, layout);
        }
        if let Some(rows) = struct_field_attrs.remove(&stripped) {
            struct_field_attrs.entry(name.clone()).or_insert(rows);
        }
        struct_fields.remove_field(&stripped);
        // The other crate's struct of this path need not be raw.
        struct_fields.raw_word_owners.remove(&stripped);
        known_struct_names.remove(&stripped);
        struct_ids.insert(name.clone(), Some(new_sid));
        struct_ids.remove(&stripped);
        struct_fields.class_identity.insert(
            name.clone(),
            Some(crate::front::semantic::ClassIdentity {
                id: new_sid,
                spelling: name.clone(),
                layout_kind,
            }),
        );
        struct_fields.class_identity.remove(&stripped);
        let leaf = name.rsplit("::").next().unwrap_or(&name).to_string();
        if struct_ids.get(&leaf) == Some(&Some(old_sid)) {
            struct_ids.insert(leaf.clone(), Some(new_sid));
            struct_fields.class_identity.insert(
                leaf.clone(),
                Some(crate::front::semantic::ClassIdentity {
                    id: new_sid,
                    spelling: name.clone(),
                    layout_kind,
                }),
            );
        }
        let TypeDeclKind::Enum(variants) = &td.kind else {
            continue;
        };
        for v in variants {
            let old_key = format!("{stripped}::{}", v.name);
            let new_key = format!("{name}::{}", v.name);
            let old_vsid = majit_ir::descr::StructId::from_canonical(&old_key);
            let new_vsid = majit_ir::descr::StructId::from_canonical(&new_key);
            if let Some(layout) = exact_layouts.remove(&old_vsid) {
                exact_layouts.insert(new_vsid, layout);
            }
            if let Some(rows) = struct_field_attrs.remove(&old_key) {
                struct_field_attrs.insert(new_key.clone(), rows);
            }
            if let Some(rows) = struct_fields.remove_field(&old_key) {
                struct_fields.fields.insert(new_key.clone(), rows);
            }
            struct_ids.insert(new_key.clone(), Some(new_vsid));
            struct_ids.remove(&old_key);
            struct_fields.class_identity.insert(
                new_key.clone(),
                Some(crate::front::semantic::ClassIdentity {
                    id: new_vsid,
                    spelling: new_key.clone(),
                    layout_kind,
                }),
            );
            struct_fields.class_identity.remove(&old_key);
            let variant_leaf = format!("{leaf}::{}", v.name);
            if struct_ids.get(&variant_leaf) == Some(&Some(old_vsid)) {
                struct_ids.insert(variant_leaf.clone(), Some(new_vsid));
                struct_fields.class_identity.insert(
                    variant_leaf,
                    Some(crate::front::semantic::ClassIdentity {
                        id: new_vsid,
                        spelling: new_key,
                        layout_kind,
                    }),
                );
            }
        }
    }
}

/// Owner spelling for a leaf [`harden_duplicate_leaf_metadata`] withdrew.
/// The crate-stripped path is kept, except when stripping yields the leaf
/// or that stripped path itself collides across crates — both paint the
/// full declaration path.
fn tombstoned_owner_spelling(
    name_path: &str,
    leaf: &str,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    let qualified = strip_crate_prefix(name_path);
    if qualified != leaf && tombstoned.contains(&qualified) {
        name_path.to_string()
    } else if qualified != leaf {
        qualified
    } else {
        name_path.to_string()
    }
}

/// Class identity of a type declaration: the crate-stripped
/// `module::Type` (`bookkeeper.py Bookkeeper.getdesc` keys one class
/// object per declaration; the bare leaf is display-only). A crate-root
/// declaration strips to its leaf. A withdrawn duplicate leaf uses
/// [`tombstoned_owner_spelling`].
///
/// `name_path` is always a full `item_meta.name_path()`. Never call this
/// on an already crate-stripped string (`option::Option` would collapse
/// to `Option`).
pub(crate) fn class_identity_spelling(
    name_path: &str,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    let leaf = name_path.rsplit("::").next().unwrap_or(name_path);
    if tombstoned.contains(leaf) {
        tombstoned_owner_spelling(name_path, leaf, tombstoned)
    } else {
        strip_crate_prefix(name_path)
    }
}

/// Instantiated enum class identity: [`class_identity_spelling`] plus a
/// `<…>` suffix. Harvested `struct_fields` (`derive_program_metadata`
/// `canon_base`) and recast dest (`resolve_aggregate_adt` variant owner)
/// share this spelling (`bookkeeper.py` `getuniqueclassdef(cls)`).
pub(crate) fn enum_ctor_class_identity(
    name_path: &str,
    suffix: Option<&str>,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    let identity = class_identity_spelling(name_path, tombstoned);
    match suffix {
        Some(s) if !s.is_empty() => majit_ir::descr::with_instantiation_suffix(&identity, s),
        _ => identity,
    }
}

/// Tombstones for one LLBC, the set [`LowerContext::new`] paints with.
/// Computed on first use and kept with the artefact's derived state.
pub(crate) fn tombstoned_leaves_of(llbc: &Llbc) -> &std::collections::HashSet<String> {
    llbc_derived(llbc).tombstoned_leaves.get_or_init(|| {
        DuplicateLeafFacts::discover(llbc, &std::collections::HashSet::new()).tombstoned_leaves()
    })
}

/// Withdraw the bare-leaf convenience aliases for struct leaves shared
/// by two or more distinct type declarations.
///
/// The dual-publish in [`derive_program_metadata`] makes the bare-leaf
/// channels silent-winner maps on a duplicate leaf — and the two
/// winners disagree (`struct_fields.fields` insert = last-decl-wins,
/// `struct_origins` `or_insert` = first-decl-wins), so a bare lookup
/// could denote one struct while `canonical_struct_name` names another.
/// RPython cannot express this state at all: every classdef and
/// `FORCE_ATTRIBUTES_INTO_CLASSES` key is a live class OBJECT
/// (bookkeeper.py:361, classdesc.py), so a name is never an  allow-line-citation
/// identity.  The string-carrier stand-in therefore keeps leaf
/// resolution only while it is injective:
///
/// - `struct_fields.fields`: the bare alias is removed when the
///   colliding declarations disagree on field shape (equal-shape
///   duplicates keep the alias — any winner answers field-type lookups
///   identically).  Lookups then miss and fall to the qualified key or
///   fail conservatively (`SomeValue::Impossible` / residual call),
///   mirroring `MirGraphLookup::insert_or_mark_ambiguous`.
/// - `struct_origins`: the entry is emptied when the colliding
///   declarations live in different crate-stripped modules, which
///   `canonical_struct_name` (descr.rs) already treats as
///   unresolvable — the bare spelling passes through unchanged instead
///   of canonicalising to whichever module registered first.
/// - variant-leaf aliases: an enum variant dual-publishes a bare
///   `Enum::Variant` 2-segment convenience alias alongside its qualified
///   spellings.  The bare struct-leaf pass keys on the LAST segment
///   (`Variant`), which mixes distinct enums' same-named variants and
///   drops a `Variant` key that was never published, so a cross-module
///   `Enum::Variant` collision survives.  A dedicated pass groups by the
///   `Enum::Variant` tail and withdraws that alias off the same
///   field-shape-divergence signal.
///
/// The exact-layout channel is no longer hardened here: it is keyed by
/// `StructId` object identity, so two distinct definitions sharing a leaf
/// are distinct entries by construction and there is no bare alias to
/// withdraw.
///
/// Derived from the current qualified (`::`-containing) keys after collapsing
/// their full/canonical spellings through the existing `StructId` object
/// identity.  The pass is therefore idempotent and safe to re-run after the
/// cross-LLBC merge re-introduces a per-crate-unique alias.
pub(crate) fn harden_duplicate_leaf_metadata(
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    struct_origins: &mut std::collections::HashMap<String, String>,
    enum_variant_by_discriminant: &mut std::collections::HashMap<
        String,
        std::collections::HashMap<i64, String>,
    >,
    struct_ids: Option<&std::collections::HashMap<String, Option<majit_ir::descr::StructId>>>,
) -> std::collections::HashSet<String> {
    // RPython groups aliases by the live class object, never by spelling.
    // `StructId` is pyre's existing object-identity carrier: discard a
    // crate-included/canonical duplicate before comparing declaration rows,
    // and discard a resolver-tombstoned alias (`None`) because it denotes no
    // unique declaration.  Tests that exercise this helper in isolation pass
    // no identity table and retain the original spelling-based behavior.
    fn unique_declarations<'a>(
        keys: &[&'a str],
        struct_ids: Option<&std::collections::HashMap<String, Option<majit_ir::descr::StructId>>>,
    ) -> Vec<&'a str> {
        let mut seen = std::collections::HashSet::new();
        let mut unique = Vec::with_capacity(keys.len());
        for key in keys {
            match struct_ids.and_then(|ids| ids.get(*key)) {
                Some(Some(id)) if seen.insert(*id) => unique.push(*key),
                Some(Some(_)) | Some(None) => {}
                None => unique.push(*key),
            }
        }
        unique
    }
    // The same parent path is tested once per key. `is_enum_base` is pure
    // for the duration of this loop: rows are not mutated until the
    // withdrawals below.
    fn cached_enum_base(
        reg: &crate::front::semantic::StructFieldRegistry,
        owner: &str,
        memo: &mut std::collections::HashMap<String, bool>,
    ) -> bool {
        if let Some(&known) = memo.get(owner) {
            return known;
        }
        let known = reg.is_enum_base(owner);
        memo.insert(owner.to_string(), known);
        known
    }
    let mut enum_base_memo: std::collections::HashMap<String, bool> =
        std::collections::HashMap::new();
    let mut by_leaf: std::collections::HashMap<&str, Vec<&str>> = std::collections::HashMap::new();
    for key in struct_fields.fields.keys() {
        if let Some((head, leaf)) = key.rsplit_once("::") {
            // A `{Enum}::{Variant}` key whose variant leaf ALSO names an
            // enum base is not a peer type-leaf of that base: its bare
            // alias is withdrawn by the variant-leaf pass below (keyed on
            // the `Enum::Variant` tail), so admitting it into this
            // type-leaf bucket lets the variant (`typedef::BytesSubArg::Buffer`,
            // rows `[__pos_0]`) withdraw the same-named enum type's bare
            // alias (`buffer::Buffer`, rows `[__discriminant]`) on a
            // spurious row divergence.  Restricting the skip to a leaf that
            // is itself an enum base withdraws only the genuine
            // type-vs-variant name collision, leaving every other
            // variant-leaf bucket (whose withdrawal the resume numbering
            // depends on) intact.
            //
            // The same holds for a variant leaf that names a struct: a
            // variant publishes only `{Enum}::{Variant}` spellings, so a
            // bare `leaf` key was published by the type declaration alone
            // and denotes that one class.  `SpaceCacheInstance::SysState`
            // (rows `[__pos_0]`) otherwise withdraws and tombstones
            // `module::sys::state::SysState`'s bare alias, and the
            // `ObjSpace.sys_state: SysState` row projects to no class.
            if cached_enum_base(struct_fields, head, &mut enum_base_memo)
                && (cached_enum_base(struct_fields, leaf, &mut enum_base_memo)
                    || struct_fields.fields.contains_key(leaf))
            {
                continue;
            }
            by_leaf.entry(leaf).or_default().push(key);
        }
    }
    let mut drop_field_aliases: Vec<String> = Vec::new();
    let mut tombstone_origins: Vec<String> = Vec::new();
    for (leaf, aliases) in &by_leaf {
        let quals = unique_declarations(aliases, struct_ids);
        if quals.len() < 2 {
            continue;
        }
        let first_rows = &struct_fields.fields[quals[0]];
        if quals[1..]
            .iter()
            .any(|q| &struct_fields.fields[*q] != first_rows)
        {
            drop_field_aliases.push((*leaf).to_string());
        }
        // Two surviving identity-backed keys are necessarily two distinct
        // declarations.  The fallback module comparison preserves the
        // isolated helper tests and metadata without a resolver table.
        let distinct_identity = struct_ids.is_some() || {
            let first_module = strip_crate_prefix(quals[0])
                .rsplit_once("::")
                .map(|(m, _)| m.to_string())
                .unwrap_or_default();
            quals[1..].iter().any(|q| {
                strip_crate_prefix(q)
                    .rsplit_once("::")
                    .map(|(m, _)| m)
                    .unwrap_or_default()
                    != first_module
            })
        };
        if distinct_identity {
            tombstone_origins.push((*leaf).to_string());
        }
    }
    drop(by_leaf);
    // Withdrawals change the key set. `remove_field` drops the suffix
    // index so a later insert that restores `fields.len()` cannot reuse it.
    for leaf in drop_field_aliases {
        struct_fields.remove_field(&leaf);
    }
    let mut tombstoned_leaves = std::collections::HashSet::new();
    for leaf in tombstone_origins {
        if let Some(module) = struct_origins.get_mut(&leaf) {
            module.clear();
            // Record the withdrawal itself. Clearing the string cannot be
            // told apart afterwards from a crate-root decl, whose module
            // was already empty.
            tombstoned_leaves.insert(leaf);
        }
    }
    // Variant-leaf aliases.  The enum-variant rows (`derive_program_metadata`)
    // dual-publish each variant under qualified spellings
    // (`module::Enum::Variant`, `crate::…::Enum::Variant`) AND a bare
    // `Enum::Variant` 2-segment convenience alias.  The struct-leaf pass above
    // groups by the LAST segment (`Variant`), which mixes distinct enums'
    // same-named variants and tries to drop a bare `Variant` key that was never
    // published — so a cross-module `Enum::Variant` collision (last-decl-wins on
    // the bare alias) survives.  Group by the `Enum::Variant` tail so only
    // genuine same-enum-leaf duplicates meet, then withdraw the bare alias off
    // the same field-shape-divergence signal.  `resolve_adt_field` emits
    // `owner_root = {enum_leaf}::{variant}`, so a withdrawn alias makes an
    // ambiguous lookup miss to the qualified key or fail conservatively.
    let mut variant_by_alias: std::collections::HashMap<String, Vec<&str>> =
        std::collections::HashMap::new();
    for key in struct_fields.fields.keys() {
        if let Some((head, var)) = key.rsplit_once("::")
            && let Some((_, enm)) = head.rsplit_once("::")
        {
            variant_by_alias
                .entry(format!("{enm}::{var}"))
                .or_default()
                .push(key);
        }
    }
    let mut drop_variant_aliases: Vec<String> = Vec::new();
    for (alias, aliases) in &variant_by_alias {
        let quals = unique_declarations(aliases, struct_ids);
        if quals.len() < 2 {
            continue;
        }
        let first_rows = &struct_fields.fields[quals[0]];
        if quals[1..]
            .iter()
            .any(|q| &struct_fields.fields[*q] != first_rows)
        {
            drop_variant_aliases.push(alias.clone());
        }
    }
    drop(variant_by_alias);
    for alias in drop_variant_aliases {
        struct_fields.remove_field(&alias);
    }
    // `enum_variant_by_discriminant` dual-publishes the same bare-leaf
    // alias (qualified path + leaf), so a cross-decl leaf collision
    // leaves a silent-winner discriminant map there too.  Same rule as
    // `struct_fields.fields`: the bare alias survives only while every
    // qualified decl answers discriminant lookups identically.
    let mut enum_by_leaf: std::collections::HashMap<&str, Vec<&str>> =
        std::collections::HashMap::new();
    for key in enum_variant_by_discriminant.keys() {
        if let Some((_, leaf)) = key.rsplit_once("::") {
            enum_by_leaf.entry(leaf).or_default().push(key);
        }
    }
    let mut drop_enum_aliases: Vec<String> = Vec::new();
    for (leaf, aliases) in &enum_by_leaf {
        let quals = unique_declarations(aliases, struct_ids);
        if quals.len() < 2 {
            continue;
        }
        let first_map = &enum_variant_by_discriminant[quals[0]];
        if quals[1..]
            .iter()
            .any(|q| &enum_variant_by_discriminant[*q] != first_map)
        {
            drop_enum_aliases.push((*leaf).to_string());
        }
    }
    drop(enum_by_leaf);
    for leaf in drop_enum_aliases {
        enum_variant_by_discriminant.remove(&leaf);
        // Every enum base row is the `__discriminant`-only sentinel
        // (`derive_program_metadata`'s enum arm), so the struct-shape
        // check above can never tell two distinct enums sharing a leaf
        // apart — their bare base alias survives and
        // `struct_root_names` pre-mints ONE merged base class for
        // both.  Withdraw it here off the same discriminant-divergence
        // signal, gated on the sentinel so a same-named real struct
        // (whose bare alias the shape check already adjudicated) is left
        // untouched.
        if struct_fields
            .fields
            .get(&leaf)
            .is_some_and(|rows| rows.len() == 1 && rows[0].name == "__discriminant")
        {
            struct_fields.remove_field(&leaf);
        }
    }
    tombstoned_leaves
}

/// Lower a single Charon [`FunDecl`] to a [`FunctionGraph`].
pub fn lower_fun_decl(
    context: &LowerContext<'_>,
    fd: &FunDecl,
) -> Result<FunctionGraph, LowerError> {
    lower_fun_decl_with_static_addrs(context, fd, crate::HostStaticAddrs::default())
}

/// Whether the framestate-threaded lowering runs for acyclic bodies.
/// Default-on; `MAJIT_MIR_FRAMESTATE=0` / `=false` is the rollback escape
/// hatch to the monotonic lowering.
fn framestate_enabled() -> bool {
    !matches!(
        std::env::var("MAJIT_MIR_FRAMESTATE").as_deref(),
        Ok("0") | Ok("false")
    )
}

/// Per-program owner of derived lowering metadata (`translator.py TranslationContext`).
/// Callers share this context across declarations from the borrowed program.
pub struct LowerContext<'a> {
    llbc: &'a Llbc,
    struct_field_attrs: std::collections::HashMap<String, Vec<(String, ValueType)>>,
    /// Harvested field rows, without `StructFieldRegistry`'s query-cache
    /// interior mutability (`RefCell` / `Cell`). Tests share this context
    /// through `OnceLock`, so the stored tables stay `Sync`; lowering
    /// rebuilds a registry from these rows for `field_name_at`.
    struct_fields: std::collections::HashMap<String, Vec<(String, String)>>,
    /// Body-carrying FunDecls harvested onto
    /// [`StructFieldRegistry::foreign_callables`]. Stored as a `Vec` so
    /// this context stays `Sync` for `OnceLock`.
    foreign_callables: Vec<(String, String)>,
    dont_look_inside: std::collections::HashSet<String>,
    /// Harvested `specialize:memo` FunDecl keys (`llbc_hints`). Computed
    /// once with `dont_look_inside` from the same harvest.
    specialize_memo: std::collections::HashSet<String>,
    /// Harvested `_jit_*_` / `llop:` tokens for this artefact, keyed by
    /// `llbc_hints::fun_decl_hint_keys`. Boxing fusion reads the declared
    /// llop off this bag (`harvested_callee_llop`).
    func_hints: std::collections::HashMap<String, Vec<String>>,
    /// Leaves [`harden_duplicate_leaf_metadata`] emptied for this LLBC.
    /// Single-function entry points paint with this set, the same one the
    /// whole-program loop computes from `struct_origins`.
    tombstoned_leaves: std::collections::HashSet<String>,
    /// Structs and enums on the `GcType` field-0 chain for this artefact.
    /// A type absent from this set is still `Gc` when it is not raw
    /// storage (`adt_def_is_raw_storage`).
    gc_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    /// `record_struct_id` class objects. `StructFieldRegistry` keeps
    /// `RefCell` query caches, so it is not `Sync`; the field rows live
    /// in [`Self::struct_fields`] and this map is copied onto the
    /// registry [`lower_fun_decl`] rebuilds. `spelling_has_class_identity`
    /// and `struct_root_template_is_gcarray_item` read it (`lltype.py`
    /// `GcArray` ITEM, `rclass.OBJECTPTR`).
    class_identity:
        crate::front::semantic::TrackedMap<Option<crate::front::semantic::ClassIdentity>>,
    /// Declared-GC spellings after `note_declared_gc_owner` (harvest
    /// seeds plus each declaration path). Same registry copy as
    /// [`Self::class_identity`].
    registry_gc_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    registry_raw_word_owners: std::collections::HashSet<String>,
    /// Declaration-ordered inlined variant-payload records. Exact-key lookup
    /// is sufficient (`tyref_by_value_struct_decl`); not a semantic side table.
    inline_variant_fields: Vec<lltype::InlineVariantField>,
    /// Harvested `_alloc_flavor_ = raw` structs. `get_type_flag` banks a
    /// pointer to one as an unsigned int word (`descr.py get_type_flag`).
    raw_alloc_flavor_structs: std::collections::HashSet<String>,
    /// `_immutable_fields_<Struct>` for this artefact, harvested once.
    immutable_fields: ImmutableFieldsTable,
    /// Per-program memo of [`gc_root_registration::root_registration_effect`]
    /// (`GraphAnalyzer._analyzed_calls`). `Mutex` keeps this context `Sync`
    /// for the `OnceLock` test share.
    gc_root_effects: gc_root_registration::EffectMemo,
    /// Enum `discriminant → variant` tables from this artefact
    /// (`derive_program_metadata`). Dual-gate tests seed the bookkeeper
    /// with the same map production `CallControl` carries.
    enum_variant_by_discriminant:
        std::collections::HashMap<String, std::collections::HashMap<i64, String>>,
}

impl Clone for LowerContext<'_> {
    /// The metadata is a property of the artefact. `gc_root_effects` is a memo
    /// of one analysis (`GraphAnalyzer._analyzed_calls`), so the clone starts
    /// its own.
    fn clone(&self) -> Self {
        Self {
            llbc: self.llbc,
            struct_field_attrs: self.struct_field_attrs.clone(),
            struct_fields: self.struct_fields.clone(),
            foreign_callables: self.foreign_callables.clone(),
            dont_look_inside: self.dont_look_inside.clone(),
            specialize_memo: self.specialize_memo.clone(),
            func_hints: self.func_hints.clone(),
            tombstoned_leaves: self.tombstoned_leaves.clone(),
            gc_struct_ids: self.gc_struct_ids.clone(),
            class_identity: self.class_identity.clone(),
            registry_gc_struct_ids: self.registry_gc_struct_ids.clone(),
            registry_raw_word_owners: self.registry_raw_word_owners.clone(),
            inline_variant_fields: self.inline_variant_fields.clone(),
            raw_alloc_flavor_structs: self.raw_alloc_flavor_structs.clone(),
            immutable_fields: self.immutable_fields.clone(),
            gc_root_effects: std::sync::Mutex::new(std::collections::HashMap::new()),
            enum_variant_by_discriminant: self.enum_variant_by_discriminant.clone(),
        }
    }
}

impl<'a> LowerContext<'a> {
    /// Derive the program's lowering metadata once for this context.
    pub fn new(llbc: &'a Llbc) -> Self {
        Self::new_with_dependency_raw_flavors(llbc, &std::collections::HashSet::new())
    }

    /// `new` plus a dependency artefact's flavor-raw classes and
    /// transparent-scalar kinds (the pair [`link_transparent_scalar_types`]
    /// publishes). Interpreter/module tests that lower one artefact still
    /// peel a defining-crate `RootScope`.
    pub fn new_with_dependency_llbc(llbc: &'a Llbc, dependency: &Llbc) -> Self {
        llbc.register_transparent_scalar_kinds(discover_transparent_scalar_kinds(dependency));
        let flavors = crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(
            std::slice::from_ref(dependency),
        );
        Self::new_with_dependency_raw_flavors(llbc, &flavors)
    }

    /// `new` plus the flavor-raw classes of the crates `llbc` links against (`lib.rs` passes the program-wide set to whole-crate lowering).
    pub fn new_with_dependency_raw_flavors(
        llbc: &'a Llbc,
        dependency_raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ) -> Self {
        // Fill `value_type_inputs` before the stack walk. `render_adt_type_args`
        // reads that OnceLock with `get` (it cannot `get_or_init`: harvest
        // re-enters through `is_unit_type`). Class-root spelling during
        // `ensure_stack_sensitive_fns` then sees the declared-GC set.
        let inputs = value_type_inputs(llbc);
        shadow_stack_erase::ensure_stack_sensitive_fns(llbc);
        // Single-function lowering is its own complete translation input.
        // Publish scalar kinds discovered from its TypeDecl layouts just as
        // [`link_transparent_scalar_types`] does for the whole-program path.
        llbc.register_transparent_scalar_kinds(discover_transparent_scalar_kinds(llbc));
        let gc_struct_ids = harvest_declared_gc_facts(llbc).gc_struct_ids();
        let immutable_fields = artefact_immutable_fields(llbc).clone();
        let mut raw_alloc_flavor_structs = inputs.raw_alloc_flavor_structs.clone();
        // Flavor is a program-wide class property; a dependency's raw classes count here too.
        raw_alloc_flavor_structs.extend(dependency_raw_alloc_flavor_structs.iter().cloned());
        llbc.register_raw_struct_paths(discover_raw_struct_paths(
            llbc,
            &gc_struct_ids,
            &immutable_fields,
            &raw_alloc_flavor_structs,
        ));
        llbc.register_raw_pointee_paths(discover_raw_pointee_paths(
            llbc,
            &gc_struct_ids,
            &immutable_fields,
            &raw_alloc_flavor_structs,
        ));
        llbc.register_raw_alloc_flavor_paths(raw_alloc_flavor_structs.iter().cloned());
        let exception_class_hints = llbc_exception_class_hints(llbc);
        let (
            _,
            _,
            mut struct_fields,
            enum_variant_by_discriminant,
            _,
            struct_field_attrs,
            mut exact_layouts,
            mut struct_ids,
        ) = derive_program_metadata(
            llbc,
            &gc_struct_ids,
            &immutable_fields,
            &raw_alloc_flavor_structs,
            exception_class_hints,
        );
        let tombstoned_leaves = tombstoned_leaves_of(llbc);
        let ref_enum_insts =
            collect_ref_enum_instantiations(llbc, &gc_struct_ids, None, None, &tombstoned_leaves);
        let mut inline_variant_fields = Vec::new();
        register_ref_enum_instantiation_rows(
            llbc,
            &ref_enum_insts,
            &enum_variant_by_discriminant,
            &mut struct_fields,
            &mut struct_ids,
            &gc_struct_ids,
            exception_class_hints,
            &mut exact_layouts,
            &mut inline_variant_fields,
            &tombstoned_leaves,
            &raw_alloc_flavor_structs,
        );
        // Same harvest `CrateLoweringState::new` runs, so a stand-alone
        // lowering sees this artefact's bodies before
        // `refuse_borrowed_transparent_scalar_residual`.
        apply_artefact_body_crate_notes(llbc, &mut struct_fields);
        let tombstoned_leaves = tombstoned_leaves_of(llbc).clone();
        // Same cell-instantiation pass [`CrateLoweringState::new`] runs
        // after the artefact's tombstone set is final.
        register_std_cell_instantiation_rows(llbc, &mut struct_fields, &tombstoned_leaves);
        // One harvest: `dont_look_inside_set_of` used to call
        // `harvest_hints_from_llbcs` again for the residual set.
        let func_hints =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        let dont_look_inside = dont_look_inside_from_hints(&func_hints);
        let specialize_memo = specialize_memo_from_hints(&func_hints);
        let class_identity = struct_fields.class_identity.clone();
        let registry_gc_struct_ids = struct_fields.gc_struct_ids.clone();
        let registry_raw_word_owners = struct_fields.raw_word_owners.clone();
        Self {
            llbc,
            struct_field_attrs,
            foreign_callables: struct_fields.foreign_callables,
            struct_fields: struct_fields.fields.into(),
            dont_look_inside,
            specialize_memo,
            func_hints,
            tombstoned_leaves,
            gc_struct_ids,
            class_identity,
            registry_gc_struct_ids,
            registry_raw_word_owners,
            inline_variant_fields,
            raw_alloc_flavor_structs,
            immutable_fields,
            gc_root_effects: std::sync::Mutex::new(std::collections::HashMap::new()),
            enum_variant_by_discriminant,
        }
    }

    /// Union another crate's harvested funcobj tokens into this context.
    /// Interpreter / module tests extra-harvest `pyre-object` so a
    /// `FrameBox::new` call sees `llop:malloc` on the allocator.
    pub fn with_merged_func_hints(
        mut self,
        extra: std::collections::HashMap<String, Vec<String>>,
    ) -> Self {
        for (key, hints) in extra {
            let entry = self.func_hints.entry(key).or_default();
            for hint in hints {
                if !entry.contains(&hint) {
                    entry.push(hint);
                }
            }
        }
        self.dont_look_inside = dont_look_inside_from_hints(&self.func_hints);
        self.specialize_memo = specialize_memo_from_hints(&self.func_hints);
        self
    }

    /// Harvested `{owner → field rows}` for this artefact. A test that
    /// assembles a graph lowered from the same LLBC installs this on
    /// `CallControl` so `fielddescrof` can `getattr` the names the
    /// lowering emitted (`descr.py get_field_descr`).
    pub fn struct_field_registry(&self) -> crate::front::semantic::StructFieldRegistry {
        lowering_struct_field_registry(self)
    }

    /// Record body-carrying FunDecls from another loaded crate so an
    /// Opaque import is a regular call
    /// (`StructFieldRegistry::foreign_callables`).
    pub fn note_loaded_crate_bodies(&mut self, llbc: &Llbc) {
        let mut fields = crate::front::semantic::StructFieldRegistry {
            foreign_callables: std::mem::take(&mut self.foreign_callables),
            ..Default::default()
        };
        apply_artefact_body_crate_notes(llbc, &mut fields);
        self.foreign_callables = fields.foreign_callables;
    }

    /// Harvested enum `discriminant → variant` table for this artefact.
    pub fn enum_variant_by_discriminant(
        &self,
    ) -> &std::collections::HashMap<String, std::collections::HashMap<i64, String>> {
        &self.enum_variant_by_discriminant
    }
}

/// Query-cached registry over the frozen rows [`LowerContext`] stores.
/// Same `field_name_at` / `lookup_fields` convention as the whole-program
/// harvest; `__pos_N` remains the missing-row fallback.
fn struct_field_registry_from_rows(
    rows: &std::collections::HashMap<String, Vec<(String, String)>>,
    foreign_callables: &[(String, String)],
) -> crate::front::semantic::StructFieldRegistry {
    crate::front::semantic::StructFieldRegistry {
        fields: crate::front::semantic::FieldRows::from(rows.clone()),
        foreign_callables: foreign_callables.to_vec(),
        ..Default::default()
    }
}

/// Field rows plus the class-identity and declared-GC maps
/// [`LowerContext`] kept off the `RefCell` registry. One copy per
/// lowering, not per field (`struct_root_template_is_gcarray_item`,
/// `spelling_has_class_identity`).
fn lowering_struct_field_registry(
    context: &LowerContext<'_>,
) -> crate::front::semantic::StructFieldRegistry {
    let mut registry =
        struct_field_registry_from_rows(&context.struct_fields, &context.foreign_callables);
    registry.class_identity = context.class_identity.clone();
    registry.gc_struct_ids = context.registry_gc_struct_ids.clone();
    registry.raw_word_owners = context.registry_raw_word_owners.clone();
    registry
}

pub fn lower_fun_decl_with_static_addrs(
    context: &LowerContext<'_>,
    fd: &FunDecl,
    static_addrs: crate::HostStaticAddrs<'_>,
) -> Result<FunctionGraph, LowerError> {
    lower_fun_decl_with_static_addrs_and_root_stack(
        context,
        fd,
        static_addrs,
        &RootStackState::new(context.llbc),
    )
}

/// Lower `fd` using the caller's per-program [`RootStackState`].
pub fn lower_fun_decl_with_root_stack(
    context: &LowerContext<'_>,
    fd: &FunDecl,
    root_stack_state: &RootStackState,
) -> Result<FunctionGraph, LowerError> {
    lower_fun_decl_with_static_addrs_and_root_stack(
        context,
        fd,
        crate::HostStaticAddrs::default(),
        root_stack_state,
    )
}

/// [`lower_fun_decl_with_static_addrs`] with the caller's per-program
/// [`RootStackState`].
pub fn lower_fun_decl_with_static_addrs_and_root_stack(
    context: &LowerContext<'_>,
    fd: &FunDecl,
    static_addrs: crate::HostStaticAddrs<'_>,
    root_stack_state: &RootStackState,
) -> Result<FunctionGraph, LowerError> {
    let llbc = context.llbc;
    let struct_fields = lowering_struct_field_registry(context);
    let binding_graphs =
        std::cell::RefCell::new(crate::front::repr_binding::BindingGraphCache::new());
    crate::local_crates::with_local_crate_root(llbc.crate_name(), || {
        let jitdriver_receiver_roots =
            crate::codewriter::jtransform::default_jitdriver_receiver_roots();
        lower_fun_decl_with_static_addrs_attrs_and_jitdriver_roots(
            llbc,
            fd,
            static_addrs,
            &jitdriver_receiver_roots,
            &context.struct_field_attrs,
            &struct_fields,
            Default::default(),
            &context.dont_look_inside,
            &context.specialize_memo,
            &context.tombstoned_leaves,
            &context.gc_struct_ids,
            &context.immutable_fields,
            &context.raw_alloc_flavor_structs,
            &context.inline_variant_fields,
            root_stack_state,
            &context.gc_root_effects,
            &context.func_hints,
            crate::front::repr_binding::BindingKey::all_one(),
            Some(&binding_graphs),
        )
    })
}

/// Lower `fd` with a caller-owned `FunctionDesc.cachedgraph` (`BindingGraphCache`).
#[cfg(test)]
pub(crate) fn lower_function_with_binding_cache(
    llbc: &Llbc,
    function_name: &str,
) -> Result<(FunctionGraph, crate::front::repr_binding::BindingGraphCache), LowerError> {
    let fd = crate::front::llbc_hints::fun_decl_for_name(llbc, function_name)
        .ok_or_else(|| LowerError::FunctionNotFound(function_name.to_string()))?;
    let context = LowerContext::new(llbc);
    let struct_fields = lowering_struct_field_registry(&context);
    let binding_graphs =
        std::cell::RefCell::new(crate::front::repr_binding::BindingGraphCache::new());
    let key = crate::front::repr_binding::BindingKey::all_one();
    let graph = crate::local_crates::with_local_crate_root(llbc.crate_name(), || {
        let jitdriver_receiver_roots =
            crate::codewriter::jtransform::default_jitdriver_receiver_roots();
        lower_fun_decl_with_static_addrs_attrs_and_jitdriver_roots(
            llbc,
            fd,
            crate::HostStaticAddrs::default(),
            &jitdriver_receiver_roots,
            &context.struct_field_attrs,
            &struct_fields,
            Default::default(),
            &context.dont_look_inside,
            &context.specialize_memo,
            &context.tombstoned_leaves,
            &context.gc_struct_ids,
            &context.immutable_fields,
            &context.raw_alloc_flavor_structs,
            &context.inline_variant_fields,
            &RootStackState::new(llbc),
            &context.gc_root_effects,
            &context.func_hints,
            key,
            Some(&binding_graphs),
        )
    })?;
    Ok((graph, binding_graphs.into_inner()))
}

pub(in crate::front::mir) fn lower_fun_decl_for_bindings(
    llbc: &Llbc,
    fd: &FunDecl,
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    dont_look_inside: &std::collections::HashSet<String>,
    specialize_memo: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    inline_variant_fields: &[lltype::InlineVariantField],
    root_stack: &RootStackState,
    always_inline: &std::collections::HashSet<String>,
    gc_root_effects: Option<&gc_root_registration::EffectMemo>,
    func_hints: &std::collections::HashMap<String, Vec<String>>,
    input_bindings: crate::front::repr_binding::BindingKey,
    binding_graphs: Option<&std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
    spec: Option<&std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    value_type_by_id: Option<&std::cell::RefCell<Vec<Option<ValueType>>>>,
    cross_crate: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
    program_oopspec: &std::collections::HashSet<String>,
    cache_leaf: String,
    substituted_body: Option<Unstructured>,
) -> Result<FunctionGraph, LowerError> {
    let empty_effects = std::sync::Mutex::new(std::collections::HashMap::new());
    let effects = gc_root_effects.unwrap_or(&empty_effects);
    let spec_body = substituted_body.is_some();
    let graph_name = spec_body.then(|| spec_segments(llbc, fd, &cache_leaf).join("::"));
    let mut u = match substituted_body {
        Some(body) => body,
        None => unstructured_body_for_decl(llbc, fd).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "{}: no Unstructured body (extracted with --ullbc?)",
                fd.item_meta.name_path_str()
            ))
        })?,
    };
    elaborate_drops(llbc, &mut u);
    let u = shadow_stack_erase::erase_or_keep_with_root_stack(fd, u, llbc, root_stack, &|cfd| {
        crate::front::llbc_hints::fun_decl_has_harvested_hint(llbc, cfd, always_inline)
    });
    let accum = AccumulatorFacts::build(llbc, &u);
    let builder_mode = accum.has_builder;
    let graph = lower_unstructured_with_static_addrs_and_attrs(
        llbc,
        fd,
        &u,
        static_addrs,
        jitdriver_receiver_roots,
        struct_field_attrs,
        struct_fields,
        struct_layouts,
        dont_look_inside,
        specialize_memo,
        program_oopspec,
        tombstoned_leaves,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        inline_variant_fields,
        builder_mode,
        &accum,
        &RootStackAnalyzer::new(llbc, root_stack),
        spec,
        spec_body,
        graph_name,
        value_type_by_id,
        None,
        cross_crate,
        Some(effects),
        func_hints,
        input_bindings,
        binding_graphs,
        cache_leaf,
        None,
    )?;
    Ok(finish_lowered_fun_decl_graph(graph, fd, llbc))
}

/// Stamp identity and FunDecl id. A `Drop::drop` graph is ordinary
/// (`FinallyBlock.handle` records the finally ops inline);
/// `policy.py` `JitPolicy.look_inside_graph` decides. The
/// `_virtualizable_` hierarchy-root destructor stamps
/// `fresh_virtualizable` on its receiver
/// (`stamp_vable_root_drop_receiver_fresh`).
fn finish_lowered_fun_decl_graph(graph: FunctionGraph, fd: &FunDecl, llbc: &Llbc) -> FunctionGraph {
    let mut graph = graph
        .with_funcobj_identity(scope_owner_identity(llbc, fd))
        .with_fun_decl_id(fd.def_id)
        .with_graph_identity(graph_identity_of_fun_decl(llbc, fd));
    if graph.func_identity_path.is_none() {
        graph = graph.with_func_identity_path(registered_path_for_fun_decl(llbc, fd));
    }
    stamp_vable_root_drop_receiver_fresh(&mut graph, fd, llbc);
    if frame_anchor::fun_decl_erased_anchor_abi(fd, llbc)
        || frame_box::fun_decl_erased_frame_box_abi(fd, llbc)
    {
        // Host still sees FrameAnchor `{depth}` / FrameBox `{ptr, owner_root}`;
        // the jitcode word is the frame GCREF. Keep `fnaddr` symbolic so
        // `bhimpl_inline_call_*` interprets the body.
        graph.func.erased_frame_anchor_abi = true;
    }
    // The graphs `prejit_optimizations` inlines precede the GC transform,
    // so they hold no barrier for a store they contain. After inlining, a
    // constant null argument would hide the store this barrier belongs to.
    crate::codewriter::jtransform::drop_guarded_gc_write_barriers(&mut graph);
    graph
}

/// The `#[dont_look_inside]` marker set for this LLBC, keyed by
/// `llbc_hints::fun_decl_hint_keys`. Recovered per call on the
/// standalone lowering entries so their call-target builder declines
/// the `CallTarget::Method` hint for the same residual callees the
/// whole-program build does.
pub(crate) fn dont_look_inside_set_of(llbc: &Llbc) -> std::collections::HashSet<String> {
    dont_look_inside_from_hints(&crate::front::llbc_hints::harvest_hints_from_llbcs(
        std::slice::from_ref(llbc),
    ))
}

pub(in crate::front::mir) fn dont_look_inside_from_hints(
    hints: &std::collections::HashMap<String, Vec<String>>,
) -> std::collections::HashSet<String> {
    hints
        .iter()
        .filter(|(_, hs)| hs.iter().any(|h| h == "dont_look_inside"))
        .map(|(path, _)| path.clone())
        .collect()
}

fn always_inline_from_hints(
    hints: &std::collections::HashMap<String, Vec<String>>,
) -> std::collections::HashSet<String> {
    hints
        .iter()
        .filter(|(_, hs)| hs.iter().any(|h| h == "always_inline"))
        .map(|(path, _)| path.clone())
        .collect()
}

fn specialize_memo_from_hints(
    hints: &std::collections::HashMap<String, Vec<String>>,
) -> std::collections::HashSet<String> {
    hints
        .iter()
        .filter(|(_, hs)| hs.iter().any(|h| h == "specialize:memo"))
        .map(|(path, _)| path.clone())
        .collect()
}

/// Empty `dont_look_inside` / `specialize:memo` key set for a `Lowering`
/// that has no harvested hints.
#[cfg(test)]
pub(crate) fn empty_hint_set() -> &'static std::collections::HashSet<String> {
    static EMPTY: std::sync::OnceLock<std::collections::HashSet<String>> =
        std::sync::OnceLock::new();
    EMPTY.get_or_init(std::collections::HashSet::new)
}

/// Whether the markers in `hints` keep a callee's body out of the JitCode
/// closure, without consulting its graph.
///
/// This is the function-level half of `JitPolicy.look_inside_graph`
/// (`rpython/jit/codewriter/policy.py`): `_jit_look_inside_` overrides
/// `_reject_function`, and otherwise `_reject_function` rejects an
/// `_elidable_function_` callee unconditionally — "explicitly elidable
/// functions are always opaque".  `call.py find_all_graphs` then never makes
/// the rejected graph a candidate, so its call sites stay residual.
///
/// `extfunc.py` `register_external` is the same residual boundary: the
/// registered function is a graphless external funcptr
/// (`ExternalFunctionRepr.get_funcptr`), so `"register_external"` rejects
/// the body here too and wins over `jit_look_inside`.
///
/// The spellings differ only in how the rejection was written down, so
/// everything that exists to serve a body-less residual boundary — above all
/// the declaration-sourced stub in
/// [`collect_policy_opaque_fn_stubs_from_llbc`] — reads them as one set.
/// The other half of `look_inside_graph` (loops, unsupported variable types)
/// needs a graph and therefore cannot be decided here; it can only reject
/// further, never admit a body this predicate already rejected.
///
/// Every elidable spelling the macros accept (`elidable`,
/// `elidable_cannot_raise`, `elidable_or_memerror`) emits
/// `_elidable_function_` alongside its own marker, so the single `"elidable"`
/// token covers all three.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn hints_reject_body(hints: &[String]) -> bool {
    if hints.iter().any(|h| h == "register_external") {
        return true;
    }
    if hints.iter().any(|h| h == "jit_look_inside") {
        return false;
    }
    hints
        .iter()
        .any(|h| h == "dont_look_inside" || h == "elidable")
}

/// The set of paths in this LLBC whose bodies an ordinary hint
/// (`dont_look_inside`, `elidable`) keeps out of the JitCode closure
/// ([`hints_reject_body`]), keyed the same way [`dont_look_inside_set_of`]
/// keys its narrower question. Registered externals are tested by identity
/// through [`registered_external_fn_set_of`] instead.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn policy_opaque_fn_set_of(llbc: &Llbc) -> std::collections::HashSet<String> {
    crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc))
        .into_iter()
        .filter_map(|(path, mut hints)| {
            hints.retain(|h| h != "register_external");
            hints_reject_body(&hints).then_some(path)
        })
        .collect()
}

/// Crate-qualified paths of the declarations the
/// `_register_external_function_` markers name (`extfunc.py`
/// `register_external`).
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn registered_external_fn_set_of(llbc: &Llbc) -> std::collections::HashSet<String> {
    llbc.iter_global_decls()
        .filter_map(|gd| crate::front::llbc_hints::register_external_marker_target(llbc, gd))
        .map(|fd| fd.item_meta.name_path_str().to_string())
        .collect()
}

fn lower_fun_decl_with_static_addrs_attrs_and_jitdriver_roots(
    llbc: &Llbc,
    fd: &FunDecl,
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    dont_look_inside: &std::collections::HashSet<String>,
    specialize_memo: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    inline_variant_fields: &[lltype::InlineVariantField],
    root_stack_state: &RootStackState,
    gc_root_effects: &gc_root_registration::EffectMemo,
    func_hints: &std::collections::HashMap<String, Vec<String>>,
    input_bindings: crate::front::repr_binding::BindingKey,
    binding_graphs: Option<&std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
) -> Result<FunctionGraph, LowerError> {
    let cache_leaf = if input_bindings.is_all_one() {
        String::new()
    } else {
        crate::front::clause_spec::harvest_leaf(fd)
    };
    let mut u = unstructured_body_for_decl(llbc, fd).ok_or_else(|| {
        LowerError::Unsupported(format!(
            "{}: no Unstructured body (extracted with --ullbc?)",
            fd.item_meta.name_path_str()
        ))
    })?;
    elaborate_drops(llbc, &mut u);
    let always_inline = always_inline_from_hints(func_hints);
    let u =
        shadow_stack_erase::erase_or_keep_with_root_stack(fd, u, llbc, root_stack_state, &|cfd| {
            crate::front::llbc_hints::fun_decl_has_harvested_hint(llbc, cfd, &always_inline)
        });
    let accum = AccumulatorFacts::build(llbc, &u);
    let builder_mode = accum.has_builder;
    let cache_key = crate::front::repr_binding::BindingCacheKey {
        fn_id: fd.def_id,
        leaf: cache_leaf.clone(),
        bindings: input_bindings.clone(),
    };
    if let Some(cache) = binding_graphs
        && !cache
            .borrow()
            .get(&cache_key)
            .is_some_and(|entry| entry.in_progress)
    {
        cache
            .borrow_mut()
            .insert_in_progress(cache_key.clone(), None);
    }
    let graph = lower_unstructured_with_static_addrs_and_attrs(
        llbc,
        fd,
        &u,
        static_addrs,
        jitdriver_receiver_roots,
        struct_field_attrs,
        struct_fields,
        struct_layouts.clone(),
        dont_look_inside,
        specialize_memo,
        &std::collections::HashSet::new(),
        tombstoned_leaves,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        inline_variant_fields,
        builder_mode,
        &accum,
        &RootStackAnalyzer::new(llbc, root_stack_state),
        None,
        false,
        None,
        None,
        None,
        None,
        Some(gc_root_effects),
        func_hints,
        input_bindings.clone(),
        binding_graphs,
        cache_leaf,
        None,
    )?;
    let graph = finish_lowered_fun_decl_graph(graph, fd, llbc);
    let Some(cache) = binding_graphs else {
        return Ok(graph);
    };
    let impossible_union = graph.impossible_union;
    cache.borrow_mut().store_finished(
        cache_key.clone(),
        graph.return_binding.clone(),
        Some(graph),
        impossible_union,
    );
    let empty_oopspec = std::collections::HashSet::new();
    crate::front::repr_binding::drain_binding_worklist(cache, |key, spec| {
        let Some(callee) = fun_decl_by_def_id(llbc, key.fn_id) else {
            return Ok::<_, LowerError>(None);
        };
        let substituted_body = if let Some(spec) = spec {
            let signature = crate::front::clause_spec::substituted_signature(
                &callee.signature,
                llbc,
                &spec.types,
                &spec.const_generics,
            );
            match maybe_oparg_arg_get_identity_body(
                llbc,
                callee,
                &signature.inputs,
                &signature.output,
            )
            .or_else(|| {
                crate::front::clause_spec::substituted_unstructured(
                    callee,
                    llbc,
                    &spec.trait_refs,
                    &spec.types,
                    &spec.const_generics,
                )
            }) {
                Some(body) => Some(body),
                None => return Ok(None),
            }
        } else {
            None
        };
        match lower_fun_decl_for_bindings(
            llbc,
            callee,
            static_addrs,
            jitdriver_receiver_roots,
            struct_field_attrs,
            struct_fields,
            struct_layouts.clone(),
            dont_look_inside,
            specialize_memo,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            inline_variant_fields,
            root_stack_state,
            &always_inline,
            Some(gc_root_effects),
            func_hints,
            key.bindings,
            Some(cache),
            None,
            None,
            None,
            &empty_oopspec,
            key.leaf,
            substituted_body,
        ) {
            Ok(graph) => Ok(Some(graph)),
            Err(
                LowerError::Unsupported(_)
                | LowerError::FunctionNotFound(_)
                | LowerError::Schema(_)
                | LowerError::AbsentOnTarget(_),
            ) => Ok(None),
        }
    })?;
    let mut cache = cache.borrow_mut();
    if cache.is_failed(&cache_key) {
        return Err(LowerError::Unsupported(format!(
            "{}: reflow rebuild failed",
            fd.item_meta.name_path_str()
        )));
    }
    cache.take_finished_graph(&cache_key).ok_or_else(|| {
        LowerError::Unsupported(format!(
            "{}: reflow rebuild failed",
            fd.item_meta.name_path_str()
        ))
    })
}

#[path = "shadow_stack_erase.rs"]
mod shadow_stack_erase;
pub use shadow_stack_erase::census as shadow_stack_erase_census;
pub use shadow_stack_erase::erase_named as shadow_stack_erase_named;
pub(crate) use shadow_stack_erase::retype_paired_raw_owned_root_guard_fields;
pub use shadow_stack_erase::{
    discover_stack_fn_effects, discover_stack_leaves_above_fns, discover_stack_sensitive_fns,
    ensure_stack_sensitive_fns,
};

#[path = "owner_root_guard.rs"]
mod owner_root_guard;

#[path = "frame_anchor.rs"]
pub(crate) mod frame_anchor;

#[path = "rbigint_gc_root.rs"]
mod rbigint_gc_root;

#[path = "gc_root_registration.rs"]
mod gc_root_registration;

#[path = "frame_box.rs"]
pub(crate) mod frame_box;

mod address;
mod consteval;
mod desugar;
mod flowcontext;
mod framestate;
mod gcroot;
mod host_tag;
mod lltype;
mod malloc;
mod operation;
mod published_impls;
mod removeassert;
mod simplify;
mod strformat;
mod views;

use self::address::*;
use self::consteval::*;
pub(in crate::front::mir) use self::desugar::std_call::{
    regular_call_is_fn_family, regular_call_is_string_family_default,
};
use self::desugar::*;
pub(crate) use self::flowcontext::KEEPALIVE_UNTIL_HERE_PATH;
use self::flowcontext::*;
use self::framestate::*;
#[cfg(test)]
pub(crate) use self::gcroot::identity_type_value;
use self::gcroot::*;
pub(crate) use self::lltype::callable_trait_input_root;
pub(crate) use self::lltype::fieldless_enum_variant_discriminant;
pub(crate) use self::lltype::type_decl_borrow_is_its_integer;
pub(crate) use self::lltype::tyref_borrow_is_its_word;
pub(crate) use self::lltype::tyref_by_value_tuple_root;
pub(crate) use self::lltype::tyref_nullable_str_enum;
pub(in crate::front::mir) use self::lltype::*;
use self::malloc::*;
pub(crate) use self::operation::signedness_retype_op;
use self::operation::*;
pub use self::published_impls::{
    PublishedTraitImpl, apply_published_trait_impls, harvest_published_trait_impls,
};
use self::removeassert::*;
use self::simplify::*;
use self::strformat::*;
pub use self::views::inherited_dyn_impl_methods;
pub(crate) use self::views::inherited_dyn_impl_methods_across;
pub(crate) use self::views::rust_vec_header_lltype;
use self::views::*;

pub use self::consteval::link_transparent_scalar_types;
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) use self::consteval::register_ambiguous_impl_foldable_const_lits;
pub(crate) use self::consteval::{
    attach_foldable_const_lits, discover_foldable_const_lits, discover_raw_pointee_paths,
    discover_raw_struct_paths, discover_transparent_scalar_kinds, harvest_named_const_folds,
    link_raw_struct_paths, push_named_const_folds, register_foldable_const_lits,
    transparent_scalar_inner_value_for_path, type_decl_stores_interior_mut_cell,
    type_flag_for_external_transparent_scalar,
};
pub use self::desugar::callee::discover_fnptr_field_families;
pub(crate) use self::desugar::callee::{
    FnPtrFamilyInputs, collect_fnptr_family_inputs, discover_eval_hook_graphs,
    discover_eval_override_graphs, discover_profilefunc_graphs, discover_profilefunc_spellings,
    fnptr_field_family_member_fn_ids, fnptr_field_under_use, fnptr_stored_field_target,
    fnptr_struct_field_target, inherent_callable_rust_path, publish_fnptr_field_families_across,
    release_declared_vable_array_address, resolve_fnptr_field_families, seed_fnptr_field_families,
    vtable_lookup_field_place, vtable_slot_under_fn_ptr_cast,
};
pub use self::desugar::callee::{harvest_path_for_fun_decl, registered_path_for_fun_decl};
pub(crate) use self::desugar::rewire::{
    AggregateCtor, AggregateShape, emit_aggregate_value, emit_enum_disc_read, emit_niche_null,
    f1_len_or_null, is_core_clone_impls_clone_path, is_core_default_path, link_arg_is_zero_word,
    operand_is_null_word,
};
#[cfg(test)]
pub(crate) use self::frame_box::{ErasedTyRef, erased_tyref_lowering};
pub(crate) use self::gc_root_registration::tyref_needs_drop_glue;
pub(crate) use self::gcroot::{
    OWNER_ROOT_DECLARED_PATH, ROOT_SCOPE_CLOSE, RootStackAnalyzer,
    harvest_root_stack_touching_paths_with, harvest_scope_owning_identities_with,
    is_root_scope_class_root, is_root_scope_drop_glue_call, is_rust_vec_free_call,
    is_shadow_stack_bracket_close, is_slice_buffer_free_call, owner_root_type_path,
};
pub use self::gcroot::{
    PublishedStructBody, PublishedStructField, RootStackState, apply_published_structs,
    erased_root_bracket_guards, fn_returns_owned_scope, function_touches_root_stack,
    harvest_published_structs, harvest_root_stack_touching_paths, harvest_rooted_value_producers,
    harvest_rooted_value_producers_with_hints, harvest_scope_owning_identities,
    mark_foreign_rooted_value_producers, mark_foreign_scope_owners, pin_roots_published_locals,
    scope_owner_identity, shadow_stack_erase_status,
};
pub(crate) use self::lltype::fieldless_enum_path;
pub(crate) use self::lltype::fundecl_stub_signature;
#[cfg(test)]
pub(crate) use self::lltype::harvest_freeze_classes_from_llbcs;
pub(crate) use self::lltype::is_refcount_header_instantiation;
#[cfg(test)]
pub(crate) use self::lltype::type_decl_nullable_str_enum;
pub(crate) use self::lltype::{
    FnPtrAliasDecls, NullableStrEnum, RPY_LIST_OF_STR, STR_FAMILY_DECLARED_PATHS,
    STR_LENGTH_FIELD_CLASS_ROOTS, ThreadLocalRefLlop, adt_head_instantiation_suffix,
    cached_global_marker_str, charon_array_len_to_string, charon_literal_to_ast_string,
    charon_type_value_to_ast_string, collect_fun_decl_identity_aliases, entry_family_is_entry_path,
    entry_family_name_path, fixed_array_index_identity, fixed_array_lowers_to_gcarray,
    fixed_list_reader, fnptr_indirect_enabled, gcarray_item_struct_ptr_annotation,
    gcarray_item_struct_ptr_lltype, graph_is_items_block_base_accessor,
    harvest_freeze_classes_from_llbcs_with_known, host_rthread_threadlocalref_llop,
    impl_method_owner_for_fundecl, impl_owner_from_item_meta, int_result_token_kind,
    is_cow_str_family_class_root, is_mut_ref_cell_name, is_niche_option_gc_payload_spelling,
    is_oparg_newtype_spelling, is_os_path_family_root, is_raw_ptr_to_str_family_spelling,
    is_refcount_header_or_thin_handle_path, is_rstr_str_family_spelling,
    is_rstr_str_layout_declaration, is_rust_heap_string_root, is_rustc_pointer_niche_spelling,
    is_str_family_class_root, is_str_length_field_class_root, is_str_oopspec_class_root,
    is_str_oopspec_class_root_or_canonical, items_block_accessor_returns_its_block,
    list_storage_record, llbc_exception_class_hints, nonzero_option_zero, output_type_is_objectptr,
    push_unichr, raw_ptr_pointee_is_non_adt_spelling, refcount_header_struct_ptr_annotation,
    resolve_trait_assoc_type, same_nominal_adt, seed_program_copaque_identities,
    seed_program_exception_class_hints, seed_program_immutable_fields, stamp_fn_ptr_spelling,
    strip_crate_prefix, strip_ty_indirections, struct_item_flexible_gcarray_block_annotation,
    trait_impl_assoc_value, trait_payload_node, trait_type_projection_args, traitref_impl_id,
    transparent_nonzst_field, type_arg_is_concrete, type_decl_adt_tyref,
    type_decl_is_fieldless_enum, type_decl_ref_adt_id, type_decl_ref_builtin,
    type_decl_ref_generics, tyref_is_fat_dyn, tyref_node, tyref_to_value_type, unichr_call,
    unsized_pointee_field_memo,
};
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) use self::lltype::{
    collect_foreign_opaque_method_externals, collect_policy_opaque_fn_stubs_from_llbc,
};
pub use self::lltype::{collect_unsafe_fn_stubs_from_llbc, slice_array_type_id};
pub(crate) use self::malloc::{forward_identity, stamp_int_type};
#[cfg(test)]
pub(crate) use self::operation::push_cast_ptr_to_int;
pub(crate) use self::operation::{
    cast_int_to_ptr_call, cast_ptr_to_int_call, lltype_for_direct_ptradd_pointer, value_type_bank,
};
pub(crate) use self::removeassert::bind_array_view_len_in_block;
pub(crate) use self::strformat::{
    interpolant_is_rust_heap_string, interpolant_is_rust_heap_vec_string, stamp_as_rstr_str,
    stamp_rust_heap_string_dest_annotation,
};
#[cfg(feature = "mir-frontend")]
pub(crate) use self::views::tagged_formals_from_dont_look_inside_trampoline;
pub(crate) use self::views::{
    f1_field_fat_data_value_type, f1_stored_data_value_type, fat_part_concretetype,
    fat_part_value_type, pair_len_field_name, spelling_f1_fat_data_keeps_list_ref,
    spelling_pair_field_kind, tagged_raw_option_disc_field_name,
};

/// Graphs that pass a pointer to `OwnerRootGuard` (or to an aggregate that
/// contains one) into a callee that stays residual. Each row is
/// `(graph path, callee path)`.
pub fn residual_owner_root_guard_escapes(llbc: &Llbc) -> Vec<(String, String)> {
    owner_root_guard::residual_escape_census(llbc)
}

/// Graphs that pass a pointer to `FrameAnchor` (or to an aggregate that
/// contains one) into a callee that stays residual. Each row is
/// `(graph path, callee path)`.
pub fn residual_frame_anchor_escapes(llbc: &Llbc) -> Vec<(String, String)> {
    frame_anchor::residual_escape_census(llbc)
}

/// Graphs that pass `RBigIntGcRoot` (or an aggregate that contains one)
/// by value or through a pointer into a callee that stays residual, or
/// receive one as the call destination. Each row is
/// `(graph path, callee path)`.
pub fn residual_rbigint_gc_root_escapes(llbc: &Llbc) -> Vec<(String, String)> {
    rbigint_gc_root::residual_escape_census(llbc)
}

/// Definitions of each MIR local: an `Assign` into the bare local, or a
/// Whether local `c` is an owned functional-concat accumulator: not the
/// return slot, not a parameter, declared as a by-value `Wtf8Buf` or
/// `String`, and defined exactly once in the forward-reachable body.
fn owned_single_def_builder(
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
    def: Option<majit_charon_reader::UniqueLocalDef>,
) -> bool {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let is_unique = matches!(
        def,
        Some(
            majit_charon_reader::UniqueLocalDef::Assign { .. }
                | majit_charon_reader::UniqueLocalDef::Call { .. }
        )
    );
    (arg_count + 1..n).contains(&c)
        && is_unique
        && tyref_is_owned_str_builder(&body.locals.locals[c].ty, llbc)
}

/// MIR locals that can be a functional-concat string accumulator.
///
/// Each one is a by-value `Wtf8Buf` or `String` in
/// `(arg_count+1..n_locals)` — the return slot and every parameter are
/// excluded — with exactly one definition.  That definition may be a
/// builder constructor, any other call's result, or a move out of a `?`
/// `Continue` payload.  Rust ownership of the single definition means the
/// local is not aliased, so rebinding it as `buf = ll_strconcat(buf, piece)`
/// is sound the same way it is for a constructor-defined accumulator.
/// Resolved on demand from the body, no per-local side table.
fn owned_builder_dest_locals(body: &Unstructured, llbc: &Llbc) -> Vec<usize> {
    let n = body.locals.locals.len();
    let defs = unique_local_defs(llbc, body);
    (0..n)
        .filter(|&c| owned_single_def_builder(body, llbc, c, defs.get(c).copied()))
        .collect()
}

/// Whether `u` (the body of `fd`) contains at least one builder-mode string
/// accumulator ([`is_builder_mode_accumulator`]) — the pre-check that selects
/// the canonical builder-form lowering. `builder_mode[c]` is that predicate
/// for local `c`, already computed for this body.
fn graph_has_builder_accumulator(llbc: &Llbc, u: &Unstructured, builder_mode: &[bool]) -> bool {
    owned_builder_dest_locals(u, llbc)
        .iter()
        .any(|c| builder_mode.get(*c).copied().unwrap_or(false))
}

/// Lower `fd` from an already-projected `Unstructured` body.
///
/// `FunDecl::body` is retained as raw JSON and `FunDecl::unstructured`
/// re-parses it on every call, so a caller that has already projected the
/// body — the whole-program loop, which needs the projection to decide
/// whether the decl has one at all — passes it in here rather than paying
/// the parse a second time.
/// The name of `fd`'s graph: its template path, or for a monomorphized copy
/// the name a clause-specialized copy of the same instance gets.
///
/// `FunctionDesc.cachedgraph` (`rpython/annotator/description.py`) names a
/// specialized graph `"%s__%s" % (self.name, valid_identifier(nameof(key)))`.
/// [`crate::front::clause_spec::spec_leaf`] is that spelling for a Charon
/// instance key, and a Charon-monomorphized copy is the same instance, so it
/// takes the same name and the passes that see through `__spec_` see
/// through it too.  The copy's identity is its `FunDeclId`.
pub(crate) fn graph_name_of(llbc: &Llbc, fd: &FunDecl) -> String {
    match instance_leaf(llbc, fd) {
        Some(leaf) => spec_segments(llbc, fd, &leaf).join("::"),
        None => fd.item_meta.name_path(),
    }
}

fn graph_name_for_bindings(
    llbc: &Llbc,
    fd: &FunDecl,
    bindings: &crate::front::repr_binding::BindingKey,
) -> String {
    let mut name = graph_name_of(llbc, fd);
    name.push_str(&crate::front::repr_binding::binding_leaf_postfix(bindings));
    name
}

/// Artefact + FunDecl + Charon instance args this declaration names
/// (`FunctionDesc.cachedgraph`). `instance_args` come from the Instantiated
/// segment when present; a clause-spec copy overrides them from the
/// specialize key.
pub(crate) fn graph_identity_of_fun_decl(llbc: &Llbc, fd: &FunDecl) -> crate::model::GraphIdentity {
    let (instance_args, instance_type_argc) = instance_args_of_fun_decl(llbc, fd);
    graph_identity_of_fun_decl_with_instance_args(llbc, fd, instance_args, instance_type_argc)
}

/// Exact `FunctionDesc.cachedgraph` identity of a direct call.  A concrete
/// call-site instantiation overrides any declaration-level instantiation;
/// an open call keeps the declaration identity.
pub(crate) fn graph_identity_of_fun_decl_for_call(
    llbc: &Llbc,
    fd: &FunDecl,
    generics: &serde_json::Value,
) -> crate::model::GraphIdentity {
    let Some((types, const_generics)) =
        crate::front::clause_spec::concrete_type_args(generics, llbc)
    else {
        return graph_identity_of_fun_decl(llbc, fd);
    };
    let instance_args =
        crate::front::clause_spec::instance_arg_spellings(&types, &const_generics, llbc);
    let mut identity =
        graph_identity_of_fun_decl_with_instance_args(llbc, fd, instance_args, types.len());
    // Opaque generic: the function object is unchanged by specialization
    // (`FunctionDesc.cachedgraph`); the instance travels on this identity
    // so `getfunctionptr(graph)` can mint `leaf__inst_<types>` later.
    // HOST_ENV oopspecs keep template `segments` for matchers; residual
    // minting still needs the names. `rlib/jit.py` hints stay unsuffixed.
    if crate::front::clause_spec::decl_is_generic(fd)
        && (!crate::front::clause_spec::decl_has_unstructured_body(fd)
            || fun_decl_name_path_is_host_env(fd))
        && !fun_decl_is_host_env_jit(fd)
        && let Some(names) = crate::front::clause_spec::residual_inst_type_names(generics, llbc)
    {
        identity.residual_inst_names = names;
    }
    identity
}

pub(crate) fn graph_identity_of_fun_decl_with_instance_args(
    llbc: &Llbc,
    fd: &FunDecl,
    instance_args: Vec<String>,
    instance_type_argc: usize,
) -> crate::model::GraphIdentity {
    let owner_module_path: Option<Vec<String>> = fundecl_module(fd).map(|module| {
        module
            .split("::")
            .filter(|seg| !seg.is_empty())
            .map(str::to_string)
            .collect()
    });
    let owner_source_file = source_file_of_span(llbc, &fd.item_meta.span).or_else(|| {
        owner_module_path
            .as_deref()
            .and_then(|module| source_file_of_module_item(llbc, module))
    });
    crate::model::GraphIdentity {
        owner_artifact: llbc.crate_name().to_string(),
        decl: Some(fd.def_id),
        synthetic: None,
        instance_args,
        instance_type_argc,
        owner_source_file,
        owner_module_path,
        residual_inst_names: Vec::new(),
    }
}

fn source_file_of_span(llbc: &Llbc, span: &majit_charon_reader::ullbc::SpanRef) -> Option<String> {
    llbc.span_data(span)
        .and_then(|span| llbc.file_path(u64::from(span.file_id)))
        .map(|path| path.replace('\\', "/"))
}

/// File from a TypeDecl or GlobalDecl whose `item_meta.name_path` is the
/// FunDecl's defining module (`fundecl_module`). Charon does not always
/// emit a module item; a miss leaves `owner_source_file` empty.
fn source_file_of_module_item(llbc: &Llbc, module: &[String]) -> Option<String> {
    let module_path = module.join("::");
    for td in llbc.iter_type_decls() {
        if td.item_meta.name_path_str() == module_path {
            if let Some(path) = source_file_of_span(llbc, &td.item_meta.span) {
                return Some(path);
            }
        }
    }
    for gd in llbc.iter_global_decls() {
        if gd.item_meta.name_path_str() == module_path {
            if let Some(path) = source_file_of_span(llbc, &gd.item_meta.span) {
                return Some(path);
            }
        }
    }
    None
}

fn instance_args_of_fun_decl(llbc: &Llbc, fd: &FunDecl) -> (Vec<String>, usize) {
    let Some(inst) = fd.item_meta.instantiation() else {
        return (Vec::new(), 0);
    };
    let generics = instantiation_generic_args(inst, llbc).unwrap_or(inst);
    let (types, consts) = crate::front::clause_spec::generic_args_lists(generics);
    let type_argc = types.len();
    let args = crate::front::clause_spec::instance_arg_spellings(&types, &consts, llbc);
    (args, type_argc)
}

/// The leaf a Charon-monomorphized copy registers and is called under:
/// [`crate::front::clause_spec::spec_leaf`] of its template leaf and its
/// instance arguments (`FunctionDesc.cachedgraph`). `None` for an item
/// Charon did not instantiate, and for a HOST_ENV residual (`rlib/jit.py`
/// `ConditionalCallEntry`): that is one ExtRegistry object. Spec-suffixing
/// it makes Layer-1 miss the declined template and Layer-3b miss the
/// builtin leaf, so `FunctionDesc.pycall` would walk the unique template
/// graph. A bodyless foreign instance is still that copy: each
/// substitution is its own FunctionDesc, the same way a look-inside
/// generic is.
fn instance_leaf(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    let args = fd.item_meta.instantiation()?;
    // A HOST_ENV residual (`rlib/jit.py ConditionalCallEntry`) is one
    // ExtRegistry object. Spec-suffixing a Charon instance makes
    // Layer-1 miss the declined template and Layer-3b miss the builtin
    // leaf, so `FunctionDesc.pycall` walks the unique template graph.
    // `isconstant` crate-strips to `["jit", leaf]`; HOST_ENV keys
    // `majit_rlib.jit` and would miss that spelling.
    if fun_decl_name_path_is_host_env(fd) || fun_decl_is_host_env_jit(fd) {
        return None;
    }
    let name = fd.item_meta.name_path_str();
    let leaf = name.rsplit("::").next().unwrap_or(&name);
    Some(crate::front::clause_spec::spec_leaf(
        leaf, fd.def_id, args, llbc,
    ))
}

/// A `Result<(), PyError>` scoped callee returns void after the
/// exception-link lowering; its returnblock is widened so the call
/// descriptor's `FUNC.RESULT` is `v`, not the `Ref`-typed unit shell.
/// `output` is the body's declared return type: the FunDecl signature
/// for a template, local 0 after substitution for a clause spec.
fn result_exc_ok_is_unit(
    output: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
) -> bool {
    crate::front::result_exc::tyref_lowers_as_result_exc(output, llbc, error_carrier)
        && crate::front::result_exc::tyref_result_ok_is_unit(output, llbc)
}

/// Declared `FUNC.RESULT` is Void: a Rust `()` return, or a scoped
/// `Result<(), PyError>` whose `Ok` payload is unit.
/// `output` is the body's declared return type: the FunDecl signature
/// for a template, local 0 after substitution for a clause spec.
fn declared_result_is_unit(
    output: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
) -> bool {
    is_unit_type(output, llbc) || result_exc_ok_is_unit(output, llbc, error_carrier)
}

fn lower_unstructured_with_static_addrs_and_attrs(
    llbc: &Llbc,
    fd: &FunDecl,
    u: &Unstructured,
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    dont_look_inside: &std::collections::HashSet<String>,
    specialize_memo: &std::collections::HashSet<String>,
    program_oopspec: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    inline_variant_fields: &[lltype::InlineVariantField],
    builder_mode: bool,
    accum: &AccumulatorFacts,
    root_stack: &RootStackAnalyzer<'_>,
    spec: Option<&std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    spec_body: bool,
    graph_name: Option<String>,
    value_type_by_id: Option<&std::cell::RefCell<Vec<Option<ValueType>>>>,
    string_return_classes: Option<&lltype::StringReturnClasses>,
    cross_crate: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
    gc_root_effects: Option<&gc_root_registration::EffectMemo>,
    func_hints: &std::collections::HashMap<String, Vec<String>>,
    input_bindings: crate::front::repr_binding::BindingKey,
    binding_graphs: Option<&std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
    cache_leaf: String,
    spec_instantiation: Option<(&[serde_json::Value], &[serde_json::Value])>,
) -> Result<FunctionGraph, LowerError> {
    lower_unstructured_body(
        llbc,
        fd,
        u,
        static_addrs,
        jitdriver_receiver_roots,
        struct_field_attrs,
        struct_fields,
        struct_layouts,
        dont_look_inside,
        specialize_memo,
        program_oopspec,
        tombstoned_leaves,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        inline_variant_fields,
        builder_mode,
        accum,
        root_stack,
        spec,
        spec_body,
        graph_name,
        value_type_by_id,
        string_return_classes,
        None,
        cross_crate,
        gc_root_effects,
        func_hints,
        input_bindings,
        binding_graphs,
        cache_leaf,
        spec_instantiation,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_unstructured_with_defining_crate_cache(
    llbc: &Llbc,
    fd: &FunDecl,
    u: &Unstructured,
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    dont_look_inside: &std::collections::HashSet<String>,
    specialize_memo: &std::collections::HashSet<String>,
    program_oopspec: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    inline_variant_fields: &[lltype::InlineVariantField],
    builder_mode: bool,
    accum: &AccumulatorFacts,
    root_stack: &RootStackAnalyzer<'_>,
    spec: Option<&std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    spec_body: bool,
    graph_name: Option<String>,
    value_type_by_id: Option<&std::cell::RefCell<Vec<Option<ValueType>>>>,
    string_return_classes: Option<&lltype::StringReturnClasses>,
    defining_crate_body_cache: Option<&std::cell::RefCell<Vec<u8>>>,
    cross_crate: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
    gc_root_effects: Option<&gc_root_registration::EffectMemo>,
    func_hints: &std::collections::HashMap<String, Vec<String>>,
    input_bindings: crate::front::repr_binding::BindingKey,
    binding_graphs: Option<&std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
    cache_leaf: String,
    spec_instantiation: Option<(&[serde_json::Value], &[serde_json::Value])>,
) -> Result<FunctionGraph, LowerError> {
    lower_unstructured_body(
        llbc,
        fd,
        u,
        static_addrs,
        jitdriver_receiver_roots,
        struct_field_attrs,
        struct_fields,
        struct_layouts,
        dont_look_inside,
        specialize_memo,
        program_oopspec,
        tombstoned_leaves,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        inline_variant_fields,
        builder_mode,
        accum,
        root_stack,
        spec,
        spec_body,
        graph_name,
        value_type_by_id,
        string_return_classes,
        defining_crate_body_cache,
        cross_crate,
        gc_root_effects,
        func_hints,
        input_bindings,
        binding_graphs,
        cache_leaf,
        spec_instantiation,
    )
}

fn lower_unstructured_body(
    llbc: &Llbc,
    fd: &FunDecl,
    u: &Unstructured,
    static_addrs: crate::HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    struct_layouts: crate::codewriter::call::StructLayoutTable,
    dont_look_inside: &std::collections::HashSet<String>,
    specialize_memo: &std::collections::HashSet<String>,
    program_oopspec: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    inline_variant_fields: &[lltype::InlineVariantField],
    // When set, each strategy's `Lowering` is switched to builder form
    // ([`Lowering::enable_builder_mode`]) so a string accumulator
    // emits the `StringBuilder` markers instead of `ll_strconcat`.  The
    // caller sets this directly from [`graph_has_builder_accumulator`], so
    // qualifying functions have one canonical marker-emitting graph.
    builder_mode: bool,
    accum: &AccumulatorFacts,
    root_stack: &RootStackAnalyzer<'_>,
    spec: Option<&std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    spec_body: bool,
    graph_name: Option<String>,
    value_type_by_id: Option<&std::cell::RefCell<Vec<Option<ValueType>>>>,
    string_return_classes: Option<&lltype::StringReturnClasses>,
    defining_crate_body_cache: Option<&std::cell::RefCell<Vec<u8>>>,
    cross_crate: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
    gc_root_effects: Option<&gc_root_registration::EffectMemo>,
    func_hints: &std::collections::HashMap<String, Vec<String>>,
    input_bindings: crate::front::repr_binding::BindingKey,
    binding_graphs: Option<&std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>>,
    cache_leaf: String,
    spec_instantiation: Option<(&[serde_json::Value], &[serde_json::Value])>,
) -> Result<FunctionGraph, LowerError> {
    // A clause specialization's readable name (`RDict::new__spec_…`) is
    // known to the caller. The body is still the template `FunDecl`, so
    // `graph_name_of` would miss that suffix. The graph keeps the
    // readable name while the body lowers.
    let name = graph_name.unwrap_or_else(|| graph_name_for_bindings(llbc, fd, &input_bindings));
    // `dont_look_inside` is keyed by `fun_decl_hint_keys` on the
    // declaration. A Charon instance name does not spell that key.
    let self_dont_look_inside = fun_decl_is_dont_look_inside(llbc, fd, dont_look_inside);
    let keep_zst_self = fundecl_keeps_zst_self(
        llbc,
        fd,
        if spec_body { None } else { Some(&u.locals) },
        tombstoned_leaves,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        Some(struct_fields),
    );
    // The Result-of-PyError exception-link lowering's callee rule
    // applies when this body is a scoped callee (see
    // `front::result_exc`); the caller rule applies to the diamond
    // sites the body lowering captured.  Both run before
    // `simplify_lowered_graph` so the freed shell ops feed the same
    // dead-op sweep the Abort → RaiseImplicit fold uses.
    //
    // Local 0 is the return place. A clause-spec body is the FunDecl
    // with type arguments substituted, so that local is the instantiated
    // output. The template signature still names the generic Result.
    let output = if spec_body {
        u.locals
            .locals
            .first()
            .map(|local| &local.ty)
            .unwrap_or(&fd.signature.output)
    } else {
        &fd.signature.output
    };
    let carrier_result_callee = crate::front::result_exc::tyref_is_result_of_carrier(
        output,
        llbc,
        static_addrs.error_carrier,
    );
    let exception_sum =
        crate::front::result_exc::exception_sum_of_result(output, llbc, static_addrs.error_carrier);
    let result_exc_callee = carrier_result_callee || exception_sum.is_some();
    let result_exc_ok_is_unit =
        result_exc_callee && crate::front::result_exc::tyref_result_ok_is_unit(output, llbc);
    let finish = |lo: &mut Lowering<'_>| -> Result<(), LowerError> {
        lo.graph.func.cachedgraph_key = lo.input_bindings.clone();
        lo.emit_pending_vec_frees();
        // SSA_to_SSI: the array store consumes the operands captured
        // by IndexMut, even if their MIR locals were reassigned. A store
        // through a GC `&mut` uses those captured at the borrow or at
        // `TupleRepr.newtuple` the same way.
        if lo
            .index_elem_alias
            .values()
            .any(|alias| alias.captured_operands)
            || lo.captured_borrow_locals_used
        {
            crate::model::thread_undefined_op_operands(&mut lo.graph);
        }
        lo.graph.return_class_root = dont_look_inside_return_class_root(
            output,
            llbc,
            static_addrs.error_carrier,
            tombstoned_leaves,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            Some(struct_fields),
        );
        let return_payload = crate::front::result_exc::result_exc_projected_ok(
            output,
            llbc,
            static_addrs.error_carrier,
        );
        if let Some(ty) = gcarray_item_pointer_concretetype(
            return_payload.as_ref().unwrap_or(output),
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            Some(struct_fields),
        ) && let Some(var) = lo.graph.block(lo.graph.returnblock).inputargs.first()
        {
            var.set_concretetype(Some(ty));
        }
        lo.graph.return_can_be_none = dont_look_inside_return_can_be_none(
            output,
            llbc,
            static_addrs.error_carrier,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        );
        lo.graph.return_is_str =
            dont_look_inside_return_is_str(output, llbc, static_addrs.error_carrier);
        // Same stamp as the header: body identity is `Ptr(STR)`
        // (`rstr.py` `StringRepr.lowleveltype`) even when this graph is
        // later residual. `GraphStamp::apply` overwrites this from the
        // header. Keep `return_class_root` so residual conversion can
        // prove the native ABI is rust-heap `String`.
        if !lo.graph.return_is_str
            && fun_decl_string_return_is_ll_str_identity(
                llbc,
                fd,
                static_addrs.error_carrier,
                dont_look_inside,
                string_return_classes,
            )
        {
            lo.graph.return_is_str = true;
        }
        lo.graph.return_container_root = dont_look_inside_return_container_root(
            output,
            llbc,
            static_addrs.error_carrier,
            gc_struct_ids,
            Some(struct_fields),
        );
        let expand_inline_field = |owner: &str, field: &str| {
            lltype::expand_inline_field(
                llbc,
                tombstoned_leaves,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                inline_variant_fields,
                owner,
                field,
                Some(struct_fields),
            )
        };
        // The simplify that runs ahead of `lower_result_exc_returns_for_sum`
        // answers struct fields only: the callee rule rewrites the one
        // logical `__pos_0` payload store of a Result shell
        // (`exceptiontransform.py` `create_exception_handling`), so a
        // by-value variant payload is split into its leaves
        // (`heaptracker.py` `all_fielddescrs`) by the final simplify.
        let expand_inline_field_before_result_exc = |owner: &str, field: &str| {
            lltype::expand_inline_field(
                llbc,
                tombstoned_leaves,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                &[],
                owner,
                field,
                Some(struct_fields),
            )
        };
        // MIR framestate argument threading must finish before adding native
        // enum arms: its successor table names MIR blocks, not these new
        // flow blocks. No temporary tagged-pair root reaches annotation.
        for site in &lo.tagged_pair_aggregate_sites {
            if lo.graph.block(site.block).dead {
                continue;
            }
            crate::front::option_variant::validate_dynamic_option_exit(&lo.graph, site.block)
                .map_err(LowerError::Unsupported)?;
            let operations = &lo.graph.block(site.block).operations;
            if operations.len() != site.operation_index + 3
                || operations[site.operation_index].result.as_ref() != Some(&site.result)
            {
                return Err(LowerError::Unsupported(
                    "tagged-pair tail changed before variant construction".to_string(),
                ));
            }
            let variants = if site.payload_owner == format!("{}::Some", site.owner) {
                ["None", "Some"]
            } else if site.payload_owner == format!("{}::Ok", site.owner) {
                ["Ok", "Err"]
            } else {
                return Err(LowerError::Unsupported(format!(
                    "tagged-pair payload has no concrete success variant: {}",
                    site.payload_owner
                )));
            };
            lo.graph
                .block_mut(site.block)
                .operations
                .truncate(site.operation_index);
            crate::front::option_variant::emit_sum_variant_dynamic(
                &mut lo.graph,
                site.block,
                site.result.clone(),
                &site.owner,
                site.disc.clone(),
                variants,
                Some((
                    &site.payload_owner,
                    site.payload.clone(),
                    site.payload_ty.clone(),
                )),
                site.variant_ids,
            );
        }
        if let Some(site) = lo
            .result_map_err_sites
            .iter()
            .find(|site| !site.closure_env_is_trivially_dropless)
        {
            return Err(LowerError::Unsupported(format!(
                "{}: Result::map_err closure {} captures values, but the Ok-arm destructor glue is not lowered",
                lo.graph.name, site.call_once_owner
            )));
        }
        // Before simplify: a merged block would put other operations beside
        // the test.
        crate::front::rpyexc_check::rewire_rpyexc_checks(&mut lo.graph);
        // `residual.map_err(...)?` fuses onto the rbigint residual's typed
        // catch before simplify and `result_exc`: the carrier map_err rewrite
        // below would FieldRead `__discriminant` of the reminted payload.
        // Every other carrier map_err rewrite waits until after result_exc
        // hung LastException on the dest-is-carrier call.
        let fused_rbigint_map_err =
            if !lo.fallible_rbigint_sites.is_empty() && !lo.result_map_err_sites.is_empty() {
                crate::front::result_exc::fuse_fallible_rbigint_map_err_sites(
                    &mut lo.graph,
                    &mut lo.fallible_rbigint_sites,
                    &lo.result_map_err_sites,
                    lo.llbc,
                )
                .map_err(LowerError::Unsupported)?
            } else {
                Vec::new()
            };
        let rbigint_map_err_fused = fused_rbigint_map_err.len();

        // `map(it, f).collect()` denotes a loop. Rewrite it at the
        // construction site — where `f` is a concrete closure ADT or a
        // function item — into `Vec::new` + `next` + (`call_mut` or a
        // direct `Call(FunctionPath)`) + `push` BEFORE the extra
        // simplify and `result_exc`. A Result-of-carrier call in the same
        // body (`c_call_trace`) turns that extra simplify on; it collapses
        // empty blocks and `result_exc` then hangs `LastException` on the
        // collect block, so the collect-site gate fails and
        // `ops::range::Range::map` stays an unregistered FunctionPath
        // (phaseA never records the graph as a prepass subject). Fail-safe:
        // a site whose callable is neither a closure ADT nor a `FnDef`, or
        // whose inner iterator is not a list `iter` / `Vec` `into_iter` /
        // exclusive Range, is left as the residual `collect`. The
        // synthesized `next` is recorded after this extra-simplify gate so
        // a map-collect-only graph does not grow a simplify it did not
        // previously run; Result-of-carrier graphs still simplify because
        // their own sites already trip it.
        let map_collect_synthesized = if !lo.map_collect_sites.is_empty() {
            crate::front::iter_adapter::rewire_map_collect_sites(
                &mut lo.graph,
                &lo.map_collect_sites,
            )
        } else {
            Vec::new()
        };
        let iterator_any_synthesized = if !lo.iterator_any_sites.is_empty() {
            crate::front::iter_adapter::rewire_iterator_any_sites(
                &mut lo.graph,
                &lo.iterator_any_sites,
            )
        } else {
            Vec::new()
        };
        let iterator_find_synthesized = if !lo.iterator_find_sites.is_empty() {
            crate::front::iter_adapter::rewire_iterator_find_sites(
                &mut lo.graph,
                &lo.iterator_find_sites,
            )
        } else {
            Vec::new()
        };
        let iterator_position_synthesized = if !lo.iterator_position_sites.is_empty() {
            crate::front::iter_adapter::rewire_iterator_position_sites(
                &mut lo.graph,
                &lo.iterator_position_sites,
            )
        } else {
            Vec::new()
        };
        let residual_slice_iter_next =
            crate::front::iter_next::graph_has_residual_slice_iter_next(&lo.graph);
        // `Iterator::skip(it, n)` on a slice/list iterator
        // (`originates_from_iter_op` / `ll_listiter`) advances at the skip
        // site, then `same_as(it)` so the later `next`-diamond still
        // follows the constructor (`rlist.py` `ll_listnext`). A source
        // that is not that constructor stays the residual call. Runs
        // before extra simplify so skip+count / skip+collect continuation
        // on `done` joins like `Map::collect` (`simplify.py join_blocks` /
        // `reproduce_exit_args`).
        let skip_rewritten = crate::front::iter_adapter::rewrite_iterator_skip_calls(&mut lo.graph);
        if !lo.result_exc_call_results.is_empty()
            || !lo.fallible_rbigint_sites.is_empty()
            || !lo.rbigint_combinator_sites.is_empty()
            || !lo.option_ok_or_else_try_sites.is_empty()
            || !lo.carrier_combinator_sites.is_empty()
            || !lo.result_map_err_sites.is_empty()
            || result_exc_callee
            || !lo.next_call_results.is_empty()
            || residual_slice_iter_next
            || skip_rewritten > 0
            || !lo.checked_arith_call_results.is_empty()
            || !lo.vec_pop_call_results.is_empty()
            || !lo.result_try_sites.is_empty()
            || !lo.disc_combinator_sites.is_empty()
            || !lo.slice_index_rangefrom_sites.is_empty()
            || !lo.slice_index_range_sites.is_empty()
            || !lo.slice_index_rangeto_sites.is_empty()
        {
            // The exception-link transforms run on a simplified graph,
            // as exceptiontransform.py does (graphs reach it after
            // `simplify_graph`, simplify.py): the discriminant
            // switch's `default → Abort` else-unreachable arm must be
            // pruned by `remove_assertion_errors` before the diamond
            // matcher sees the switch, leaving the plain 0/1 pair.
            // Untouched graphs skip this and keep their single
            // end-of-lowering simplify, byte-identical.
            let rbigint_before = if lo.fallible_rbigint_sites.is_empty() {
                Vec::new()
            } else {
                crate::front::result_exc::snapshot_fallible_rbigint_producers(
                    &lo.graph,
                    &lo.fallible_rbigint_sites,
                )
                .map_err(LowerError::Unsupported)?
            };
            simplify_lowered_graph_expanding(
                &mut lo.graph,
                struct_field_attrs,
                false,
                &expand_inline_field_before_result_exc,
                func_hints,
            )?;
            crate::front::result_exc::drop_cleared_fallible_rbigint_sites(
                &lo.graph,
                &mut lo.fallible_rbigint_sites,
                &rbigint_before,
            );
        }
        lo.next_call_results.extend(map_collect_synthesized);
        lo.next_call_results.extend(iterator_any_synthesized);
        lo.next_call_results.extend(iterator_find_synthesized);
        lo.next_call_results.extend(iterator_position_synthesized);
        let mut tail_forwarded_returns = 0usize;
        if !lo.slice_index_rangefrom_sites.is_empty() {
            crate::front::slice_index::rewire_slice_index_rangefrom_sites(
                &mut lo.graph,
                &lo.slice_index_rangefrom_sites,
            );
        }
        if !lo.slice_index_range_sites.is_empty() {
            crate::front::slice_index::rewire_slice_index_range_sites(
                &mut lo.graph,
                &lo.slice_index_range_sites,
            );
        }
        if !lo.slice_index_rangeto_sites.is_empty() {
            crate::front::slice_index::rewire_slice_index_rangeto_sites(
                &mut lo.graph,
                &lo.slice_index_rangeto_sites,
            );
        }
        // `map`/`and_then` on a carrier Result is an if/else on the receiver
        // (`DiscCombinatorSite::carrier_recv`); build it before the carrier
        // becomes exception edges.
        let (carrier_disc_sites, disc_combinator_sites): (Vec<_>, Vec<_>) = lo
            .disc_combinator_sites
            .iter()
            .cloned()
            .partition(|site| site.carrier_recv);
        if !carrier_disc_sites.is_empty() {
            rewire_disc_combinator_sites_into(
                &mut lo.graph,
                &carrier_disc_sites,
                static_addrs.error_carrier,
                &mut lo.native_header_tag_sites,
            );
        }
        // `Option::ok_or_else(...)?` is recorded twice: the combined
        // try-site (`recognize_option_ok_or_else_try_site`) and
        // `DiscCombinator::OptionOkOrElse` (`from_method` on Method and
        // Regular FunctionPath `core::option::<Impl>::ok_or_else`). Fuse
        // the `?` first — that rewrite keys on the residual call as
        // producer (`rewire_one_option_ok_or_else_try_site`). A
        // tail-return / `and_then` consumer declines
        // (`forwards_to_returnblock`) and leaves the call for the
        // combinator below, which rebuilds `Ok(payload)` with `__pos_0`
        // so `classify_slot_value` does not mint unit `ConstNone`
        // (`annrpython.py` `follow_link`; `rnone.py` `NoneRepr`;
        // `exceptiontransform.py` `transform_completely`).
        let option_ok_or_else_try_rewritten = if lo.option_ok_or_else_try_sites.is_empty() {
            0
        } else {
            crate::front::result_exc::rewire_option_ok_or_else_try_sites(
                &mut lo.graph,
                &lo.option_ok_or_else_try_sites,
                result_exc_callee,
                &mut lo.fallible_rbigint_sites,
            )
        };
        // The combinator below reads a tag and a payload field, which the
        // two words of a leftover F1 Option do not have.
        if lo.option_ok_or_else_try_sites.iter().any(|site| {
            site.f1_payload
                && lo.graph.blocks.iter().any(|block| {
                    block
                        .operations
                        .iter()
                        .any(|op| op.result.as_ref() == Some(&site.result_var))
                })
        }) {
            return Err(LowerError::Unsupported(format!(
                "{}: `?` on ok_or_else of an address-pair slice is not fused",
                lo.graph.name
            )));
        }
        let (option_ok_or_else_sites, disc_combinator_sites): (Vec<_>, Vec<_>) =
            disc_combinator_sites
                .into_iter()
                .partition(|site| site.kind == DiscCombinator::OptionOkOrElse);
        let option_ok_or_else_disc = !option_ok_or_else_sites.is_empty();
        // Try-sites already consumed `ok_or_else()?`. Rebuild the remaining
        // tail-return `Ok`/`Err` shells with `__pos_0` before
        // `classify_slot_value` walks a merged continue
        // (`exceptiontransform.py` `transform_completely`). A sibling
        // Result tail-forward (`simplequeue_wait_and_pop`, `dir1`) joins
        // the same returnblock; classifying the residual combinator Call
        // there panics. Only `checked_*(..).ok_or_else` with a signed Int
        // Ok payload stays residual for `rewire_checked_arith_ok_or_else`
        // (`checked_arith.rs`); a closure `ok_or_else` that is merely
        // recorded for type ownership is not that shape.
        let (late_option_ok_or_else, early_option_ok_or_else): (Vec<_>, Vec<_>) =
            option_ok_or_else_sites.into_iter().partition(|site| {
                lo.checked_arith_ok_or_else_sites.iter().any(|checked| {
                    checked.result_var == site.result_var
                        && checked.ok_payload_ty == crate::model::ValueType::Int
                })
            });
        if !early_option_ok_or_else.is_empty() {
            rewire_disc_combinator_sites_into(
                &mut lo.graph,
                &early_option_ok_or_else,
                static_addrs.error_carrier,
                &mut lo.native_header_tag_sites,
            );
        }
        // The combinator fusions and the exception-link rewrite below remint
        // the call's result, so key the recasts first.
        let recasts = crate::front::result_exc::locate_payload_recasts(
            &lo.graph,
            &lo.lowlevel_payload_recasts,
        );
        // The carrier rewrites below give a rewired call a fresh result, so tie each
        // `map_err` site to its call first. Fused rbigint sites are gone; skip
        // them so the generic rewrite does not bind a leftover `map_err` in
        // the same body.
        let remaining_map_err: Vec<_> = lo
            .result_map_err_sites
            .iter()
            .filter(|site| {
                fused_rbigint_map_err
                    .iter()
                    .all(|fused| fused != &site.result_var)
            })
            .cloned()
            .collect();
        let bound_map_err_sites =
            crate::front::result_map_err::bind_result_map_err_sites(&lo.graph, remaining_map_err);
        // Carrier `unwrap_or` / `expect` / `unwrap` fuse onto the call's
        // `LastException` join (`try/except OperationError`, or the implicit
        // `AssertionError` panic for `core` `Result::expect`) before
        // [`catch_and_rewrap`] can rebuild a Result shell around the same call.
        // `Result<T, RBigIntError>::unwrap_or` uses the typed catch of the
        // recorded rbigint residual (`rpython/rlib/rbigint.py` `rbigint.toint`).
        let result_unwrap_or_rewritten = {
            let overflow = if lo.rbigint_combinator_sites.is_empty() {
                0
            } else {
                crate::front::result_exc::rewire_rbigint_combinator_sites(
                    &mut lo.graph,
                    &lo.rbigint_combinator_sites,
                    &mut lo.fallible_rbigint_sites,
                )
                .map_err(LowerError::Unsupported)?
            };
            let carrier = if lo.carrier_combinator_sites.is_empty() {
                0
            } else {
                crate::front::result_exc::rewire_carrier_combinator_sites(
                    &mut lo.graph,
                    &lo.carrier_combinator_sites,
                    &mut lo.fallible_rbigint_sites,
                )
            };
            overflow + carrier
        };
        // Before the call-site rule: an arm threaded here can hold a scoped
        // call whose own `?` that rule then matches.
        if result_exc_callee {
            rewire_literal_result_questions(&mut lo.graph, static_addrs.error_carrier);
        }
        if !lo.result_exc_call_results.is_empty() {
            let carrier = static_addrs.error_carrier;
            // `FromResidual::from_residual` of a foreign error becomes
            // `Err(From::from(e))` raised as the carrier only when this
            // graph *is* `Result<T, PyError>` (`result_exc_callee`).
            if result_exc_callee {
                let foreign_sites = crate::front::result_exc::foreign_from_residual_sites_in(
                    &lo.graph,
                    carrier,
                    exception_sum.as_ref(),
                );
                let mut conversions = Vec::with_capacity(foreign_sites.len());
                for site in &foreign_sites {
                    let conversion = if let Some(sum) = exception_sum.as_ref() {
                        from_impl_conversion_declared(
                            lo.llbc,
                            &sum.identity,
                            &sum.path,
                            &site.error_ty,
                        )
                    } else {
                        from_impl_conversion(lo.llbc, carrier.carrier_path, &site.error_ty)
                    };
                    conversions.push(conversion.map_err(|err| {
                        LowerError::Unsupported(format!("{}: {err}", lo.graph.name))
                    })?);
                }
                crate::front::result_exc::apply_foreign_from_residuals(
                    &mut lo.graph,
                    &foreign_sites,
                    &conversions,
                )
                .map_err(LowerError::Unsupported)?;
            }
            // Fusion removed the map_err call; its dest may still be in
            // `result_exc_call_results`. Skip it so the missing producer
            // is not a graph-wide decline.
            let remaining_exc: Vec<_> = lo
                .result_exc_call_results
                .iter()
                .filter(|call| {
                    fused_rbigint_map_err
                        .iter()
                        .all(|fused| fused != &call.result)
                })
                .cloned()
                .collect();
            if !remaining_exc.is_empty() {
                let outcome = crate::front::result_exc::rewire_result_exc_call_sites(
                    &mut lo.graph,
                    &remaining_exc,
                    result_exc_callee,
                    static_addrs.error_carrier,
                    &mut lo.fallible_rbigint_sites,
                )
                .map_err(LowerError::Unsupported)?;
                tail_forwarded_returns = outcome.tail_forwards;
                if result_exc_callee && outcome.rewrapped > 0 {
                    // A call arm that `catch_and_rewrap` caught now builds its own `Ok` and
                    // `Err` shells, so a `?` past the join of such arms has only literal ones.
                    rewire_literal_result_questions(&mut lo.graph, static_addrs.error_carrier);
                }
            }
        }
        crate::front::result_exc::apply_payload_recasts(&mut lo.graph, &recasts)
            .map_err(LowerError::Unsupported)?;
        if !lo.fallible_rbigint_sites.is_empty() {
            crate::front::result_exc::rewire_fallible_rbigint_call_sites(
                &mut lo.graph,
                &mut lo.fallible_rbigint_sites,
                lo.llbc,
            )
            .map_err(LowerError::Unsupported)?;
        }
        // After result_exc: the dest-is-carrier call block now has
        // LastException. Err calls the mapper and raises; a declined
        // site stays the extracted helper graph.
        let result_map_err_rewritten = crate::front::result_map_err::rewire_result_map_err_sites(
            &mut lo.graph,
            bound_map_err_sites,
        ) + rbigint_map_err_fused;

        if result_exc_callee {
            // `exceptiontransform.py` `ExceptionTransformer.create_exception_handling`:
            // `graph.exceptiontransformed = self.exc_data_ptr`.
            lo.graph.exceptiontransformed = true;
            crate::front::result_exc::lower_result_exc_returns_for_sum(
                &mut lo.graph,
                tail_forwarded_returns,
                static_addrs.error_carrier,
                exception_sum.as_ref(),
            )
            .map_err(LowerError::Unsupported)?;
            if result_exc_ok_is_unit {
                // Stamp `FUNC.RESULT = void`.  The exception-link lowering
                // already returns the unit `()` (the callee no longer
                // builds a `Result` shell), but `front::mir` types every
                // aggregate — including `()` — as `Ref`, so the CFG return
                // kind is still `r`.  The codewriter reconciles this by
                // collapsing the returnblock to a genuine void return
                // post-annotation (the `declared==v && cfg==r` gate),
                // mirroring `exceptiontransform.py` running after rtyping;
                // doing the structural collapse here, before the
                // whole-program annotation fixpoint, destabilises it.
                lo.graph.return_type = Some("()".to_string());
            }
        }
        if declared_result_is_unit(&fd.signature.output, llbc, static_addrs.error_carrier)
            && !integer_repr_hash_hash_inout(llbc, fd, &u.locals)
        {
            // A plain `fn(...) -> ()` is the same Void RESULT: the CFG
            // still returns the unit shell as Ref. Stamp FUNC.RESULT only;
            // do not rewrite the return value here. A unit-return
            // `&mut` IntegerRepr argument is in-out of that word
            // (`rint.py` `IntegerRepr`) and must not stamp void.
            lo.graph.return_type = Some("()".to_string());
        }
        // The `?`-diamond rewrite (`rewire_result_exc_call_sites`) detaches
        // the pre-rewrite branch / discriminant / break blocks: the call
        // block now exits straight to the continue arm and `exceptblock`,
        // so those blocks lose their only predecessor.  RPython graph
        // consumers only iterate blocks reachable from `startblock`
        // (`flowspace/model.py iterblocks`), so drop the now-unreachable
        // blocks here — before `prune_dead_phis`, which would otherwise
        // treat a no-predecessor block as an extra root
        // (`transform_dead_op_vars`'s start set), and before the
        // `codewriter` consumers that scan `graph.blocks` directly.
        // The `next`-diamond rewrite (`front::iter_next`) runs on the same
        // simplified graph: the Option discriminant switch's default→Abort
        // arm must be pruned first, identically to the `?` diamond.  It is
        // fail-safe — a non-for-loop `Option` match is left as the residual
        // call — so it runs over every recorded site and reports how many
        // it actually rewrote.  Only an actual rewrite detaches blocks (the
        // discriminant switch), so the unreachable-block sweep is gated on
        // that count, leaving a declined graph byte-identical.
        // Divert exclusive int-`Range` for-loops (`for _ in a..b`) to the
        // orthodox `range()` builtin + list-iter BEFORE the `next`-diamond
        // runs, so its `originates_from_iter_op` gate sees the
        // `["core","slice","iter"]` op and folds the loop.  Runs on the same
        // simplified graph; fail-safe — an unpaired / multi-consumer range
        // aggregate stays the ordinary ADT ctor (census Skip).
        // `map(it, f).collect()` already ran before the extra simplify /
        // `result_exc` above; `next_call_results` holds any synthesized
        // `next` from that rewrite.
        if !lo.range_iter_new_sites.is_empty() && !lo.next_call_results.is_empty() {
            // The range rewrite only locates the `next()` producer; the
            // element kind recorded beside it belongs to the diamond fold.
            let next_vars: Vec<Variable> = lo
                .next_call_results
                .iter()
                .map(|(var, _)| var.clone())
                .collect();
            crate::front::range_iter::rewire_range_iter_sites(
                &mut lo.graph,
                &lo.range_iter_new_sites,
                &next_vars,
            );
        }
        let next_rewritten = if lo.next_call_results.is_empty() && !residual_slice_iter_next {
            0
        } else {
            crate::front::iter_next::rewire_next_call_sites(
                &mut lo.graph,
                &lo.next_call_results,
                lo.code_point_payload.as_ref(),
            )
        };
        // The checked-arith rewrite (`front::checked_arith`) runs on the
        // same simplified graph as the `next`-diamond rewrite: the Option
        // discriminant switch's default→Abort arm must be pruned first,
        // identically.  Match and paired `ok_or_else` run first; any other
        // consumer gets the general `*_ovf` + Some/None join.  Only an
        // actual rewrite detaches the producer block, so the
        // unreachable-block sweep is gated on that count.
        let checked_arith_rewritten = if lo.checked_arith_call_results.is_empty() {
            crate::front::checked_arith::CheckedArithRewriteCount::default()
        } else {
            crate::front::checked_arith::rewire_checked_arith_call_sites(
                &mut lo.graph,
                &lo.checked_arith_call_results,
                &lo.checked_arith_ok_or_else_sites,
            )
        };
        // The unsigned and narrow-signed checked-arith rewrite
        // (`front::checked_arith_uint`) runs AFTER `checked_arith`: a signed
        // match-shape site the first pass already rewrote is now a `*_ovf`
        // BinOp producer (skipped by the "the producer must still be the
        // `Call`" gate), so the two passes never fight over a site.  It
        // replaces each residual in place with native overflow tests and a
        // Some/None diamond.  The existing reachability-sweep gate covers the
        // new arm edges.
        let checked_arith_uint_rewritten = if lo.checked_arith_uint_sites.is_empty() {
            0
        } else {
            crate::front::checked_arith_uint::rewire_checked_arith_uint_sites(
                &mut lo.graph,
                &lo.checked_arith_uint_sites,
            )
        };
        // The vec-pop rewrite (`front::vec_pop`) runs on the same
        // simplified graph as the checked-arith / `next`-diamond rewrites:
        // the Option discriminant switch's default→Abort arm must be
        // pruned first.  It is fail-safe — a non-diamond `Option` match is
        // left as the residual call — so it runs over every recorded site
        // and reports how many it actually rewrote.  Only an actual
        // rewrite detaches the discriminant switch's block, so the
        // unreachable-block sweep is gated on that count.
        let vec_pop_rewritten = if lo.vec_pop_call_results.is_empty() {
            0
        } else {
            crate::front::vec_pop::rewire_vec_pop_call_sites(
                &mut lo.graph,
                &lo.vec_pop_call_results,
            )
        };
        // `rewire_checked_arith_ok_or_else` rebuilds `Result::Ok(sum)` /
        // `Result::Err(closure())` shells on the two edges it fuses, and it
        // runs after the callee rule above.  A scoped callee whose return WAS
        // that `checked_*(..).ok_or_else(..)` pair therefore had nothing for
        // the callee rule to rewrite when it ran, and carries the fold's fresh
        // shells into its returnblock afterwards — while
        // `rewire_result_exc_call_sites` has already rewired this callee's
        // call sites to receive the unwrapped value.  Lower what the fold
        // produced, so the two halves of the one decision agree again.
        if result_exc_callee && checked_arith_rewritten.result_shells > 0 {
            // This is a new validation pass over the shells the checked-arith
            // rewrites just created.  Earlier tail-forwards and rewritten
            // returns cannot certify these new returns: if none of them has a
            // supported shape, the callee must decline instead of exposing a
            // mixture of unwrapped values and Result shells to its callers.
            crate::front::result_exc::lower_result_exc_returns_for_sum(
                &mut lo.graph,
                0,
                static_addrs.error_carrier,
                exception_sum.as_ref(),
            )
            .map_err(LowerError::Unsupported)?;
            crate::front::result_exc::fuse_kind_ctor_raise(&mut lo.graph);
        }
        // `Layout::from_size_align(size, align)` itself (`front::from_size_align`)
        // — Opaque core, no extracted body — becomes int arithmetic plus a
        // virtualized `Result<Layout, LayoutError>`, the producer-side twin of
        // `checked_arith_uint`.  Downstream `Result::ok` / `expect` consume
        // that Result through the existing combinator passes.  Independent of
        // the checked-arith passes (it consumes their `Option<usize>` result
        // as its `size` arg only after they have already produced it).
        let from_size_align_call_rewritten = if lo.from_size_align_call_sites.is_empty() {
            0
        } else {
            crate::front::from_size_align::rewire_from_size_align_call_sites(
                &mut lo.graph,
                &lo.from_size_align_call_sites,
            )
        };
        // The `Layout::from_size_align(..).ok()` rewrite
        // (`front::from_size_align`) collapses the `from_size_align` + `ok`
        // residual pair into a native `uint_lt` bound test + a virtualized
        // nested `Option<Layout>` aggregate.  Independent of the checked-arith
        // passes (it consumes their `Option<usize>` result as its `size` arg
        // only after they have already produced it). Its Some/None arms use
        // the same reachability-sweep gate as the other graph rewrites.
        let from_size_align_rewritten = if lo.from_size_align_sites.is_empty() {
            0
        } else {
            crate::front::from_size_align::rewire_from_size_align_sites(
                &mut lo.graph,
                &lo.from_size_align_sites,
            )
        };
        // The by-value `Layout::from_size_align(..).expect(..)` sibling
        // (`front::from_size_align`) collapses the `from_size_align` + `expect`
        // residual pair into the same native `uint_lt` bound test + a by-value
        // virtualized `Layout`, branching to an implicit raise on overflow.  It
        // splits the `from_size_align` block into a fits/overflow diamond, so it
        // needs the reachability sweep gate below.
        let from_size_align_expect_rewritten = if lo.from_size_align_expect_sites.is_empty() {
            0
        } else {
            crate::front::from_size_align::rewire_from_size_align_expect_sites(
                &mut lo.graph,
                &lo.from_size_align_expect_sites,
            )
        };
        if !lo.layout_accessor_sites.is_empty() {
            crate::front::from_size_align::rewire_layout_accessor_sites(
                &mut lo.graph,
                &lo.layout_accessor_sites,
            );
        }
        // Non-carrier `Result` `?` is the ControlFlow diamond with Ok/Err
        // polarity and an `Err` return.  Option `?` is a regular call of
        // the extracted `core::option::<Impl>::branch` body.  Exception-carrier
        // Results are already rewritten above.
        let result_try_stats = if lo.result_try_sites.is_empty() {
            ResultTryStats::default()
        } else {
            let return_owners = lo.resolve_result_return_owners(output)?;
            rewire_result_try_call_sites(&mut lo.graph, &lo.result_try_sites, return_owners)
        };
        // A `?` whose diamond did not match still has `Try::branch`.
        // Equal `Result` / `ControlFlow` layouts were already emitted as
        // `same_as`. Anything left is the match: read the discriminant
        // and build `Continue` / `Break`.
        lower_result_branch_to_control_flow(&mut lo.graph);
        // The `<[T]>::first(slice)` length-checked `Option<&T>` diamond rewrite
        // (`front::slice_first`) splits the residual `first` call block into a
        // guarded `Some`/`None` diamond (`if len(slice) > 0`). It runs on the
        // post-lowering graph (its block A is closed with a single goto by
        // `lower_call`) and is fail-safe: a structural mismatch leaves the
        // residual call (rtyper Skip). Gate the reachability sweep on an
        // actual rewrite.
        let slice_first_rewritten = if lo.slice_first_sites.is_empty() {
            0
        } else {
            crate::front::slice_first::rewire_slice_first_call_sites(
                &mut lo.graph,
                &lo.slice_first_sites,
            )
        };
        // The `<[T]>::get(slice, i)` bounds-checked `Option<&T>` diamond
        // rewrite (`front::slice_get`) splits the residual `get` call block
        // into a guarded `Some`/`None` diamond (`if i < len(slice)`), same
        // post-lowering shape and fail-safe contract as `slice_first`, of
        // which it is the general case; gate the reachability sweep on an
        // actual rewrite.
        let slice_get_rewritten = if lo.slice_get_sites.is_empty() {
            0
        } else {
            crate::front::slice_get::rewire_slice_get_call_sites(&mut lo.graph, &lo.slice_get_sites)
        };
        // The `<[u8]>::is_ascii(slice)` rewrite (`front::slice_ascii`)
        // replaces the residual with `first_non_ascii_char(s) < 0`
        // (`rutf8.check_ascii`).  The scan loop lives in the helper graph,
        // not the caller; gate the reachability sweep on an actual rewrite.
        let slice_is_ascii_rewritten = if lo.slice_is_ascii_sites.is_empty() {
            0
        } else {
            crate::front::slice_ascii::rewire_slice_is_ascii_call_sites(
                &mut lo.graph,
                &lo.slice_is_ascii_sites,
            )
        };
        // Header-view `slice::from_raw_parts{,_mut}` (`front::from_raw_parts`)
        // aliases the residual fat slice to the length-prefixed GC string
        // header.  In-place `same_as`; no new blocks.
        let _from_raw_parts_rewritten =
            crate::front::from_raw_parts::rewire_from_raw_parts_sites(&mut lo.graph);
        // Word-sized `saturating_mul` clamp (`front::saturating_mul`):
        // unsigned splits into `lo = a * b; hi = uint_mul_high; if ne(hi, 0)
        // { MAX } else { lo }`; signed is `mul_ovf` + OverflowError MIN/MAX
        // by operand sign xor. Same fail-safe as add.
        let _saturating_mul_rewritten = if lo.saturating_mul_sites.is_empty() {
            0
        } else {
            crate::front::saturating_mul::rewire_saturating_mul_call_sites(
                &mut lo.graph,
                &lo.saturating_mul_sites,
            )
        };
        // `core::intrinsics::saturating_{add,sub}` clamp
        // (`front::saturating_intrinsic`) splits the residual Call into
        // the unsigned floor / signed `*_ovf` diamond. Same post-lowering
        // contract as `saturating_mul`: an in-lowering
        // split would replace the Call's goto to the MIR `target` with
        // edges to fresh non-MIR arms, so `lower_framestate` would
        // `stub_dead_block` the continuation (`flowcontext.py`
        // `make_next_block` unions only the just-closed exits).
        let saturating_add_rewritten = if lo.saturating_add_sites.is_empty() {
            0
        } else {
            crate::front::saturating_intrinsic::rewire_saturating_add_call_sites(
                &mut lo.graph,
                &lo.saturating_add_sites,
            )
        };
        let saturating_sub_rewritten = if lo.saturating_sub_sites.is_empty() {
            0
        } else {
            crate::front::saturating_intrinsic::rewire_saturating_sub_call_sites(
                &mut lo.graph,
                &lo.saturating_sub_sites,
            )
        };
        // Option/Result unwrap and plain Result expect are regular calls of
        // the extracted core bodies
        // (`match self { Some(v)/Ok(v) => v, None/Err => <diverging Never call> }`).
        // The Never callee is `RaiseImplicit` (`TermKind::Abort`);
        // `remove_assertion_errors` then prunes that arm. Carrier
        // `Result<T, PyError>` unwrap/expect stay on `result_exc`.
        // Late combinators run after checked-arith so a general Some/None
        // join is a live Option receiver: kept-back `ok_or_else` and
        // `and_then` become ordinary discriminant diamonds
        // (`DiscCombinator::OptionOkOrElse` / `OptionAndThen`).
        if !disc_combinator_sites.is_empty() {
            rewire_disc_combinator_sites_into(
                &mut lo.graph,
                &disc_combinator_sites,
                static_addrs.error_carrier,
                &mut lo.native_header_tag_sites,
            );
        }
        if !late_option_ok_or_else.is_empty() {
            rewire_disc_combinator_sites_into(
                &mut lo.graph,
                &late_option_ok_or_else,
                static_addrs.error_carrier,
                &mut lo.native_header_tag_sites,
            );
        }
        // `OptionOkOrElse` rebuilds `Result::Ok` / `Result::Err` after the
        // callee rule above.  A scoped graph whose return was that
        // `ok_or_else` pair therefore had nothing for the callee rule to
        // rewrite when it ran.  Lower the fold's fresh shells, the same
        // follow-up `rewire_checked_arith_ok_or_else` uses.
        //
        // `tail_forwarded_returns` is non-zero because this is a follow-up:
        // the callee is already transformed.  Zero new shells means the
        // combinator's Result was consumed in-graph (`?` / `and_then`), not
        // that the callee has no returns.
        if result_exc_callee && option_ok_or_else_disc {
            crate::front::result_exc::lower_result_exc_returns_for_sum(
                &mut lo.graph,
                1,
                static_addrs.error_carrier,
                exception_sum.as_ref(),
            )
            .map_err(LowerError::Unsupported)?;
            crate::front::result_exc::fuse_kind_ctor_raise(&mut lo.graph);
        }
        // A scoped scalar callee can `return` an `Option<Result<T, PyError>>::Some`
        // payload it did not build. [`lower_result_exc_returns`] rewrites `Ok`/`Err`
        // ctors and tail-forwarded calls, so that aggregate stays `Ref` and
        // `graph_result_kind` reports `r` against the scalar `FUNC.RESULT`
        // (`dont_look_inside_return_token`). Checked-arith's second callee rule
        // can still rebuild shells, so this runs after both.
        // `exceptiontransform.py` `transform_completely` carries `T` on the
        // normal edge and raises on the error edge.
        let scalar_shell_owners = if carrier_result_callee {
            lo.resolve_result_owners(output)
        } else {
            None
        };
        if let Some((result_owner, ok_owner, err_owner, ok_ty, err_ty, _)) = scalar_shell_owners {
            crate::front::result_exc::unwrap_returned_scalar_result_shells(
                &mut lo.graph,
                &result_owner,
                &ok_owner,
                &err_owner,
                &ok_ty,
                &err_ty,
            )
            .map_err(LowerError::Unsupported)?;
        }
        crate::front::result_exc::check_return_len_is_stored(&lo.graph)
            .map_err(LowerError::Unsupported)?;
        if !lo.result_exc_call_results.is_empty()
            || !lo.fallible_rbigint_sites.is_empty()
            || result_exc_callee
            || option_ok_or_else_try_rewritten > 0
            || result_unwrap_or_rewritten > 0
            || result_map_err_rewritten > 0
            || next_rewritten > 0
            || checked_arith_rewritten.total > 0
            || vec_pop_rewritten > 0
            || checked_arith_uint_rewritten > 0
            || from_size_align_call_rewritten > 0
            || from_size_align_rewritten > 0
            || from_size_align_expect_rewritten > 0
            || result_try_stats.rewritten > 0
            || !lo.result_try_sites.is_empty()
            || slice_first_rewritten > 0
            || slice_get_rewritten > 0
            || slice_is_ascii_rewritten > 0
            || saturating_add_rewritten > 0
            || saturating_sub_rewritten > 0
            || !lo.disc_combinator_sites.is_empty()
        {
            crate::model::clear_unreachable_blocks(&mut lo.graph);
        }
        simplify_lowered_graph_expanding(
            &mut lo.graph,
            struct_field_attrs,
            true,
            &expand_inline_field,
            func_hints,
        )?;
        // `removeassert.py` melt of abort-bound `format!` / `assert_eq!`
        // message construction.  Runs before the live `format!` collapsers
        // so a placeholder panic does not expand into `str` + `ll_strconcat`
        // only to be discarded.  `format!("line {lineno}")` that feeds an
        // exception string is not abort-bound and stays for those collapsers.
        let abort_messages_melted = melt_abort_message_ops(&mut lo.graph);
        // `format!`-chain expansion (descriptor census): rewrite the recognized
        // `Argument::new_display`/`Arguments::new`/`alloc::fmt::format`
        // chain into native `str` + `ll_strconcat` ops so the graph-less
        // fmt externs stop blocking the rtyper.  All emitted ops are ones
        // the legacy walker and codewriter already handle, so it runs
        // unconditionally.
        let mut fmt_collapsed = collapse_fmt_chains(&mut lo.graph);
        // The bytearray repr's sole non-default format is `\\x{c:02x}`.
        // PyPy spells it as two nibble lookups in a constant hex table; lower
        // the proven-u8 Rust fmt shell to that same source-level shape.
        fmt_collapsed += collapse_lower_hex_byte_fmt_chains(&mut lo.graph);
        // Constant `format!("literal")` — a zero-placeholder format charon has
        // already folded to the fully-rendered constant string, so the format
        // op's argument is a bare `__str_const` with no pieces/args chain.
        // Replace the op with that constant string in place.
        fmt_collapsed += collapse_const_fmt(&mut lo.graph);
        // Multi-argument `format!("{a}…{b}", …)` chains build an N-field
        // argument tuple and N `Argument::new_display` ctors across several
        // blocks — a shape the single-argument collapser above does not
        // recognize.  This phase rewrites each `new_display` to `str` in
        // place and folds the rendered values with the literal pieces at
        // the `Arguments::new` block, so multi-arg Display chains lower to
        // native `str` + `ll_strconcat` like the single-arg case.
        fmt_collapsed += collapse_fmt_chains_multi(&mut lo.graph);
        // Fieldless-enum `Debug` (`{:?}`) `format!` chains the string
        // collapsers above decline: a `Debug` render of a fieldless enum has
        // no native rstr counterpart, but each variant's derived `Debug` is
        // the bare variant identifier — a compile-time constant — so the whole
        // rendered message is a per-variant constant.  Lower the chain to a
        // switch on the enum discriminant emitting the constant message per
        // arm (the `discriminant → name-table` shape the enum's `Debug` is),
        // retiring the graph-less `fmt::rt::Argument::new_debug` extern.
        fmt_collapsed += collapse_debug_enum_fmt_chains(&mut lo.graph, lo.llbc);
        // Re-threading a rendered value onto a forwarding link and deleting
        // the chain's intermediate ops can leave a block with no remaining
        // predecessor (the pre-collapse branch arm) whose `Link.args` still
        // reference a now-deleted chain var; under framestate threading such
        // an orphan also pins the deleted var into a merge phi.  Drop the
        // orphaned blocks and the dead phis so the adapter does not later
        // reject the graph on an undefined `Link.args` operand — the same
        // post-collapse cleanup the panic-message phase below performs.
        if fmt_collapsed > 0 {
            // `rewrite_debug_enum_fmt_site` installs a new exitswitch use.
            // Thread it onto the block local before prune drops an unused
            // family member (`ssa.py` `SSA_to_SSI` `record_used_var`).
            crate::model::thread_undefined_op_operands(&mut lo.graph);
            crate::model::clear_unreachable_blocks(&mut lo.graph);
            crate::model::prune_dead_phis(&mut lo.graph);
        }
        // `panic!` / `assert!` message-block chains end in an implicit
        // `AssertionError` raise but route through graph-less `fmt`
        // message externs the rtyper can't type; collapse them to the
        // bare raise so `remove_assertion_errors` prunes the branch as it
        // does for a direct implicit raise.  Gated on an actual collapse
        // so untouched graphs keep their single end-of-lowering simplify.
        if abort_messages_melted > 0 || collapse_panic_message_chains(&mut lo.graph) > 0 {
            crate::model::clear_unreachable_blocks(&mut lo.graph);
            simplify_lowered_graph_expanding(
                &mut lo.graph,
                struct_field_attrs,
                true,
                &expand_inline_field,
                func_hints,
            )?;
        }
        crate::front::dyn_fat::retarget_fat_dyn_method_bases(&mut lo.graph, llbc);
        // Field reads emitted while blocks were still being closed name a
        // base defined only in a predecessor. Thread once every edge exists.
        // Doing so earlier leaves a later edge short one link arg
        // (`simplify.py` `len(link.args) == len(link.target.inputargs)`).
        lo.finish_gc_header_views()?;
        crate::model::thread_undefined_op_operands(&mut lo.graph);
        lo.graph.thread_undefined_field_bases();
        // `flowcontext.py` `fixeggblocks`, once the body is a finished graph.
        lo.graph.fixeggblocks();
        lo.note_moving_f1_array_storage();
        reject_rust_heap_string_attr_call(lo)?;
        // `binding(graph.getreturnvar())` after the body (`recursivecall`).
        lo.finish_return_binding();
        // The graph is finished and is stored for the rest of the
        // translation; release what the lowering's pushes over-allocated.
        lo.graph.shrink_to_fit();
        Ok(())
    };
    let constructed = std::cell::Cell::new(false);
    let split;
    let new_lowering = |u| -> Result<Lowering<'_>, LowerError> {
        let mut lo = Lowering::new_with_program_oopspec(
            llbc,
            name.clone(),
            u,
            static_addrs,
            jitdriver_receiver_roots,
            fd.generics.as_ref(),
            trait_impl_id_for_fundecl(fd),
            dont_look_inside,
            specialize_memo,
            tombstoned_leaves,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            accum,
            root_stack,
            self_dont_look_inside,
            keep_zst_self,
            program_oopspec,
            value_type_by_id,
            Some(struct_fields),
            struct_layouts.clone(),
            input_bindings.clone(),
            binding_graphs,
        )?;
        constructed.set(true);
        lo.fn_id = fd.def_id;
        lo.cache_leaf = cache_leaf.clone();
        lo.inline_variant_fields = inline_variant_fields;
        lo.raw_alloc_flavor_structs = raw_alloc_flavor_structs.clone();
        if builder_mode {
            lo.enable_builder_mode();
        }
        if let Some(spec) = spec {
            lo.set_spec(spec);
            if spec_body {
                lo.set_spec_body();
            }
        }
        if let Some(cross) = cross_crate {
            lo.set_cross_crate(cross);
        }
        if let Some(cache) = gc_root_effects {
            lo.set_gc_root_effects(cache);
        }
        if let Some(classes) = string_return_classes {
            lo.set_string_return_classes(classes);
        }
        if let Some(cache) = defining_crate_body_cache {
            lo.set_defining_crate_body_cache(cache);
        }
        if let Some((types, consts)) = spec_instantiation {
            lo.set_spec_instantiation(types, consts);
        }
        Ok(lo)
    };
    // Framestate-threaded lowering (the GAP-B path that threads locals
    // as block inputargs / phis — the orthodox flowspace shape).
    // Default-on; `MAJIT_MIR_FRAMESTATE=0` rolls back to the monotonic
    // lowering.  Acyclic bodies thread via the two-pass RPO walk; cyclic
    // bodies additionally pre-seed each loop header's entry framestate
    // with the live-in phis `new` pre-bound, so the back-edge threads
    // into them in pass 2 instead of skipping the body to the monotonic
    // single-slot scheme.  On any framestate failure the body falls back
    // to the monotonic path — so the threaded path is never worse than
    // the monotonic one — unless `MAJIT_MIR_FRAMESTATE_STRICT` is set,
    // which propagates the error for debugging.
    if framestate_enabled() {
        let mut loop_headers = mir_cfg_loop_headers(llbc, u);
        split = split_entry_loop(u, &mut loop_headers);
        let body = split.as_ref().unwrap_or(u);
        // An acyclic body has no loop headers, in
        // which case `lower_framestate` reduces exactly to the two-pass
        // RPO walk.  Treat the threaded lowering and its shared
        // post-lowering stage (`finish`) as one attempt.  `finish` runs
        // uniformly, same as the linear / RPO paths below — it folds
        // constant exitswitches, drops `Abort` arms, runs
        // `simplify_lowered_graph` and installs the exception-link ABI
        // (raise-through vs Result return); gating it on result-exc
        // activity would let the framestate path keep dead arms the other
        // strategies prune.  A post-pass (e.g. the result-exc diamond
        // rewrite) can reject a body the threading itself accepted, and
        // the threading can fail on a CFG shape it does not yet model, so
        // fold both into one fallback: on any error fall through to the
        // monotonic path below, which is known to lower the body — the
        // threaded path is never worse than the monotonic one.
        let attempt = Lowering::lower_framestate_to_fixpoint(|| new_lowering(body), &loop_headers)
            .and_then(|mut lo| finish(&mut lo).map(|()| lo));
        match attempt {
            Ok(lo) => return Ok(lo.graph),
            Err(e) if !constructed.get() => return Err(e),
            Err(e) => {
                if std::env::var_os("MAJIT_MIR_FRAMESTATE_DEBUG").is_some() {
                    eprintln!("[FRAMESTATE fallback] {:?}: {e:?}", name);
                }
                if std::env::var_os("MAJIT_MIR_FRAMESTATE_STRICT").is_some() {
                    return Err(e);
                }
            }
        }
    }
    let mut lo = new_lowering(u)?;
    match lo.lower(BlockOrder::Linear) {
        Ok(()) => {
            finish(&mut lo)?;
            Ok(lo.graph)
        }
        // A forward-referenced definition — typically a `TermKind::Call`
        // dest at a higher MIR index than the block that reads it — reads
        // as an uninitialised local under MIR-index order.  Re-lower the
        // whole body in reverse-postorder, which visits the defining
        // block first.  This is scoped to exactly the bodies that fail
        // linearly (every other body keeps its linear-order bindings
        // untouched).  Loop-carried locals do not need RPO at all: they
        // ride the per-block live-in inputargs minted in `new` and
        // threaded by `edge_args` across the back-edge (phi / block
        // inputargs), which is order-independent.  RPO only resolves the
        // acyclic forward-reference case above.
        Err(LowerError::Unsupported(msg)) if is_known_lowering_gap(&msg) => {
            let mut lo = new_lowering(u)?;
            lo.lower(BlockOrder::ReversePostorder)?;
            finish(&mut lo)?;
            Ok(lo.graph)
        }
        Err(e) => Err(e),
    }
}

/// A by-value `String` exception attr is `Ptr(STR)`. A call that still
/// passes that word into a rust-heap `String` ABI after format collapse
/// is a miscompile: the callee would read `{cap, ptr, len}` off an rstr.
fn reject_rust_heap_string_attr_call(lo: &Lowering<'_>) -> Result<(), LowerError> {
    if lo.rust_heap_string_attr_call_results.is_empty() {
        return Ok(());
    }
    for block in &lo.graph.blocks {
        for op in &block.operations {
            let Some(result) = op.result.as_ref() else {
                continue;
            };
            if !lo.rust_heap_string_attr_call_results.contains(&result.id()) {
                continue;
            }
            if matches!(op.kind, OpKind::Call { .. } | OpKind::CallResidual { .. }) {
                return Err(LowerError::Unsupported(
                    "String attr read as rust-heap String".to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Order in which [`Lowering::lower`] walks the MIR basic blocks.
#[derive(Clone, Copy)]
pub(in crate::front::mir) enum BlockOrder {
    /// Plain MIR index order (`0..len`) — the default.
    Linear,
    /// Reverse-postorder of the CFG — the fallback used only for bodies
    /// whose linear lowering hits a forward-referenced (uninitialised)
    /// local.
    ReversePostorder,
}

/// Errors the driver fails with. The driver fails loud — `Unsupported`
/// surfaces a precise variant + the MIR shape that prompted it so
/// each widening can be a small targeted change.
#[derive(Debug)]
pub enum LowerError {
    FunctionNotFound(String),
    /// A MIR construct the current driver does not yet handle.
    Unsupported(String),
    /// A failure to project raw JSON into the typed ULLBC subset.
    Schema(String),
    /// A use of a type that is not compiled for the requested target.
    AbsentOnTarget(String),
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LowerError::FunctionNotFound(n) => write!(f, "function not found: {n}"),
            LowerError::Unsupported(s) => write!(f, "unsupported MIR: {s}"),
            LowerError::Schema(s) => write!(f, "schema decode: {s}"),
            LowerError::AbsentOnTarget(name) => write!(f, "absent on target: {name}"),
        }
    }
}

impl std::error::Error for LowerError {}

impl From<LayoutUseError> for LowerError {
    fn from(err: LayoutUseError) -> Self {
        match err {
            LayoutUseError::AbsentOnTarget { type_name, .. } => {
                LowerError::AbsentOnTarget(type_name)
            }
        }
    }
}

// Lowering state

pub use majit_jitcode::codewriter::jtransform::{
    LIST_FLOAT_ITEMS_ARRAY, LIST_INT_ITEMS_ARRAY, OBJECT_REF_GCARRAY_TYPE_ID,
};
/// PyPy `BytesListStrategy` / `AsciiListStrategy` expose `SomeString`
/// elements, while `rmodel.externalvsinternal(..., gcref=True)` stores those
/// GC pointers in `GcArray(GCREF)`.  The logical list identity must therefore
/// remain `[str]`; the rtyper's ordinary ListRepr recast supplies the
/// STRPTR↔GCREF conversion at each item boundary.
const STRING_GCREF_GCARRAY_TYPE_ID: &str = "[str]";

/// MIR block → the flow-graph block recorded for it.
///
/// `FlowContext.build_flow` records a block only when `pendingblocks`
/// reaches it. Edges [`successor_blocks`] does not emit — every
/// `on_unwind`, and a `SwitchInt` panic default whose arms are outside
/// the niche shape — never enqueue a block, so those MIR blocks have no
/// [`BlockId`] and no per-block row. A niche-shaped `SwitchInt` keeps
/// that default so [`Lowering::lower_niche_option_switch`] can emit it
/// as the missing 0/1 arm.
/// `Index` yields the graph block; [`MirBlockMap::row`] is the dense
/// index into the per-block tables.
#[derive(Clone)]
struct MirBlockMap {
    ids: Vec<Option<BlockId>>,
    row_of: Vec<u32>,
    nrows: usize,
}

impl MirBlockMap {
    fn from_lowered(graph: &mut FunctionGraph, lowered: &[bool]) -> Self {
        let n = lowered.len();
        let mut ids = vec![None; n];
        let mut row_of = vec![u32::MAX; n];
        let mut nrows = 0usize;
        if n > 0 {
            debug_assert!(lowered[0], "bb0 is the entry of every body");
            ids[0] = Some(graph.startblock);
            row_of[0] = 0;
            nrows = 1;
            for mir_bb in 1..n {
                if !lowered[mir_bb] {
                    continue;
                }
                ids[mir_bb] = Some(graph.create_block());
                row_of[mir_bb] = nrows as u32;
                nrows += 1;
            }
        }
        Self { ids, row_of, nrows }
    }

    fn nrows(&self) -> usize {
        self.nrows
    }

    fn is_lowered(&self, mir_bb: usize) -> bool {
        self.ids.get(mir_bb).is_some_and(Option::is_some)
    }

    fn row(&self, mir_bb: usize) -> usize {
        let row = self.row_of.get(mir_bb).copied().unwrap_or(u32::MAX);
        assert!(
            row != u32::MAX,
            "MIR bb{mir_bb} is outside the lowered closure"
        );
        row as usize
    }

    /// Move the emit cursor for this MIR block to `id`. The dense row and
    /// the entry stay fixed: `store_enum_variant` / `copy_enum_switch` split
    /// the block and only move where the rest of the block is emitted.
    fn set(&mut self, mir_bb: usize, id: BlockId) {
        let slot = self
            .ids
            .get_mut(mir_bb)
            .unwrap_or_else(|| panic!("MIR bb{mir_bb} is outside the lowered closure"));
        assert!(
            slot.is_some(),
            "MIR bb{mir_bb} is outside the lowered closure"
        );
        *slot = Some(id);
    }

    fn iter_lowered(&self) -> impl Iterator<Item = (usize, BlockId)> + '_ {
        self.ids
            .iter()
            .enumerate()
            .filter_map(|(mir, id)| id.map(|id| (mir, id)))
    }
}

impl std::ops::Index<usize> for MirBlockMap {
    type Output = BlockId;

    fn index(&self, mir_bb: usize) -> &BlockId {
        self.ids[mir_bb]
            .as_ref()
            .unwrap_or_else(|| panic!("MIR bb{mir_bb} is outside the lowered closure"))
    }
}

fn terminator_is_panic_abort(llbc: &Llbc, body: &Unstructured, bb: u64) -> bool {
    matches!(
        body.body()
            .get(bb as usize)
            .and_then(|block| block.term_ref(llbc).ok()),
        Some(
            TermKind::Abort(_)
                | TermKind::Panic { .. }
                | TermKind::UnwindResume
                | TermKind::UnwindTerminate
                | TermKind::UndefinedBehavior
        )
    )
}

/// MIR counterpart of rpython/translator/unsimplify.py insert_empty_startblock.
/// A back edge must enter the loop with its current locals (FlowContext.mergeblock),
/// without running the parameter bindings again. Split before Lowering::new
/// computes live-ins and allocates header phis. Moving only bb0 preserves
/// the other block indices and the DFS order of the original loop.
fn split_entry_loop(u: &Unstructured, headers: &mut Vec<bool>) -> Option<Unstructured> {
    if !headers.first().copied()? {
        return None;
    }
    let mut body = u.clone();
    let blocks = body.body_mut();
    let header = blocks.len() as u64;
    for block in blocks.iter_mut() {
        block.redirect_edges(0, header);
    }
    let mut entry = blocks[0].clone();
    entry.statements.clear();
    entry.set_terminator_kind(serde_json::json!({"Goto": {"target": header}}));
    let old_entry = std::mem::replace(&mut blocks[0], entry);
    blocks.push(old_entry);
    headers[0] = false;
    headers.push(true);
    Some(body)
}

/// Back-edge targets of the model-reachable CFG from bb0, over
/// [`successor_blocks`] with panic-abort defaults omitted.
pub(in crate::front::mir) fn mir_cfg_loop_headers(llbc: &Llbc, body: &Unstructured) -> Vec<bool> {
    let n = body.body().len();
    let mut headers = vec![false; n];
    if n == 0 {
        return headers;
    }
    // 0 = white, 1 = grey (on stack), 2 = black (done).
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    state[0] = 1;
    while let Some(&(node, idx)) = stack.last() {
        let succs = successor_blocks(llbc, body, node, false);
        if idx < succs.len() {
            stack.last_mut().unwrap().1 += 1;
            let nxt = succs[idx];
            match state[nxt] {
                0 => {
                    state[nxt] = 1;
                    stack.push((nxt, 0));
                }
                1 => headers[nxt] = true, // a grey successor is a back-edge target
                _ => {}
            }
        } else {
            state[node] = 2;
            stack.pop();
        }
    }
    headers
}

/// Successors [`Lowering::lower_terminator`] materialises, plus — when
/// `include_panic_default` — a `SwitchInt` default that targets a panic
/// abort. A niche-shaped `SwitchInt` ([`switch_int_niche_emits_default`])
/// keeps that default even when `include_panic_default` is false, because
/// [`Lowering::lower_niche_option_switch`] may emit it as the missing 0/1
/// arm. `on_unwind` is never a successor: a Rust panic propagates out of
/// the frame, the way an RPython operation with no handler raises to its
/// caller.
///
/// A normal successor may be a cleanup block:
/// `kept_block_normal_successor_is_cleanup` is why `strip_cleanup_blocks`
/// left those bodies unchanged.
fn push_forward_successors(term: &TermKind, n: usize, out: &mut Vec<usize>) {
    let push_unique = |target: u64, out: &mut Vec<usize>| {
        let target = target as usize;
        if target < n && !out.contains(&target) {
            out.push(target);
        }
    };
    match term {
        TermKind::Goto { target }
        | TermKind::Call { target, .. }
        | TermKind::Assert { target, .. }
        | TermKind::Drop { target, .. } => push_unique(*target, out),
        TermKind::Switch { targets, .. } => match targets {
            SwitchTargets::If(a, b) => {
                push_unique(*a, out);
                push_unique(*b, out);
            }
            SwitchTargets::SwitchInt(_, arms, default) => {
                for (_, bb) in arms {
                    push_unique(*bb, out);
                }
                push_unique(*default, out);
            }
        },
        TermKind::Return
        | TermKind::UnwindResume
        | TermKind::UnwindTerminate
        | TermKind::Abort(_)
        | TermKind::Panic { .. }
        | TermKind::UndefinedBehavior
        | TermKind::Unknown => {}
    }
}

pub(in crate::front) fn forward_reachable_mask_terms(
    llbc: &Llbc,
    blocks: &[majit_charon_reader::ullbc::BasicBlockTerminator],
) -> Vec<bool> {
    let n = blocks.len();
    let mut reached = vec![false; n];
    if n == 0 {
        return reached;
    }
    reached[0] = true;
    let mut stack = vec![0usize];
    let mut succs = Vec::new();
    while let Some(bb) = stack.pop() {
        let Ok(term) = blocks[bb].term_ref(llbc) else {
            continue;
        };
        succs.clear();
        push_forward_successors(term, n, &mut succs);
        for &succ in &succs {
            if !reached[succ] {
                reached[succ] = true;
                stack.push(succ);
            }
        }
    }
    reached
}

pub(in crate::front::mir) fn successor_blocks(
    llbc: &Llbc,
    body: &Unstructured,
    mir_bb: usize,
    include_panic_default: bool,
) -> Vec<usize> {
    let n = body.body().len();
    let Ok(term) = body.body()[mir_bb].term_ref(llbc) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if include_panic_default {
        push_forward_successors(term, n, &mut out);
        return out;
    }
    let raw: Vec<u64> = match term {
        TermKind::Goto { target } => vec![*target],
        TermKind::Call { target, .. }
        | TermKind::Assert { target, .. }
        | TermKind::Drop { target, .. } => vec![*target],
        TermKind::Switch { targets, .. } => match targets {
            SwitchTargets::If(a, b) => vec![*a, *b],
            SwitchTargets::SwitchInt(_, arms, default) => {
                let mut targets: Vec<u64> = arms.iter().map(|(_, bb)| *bb).collect();
                let panic = terminator_is_panic_abort(llbc, body, *default);
                if !panic || switch_int_niche_emits_default(llbc, arms) {
                    targets.push(*default);
                }
                targets
            }
        },
        TermKind::Return
        | TermKind::UnwindResume
        | TermKind::UnwindTerminate
        | TermKind::Abort(_)
        | TermKind::Panic { .. }
        | TermKind::UndefinedBehavior
        | TermKind::Unknown => Vec::new(),
    };
    for target in raw {
        let target = target as usize;
        if target >= n || out.contains(&target) {
            continue;
        }
        out.push(target);
    }
    out
}

/// True when the panic default of a `SwitchInt` is kept as a successor
/// because [`Lowering::lower_niche_option_switch`] may emit it as the
/// missing 0/1 arm of a niche `Option` `If`.
///
/// Shape-only over-approximation: a single `Ref` arm, or exactly one of
/// the 0/1 integer arms and nothing else. Niche routing is decided during
/// lowering (`niche_disc_vars`), and the mask is computed before that set
/// is filled. The generic `SwitchInt` path still filters the panic default
/// link, so an over-included panic block just becomes a lowered block with
/// no incoming link.
fn switch_int_niche_emits_default(llbc: &Llbc, arms: &[(JsonVal, u64)]) -> bool {
    if arms.len() == 1 && arms[0].0.get("Ref").is_some() {
        return true;
    }
    niche_option_switch_missing_01_arm(llbc, arms)
}

fn niche_option_switch_missing_01_arm(llbc: &Llbc, arms: &[(JsonVal, u64)]) -> bool {
    let mut has0 = false;
    let mut has1 = false;
    for (scalar, _) in arms {
        match scalar_to_const_value(scalar, llbc) {
            Some(ConstValue::Int(0) | ConstValue::UInt(0)) => has0 = true,
            Some(ConstValue::Int(1) | ConstValue::UInt(1)) => has1 = true,
            _ => return false,
        }
    }
    has0 != has1
}

fn reachable_mask(llbc: &Llbc, body: &Unstructured, include_panic_default: bool) -> Vec<bool> {
    let n = body.body().len();
    let mut reached = vec![false; n];
    if n == 0 {
        return reached;
    }
    reached[0] = true;
    let mut stack = vec![0usize];
    while let Some(bb) = stack.pop() {
        for succ in successor_blocks(llbc, body, bb, include_panic_default) {
            if !reached[succ] {
                reached[succ] = true;
                stack.push(succ);
            }
        }
    }
    reached
}

/// Blocks reachable from bb0 along every normal edge, including a
/// `SwitchInt` default the lowering does not emit. Whole-body scans use
/// this set: a panic-abort block can still assign a local, and an
/// `on_unwind` cleanup block cannot.
pub(crate) fn forward_reachable_mask(llbc: &Llbc, body: &Unstructured) -> Vec<bool> {
    body.cached_forward_reachable(|| reachable_mask(llbc, body, true))
        .to_vec()
}

/// Empty every block outside [`forward_reachable_mask`]: its statements are
/// dropped and its terminator becomes `UnwindResume`. Block indices stay as
/// they are, so every edge into such a block still resolves. The lowering
/// never emits these blocks; emptying them keeps the whole-body passes that
/// run before it from projecting their terminators.
pub(crate) fn clear_unreachable_blocks(llbc: &Llbc, body: &mut Unstructured) {
    let forward = forward_reachable_mask(llbc, body);
    for (block, reached) in body.body_mut().iter_mut().zip(forward) {
        if !reached {
            block.statements = Vec::new();
            block.set_terminator_kind(serde_json::Value::String("UnwindResume".into()));
        }
    }
}

/// Blocks reachable from bb0 along the edges the lowering emits.
fn lowered_reachable_mask(llbc: &Llbc, body: &Unstructured) -> Vec<bool> {
    body.cached_lowered_reachable(|| reachable_mask(llbc, body, false))
        .to_vec()
}

/// Resolve a `Variable` used as a call argument back to the operation
/// that produced it, following block-input `Link`s across blocks.
///
/// The `fmt`-chain recognizer (#277) fires at `alloc::fmt::format(v)`
/// where `v` is the `Arguments` value — but `v` reaches that block as an
/// `inputarg` threaded from the predecessor's `Arguments::new` result via
/// the outgoing `Link`, not as a direct op result in the current block.
/// Existing `try_lower_*` folds only read a call's direct args; the fmt
/// recognizer needs this cross-block back-trace.
///
/// Returns `(block, op_index)` of the producing `SpaceOperation`, or
/// `None` when `var` traces to a `Const`, a function input (no producing
/// op), a phi merge (a block with more than one incoming `Link`, so no
/// single producer), or a producer not yet emitted into `graph`.
pub(crate) fn resolve_to_producer_op(
    graph: &FunctionGraph,
    var: &crate::flowspace::model::Variable,
) -> Option<(BlockId, usize)> {
    let mut current = var.clone();
    let mut visited: Vec<u64> = Vec::new();
    loop {
        let current_id = current.id();
        if visited.contains(&current_id) {
            return None; // cycle guard
        }
        visited.push(current_id);

        // Single reverse pass: recently emitted ops live near the tail, and an
        // op producer always takes precedence over a block inputarg match.
        let mut inputarg_owner: Option<(BlockId, usize)> = None;
        for block in graph.blocks.iter().rev() {
            if let Some((idx, _)) = block
                .operations
                .iter()
                .enumerate()
                .rev()
                .find(|(_, op)| op.result.as_ref().is_some_and(|r| r.id() == current_id))
            {
                return Some((block.id, idx));
            }
            if inputarg_owner.is_none()
                && let Some(pos) = block.inputargs.iter().position(|a| a.id() == current_id)
            {
                inputarg_owner = Some((block.id, pos));
            }
        }

        // (2) Otherwise it is a block inputarg — follow the single
        // incoming Link's matching positional arg back one block.
        let (owner, pos) = inputarg_owner?;
        let mut incoming = graph
            .blocks
            .iter()
            .flat_map(|b| b.exits.iter())
            .filter(|link| link.target == owner);
        let first = incoming.next()?;
        if incoming.next().is_some() {
            return None; // phi merge: no single producer
        }
        match first.args.get(pos)? {
            crate::model::LinkArg::Value(v) => current = v.clone(),
            crate::model::LinkArg::Const(_) => return None,
        }
    }
}

/// Whether `op` is this graph's `ll_vec_newemptylist` / `ll_vec_newlist_hint`
/// / `ll_vec_alloc_and_set` — the helpers that produce the
/// `raw_malloc_varsize_char` header `ll_vec_free` releases.
fn op_is_in_graph_vec_alloc(op: &SpaceOperation) -> bool {
    op_vec_alloc_kind(op).is_some()
}

fn op_vec_alloc_kind(op: &SpaceOperation) -> Option<majit_ir::rvec::VecItemKind> {
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        ..
    } = &op.kind
    else {
        return None;
    };
    match majit_ir::rvec::vec_helper_for_path(&segments.join("::")) {
        Some((
            majit_ir::rvec::VecOp::NewEmpty
            | majit_ir::rvec::VecOp::NewHint
            | majit_ir::rvec::VecOp::AllocAndSet
            | majit_ir::rvec::VecOp::NewFixed,
            kind,
        )) => Some(kind),
        _ => None,
    }
}

/// Whether `header` is a `Vec` this graph allocated through
/// `ll_vec_newemptylist` / `ll_vec_newlist_hint` / `ll_vec_alloc_and_set`.
///
/// `rewrite_op_free` (`jtransform.py`) emits `raw_free` wherever the graph
/// frees; the pointer is threaded through Links like any other variable,
/// so a phi merge is not a different owner. Every incoming SSA path must
/// reach one of those producers. A call result or function input is not
/// this graph's allocation.
pub(crate) fn rust_vec_header_allocated_in_graph(graph: &FunctionGraph, header: &Variable) -> bool {
    rust_vec_header_allocated_in_graph_rec(graph, header, &mut Vec::new(), &mut Vec::new())
        == Some(true)
}

/// `Some(true)` allocated here, `Some(false)` not, `None` a cycle in the
/// current walk (a loop-carried phi). Other incoming arms decide a cycle.
fn rust_vec_header_allocated_in_graph_rec(
    graph: &FunctionGraph,
    header: &Variable,
    visiting: &mut Vec<u64>,
    cache: &mut Vec<(u64, bool)>,
) -> Option<bool> {
    let id = header.id();
    if let Some((_, ok)) = cache.iter().find(|(k, _)| *k == id) {
        return Some(*ok);
    }
    if visiting.contains(&id) {
        return None;
    }
    visiting.push(id);

    let computed = 'compute: {
        for block in &graph.blocks {
            for op in &block.operations {
                if op.result.as_ref().is_some_and(|r| r.id() == id) {
                    break 'compute Some(op_is_in_graph_vec_alloc(op));
                }
            }
        }
        let Some((owner, pos)) = graph.blocks.iter().find_map(|block| {
            block
                .inputargs
                .iter()
                .position(|a| a.id() == id)
                .map(|pos| (block.id, pos))
        }) else {
            break 'compute Some(false);
        };
        let incoming: Vec<&Link> = graph
            .blocks
            .iter()
            .flat_map(|b| b.exits.iter())
            .filter(|link| link.target == owner)
            .collect();
        if incoming.is_empty() {
            break 'compute Some(false);
        }
        let mut saw_alloc = false;
        let mut saw_other = false;
        for link in incoming {
            match link.args.get(pos) {
                Some(LinkArg::Value(v)) => {
                    match rust_vec_header_allocated_in_graph_rec(graph, v, visiting, cache) {
                        Some(true) => saw_alloc = true,
                        Some(false) => saw_other = true,
                        None => {}
                    }
                }
                _ => saw_other = true,
            }
        }
        if saw_other {
            Some(false)
        } else if saw_alloc {
            Some(true)
        } else {
            // Every incoming arm is a cycle (`None`). Caching `Some(false)`
            // here makes the header that also carries `ll_vec_alloc_and_set`
            // look unowned, so the drop never emits `free`. A loop-carried
            // copy is that same raw pointer (`Block.inputargs`):
            // `rtype_free_non_gc_object` emits `free` for the malloc, and
            // `rewrite_op_free` turns flavor `raw` into `raw_free`. The
            // cycle stays `None` (and is not cached) so the alloc arm decides.
            None
        }
    };

    visiting.pop();
    if let Some(ok) = computed {
        cache.push((id, ok));
    }
    computed
}

/// Emit `ll_vec_free_*` of `header` when this graph allocated it.
///
/// Returns whether a free was emitted. A call-result or function-input
/// header records `header-not-allocated-in-graph` and is left alone.
pub(crate) fn emit_rust_vec_drop_if_allocated(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    header: &Variable,
    kind: majit_ir::rvec::VecItemKind,
) -> bool {
    if !rust_vec_header_allocated_in_graph(graph, header) {
        crate::decline::record_named(
            crate::decline::gate::RUST_VEC_DROP,
            "header-not-allocated-in-graph",
            &graph.name,
        );
        return false;
    }
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::Call {
            target: CallTarget::function_path(rust_vec_helper_segments(
                majit_ir::rvec::VecOp::Free,
                kind,
            )),
            args: crate::model::call_args(vec![header.clone()]),
            result_ty: ValueType::Void,
        },
    });
    true
}

/// Whether `dom` dominates `target`: every path from the graph entry to
/// `target` passes through `dom`.  Computed as "with `dom` removed, is
/// `target` unreachable from `startblock`" (the standard reachability
/// formulation; a block dominates itself).  Used to prove a value defined
/// in `dom` is available at every op in `target`.
fn block_dominates(graph: &FunctionGraph, dom: BlockId, target: BlockId) -> bool {
    if dom == target {
        return true;
    }
    let mut seen: Vec<BlockId> = vec![graph.startblock];
    let mut stack = vec![graph.startblock];
    while let Some(b) = stack.pop() {
        if b == dom {
            continue; // cut: do not traverse through the candidate dominator
        }
        if b == target {
            return false; // reached target without passing through dom
        }
        if let Some(block) = graph.blocks.iter().find(|x| x.id == b) {
            for l in &block.exits {
                if !seen.contains(&l.target) {
                    seen.push(l.target);
                    stack.push(l.target);
                }
            }
        }
    }
    // If cutting `dom` makes `target` unreachable, `dom` dominates `target`.
    // Guard against an unreachable `target` (vacuously "dominated"): only
    // treat as dominated when `target` is genuinely reachable in the full
    // graph.
    block_reachable(graph, target)
}

/// Whether `target` is reachable from `startblock` following exits.
fn block_reachable(graph: &FunctionGraph, target: BlockId) -> bool {
    let mut seen: Vec<BlockId> = vec![graph.startblock];
    let mut stack = vec![graph.startblock];
    while let Some(b) = stack.pop() {
        if b == target {
            return true;
        }
        if let Some(block) = graph.blocks.iter().find(|x| x.id == b) {
            for l in &block.exits {
                if !seen.contains(&l.target) {
                    seen.push(l.target);
                    stack.push(l.target);
                }
            }
        }
    }
    false
}

#[cfg(test)]
#[path = "mir/exception_sum.rs"]
mod exception_sum;

#[cfg(test)]
pub(crate) mod tests;
