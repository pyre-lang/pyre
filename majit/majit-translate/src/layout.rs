//! Layout provider — RPython `symbolic.get_field_token` / `symbolic.get_size`.
//!
//! RPython uses `llmemory.offsetof()` and `llmemory.sizeof()` (backed by C-level
//! layout via ll2ctypes) to compute exact field offsets and struct sizes. The JIT
//! codewriter calls `cpu.fielddescrof(STRUCT, fieldname)` which delegates to
//! `symbolic.get_field_token(STRUCT, fieldname, translate_support_code)`.
//!
//! In majit, the `LayoutProvider` trait serves the same purpose: it supplies
//! real struct layouts from the host runtime. The default `HeuristicLayoutProvider`
//! approximates `#[repr(C)]` layout from parsed type strings; production runtimes
//! (e.g. pyre) should override with layouts from `std::mem::offset_of!()` /
//! `std::mem::size_of::<T>()`.

use std::collections::{HashMap, HashSet};

use crate::call::StructLayout;
use crate::model::ImmutableRank;

/// Byte width of a pointer on the target these layouts describe — RPython's
/// `WORD`.
///
/// The layouts computed here are baked into build-time artefacts (the descr
/// pool `pyre-jit-trace/build.rs` serialises) that the *target* binary reads
/// back, so they must describe the target's structs, not the build host's.
/// Cargo exports the target's pointer width to build scripts as
/// `CARGO_CFG_TARGET_POINTER_WIDTH`; the layout model also runs in-process
/// (where the host *is* the target), and there the host width applies.
///
/// Read once: neither the environment nor the target changes within a run.
pub fn target_word_size() -> usize {
    static WORD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WORD.get_or_init(|| {
        std::env::var("CARGO_CFG_TARGET_POINTER_WIDTH")
            .ok()
            .and_then(|bits| bits.parse::<usize>().ok())
            .map(|bits| bits / 8)
            .unwrap_or(std::mem::size_of::<usize>())
    })
}

/// First word of a host-niche `Option<Cow<str>>` None, as an int-bank
/// constant of `word` bytes.
///
/// rustc reserves `usize::MAX - 1` in the guest pointer word
/// (`GcRef::NO_CONCRETE` when the host is that width). `fielddescrof`
/// stamps `HostNicheWord` as `field_size = word` with
/// `field_flag = Unsigned` and `is_field_signed = false`
/// (`SimpleFieldDescr::is_field_signed` is `flag == Signed`), so a
/// 4-byte load zero-extends `0xFFFF_FFFE` to i64 `4294967294`. A
/// 64-bit translator's `GcRef::NO_CONCRETE.0 as i64` is always `-2`
/// and never matches. Same unsigned-mask as the host-tag
/// `tag_word_const` path. The niche lives in the pointer word, not
/// [`target_signed_size`] (wasm32 Signed is 8 while this word is 4).
pub fn host_niche_none_word(word: usize) -> i64 {
    let bits = word.saturating_mul(8).min(64);
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    mask.wrapping_sub(1) as i64
}

/// [`host_niche_none_word`] for [`target_word_size`].
pub fn target_host_niche_none_word() -> i64 {
    host_niche_none_word(target_word_size())
}

/// Byte width of `lltype.Signed` for `target_arch` (`rffi.sizeof(lltype.Signed)`
/// / `rarithmetic.LONG_BIT // 8`).
///
/// Pointers stay [`target_word_size`]. wasm32 has native i64 ops and pyre's
/// Python int is `i64`, so Signed is 8 while the pointer is 4. wasm64 is also
/// 8. A native 32-bit target (i686) keeps Signed equal to `word`. Precedent:
/// `is_emulated_long` / `_get_long_bit` widen Signed past C `long` on Win64
/// (the inverse split).
pub fn signed_size_for(target_arch: &str, word: usize) -> usize {
    if matches!(target_arch, "wasm32" | "wasm64") {
        8
    } else {
        word
    }
}

/// Cached [`signed_size_for`] for the layout target. Arch is
/// `CARGO_CFG_TARGET_ARCH`, falling back to the host `std::env::consts::ARCH`
/// (same channel as [`target_arch`]).
pub fn target_signed_size() -> usize {
    static SIGNED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIGNED.get_or_init(|| signed_size_for(target_arch(), target_word_size()))
}

fn host_target_env() -> &'static str {
    if cfg!(target_env = "msvc") {
        "msvc"
    } else if cfg!(target_env = "gnu") {
        "gnu"
    } else if cfg!(target_env = "musl") {
        "musl"
    } else if cfg!(target_env = "sgx") {
        "sgx"
    } else if cfg!(target_env = "uclibc") {
        "uclibc"
    } else if cfg!(target_env = "newlib") {
        "newlib"
    } else {
        ""
    }
}

/// OS field of a rustc target triple (`arch-vendor-os[-env]`).
///
/// Apple triples yield `darwin` rather than cargo's `macos`
/// (`aarch64-apple-darwin` → `"darwin"`).
/// `rfficache::sizeof_oracle_for` only uses it to recognise
/// the `"unknown"` OS of a target with no C toolchain
/// (`wasm32-unknown-unknown` → `"unknown"`).
pub fn target_os_of(triple: &str) -> &str {
    let mut parts = triple.split('-');
    let _arch = parts.next();
    match (parts.next(), parts.next()) {
        (Some(_), Some(os)) => os,
        (Some(os), None) => os,
        _ => "",
    }
}

/// OS the layout model describes — cargo's `CARGO_CFG_TARGET_OS`.
/// Host `std::env::consts::OS` when unset. Same channel as
/// [`target_word_size`].
pub fn target_os() -> &'static str {
    static OS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    OS.get_or_init(|| {
        std::env::var("CARGO_CFG_TARGET_OS")
            .ok()
            .filter(|os| !os.is_empty())
            .unwrap_or_else(|| std::env::consts::OS.to_string())
    })
    .as_str()
}

/// Arch the layout model describes — cargo's `CARGO_CFG_TARGET_ARCH`.
/// Host `std::env::consts::ARCH` when unset. Same channel as
/// [`target_word_size`].
pub fn target_arch() -> &'static str {
    static ARCH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ARCH.get_or_init(|| {
        std::env::var("CARGO_CFG_TARGET_ARCH")
            .ok()
            .filter(|arch| !arch.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_string())
    })
    .as_str()
}

/// Env the layout model describes — cargo's `CARGO_CFG_TARGET_ENV`
/// (empty on macOS / wasm32). Host `cfg!(target_env)` when unset.
/// Same channel as [`target_word_size`].
pub fn target_env() -> &'static str {
    static ENV: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_else(|_| host_target_env().to_string())
    })
    .as_str()
}

/// Whether `target` is a real cross target — non-empty and distinct from the
/// build `host` — so its layout sidecars apply. Native builds share the host's
/// struct layouts and need no sidecar.
pub fn is_cross_target(target: &str, host: &str) -> bool {
    !target.is_empty() && target != host
}

/// Filename of the cross-target layout sidecar for `crate_stem` (an `.ullbc`
/// stem such as `pyre-object`) and `target`, e.g.
/// `pyre-object.wasm32-unknown-unknown.layouts.ullbc`.
///
/// The single home for this naming convention: `pyre-jit-trace/build.rs`
/// (preflight, rerun tracking, the codegen cache key) and
/// [`crate::auto_discover_workspace_llbc_paths`] both derive sidecar names
/// through here, so the convention cannot drift between them.
pub fn layout_sidecar_filename(crate_stem: &str, target: &str) -> String {
    format!("{crate_stem}.{target}.layouts.ullbc")
}

/// Crate stems whose `.layouts.ullbc` sidecars the prepass consumes on a
/// cross target. `include_optional_product` is the same signal
/// `codegen_cache_key` folds (`CARGO_FEATURE_PYRE_MODULE`).
///
/// `pyre-jit` is always present: the prepass lowers pyre-jit bodies for the
/// target (`GraphBodyProvider::declare_crate` from
/// `register_configured_jitdrivers`), and those bodies read pyre-jit's own
/// type layouts (`pyre_jit::eval::LoopResult`'s enum host tag).
pub fn layout_sidecar_crate_stems(include_optional_product: bool) -> &'static [&'static str] {
    if include_optional_product {
        &[
            "majit-rlib",
            "pyre-object",
            "pyre-interpreter",
            "pyre-module",
            "pyre-jit",
        ]
    } else {
        &["majit-rlib", "pyre-object", "pyre-interpreter", "pyre-jit"]
    }
}

/// Layout-sidecar artefact names a prepass with this `target` / `host` /
/// `pyre-module` feature consumes. Empty when `target` is not a cross
/// target.
pub fn layout_sidecar_names(
    target: &str,
    host: &str,
    include_optional_product: bool,
) -> Vec<String> {
    if !is_cross_target(target, host) {
        return Vec::new();
    }
    layout_sidecar_crate_stems(include_optional_product)
        .iter()
        .map(|crate_name| layout_sidecar_filename(crate_name, target))
        .collect()
}

/// RPython: `symbolic.get_field_token` + `symbolic.get_size` provider.
///
/// Supplies struct layouts for the codewriter pipeline. Each struct is
/// identified by name (RPython uses LLTYPE identity).
pub trait LayoutProvider {
    /// Return the layout for a struct, or None to fall back to heuristic.
    fn get_struct_layout(&self, struct_name: &str) -> Option<StructLayout>;

    /// Return the layout corrected with exact rtyper-resolved per-field byte
    /// offsets and total size — the offsets `symbolic.get_field_token` reads
    /// from the C compiler in RPython (`symbolic.py:7`), which the heuristic
    /// only approximates.  No default: a provider must decide explicitly how
    /// it honours the exact layout (the heuristic applies the offsets over
    /// its `#[repr(C)]` approximation; an `offset_of!()`-backed provider
    /// returns its already-exact layout).  There is no "optionally ignore
    /// the symbolic layout" path — that would silently emit approximate
    /// offsets where the exact ones were known.
    fn get_struct_layout_exact(
        &self,
        struct_name: &str,
        exact_offsets: &crate::front::semantic::ExactFieldMap,
        exact_size: Option<u64>,
    ) -> Option<StructLayout>;
}

/// Default provider using type-string heuristic.
///
/// Approximates `#[repr(C)]` layout by parsing field type strings and
/// applying alignment rules. Equivalent to the pre-LayoutProvider code path.
///
/// Production runtimes should provide a concrete `LayoutProvider` with
/// real offsets from `std::mem::offset_of!()` instead.
pub struct HeuristicLayoutProvider {
    known_struct_names: HashSet<String>,
    known_struct_sizes: HashMap<String, usize>,
    known_struct_aligns: HashMap<String, usize>,
    fields_by_struct: HashMap<String, Vec<(String, String)>>,
    /// Same keys as `fields_by_struct`, for `lookup_fields` /
    /// `is_enum_base` (`tag_carrying_enum_base_of_variant`).
    struct_fields: crate::front::semantic::StructFieldRegistry,
    /// RPython: per-class `_immutable_fields_` declarations paired with
    /// `ImmutableRank` (see `rpython/rtyper/rclass.py _parse_field_list`).  Empty
    /// when the source did not declare any immutable fields for that
    /// struct.
    immutable_fields_by_struct: HashMap<String, HashMap<String, ImmutableRank>>,
    /// Harvested `_alloc_flavor_ = raw` structs. `get_type_flag` banks a
    /// pointer to one as an unsigned int word (`descr.py get_type_flag`).
    raw_alloc_flavor_structs: HashSet<String>,
}

impl HeuristicLayoutProvider {
    /// Build the heuristic provider from struct field definitions.
    ///
    /// Runs fixed-point iteration to resolve nested struct sizes, matching
    /// the convergence loop that `symbolic.get_size()` doesn't need (because
    /// RPython queries the C compiler directly).
    ///
    /// `immutable_fields_by_struct`: parsed `#[jit_immutable_fields(...)]`
    /// per struct (RPython `_immutable_fields_`). Used to set
    /// `StructFieldLayout.is_immutable` and `StructFieldLayout.rank`.
    pub fn from_struct_fields(
        fields_by_struct: &HashMap<String, Vec<(String, String)>>,
        known_struct_names: &HashSet<String>,
        immutable_fields_by_struct: &HashMap<String, Vec<(String, ImmutableRank)>>,
        raw_alloc_flavor_structs: &HashSet<String>,
    ) -> Self {
        let mut struct_fields = crate::front::semantic::StructFieldRegistry::default();
        struct_fields.fields = fields_by_struct.clone().into();
        let mut immutable: HashMap<String, HashMap<String, ImmutableRank>> =
            immutable_fields_by_struct
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().map(|(n, r)| (n.clone(), *r)).collect()))
                .collect();
        // `InstanceRepr._setup_immutable_field_list` unions
        // `immutable_field_set` along the `rbase` chain into each STRUCT's own
        // accessor.  A variant's `rbase` is its enum, whose STRUCT holds only
        // the discriminant, so the names the enum declares are ranked on the
        // variant.  The enums' lists are collected before any variant's is
        // extended, so no result depends on the map order.
        let inherited: Vec<(&String, HashMap<String, ImmutableRank>)> = fields_by_struct
            .keys()
            .filter(|owner| crate::call::pair_fields_owner_is_enum_variant(&struct_fields, owner))
            .filter_map(|owner| {
                let (base, _) = owner.rsplit_once("::")?;
                let ranks = immutable.get(base).or_else(|| {
                    immutable.get(struct_fields.enum_base_registry_key(base)?.as_str())
                })?;
                Some((owner, ranks.clone()))
            })
            .collect();
        for (owner, ranks) in inherited {
            let own = immutable.entry(owner.clone()).or_default();
            for (name, rank) in ranks {
                own.entry(name).or_insert(rank);
            }
        }
        let mut known_sizes: HashMap<String, usize> = HashMap::new();
        let mut known_aligns: HashMap<String, usize> = fields_by_struct
            .keys()
            .map(|name| (name.clone(), 1))
            .collect();
        let empty_known_structs = HashSet::new();
        loop {
            let mut changed = false;
            for (struct_name, fields) in fields_by_struct {
                let (size, align) = StructLayout::size_and_align_from_type_strings(
                    fields,
                    &empty_known_structs,
                    &known_sizes,
                    &known_aligns,
                    immutable.get(struct_name),
                    raw_alloc_flavor_structs,
                );
                if known_sizes.get(struct_name) != Some(&size)
                    || known_aligns.get(struct_name) != Some(&align)
                {
                    known_sizes.insert(struct_name.clone(), size);
                    known_aligns.insert(struct_name.clone(), align);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self {
            known_struct_names: known_struct_names.clone(),
            known_struct_sizes: known_sizes,
            known_struct_aligns: known_aligns,
            fields_by_struct: fields_by_struct.clone(),
            struct_fields,
            immutable_fields_by_struct: immutable,
            raw_alloc_flavor_structs: raw_alloc_flavor_structs.clone(),
        }
    }
}

/// Pair-field rows for the heuristic layout provider, with by-value
/// `#[repr(transparent)]` wrappers peeled to the inner field spelling
/// (`rordereddict.py` `get_ll_dict` `DICTKEY`; `field_row_lltype`) and a
/// pointer to declared raw storage erased to the raw word
/// (`StructFieldRegistry::erase_raw_struct_pointer`).
pub(crate) fn provider_pair_fields(
    struct_fields: &crate::front::semantic::StructFieldRegistry,
) -> HashMap<String, Vec<(String, String)>> {
    let mut pair_fields: HashMap<String, Vec<(String, String)>> =
        struct_fields.fields.clone().into();
    for rows in pair_fields.values_mut() {
        for (_name, ty) in rows.iter_mut() {
            if let Some(inner) = struct_fields.transparent_inner_field(ty) {
                *ty = inner;
            }
            let erased = struct_fields.erase_raw_struct_pointer(ty);
            if erased != ty.as_str() {
                *ty = erased.to_string();
            }
        }
    }
    pair_fields
}

impl LayoutProvider for HeuristicLayoutProvider {
    fn get_struct_layout(&self, struct_name: &str) -> Option<StructLayout> {
        let fields = self.fields_by_struct.get(struct_name)?;
        let imm_ranks = self
            .immutable_fields_by_struct
            .get(struct_name)
            .cloned()
            .unwrap_or_default();
        Some(StructLayout::from_type_strings_for_owner(
            fields,
            &self.known_struct_names,
            &self.known_struct_sizes,
            &self.known_struct_aligns,
            &imm_ranks,
            &self.raw_alloc_flavor_structs,
            &self.fields_by_struct,
            crate::call::pair_fields_owner_is_enum_variant(&self.struct_fields, struct_name),
        ))
    }

    fn get_struct_layout_exact(
        &self,
        struct_name: &str,
        exact_offsets: &crate::front::semantic::ExactFieldMap,
        exact_size: Option<u64>,
    ) -> Option<StructLayout> {
        let rows = self.fields_by_struct.get(struct_name)?;
        let imm_ranks = self
            .immutable_fields_by_struct
            .get(struct_name)
            .cloned()
            .unwrap_or_default();
        Some(struct_layout_from_rows_and_exact_with(
            rows,
            exact_offsets,
            exact_size,
            &self.known_struct_names,
            &self.known_struct_sizes,
            &self.known_struct_aligns,
            &imm_ranks,
            &self.raw_alloc_flavor_structs,
            &self.fields_by_struct,
            crate::call::pair_fields_owner_is_enum_variant(&self.struct_fields, struct_name),
        ))
    }
}

/// `from_type_strings` then `apply_exact_layout`: the conversion
/// [`program_struct_layouts`] uses through [`HeuristicLayoutProvider::get_struct_layout_exact`].
#[cfg(test)]
pub(crate) fn struct_layout_from_rows_and_exact(
    rows: &[(String, String)],
    exact_offsets: &crate::front::semantic::ExactFieldMap,
    exact_size: Option<u64>,
    known_struct_names: &HashSet<String>,
    known_struct_sizes: &HashMap<String, usize>,
    known_struct_aligns: &HashMap<String, usize>,
    immutable_field_ranks: &HashMap<String, ImmutableRank>,
    raw_alloc_flavor_structs: &HashSet<String>,
    nested_fields: &HashMap<String, Vec<(String, String)>>,
) -> StructLayout {
    struct_layout_from_rows_and_exact_with(
        rows,
        exact_offsets,
        exact_size,
        known_struct_names,
        known_struct_sizes,
        known_struct_aligns,
        immutable_field_ranks,
        raw_alloc_flavor_structs,
        nested_fields,
        false,
    )
}

pub(crate) fn struct_layout_from_rows_and_exact_with(
    rows: &[(String, String)],
    exact_offsets: &crate::front::semantic::ExactFieldMap,
    exact_size: Option<u64>,
    known_struct_names: &HashSet<String>,
    known_struct_sizes: &HashMap<String, usize>,
    known_struct_aligns: &HashMap<String, usize>,
    immutable_field_ranks: &HashMap<String, ImmutableRank>,
    raw_alloc_flavor_structs: &HashSet<String>,
    nested_fields: &HashMap<String, Vec<(String, String)>>,
    enum_variant_owner: bool,
) -> StructLayout {
    let mut layout = StructLayout::from_type_strings_for_owner(
        rows,
        known_struct_names,
        known_struct_sizes,
        known_struct_aligns,
        immutable_field_ranks,
        raw_alloc_flavor_structs,
        nested_fields,
        enum_variant_owner,
    );
    layout.apply_exact_layout(
        rows,
        exact_offsets,
        exact_size,
        known_struct_names,
        known_struct_sizes,
        immutable_field_ranks,
        raw_alloc_flavor_structs,
    );
    layout
}

/// One STRUCT's layout ready to install on `CallControl`.
///
/// Exact Charon layouts are emitted first, keyed by STRUCT identity
/// (`descr.py` `get_field_descr(STRUCT, fieldname)`). The field rows come
/// from a registry spelling that resolves to that same identity. Heuristic
/// layouts fill remaining names.
pub(crate) struct ProgramStructLayout {
    pub spelling: String,
    pub sid: majit_ir::descr::StructId,
    pub exact: Option<crate::front::semantic::ExactLayout>,
    pub layout: StructLayout,
}

fn field_rows_cover_exact(
    rows: &[crate::front::semantic::FieldRow],
    exact: &crate::front::semantic::ExactLayout,
) -> bool {
    exact
        .field_offsets
        .keys()
        .all(|name| rows.iter().any(|row| row.name == *name))
}

/// Every registry spelling that has a STRUCT identity, with its rows, ordered
/// by identity; within one identity the spelling it is minted from comes first
/// and the aliases follow by name, so the choice between spellings with
/// different rows does not depend on the registry's map order.
fn spellings_by_struct_id(
    struct_fields: &crate::front::semantic::StructFieldRegistry,
) -> Vec<(
    majit_ir::descr::StructId,
    &str,
    &[crate::front::semantic::FieldRow],
)> {
    let mut out: Vec<_> = struct_fields
        .fields
        .iter()
        .filter_map(|(name, rows)| {
            majit_ir::descr::struct_id_for_name(name).map(|sid| (sid, name.as_str(), &rows[..]))
        })
        .collect();
    out.sort_by_cached_key(|(sid, name, _)| {
        (
            *sid,
            majit_ir::descr::StructId::from_canonical_spelling(name) != *sid,
            name.to_string(),
        )
    });
    out
}

/// Registry spelling whose STRUCT identity is `sid` and whose rows name
/// every field in `exact`. `get_field_descr(STRUCT, fieldname)` reads
/// FIELD off STRUCT; a covering name of a different identity is not
/// that STRUCT.
fn spelling_covering_exact<'a>(
    sid: majit_ir::descr::StructId,
    exact: &crate::front::semantic::ExactLayout,
    by_struct_id: &[(
        majit_ir::descr::StructId,
        &'a str,
        &'a [crate::front::semantic::FieldRow],
    )],
) -> Option<&'a str> {
    let start = by_struct_id.partition_point(|(id, _, _)| *id < sid);
    for (_, name, rows) in by_struct_id[start..]
        .iter()
        .take_while(|(id, _, _)| *id == sid)
    {
        // A Void-only instance has empty offsets and empty rows; that
        // spelling still names the STRUCT (`get_size_descr` cache[STRUCT]).
        if !exact.field_offsets.is_empty() {
            if rows.is_empty() || !field_rows_cover_exact(rows, exact) {
                continue;
            }
        } else if !rows.is_empty() && !field_rows_cover_exact(rows, exact) {
            continue;
        }
        return Some(name);
    }
    None
}

/// Exact layouts by STRUCT identity, then heuristic layouts for names
/// that still have no identity-keyed row.
///
/// An instantiated STRUCT does not inherit the template's offsets, but a
/// missing Charon row must still get a layout: otherwise
/// `compute_struct_size` / `fielddescrof_concrete` fall through to the
/// C-order accumulator on every use.
pub(crate) fn program_struct_layouts(
    struct_fields: &crate::front::semantic::StructFieldRegistry,
    exact_layouts: &HashMap<majit_ir::descr::StructId, crate::front::semantic::ExactLayout>,
    provider: &dyn LayoutProvider,
) -> Vec<ProgramStructLayout> {
    let mut installed = HashSet::new();
    let mut out = Vec::new();
    let by_struct_id = spellings_by_struct_id(struct_fields);
    for (sid, exact) in exact_layouts {
        // A Void-only variant keeps `size` and no occupying fields
        // (`heaptracker.all_fielddescrs` skips `lltype.Void`). Install
        // that STRUCT so `bh_size_spec_for` does not walk the template
        // under this instance id.
        if exact.field_offsets.is_empty() && exact.size.is_none() {
            continue;
        }
        let Some(spelling) = spelling_covering_exact(*sid, exact, &by_struct_id) else {
            continue;
        };
        let Some(layout) =
            provider.get_struct_layout_exact(spelling, &exact.field_offsets, exact.size)
        else {
            continue;
        };
        installed.insert(*sid);
        out.push(ProgramStructLayout {
            spelling: spelling.to_string(),
            sid: *sid,
            exact: Some(exact.clone()),
            layout,
        });
    }
    for (sid, struct_name, rows) in &by_struct_id {
        if !installed.insert(*sid) {
            continue;
        }
        let exact = exact_layouts.get(sid);
        let probe = if exact.is_some_and(|layout| !layout.field_offsets.is_empty()) {
            None
        } else {
            crate::codeobject_layout::exact_layout_for(struct_name)
        };
        if exact.is_some_and(|layout| !layout.field_offsets.is_empty()) && rows.is_empty() {
            continue;
        }
        let layout = match (exact, probe.as_ref()) {
            (Some(exact), _) if !exact.field_offsets.is_empty() => {
                provider.get_struct_layout_exact(struct_name, &exact.field_offsets, exact.size)
            }
            (_, Some(probe)) => {
                provider.get_struct_layout_exact(struct_name, &probe.field_offsets, probe.size)
            }
            _ => provider.get_struct_layout(struct_name),
        };
        let Some(layout) = layout else {
            continue;
        };
        out.push(ProgramStructLayout {
            spelling: struct_name.to_string(),
            sid: *sid,
            exact: exact.cloned().or(probe),
            layout,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_key_entry_heuristic_value_offset_is_two_words() {
        let word = target_word_size();
        if word != 8 {
            return;
        }
        let mut fields = HashMap::new();
        fields.insert(
            "ObjectKey".to_string(),
            vec![
                ("hash".to_string(), "i64".to_string()),
                ("obj".to_string(), "*mut PyObject".to_string()),
            ],
        );
        let entry = "rordereddict_entries::Entry<ObjectKey,*mut PyObject>";
        fields.insert(
            entry.to_string(),
            vec![
                ("key".to_string(), "ObjectKey".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "*mut PyObject".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        let known = HashSet::from(["ObjectKey".to_string(), entry.to_string()]);
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &known,
            &HashMap::new(),
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout(entry).unwrap();
        let value = layout
            .fields
            .iter()
            .find(|field| field.name == "value")
            .expect("value");
        assert_eq!(value.offset, 24);
        assert_eq!(layout.size, 40);
        assert_eq!(layout.fields[0].flag, majit_ir::descr::ArrayFlag::Struct);
        assert_eq!(layout.fields[0].size, 16);
    }

    #[test]
    fn test_heuristic_provider_basic_struct() {
        let mut fields = HashMap::new();
        fields.insert(
            "MyStruct".to_string(),
            vec![
                ("x".to_string(), "i64".to_string()),
                ("y".to_string(), "i64".to_string()),
            ],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout("MyStruct").unwrap();
        assert_eq!(layout.size, 16);
        assert_eq!(layout.fields.len(), 2);
        assert_eq!(layout.fields[0].name, "x");
        assert_eq!(layout.fields[0].offset, 0);
        assert!(!layout.fields[0].is_immutable());
        assert_eq!(layout.fields[1].name, "y");
        assert_eq!(layout.fields[1].offset, 8);
        assert!(!layout.fields[1].is_immutable());
    }

    #[test]
    fn test_heuristic_provider_unknown_struct() {
        let fields = HashMap::new();
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        );
        assert!(provider.get_struct_layout("NoSuchStruct").is_none());
    }

    #[test]
    fn test_heuristic_provider_immutable_field() {
        // RPython parity: STRUCT._immutable_field("pools") == True
        // when "pools" is in _immutable_fields_.
        let mut fields = HashMap::new();
        fields.insert(
            "Storage".to_string(),
            vec![
                ("pools".to_string(), "i64".to_string()),
                ("scratch".to_string(), "i64".to_string()),
            ],
        );
        let mut immutable = HashMap::new();
        immutable.insert(
            "Storage".to_string(),
            vec![("pools".to_string(), ImmutableRank::Immutable)],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &immutable,
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout("Storage").unwrap();
        assert_eq!(layout.fields[0].name, "pools");
        assert!(layout.fields[0].is_immutable());
        assert_eq!(layout.fields[1].name, "scratch");
        assert!(!layout.fields[1].is_immutable());
    }

    #[test]
    fn test_heuristic_provider_quasi_immutable_field_rank() {
        // RPython parity: `?` suffix → `IR_QUASIIMMUTABLE` rank.
        let mut fields = HashMap::new();
        fields.insert(
            "Cell".to_string(),
            vec![
                ("value".to_string(), "i64".to_string()),
                ("flag".to_string(), "i64".to_string()),
            ],
        );
        let mut immutable = HashMap::new();
        immutable.insert(
            "Cell".to_string(),
            vec![("value".to_string(), ImmutableRank::QuasiImmutable)],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &immutable,
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout("Cell").unwrap();
        assert_eq!(layout.fields[0].name, "value");
        assert_eq!(layout.fields[0].rank, Some(ImmutableRank::QuasiImmutable));
        assert!(layout.fields[0].is_immutable());
        assert!(layout.fields[0].is_quasi_immutable());
        assert_eq!(layout.fields[1].name, "flag");
        // RPython `STRUCT._immutable_field` returns False (not a default
        // rank) for fields outside `_immutable_fields_`.
        assert_eq!(layout.fields[1].rank, None);
        assert!(!layout.fields[1].is_immutable());
    }

    /// `InstanceRepr._setup_immutable_field_list` unions the `rbase` chain, so
    /// a variant STRUCT answers for the names its enum declares.  The enum
    /// base row is `__discriminant` alone and cannot carry them.
    #[test]
    fn enum_variant_layout_inherits_the_enum_immutable_fields() {
        let row = |name: &str| (name.to_string(), "i64".to_string());
        let mut fields = HashMap::new();
        fields.insert("buffer::Buffer".to_string(), vec![row("__discriminant")]);
        fields.insert(
            "buffer::Buffer::String".to_string(),
            vec![row("w_obj"), row("scratch"), row("own")],
        );
        // `outer` is a struct, so `outer::Inner` is a class of its own.
        fields.insert("outer".to_string(), vec![row("w_obj")]);
        fields.insert("outer::Inner".to_string(), vec![row("w_obj")]);
        let declared = |name: &str, rank| (name.to_string(), rank);
        let mut immutable = HashMap::new();
        immutable.insert(
            "buffer::Buffer".to_string(),
            vec![
                declared("w_obj", ImmutableRank::Immutable),
                declared("own", ImmutableRank::Immutable),
            ],
        );
        immutable.insert(
            "buffer::Buffer::String".to_string(),
            vec![declared("own", ImmutableRank::QuasiImmutable)],
        );
        immutable.insert(
            "outer".to_string(),
            vec![declared("w_obj", ImmutableRank::Immutable)],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &immutable,
            &HashSet::new(),
        );
        let offsets = |names: &[&str]| {
            crate::front::semantic::ExactFieldMap::from_offsets(
                names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| (name.to_string(), 8 * (i as u64 + 1)))
                    .collect(),
            )
        };
        let rank = |layout: &StructLayout, name: &str| {
            let field = layout.fields.iter().find(|field| field.name == name);
            field.expect(name).rank
        };

        let variant = "buffer::Buffer::String";
        let exact_offsets = offsets(&["w_obj", "scratch", "own"]);
        for layout in [
            provider.get_struct_layout(variant).unwrap(),
            provider
                .get_struct_layout_exact(variant, &exact_offsets, Some(32))
                .unwrap(),
        ] {
            assert_eq!(rank(&layout, "w_obj"), Some(ImmutableRank::Immutable));
            assert_eq!(rank(&layout, "scratch"), None);
            // The variant's own declaration wins.
            assert_eq!(rank(&layout, "own"), Some(ImmutableRank::QuasiImmutable));
        }
        for layout in [
            provider.get_struct_layout("outer::Inner").unwrap(),
            provider
                .get_struct_layout_exact("outer::Inner", &offsets(&["w_obj"]), Some(16))
                .unwrap(),
        ] {
            assert_eq!(rank(&layout, "w_obj"), None);
        }
    }

    /// A variant owner packs a tagged word-int Option payload as one Ref
    /// word, so the next field sits at the following word and `gckind` is
    /// Gc (`rclass.py` `InstanceRepr._setup_repr`, `descr.py get_type_flag`
    /// FLAG_POINTER).
    #[test]
    fn heuristic_variant_option_usize_then_usize_packs_one_word_ref() {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        use majit_ir::descr::ArrayFlag;
        use majit_ir::value::Type;

        let mut fields = HashMap::new();
        fields.insert(
            "E".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        let owner = "E::Var";
        fields.insert(
            owner.to_string(),
            vec![
                (
                    "__pos_0".to_string(),
                    "core::option::Option<usize>".to_string(),
                ),
                ("__pos_1".to_string(), "usize".to_string()),
            ],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout(owner).unwrap();
        let word = target_word_size();
        let pos0 = layout
            .fields
            .iter()
            .find(|field| field.name == "__pos_0")
            .expect("__pos_0");
        assert_eq!(pos0.offset, 0);
        assert_eq!(pos0.size, word);
        assert_eq!(pos0.flag, ArrayFlag::Pointer);
        assert_eq!(pos0.field_type, Type::Ref);
        let pos1 = layout
            .fields
            .iter()
            .find(|field| field.name == "__pos_1")
            .expect("__pos_1");
        assert_eq!(pos1.offset, word);
        assert_eq!(pos1.size, word);
        assert_eq!(layout.size, 2 * word);
        assert_eq!(layout.gckind, GcKind::Gc);
    }

    /// finding 3a: the enum base's `__discriminant` field resolves at the
    /// tag's real byte position (`discriminant_offset`), not the heuristic
    /// 0.  Mirrors the enum arm of `derive_program_metadata` (base
    /// `ExactLayout` carries `{"__discriminant": discriminant_offset}`)
    /// feeding the bridge's `get_struct_layout_exact`.
    #[test]
    fn enum_base_discriminant_resolves_at_tag_offset() {
        use majit_charon_reader::ullbc::TypeLayout;

        // A niche/tag enum whose tag sits at byte 8, not 0.
        let niche: TypeLayout = serde_json::from_str(
            r#"{ "size": 16, "align": 8,
                 "variant_layouts": [{"field_offsets": [0]}, {"field_offsets": [0]}],
                 "discriminator": {"Branch": {"offset": 8}} }"#,
        )
        .unwrap();
        assert_eq!(niche.discriminant_offset(), Some(8));

        // The base row registry: the discriminant-only sentinel the enum
        // arm registers under the base spelling.
        let mut fields = HashMap::new();
        fields.insert(
            "module::Enum".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &fields,
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        );

        // Heuristic alone would place the tag at offset 0.
        assert_eq!(
            provider.get_struct_layout("module::Enum").unwrap().fields[0].offset,
            0
        );

        // The base ExactLayout the enum arm builds from the niche layout.
        let mut base_offsets = HashMap::new();
        base_offsets.insert(
            "__discriminant".to_string(),
            niche.discriminant_offset().unwrap_or(0),
        );
        let base_offsets = crate::front::semantic::ExactFieldMap::from_offsets(base_offsets);
        let exact = provider
            .get_struct_layout_exact("module::Enum", &base_offsets, niche.size)
            .unwrap();
        let disc = exact
            .fields
            .iter()
            .find(|f| f.name == "__discriminant")
            .expect("base layout carries the discriminant field");
        assert_eq!(disc.offset, 8, "niche tag resolves at its real offset");
        assert_eq!(exact.size, 16);

        // A tag at offset 0 (the common case) registers 0, matching the
        // heuristic exactly.
        let mut zero_offsets = HashMap::new();
        zero_offsets.insert("__discriminant".to_string(), 0u64);
        let zero_offsets = crate::front::semantic::ExactFieldMap::from_offsets(zero_offsets);
        let exact0 = provider
            .get_struct_layout_exact("module::Enum", &zero_offsets, Some(8))
            .unwrap();
        assert_eq!(
            exact0
                .fields
                .iter()
                .find(|f| f.name == "__discriminant")
                .unwrap()
                .offset,
            0
        );
    }

    #[test]
    fn signed_size_for_widens_wasm32_and_follows_word_elsewhere() {
        assert_eq!(signed_size_for("wasm32", 4), 8);
        assert_eq!(signed_size_for("x86", 4), 4);
        assert_eq!(signed_size_for("x86_64", 8), 8);
        assert_eq!(signed_size_for("aarch64", 8), 8);
    }

    #[test]
    fn host_niche_none_word_is_target_width_unsigned() {
        assert_eq!(host_niche_none_word(4), 0xFFFF_FFFE_u32 as i64);
        assert_eq!(host_niche_none_word(8), -2);
        assert_eq!(
            host_niche_none_word(std::mem::size_of::<usize>()),
            majit_ir::GcRef::NO_CONCRETE.0 as i64
        );
        assert_eq!(
            target_host_niche_none_word(),
            host_niche_none_word(target_word_size())
        );
    }

    #[test]
    fn layout_sidecar_names_are_empty_when_not_cross() {
        let host = "aarch64-apple-darwin";
        assert!(layout_sidecar_names(host, host, true).is_empty());
        assert!(layout_sidecar_names("", host, true).is_empty());
        assert!(layout_sidecar_names(host, host, false).is_empty());
    }

    #[test]
    fn layout_sidecar_names_include_jit_crate_when_cross_and_product_iff_flag() {
        let host = "aarch64-apple-darwin";
        let target = "wasm32-unknown-unknown";
        let with_module = layout_sidecar_names(target, host, true);
        let without_module = layout_sidecar_names(target, host, false);
        assert!(with_module.iter().any(|n| n.starts_with("pyre-module.")));
        assert!(
            without_module
                .iter()
                .all(|n| !n.starts_with("pyre-module."))
        );
        assert_eq!(
            without_module,
            vec![
                "majit-rlib.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-object.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-interpreter.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-jit.wasm32-unknown-unknown.layouts.ullbc".to_string(),
            ]
        );
        assert_eq!(
            with_module,
            vec![
                "majit-rlib.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-object.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-interpreter.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-module.wasm32-unknown-unknown.layouts.ullbc".to_string(),
                "pyre-jit.wasm32-unknown-unknown.layouts.ullbc".to_string(),
            ]
        );
        assert!(layout_sidecar_crate_stems(true).contains(&"pyre-jit"));
        assert!(layout_sidecar_crate_stems(false).contains(&"pyre-jit"));
    }
    /// `get_field_descr(STRUCT, fieldname)` reads FIELD off STRUCT. An
    /// exact layout whose identity has no registry spelling must not
    /// borrow another STRUCT's rows because the field names match.
    #[test]
    fn exact_layout_does_not_borrow_another_structs_rows() {
        use crate::front::semantic::{ExactLayout, FieldRow, StructFieldRegistry};
        use crate::test_support::register_struct_ids_serialized;

        let owner = "OtherStruct";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let orphan = majit_ir::descr::StructId::from_canonical("OrphanStruct");
        assert_ne!(owner_id, orphan);

        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![FieldRow::named("a", "i64"), FieldRow::named("b", "i64")],
        );
        let _registry =
            register_struct_ids_serialized(HashMap::from([(owner.to_string(), Some(owner_id))]));

        let mut field_offsets = HashMap::new();
        field_offsets.insert("a".to_string(), 0u64);
        field_offsets.insert("b".to_string(), 8u64);
        let mut exact_layouts = HashMap::new();
        exact_layouts.insert(
            orphan,
            ExactLayout {
                size: Some(16),
                align: Some(8),
                field_offsets: crate::front::semantic::ExactFieldMap::from_offsets(field_offsets),
                host: None,
            },
        );
        let pair_fields: HashMap<String, Vec<(String, String)>> = fields.fields.clone().into();
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &pair_fields,
            &HashSet::new(),
            &HashMap::new(),
            &HashSet::new(),
        );
        let installed: Vec<_> = program_struct_layouts(&fields, &exact_layouts, &provider)
            .into_iter()
            .map(|entry| entry.sid)
            .collect();
        assert!(
            !installed.contains(&orphan),
            "orphan exact layout must not borrow OtherStruct rows"
        );
    }

    /// The spelling an identity is minted from is chosen even when
    /// aliases with different rows appear first in the registry map.
    #[test]
    fn a_layout_comes_from_the_spelling_that_mints_the_identity() {
        use crate::front::semantic::{FieldRow, StructFieldRegistry};
        use crate::test_support::register_struct_ids_serialized;

        let identity = "demo::Wrapper";
        let sid = majit_ir::descr::StructId::from_canonical(identity);
        for _ in 0..16 {
            let mut fields = StructFieldRegistry::default();
            fields.fields.insert(
                identity.to_string(),
                vec![FieldRow::named("a", "i64"), FieldRow::named("b", "i64")],
            );
            fields
                .fields
                .insert("Wrapper".to_string(), vec![FieldRow::named("a", "i64")]);
            fields.fields.insert(
                "krate::demo::Wrapper".to_string(),
                vec![
                    FieldRow::named("a", "i64"),
                    FieldRow::named("b", "i64"),
                    FieldRow::named("c", "i64"),
                ],
            );
            let _registry = register_struct_ids_serialized(HashMap::from([
                (identity.to_string(), Some(sid)),
                ("Wrapper".to_string(), Some(sid)),
                ("krate::demo::Wrapper".to_string(), Some(sid)),
            ]));
            let pair_fields: HashMap<String, Vec<(String, String)>> = fields.fields.clone().into();
            let provider = HeuristicLayoutProvider::from_struct_fields(
                &pair_fields,
                &HashSet::new(),
                &HashMap::new(),
                &HashSet::new(),
            );
            let installed: Vec<_> = program_struct_layouts(&fields, &HashMap::new(), &provider)
                .into_iter()
                .filter(|entry| entry.sid == sid)
                .collect();
            assert_eq!(installed.len(), 1);
            assert_eq!(installed[0].spelling, identity);
            assert_eq!(installed[0].layout.size, 16);
        }
    }

    #[test]
    fn transparent_pointer_wrapper_key_field_is_flag_pointer_word() {
        use crate::front::semantic::{FieldRow, StructFieldRegistry};

        let wrapper = "dictmultiobject::ObjectKey";
        let entry = "rordereddict::Entry<dictmultiobject::ObjectKey,*mut pyobject::PyObject>";
        let inner = "*mut pyobject::PyObject";

        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(wrapper.to_string(), vec![FieldRow::named("0", inner)]);
        reg.fields.insert(
            entry.to_string(),
            vec![
                FieldRow::named("key", wrapper),
                FieldRow::named("value", inner),
                FieldRow::named("f_hash", "u64"),
                FieldRow::named("f_valid", "bool"),
            ],
        );
        reg.note_transparent_inner(wrapper, inner);

        let known = HashSet::from([wrapper.to_string(), entry.to_string()]);
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &provider_pair_fields(&reg),
            &known,
            &HashMap::new(),
            &HashSet::new(),
        );
        let layout = provider.get_struct_layout(entry).unwrap();
        let key = layout
            .fields
            .iter()
            .find(|field| field.name == "key")
            .expect("key");
        assert_eq!(key.flag, majit_ir::descr::ArrayFlag::Pointer);
        assert_eq!(key.field_type, majit_ir::value::Type::Ref);
        assert_eq!(key.size, target_word_size());

        let unpeeled: HashMap<String, Vec<(String, String)>> = reg.fields.clone().into();
        let unpeeled_provider = HeuristicLayoutProvider::from_struct_fields(
            &unpeeled,
            &known,
            &HashMap::new(),
            &HashSet::new(),
        );
        let unpeeled_layout = unpeeled_provider.get_struct_layout(entry).unwrap();
        let unpeeled_key = unpeeled_layout
            .fields
            .iter()
            .find(|field| field.name == "key")
            .expect("key");
        assert_eq!(unpeeled_key.flag, majit_ir::descr::ArrayFlag::Struct);
    }

    /// `descr.py` `get_type_flag`: a `Ptr` to a raw struct is
    /// `FLAG_UNSIGNED`, so a C struct of such pointers stays raw. A pointer
    /// to any other struct is `FLAG_POINTER`.
    #[test]
    fn pointer_to_a_raw_struct_is_an_address_word() {
        use crate::front::semantic::{FieldRow, StructFieldRegistry};
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let (table, procs, object) = ("capi::Table", "capi::Procs", "obj::Object");
        let view = "capi::View";
        let holder = "obj::Holder";
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(procs.to_string(), vec![FieldRow::named("get", "usize")]);
        reg.fields.insert(
            table.to_string(),
            vec![
                FieldRow::named("size", "usize"),
                FieldRow::named("procs", "*mut capi::Procs"),
                FieldRow::named("base", "*const capi::Table"),
            ],
        );
        reg.fields.insert(
            holder.to_string(),
            vec![
                FieldRow::named("procs", "*mut capi::Procs"),
                FieldRow::named("object", "*mut obj::Object"),
            ],
        );
        reg.raw_word_owners.insert(table.to_string());
        reg.raw_word_owners.insert(procs.to_string());
        // An immutable GC pointer field does not make a C struct `'gc'`.
        reg.fields.insert(
            view.to_string(),
            vec![FieldRow::named("w_obj", "*mut obj::Object")],
        );
        reg.raw_word_owners.insert(view.to_string());

        let known = HashSet::from([table, procs, object, holder, view].map(str::to_string));
        let provider = HeuristicLayoutProvider::from_struct_fields(
            &provider_pair_fields(&reg),
            &known,
            &HashMap::new(),
            &HashSet::new(),
        );
        let flags = |owner: &str| -> Vec<_> {
            let layout = provider.get_struct_layout(owner).unwrap();
            layout
                .fields
                .iter()
                .map(|field| (field.name.clone(), field.flag, field.field_type))
                .collect()
        };
        let address = (
            majit_ir::descr::ArrayFlag::Unsigned,
            majit_ir::value::Type::Int,
        );
        let word = |name: &str| (name.to_string(), address.0, address.1);
        assert_eq!(flags(table), [word("size"), word("procs"), word("base")]);
        assert_eq!(
            provider.get_struct_layout(table).unwrap().gckind,
            GcKind::Raw
        );
        let gc_word = (
            "object".to_string(),
            majit_ir::descr::ArrayFlag::Pointer,
            majit_ir::value::Type::Ref,
        );
        assert_eq!(flags(holder), [word("procs"), gc_word]);
        assert_eq!(
            provider.get_struct_layout(holder).unwrap().gckind,
            GcKind::Gc
        );

        // The flavor of the owner does not follow from the field's flag
        // (`rclass.py` `InstanceRepr._setup_repr`).
        let no_flavor = HashSet::new();
        assert!(reg.instance_points_to_raw_struct(holder, &no_flavor));
        assert!(!reg.instance_points_to_raw_struct(table, &no_flavor));
        assert!(!reg.instance_points_to_raw_struct(object, &no_flavor));
        // `_alloc_flavor_ = 'raw'` is the owner's own declaration.
        let raw_flavor = HashSet::from([holder.to_string()]);
        assert!(!reg.instance_points_to_raw_struct(holder, &raw_flavor));

        // The registered layout and the lltype of one STRUCT have one
        // `_gckind` (`jtransform.py` `rewrite_op_getfield`).
        let mut cc = crate::codewriter::call::CallControl::new();
        for (owner, gckind) in [
            (view, GcKind::Raw),
            (table, GcKind::Raw),
            (holder, GcKind::Gc),
        ] {
            let mut layout = provider.get_struct_layout(owner).unwrap().clone();
            layout.gckind = reg.layout_gckind(owner, &layout, false, &no_flavor);
            assert_eq!(layout.gckind, gckind, "{owner}");
            cc.set_struct_layout(majit_ir::descr::StructId::from_canonical(owner), layout);
        }
        cc.set_struct_fields(reg);
        let _ids = crate::test_support::register_struct_ids_serialized(HashMap::from(
            [view, holder].map(|owner| {
                let id = majit_ir::descr::StructId::from_canonical(owner);
                (owner.to_string(), Some(id))
            }),
        ));
        assert_eq!(cc.declared_gckind_for(view), Some(GcKind::Raw));
        assert_eq!(cc.declared_gckind_for("*mut capi::View"), Some(GcKind::Raw));
        assert_eq!(cc.declared_gckind_for(holder), Some(GcKind::Gc));
        let (flag, ty, _) = cc.type_flag("*mut capi::Procs", None);
        assert_eq!((flag, ty), address);
        let (flag, _, _) = cc.type_flag("*mut obj::Object", None);
        assert_eq!(flag, majit_ir::descr::ArrayFlag::Pointer);
        // A name that no raw declaration has is a GC pointee.
        let (flag, _, _) = cc.type_flag("*mut ZzUnregisteredProcs", None);
        assert_eq!(flag, majit_ir::descr::ArrayFlag::Pointer);
    }

    /// Explicit sum-shell payload slots are WORD (`rclass.py`
    /// `InstanceRepr._setup_repr`; `symbolic.get_field_token` of
    /// `llmemory.GCREF`). wasm32 WORD is 4; a host-sized 8-byte slot
    /// would classify as `FLAG_STRUCT` (`descr.py` `get_type_flag`).
    ///
    /// `target_word_size` is a `OnceLock` from
    /// `CARGO_CFG_TARGET_POINTER_WIDTH` and cannot be overridden here, so
    /// the wasm32 numbers are the helpers' `word` argument and the host
    /// layout path uses `target_word_size()`.
    #[test]
    fn explicit_sum_shell_wasm32_pointer_payload_is_flag_pointer_word() {
        use crate::front::mir::{
            sum_shell_discriminant_type, sum_shell_field_offset, sum_shell_size_from_exact,
        };
        use crate::front::semantic::ExactFieldMap;
        use majit_ir::descr::ArrayFlag;

        let wasm_word = 4u64;
        assert_eq!(sum_shell_field_offset(wasm_word, 1), 4);
        let mut wasm_offsets = HashMap::new();
        wasm_offsets.insert("__discriminant".to_string(), 0);
        wasm_offsets.insert("__pos_0".to_string(), sum_shell_field_offset(wasm_word, 1));
        let mut wasm_exact = ExactFieldMap::from_offsets(wasm_offsets);
        wasm_exact.set_type_size("__pos_0", wasm_word);
        assert_eq!(wasm_exact.get("__pos_0").copied(), Some(4));
        assert_eq!(wasm_exact.type_size("__pos_0"), Some(4));
        assert_eq!(sum_shell_size_from_exact(&wasm_exact, wasm_word), 8);
        // An i64 payload is eight bytes at WORD; field-end 12 rounds to
        // 16 (`lltype.py` `Struct._compute_ll_sizes`, align 8).
        let mut wasm_i64_offsets = HashMap::new();
        wasm_i64_offsets.insert("__discriminant".to_string(), 0);
        wasm_i64_offsets.insert("__pos_0".to_string(), wasm_word);
        let mut wasm_i64 = ExactFieldMap::from_offsets(wasm_i64_offsets);
        wasm_i64.set_type_size("__pos_0", 8);
        assert_eq!(sum_shell_size_from_exact(&wasm_i64, wasm_word), 16);
        assert!(
            wasm_exact.type_size("__pos_0").unwrap() as usize <= wasm_word as usize,
            "a GCREF slot wider than WORD is FLAG_STRUCT"
        );

        let word = target_word_size();
        // Host WORD is 8, so `i64` stays `i64`. wasm32 WORD is 4, and
        // `sum_shell_discriminant_type` then interns `isize`.
        assert_eq!(sum_shell_discriminant_type(Some("u8")), "u8");
        if word == 8 {
            assert_eq!(sum_shell_discriminant_type(Some("i64")), "i64");
        } else if word == 4 {
            assert_eq!(sum_shell_discriminant_type(Some("i64")), "isize");
        }
        let mut host_offsets = HashMap::new();
        host_offsets.insert("__discriminant".to_string(), 0u64);
        host_offsets.insert("__pos_0".to_string(), word as u64);
        let mut host_exact = ExactFieldMap::from_offsets(host_offsets);
        host_exact.set_type_size("__pos_0", word as u64);
        let layout = struct_layout_from_rows_and_exact(
            &[
                ("__discriminant".to_string(), "u8".to_string()),
                ("__pos_0".to_string(), "*mut payload::Object".to_string()),
            ],
            &host_exact,
            Some(sum_shell_size_from_exact(&host_exact, word as u64)),
            &HashSet::new(),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            &HashMap::new(),
        );
        let pos0 = layout
            .fields
            .iter()
            .find(|field| field.name == "__pos_0")
            .expect("__pos_0");
        assert_eq!(pos0.flag, ArrayFlag::Pointer);
        assert_eq!(pos0.size, word);
        assert_eq!(pos0.offset, word);
        assert!(
            layout.holds_gc_pointer(),
            "FLAG_POINTER payload makes the shell GC"
        );
    }
}
