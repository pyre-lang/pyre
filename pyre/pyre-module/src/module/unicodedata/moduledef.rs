//! `pypy/module/unicodedata/moduledef.py` — `class Module(MixedModule)`.
//!
//! Bodies live in `interp_ucd`.

use pyre_object::*;

use super::interp_ucd;

pyre_interpreter::py_module! {
    "unicodedata",
    interpleveldefs: {
        "unidata_version" => w_str_new(rustpython_unicode::UNICODE_VERSION),
    },
    functions: {
        "category"         / 1 = interp_ucd::category,
        "bidirectional"    / 1 = interp_ucd::bidirectional,
        "east_asian_width" / 1 = interp_ucd::east_asian_width,
        "combining"        / 1 = interp_ucd::combining,
        "mirrored"         / 1 = interp_ucd::mirrored,
        "decomposition"    / 1 = interp_ucd::decomposition,
        "digit"            / * = interp_ucd::digit; pyre_interpreter::Signature::new(vec!["chr", "default"], None, None, 0, 2),
        "decimal"          / * = interp_ucd::decimal; pyre_interpreter::Signature::new(vec!["chr", "default"], None, None, 0, 2),
        "numeric"          / * = interp_ucd::numeric; pyre_interpreter::Signature::new(vec!["chr", "default"], None, None, 0, 2),
        "name"             / * = interp_ucd::name; pyre_interpreter::Signature::new(vec!["chr", "default"], None, None, 0, 2),
        "lookup"           / 1 = interp_ucd::lookup,
        "normalize"        / 2 = interp_ucd::normalize,
        "is_normalized"    / 2 = interp_ucd::is_normalized,
        "isxidstart"              / 1 = interp_ucd::isxidstart,
        "isxidcontinue"           / 1 = interp_ucd::isxidcontinue,
        "block"                   / 1 = interp_ucd::block,
        "grapheme_cluster_break"  / 1 = interp_ucd::grapheme_cluster_break,
        "indic_conjunct_break"    / 1 = interp_ucd::indic_conjunct_break,
        "extended_pictographic"   / 1 = interp_ucd::extended_pictographic,
        "iter_graphemes" / * = interp_ucd::iter_graphemes; pyre_interpreter::Signature::new(vec!["unistr", "start", "end"], None, None, 0, 3),
    },
    extra_init: |ns| {
        // `unicodedata.ucd_3_2_0` — a `UCD` instance pinned to the Unicode
        // 3.2.0 database (used by `stringprep`).  Version-sensitive queries
        // the typed UCD instance selects `Ucd::new(false)` while
        // lookup/normalize/is_normalized share version-independent
        // implementations with the module callables.
        // Install the TypeDef before allocation so the generated allocator
        // can stamp the canonical Python class in `w_class`.
        let mut ns = ns;
        let extra_ns_slot = pyre_object::gc_roots::shadow_stack_len();
        ns = pyre_object::gc_roots::pin_root(ns);
        // Optional `default` is a trailing positional (`UCD.digit` /
        // `interp2app._getdefaults`). Omitted slots stay `PY_NULL` so
        // `char_and_default` still distinguishes absence from `None`.
        for name in ["digit", "decimal", "numeric", "name"] {
            if let Some(mut function) = pyre_object::with_roots!(ns => unsafe { pyre_object::w_dict_getitem_str(ns, name) }) {
                function =
                    pyre_interpreter::gateway::function_set_null_positional_defaults(function, 1);
                ns = pyre_object::gc_roots::shadow_stack_get(extra_ns_slot);
                pyre_interpreter::__pyre_store!(ns, name, function);
            }
        }
        if let Some(mut function) = pyre_object::with_roots!(ns => unsafe { pyre_object::w_dict_getitem_str(ns, "iter_graphemes") }) {
            function =
                pyre_interpreter::gateway::function_set_null_positional_defaults(function, 2);
            ns = pyre_object::gc_roots::shadow_stack_get(extra_ns_slot);
            pyre_interpreter::__pyre_store!(ns, "iter_graphemes", function);
        }
        let ucd_type = pyre_object::with_roots!(ns => interp_ucd::type_object());
        // `interp_ucd.py UCD.typedef` declares no `__new__`, so the two
        // database instances the module exports are the only ones that exist;
        // reaching generic allocation would hand back a `UCD` with no
        // database at all.
        unsafe { pyre_object::w_type_set_disallow_instantiation(ucd_type) };
        // `Segment` / `GraphemeBreakIterator` live in module state only;
        // they are not stored as module attributes.
        let segment_type =
            pyre_object::with_roots!(ns => interp_ucd::segment_class::type_object());
        unsafe { pyre_object::w_type_set_disallow_instantiation(segment_type) };
        let grapheme_iter_type =
            pyre_object::with_roots!(ns => interp_ucd::grapheme_iter_class::type_object());
        unsafe { pyre_object::w_type_set_disallow_instantiation(grapheme_iter_type) };
        // Installing the module attribute can allocate; keep the freshly
        // allocated instance rooted until the namespace owns it.
        let mut ucd = pyre_object::with_roots!(ns => interp_ucd::ucd_3_2_0());
        pyre_interpreter::__pyre_store!(ns, "ucd_3_2_0", ucd);
    },
}

/// The GC types this module owns, in `build_gc` registration order.
pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    use pyre_interpreter::importing::{ModuleGcLayout, ModuleGcType};
    use pyre_object::lltype::PyreClassPyTypeOf;
    // `unicodedata.UCD`: an `allocate_stable` type with no inline object
    // payload, so the header `w_class` — which a Python subclass instance points
    // at a managed heap type — is the only edge its marker forwards.
    types.push(ModuleGcType {
        descriptor: <interp_ucd::W_UCD as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    // `unicodedata.Segment` keeps the parent `str` in a traced payload field
    // beside the code-point and byte window.
    types.push(ModuleGcType {
        descriptor: <interp_ucd::W_Segment as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    // `unicodedata.GraphemeBreakIterator` keeps the scanned `str` in a traced
    // payload field beside the break cursor.
    types.push(ModuleGcType {
        descriptor: <interp_ucd::W_GraphemeBreakIterator as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
}
