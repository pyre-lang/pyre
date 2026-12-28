//! Syn-free type-id string classifiers used on the MIR path.
//!
//! These helpers inspect type identities as plain strings (the
//! `array_type_id` / declared-signature strings the codewriter already
//! carries); they parse no `syn` tree.  Their only consumers live in
//! `codewriter::call`.

/// `>` of a `->` token in a fn-pointer spelling, not a generic closer.
pub(crate) fn is_thin_arrow_gt(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&b'>') && i > 0 && bytes[i - 1] == b'-'
}

/// Detect the canonical `Result<T, …>` wrapper and project the inner
/// `T`.  Returns `None` for non-`Result` shapes, for `Result<(), …>`
/// (no transparent type to project), and for malformed inputs.
///
/// The only consumers live in `codewriter::call`.
pub fn transparent_result_ok_type(type_str: &str) -> Option<&str> {
    let trimmed = type_str.trim();
    for prefix in ["Result<", "std::result::Result<", "core::result::Result<"] {
        let Some(inner) = trimmed
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix('>'))
        else {
            continue;
        };
        let ok_type = first_top_level_generic_arg(inner).map(str::trim)?;
        if ok_type == "()" {
            return None;
        }
        return Some(ok_type);
    }
    None
}

/// Return the first comma-delimited top-level generic argument in
/// `args` (`"A, B<C, D>, E"` → `"A"`).  Tracks bracket depth so a
/// nested generic boundary does not confuse the split.
///
/// Used by [`transparent_result_ok_type`].
pub fn first_top_level_generic_arg(args: &str) -> Option<&str> {
    let bytes = args.as_bytes();
    let mut depth = 0usize;
    for (idx, ch) in args.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' if is_thin_arrow_gt(bytes, idx) => {}
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => return Some(&args[..idx]),
            _ => {}
        }
    }
    if args.is_empty() { None } else { Some(args) }
}

/// Whole-argument unsubstituted type-variable marker.
///
/// `charon_type_value_to_ast_string_with` (TypeVar arm) spells a bound
/// parameter as `??TypeVar#{index}` and a bound-index-less node as
/// `??TypeVar`. A TypeVar JSON key used as the argument itself is
/// `TypeVar` or `TypeVar#{index}` (`RangeInclusive::new` Aggregate
/// `types`). The match is the whole argument: a concrete ADT whose name
/// begins with `TypeVar` (`TypeVarPayload`) is not this marker
/// (`bookkeeper.py` `Bookkeeper.getdesc` keys by the class object).
pub fn type_arg_is_unsubstituted_typevar(arg: &str) -> bool {
    let rest = arg.strip_prefix("??").unwrap_or(arg);
    if rest == "TypeVar" {
        return true;
    }
    rest.strip_prefix("TypeVar#")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// True when `arg` or a nested type argument is
/// [`type_arg_is_unsubstituted_typevar`]. Delimiters are the type-string
/// constructors (`<>`, `()`, `[]`, pointers); `#` stays inside
/// `TypeVar#0`.
pub fn type_arg_contains_unsubstituted_typevar(arg: &str) -> bool {
    const DELIMITERS: &[u8] = b"<>,()[]; &*";
    let bytes = arg.as_bytes();
    let mut start = 0;
    for i in 0..=bytes.len() {
        if i == bytes.len() || DELIMITERS.contains(&bytes[i]) {
            if start < i && type_arg_is_unsubstituted_typevar(&arg[start..i]) {
                return true;
            }
            start = i + 1;
        }
    }
    false
}

/// Peel one `*const ` / `*mut ` / `&mut ` / `&` prefix.
pub fn peel_pointer_prefix(ty: &str) -> Option<&str> {
    let t = ty.trim();
    t.strip_prefix("*const ")
        .or_else(|| t.strip_prefix("*mut "))
        .or_else(|| t.strip_prefix("&mut "))
        .or_else(|| t.strip_prefix('&'))
        .map(str::trim)
}

/// The pointer a borrow of a pointer holds: `&*mut T` is `*mut T` and `&&T`
/// is `&T`. A borrow of anything else, and a raw pointer, is unchanged.
pub fn borrowed_pointer_word(ty: &str) -> &str {
    let mut word = ty.trim();
    while word.starts_with('&')
        && let Some(referent) = peel_pointer_prefix(word)
        && peel_pointer_prefix(referent).is_some()
    {
        word = referent;
    }
    word
}

/// Index of `sep` at bracket depth 0. Nested `[]` / `<>` / `()` do not split.
pub fn depth0_sep(spelling: &str, sep: char) -> Option<usize> {
    let bytes = spelling.as_bytes();
    let mut depth = 0usize;
    for (idx, ch) in spelling.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' if is_thin_arrow_gt(bytes, idx) => {}
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

pub use majit_jitcode::codewriter::jtransform::canonical_array_type_id;

/// Headerless ARRAY identity for a fat `Box<[T]>` / `&[T]`.
///
/// `[u8]` / `[i64]` / `[f64]` are length-prefixed GcArray spellings
/// shared with bytes blocks and list items; the fat box's data word has
/// no header, so the index uses the `Vec<T>` identity (`nolength`, item
/// width from `get_type_flag`). Every item type `T` uses that identity:
/// the element buffer is raw.
pub fn fat_box_array_id(spelling: &str) -> Option<String> {
    let spelling = spelling.trim();
    // `Box<[u8]>` does not end at the slice bracket. Take the body of the
    // first `[` … matching `]`. A nested `[[u8]]` body still contains `[`.
    let inner = if spelling.contains('[') {
        let body = bracket_group_body(spelling)?;
        let inner = body.trim();
        if inner.is_empty() || inner.contains(';') || inner.contains('[') {
            return None;
        }
        inner
    } else {
        // Element spelling fallback (`u8`, `String`). A `Vec<T>` identity
        // is already the remapped form.
        let leaf = spelling.rsplit("::").next().unwrap_or(spelling);
        if spelling.is_empty() || leaf.starts_with("Vec<") {
            return None;
        }
        spelling
    };
    Some(format!("Vec<{inner}>"))
}

/// Body of the first bracket group. `Box<[u8]>` → `u8`, `[[u8]]` → `[u8]`.
fn bracket_group_body(spelling: &str) -> Option<&str> {
    let start = spelling.find('[')?;
    let mut depth = 0usize;
    for (offset, ch) in spelling[start..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&spelling[start + 1..start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Decide whether a registered `array_type_id` describes a
/// headerless item-run pointee or a length-prefixed wrapper.  Bare
/// pointers to identifier types address `items[0]` (no length word).
/// `GcArray<T>` / `Ptr(GcArray(T))` carry a length header at offset 0
/// and therefore keep the PyPy default `False`.  A Rust `Vec<T>` is
/// `{cap, ptr, len}`: the buffer pointer is the middle word and the
/// buffer itself has no length header.
///
/// The synthetic ARRAY names `[u8]` / `[str]` / `[i64]` / `[f64]` are
/// the same length-prefixed GcArray identities the front stamps on
/// bytes-block chars, string arrays, and int/float list items. Other
/// `[T]` / `[T; N]` spellings stay headerless — they are item runs,
/// not those wrappers. descr.py get_array_descr: `nolength` is a property of
/// the ARRAY lltype, so one identity never answers both ways.
pub fn nolength_from_array_type_id(array_type_id: Option<&str>) -> bool {
    let Some(s) = array_type_id else {
        return false;
    };
    let mut inner = s.trim();
    while let Some(rest) = peel_pointer_prefix(inner) {
        inner = rest;
    }
    if inner.starts_with('[') && inner.ends_with(']') {
        // Length-prefixed synthetic ARRAY identities. Everything else
        // in `[…]` — `[T; N]`, a headerless item run — has no length
        // word. `[*mut PyObject]` is the published `wrappeditems`
        // layout, the same `GcArray(OBJECTPTR)` as
        // `OBJECT_REF_GCARRAY_TYPE_ID`.
        return !matches!(
            inner,
            "[u8]" | "[str]" | "[i64]" | "[f64]" | "[*mut PyObject]"
        );
    }
    // `{cap, ptr, len}` — the indexed pointer is the buffer, which has
    // no length word. Length lives in the third word of the Vec value.
    // Compare the ADT constructor path (`alloc::vec::Vec`), not a
    // crate-stripped leaf: a qualified type argument (`Vec<module::T>`)
    // still names this declaration.
    if crate::vec_layout::spelling_is_alloc_vec(inner) {
        return true;
    }
    // Length-prefixed wrappers carry `<` (generic) or `(` (paren-style
    // lltype spelling such as `Ptr(GcArray(...))`).  Keep the PyPy
    // default `False` for those — a pointer to a wrapper still
    // dereferences a length header.
    if inner.contains('<') || inner.contains('(') {
        return false;
    }
    // Bare identifier pointee (`*const i64`, `*const Point`) means the
    // pointer addresses items[0] of a primitive / struct item type.
    // A bare identifier with NO pointer prefix is a value-type binding
    // (e.g. an `array_type_id` directly naming a struct that contains
    // an embedded array); preserve the PyPy default `False` for that.
    s.trim() != inner
}

/// `ARRAY._gckind` from a registered array type identity.
///
/// `rewrite_op_getarrayitem` branches on `ARRAY._gckind`, independent of
/// the `nolength` hint: `lltype.GcArray` is `'gc'` even with
/// `_hints['nolength']`; `lltype.Array` / `rffi.CArray` is `'raw'`.
/// An alloc `Vec<T>` identity is the malloc'd item buffer
/// (`jtransform.rs` `rust_vec_item_array` = `rffi.CArray(ITEM)`);
/// `writeanalyze.py` / `effectinfo.py` `consider_array` and
/// `rewrite_op_getarrayitem` both read that ARRAY's `_gckind`. Classify
/// with the same `spelling_is_alloc_vec` predicate as
/// `nolength_from_array_type_id`: a qualified type argument
/// (`Vec<module::T>`) is still this ADT. A headerless `*const T` /
/// `[T; N]` / `[u32]` item-run is `'raw'` as well. Missing identity
/// keeps the `getattr(ARRAY, '_gckind', 'gc')` default.
pub fn gckind_from_array_type_id(array_type_id: Option<&str>) -> crate::model::ArrayGcKind {
    if !nolength_from_array_type_id(array_type_id) {
        return crate::model::ArrayGcKind::Gc;
    }
    crate::model::ArrayGcKind::Raw
}

#[cfg(test)]
mod tests {
    use super::{
        borrowed_pointer_word, canonical_array_type_id, depth0_sep, fat_box_array_id,
        first_top_level_generic_arg, gckind_from_array_type_id, nolength_from_array_type_id,
        peel_pointer_prefix, type_arg_contains_unsubstituted_typevar,
        type_arg_is_unsubstituted_typevar,
    };
    use crate::model::ArrayGcKind;

    #[test]
    fn type_arg_is_unsubstituted_typevar_is_a_whole_argument_marker() {
        assert!(type_arg_is_unsubstituted_typevar("??TypeVar"));
        assert!(type_arg_is_unsubstituted_typevar("??TypeVar#0"));
        assert!(type_arg_is_unsubstituted_typevar("TypeVar"));
        assert!(type_arg_is_unsubstituted_typevar("TypeVar#0"));
        assert!(!type_arg_is_unsubstituted_typevar("TypeVarPayload"));
        assert!(!type_arg_is_unsubstituted_typevar("??TypeVarPayload"));
        assert!(!type_arg_is_unsubstituted_typevar("Holder<TypeVarPayload>"));
        assert!(!type_arg_contains_unsubstituted_typevar(
            "Option<TypeVarPayload>"
        ));
        assert!(type_arg_contains_unsubstituted_typevar(
            "Option<??TypeVar#0>"
        ));
        assert!(type_arg_contains_unsubstituted_typevar(
            "Result<TypeVar, E>"
        ));
    }

    #[test]
    fn peel_pointer_prefix_strips_one_raw_or_ref_prefix() {
        assert_eq!(peel_pointer_prefix("*mut T"), Some("T"));
        assert_eq!(peel_pointer_prefix("*const T"), Some("T"));
        assert_eq!(peel_pointer_prefix("&mut T"), Some("T"));
        assert_eq!(peel_pointer_prefix("&T"), Some("T"));
        assert_eq!(peel_pointer_prefix("T"), None);
        assert_eq!(peel_pointer_prefix("Box<T>"), None);
    }

    #[test]
    fn borrowed_pointer_word_drops_borrows_of_a_pointer() {
        assert_eq!(borrowed_pointer_word("&*mut T"), "*mut T");
        assert_eq!(borrowed_pointer_word("&mut *const T"), "*const T");
        assert_eq!(borrowed_pointer_word("&&T"), "&T");
        assert_eq!(borrowed_pointer_word("&T"), "&T");
        assert_eq!(borrowed_pointer_word("*mut *mut T"), "*mut *mut T");
        assert_eq!(borrowed_pointer_word("&*mut *mut T"), "*mut *mut T");
    }

    #[test]
    fn fat_box_slice_uses_the_headerless_vec_identity() {
        assert_eq!(fat_box_array_id("[u8]").as_deref(), Some("Vec<u8>"));
        assert_eq!(fat_box_array_id("Box<[u8]>").as_deref(), Some("Vec<u8>"));
        assert_eq!(
            fat_box_array_id("alloc::boxed::Box<[u8]>").as_deref(),
            Some("Vec<u8>")
        );
        assert_eq!(fat_box_array_id("&[i64]").as_deref(), Some("Vec<i64>"));
        assert_eq!(fat_box_array_id("u8").as_deref(), Some("Vec<u8>"));
        assert_eq!(
            fat_box_array_id("Box<[String]>").as_deref(),
            Some("Vec<String>")
        );
        assert_eq!(fat_box_array_id("[str]").as_deref(), Some("Vec<str>"));
        assert_eq!(fat_box_array_id("String").as_deref(), Some("Vec<String>"));
        assert_eq!(
            fat_box_array_id("[ConstantData]").as_deref(),
            Some("Vec<ConstantData>")
        );
        assert_eq!(fat_box_array_id("Vec<String>"), None);
        assert_eq!(fat_box_array_id("[u8; 4]"), None);
        assert_eq!(fat_box_array_id("Box<[u8; 4]>"), None);
        assert_eq!(fat_box_array_id("[[u8]]"), None);
        let u8_id = fat_box_array_id("Box<[u8]>").expect("u8 fat box");
        let u8_elem = crate::codewriter::call::extract_element_type_from_str(&u8_id)
            .expect("CArray item spelling");
        assert_eq!(
            crate::codewriter::call::get_type_flag(&u8_elem, &std::collections::HashSet::new()).2,
            1
        );
        assert!(nolength_from_array_type_id(Some("Vec<u8>")));
        assert!(nolength_from_array_type_id(Some("Vec<String>")));
        assert!(!nolength_from_array_type_id(Some("[u8]")));
        assert_eq!(gckind_from_array_type_id(Some("Vec<u8>")), ArrayGcKind::Raw);
        assert_eq!(gckind_from_array_type_id(Some("[u8]")), ArrayGcKind::Gc);
        assert_eq!(
            gckind_from_array_type_id(Some("*const i64")),
            ArrayGcKind::Raw
        );
        assert_eq!(
            gckind_from_array_type_id(Some("[i64; 4]")),
            ArrayGcKind::Raw
        );
        assert_eq!(gckind_from_array_type_id(None), ArrayGcKind::Gc);
    }

    #[test]
    fn synthetic_gcarray_spellings_are_length_prefixed() {
        for id in [
            "[u8]",
            "[str]",
            "[i64]",
            "[f64]",
            "[*mut PyObject]",
            "&[u8]",
            "GcArray<i64>",
            "GcArray<rordereddict_entries::Entry>",
            "majit::object_ref_gcarray",
        ] {
            assert!(
                !nolength_from_array_type_id(Some(id)),
                "{id} must share one length-prefixed descr"
            );
        }
    }

    #[test]
    fn rust_vec_buffer_has_no_length_header() {
        for id in [
            "Vec<u8>",
            "alloc::vec::Vec<u8>",
            "&mut Vec<i64>",
            "Vec<module::marshal::Rooted>",
            "vec::Vec<module::marshal::Rooted>",
        ] {
            assert!(
                nolength_from_array_type_id(Some(id)),
                "{id} indexes a headerless buffer"
            );
            assert_eq!(
                gckind_from_array_type_id(Some(id)),
                ArrayGcKind::Raw,
                "{id} is rffi.CArray (malloc item buffer, no GC header)"
            );
        }
    }

    #[test]
    fn fixed_size_and_bare_item_pointers_are_headerless() {
        for id in [
            "[i64;4]",
            "[i64; 4]",
            "[rordereddict_entries::Entry]",
            "*const i64",
            "*mut Point",
        ] {
            assert!(
                nolength_from_array_type_id(Some(id)),
                "{id} has no length header"
            );
            assert_eq!(
                gckind_from_array_type_id(Some(id)),
                ArrayGcKind::Raw,
                "{id} is lltype.Array"
            );
        }
    }

    #[test]
    fn i64_and_f64_spellings_share_one_canonical_identity() {
        assert_eq!(canonical_array_type_id("[i64]").as_ref(), "GcArray<i64>");
        assert_eq!(
            canonical_array_type_id("GcArray<i64>").as_ref(),
            "GcArray<i64>"
        );
        assert_eq!(canonical_array_type_id("[f64]").as_ref(), "GcArray<f64>");
        assert_eq!(
            canonical_array_type_id("GcArray<f64>").as_ref(),
            "GcArray<f64>"
        );
        assert_eq!(canonical_array_type_id("[u32]").as_ref(), "[u32]");
        assert_eq!(
            canonical_array_type_id("[*mut PyObject]").as_ref(),
            "majit::object_ref_gcarray"
        );
        // `[str]` is `rlist.py` `get_itemarray_lowleveltype` after
        // `rmodel.externalvsinternal(..., gcref=True)`: `GcArray(GCREF)`.
        // `get_type_id` / `get_array_descr` key that ARRAY once, the same
        // key as `[*mut PyObject]`. The literal `GcArray<GCREF>` is not
        // emitted; `try_array_type_id_of_lltype` spells the gc-pointer
        // ARRAY as `LIST_OBJ_ITEMS_ARRAY`.
        assert_eq!(
            canonical_array_type_id("[str]").as_ref(),
            "majit::object_ref_gcarray"
        );
        assert_eq!(
            canonical_array_type_id("GcArray<GCREF>").as_ref(),
            "GcArray<GCREF>"
        );
        assert_eq!(
            canonical_array_type_id("majit::object_ref_gcarray").as_ref(),
            "majit::object_ref_gcarray"
        );
        assert_eq!(depth0_sep("a;b<c;d>;e", ';'), Some(1));
        assert_eq!(depth0_sep("[u8; 4];2", ';'), Some(7));
    }

    #[test]
    fn generic_args_first_keeps_return_arrow() {
        assert_eq!(
            first_top_level_generic_arg("fn() -> u8, E"),
            Some("fn() -> u8")
        );
        assert_eq!(
            first_top_level_generic_arg("Foo<fn() -> Bar, Baz>, Q"),
            Some("Foo<fn() -> Bar, Baz>")
        );
    }

    #[test]
    fn depth0_sep_ignores_return_arrow() {
        assert_eq!(depth0_sep("Foo<fn() -> Bar, Baz>", ','), None);
        let spelling = "fn() -> Foo, Bar";
        assert_eq!(depth0_sep(spelling, ','), spelling.find(','));
    }
}
