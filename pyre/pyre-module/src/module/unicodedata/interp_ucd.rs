//! `pypy/module/unicodedata/interp_ucd.py`: the `UCD` type and the
//! character-database queries.
//!
//! Real implementation backed by the runtime-independent
//! `rustpython-unicode` crate.  The module-level functions read the latest
//! bundled database; `unicodedata.ucd_3_2_0` reads the Unicode 3.2.0 view
//! (used by `stringprep`).  `normalize` / `is_normalized` go through the
//! instance's `Ucd` (`interp_ucd.py UCD.normalize` via `self._unicodedb`), so
//! the 3.2.0 view applies that version's decomposition corrections. `lookup`
//! consults the instance's UCD: the modern view resolves name aliases and
//! named sequences; `ucd_3_2_0` does not.
//!
//! Signatures and error types/messages follow CPython 3.14.
//!
//! Data-version caveat: the pinned crate bundles a newer Unicode release
//! (`unidata_version` reports 17.0.0) than CPython 3.14 (16.0.0), so results
//! differ on code points that release newly assigns (they read as unassigned
//! under 16.0.0), and on two assigned-character cases the crate handles
//! differently: `decomposition` of Hangul LVT syllables yields the two-part
//! `<LV> <T>` form rather than the fully expanded jamo, and `numeric` of
//! vulgar-fraction code points carries f32-rounded values.  These are
//! upstream-crate properties, to reconcile when the pin is revisited.

use pyre_object::*;
use rustpython_unicode::{self as ucd_core, NormalizeForm};
use rustpython_wtf8::{CodePoint, Wtf8, Wtf8Buf};

use pyre_interpreter::PyError;

/// `interp_ucd.py UCD._unicodedb` — the view is a field of the UCD
/// instance, not a constructor the translator would residualize.
/// `legacy` is `W_UCD.legacy`; module callables pass `false` (latest tables).
const UCD_MODERN: ucd_core::Ucd = ucd_core::Ucd::new(true);
const UCD_LEGACY: ucd_core::Ucd = ucd_core::Ucd::new(false);

/// Residual choke: `Ucd::new` is a foreign constructor. The two views
/// are prebuilt consts (`interp_ucd.py` `_unicodedb` field).
#[majit_macros::dont_look_inside]
fn ucd(legacy: bool) -> &'static ucd_core::Ucd {
    if legacy { &UCD_LEGACY } else { &UCD_MODERN }
}

/// Extract the single-code-point argument of a character function.
///
/// `argno` is `Some(1)` for functions that also accept an optional default
/// (the argument clinic numbers those "argument 1"); `None` for single-argument
/// functions.  A non-string argument and a string not exactly one code point
/// long both raise `TypeError`, matching the clinic's converter messages.
fn extract_char(func: &str, argno: Option<u32>, obj: PyObjectRef) -> Result<CodePoint, PyError> {
    let argword = match argno {
        Some(n) => format!("argument {n}"),
        None => "argument".to_string(),
    };
    if !unsafe { is_str(obj) } {
        let ty = pyre_interpreter::baseobjspace::object_functionstr_type_name(obj);
        return Err(PyError::type_error(format!(
            "{func}() {argword} must be a unicode character, not {ty}"
        )));
    }
    let s = unsafe { w_str_get_wtf8(obj) };
    let mut cps = s.code_points();
    if let Some(cp) = cps.next()
        && cps.next().is_none()
    {
        return Ok(cp);
    }
    let n = s.code_points().count();
    Err(PyError::type_error(format!(
        "{func}(): {argword} must be a unicode character, not a string of length {n}"
    )))
}

// Version-sensitive queries take a `Ucd` built from `W_UCD.legacy`
// (`interp_ucd.py` `self._unicodedb`).

fn category_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_str_new_managed(
        db.category(extract_char("category", None, chr)?),
    ))
}

fn bidirectional_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_str_new_managed(db.bidirectional(extract_char(
        "bidirectional",
        None,
        chr,
    )?)))
}

fn east_asian_width_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_str_new_managed(db.east_asian_width(extract_char(
        "east_asian_width",
        None,
        chr,
    )?)))
}

fn combining_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_int_new(
        db.combining(extract_char("combining", None, chr)?) as i64,
    ))
}

fn mirrored_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_int_new(
        db.mirrored(extract_char("mirrored", None, chr)?) as i64
    ))
}

fn decomposition_impl(db: &ucd_core::Ucd, chr: PyObjectRef) -> Result<PyObjectRef, PyError> {
    Ok(w_str_new_managed(&db.decomposition(extract_char(
        "decomposition",
        None,
        chr,
    )?)))
}

fn digit_impl(
    db: &ucd_core::Ucd,
    chr: PyObjectRef,
    default: Option<PyObjectRef>,
) -> Result<PyObjectRef, PyError> {
    let cp = extract_char("digit", Some(1), chr)?;
    match db.digit(cp) {
        Some(v) => Ok(w_int_new(v as i64)),
        None => default.ok_or_else(|| PyError::value_error("not a digit")),
    }
}

fn decimal_impl(
    db: &ucd_core::Ucd,
    chr: PyObjectRef,
    default: Option<PyObjectRef>,
) -> Result<PyObjectRef, PyError> {
    let cp = extract_char("decimal", Some(1), chr)?;
    match db.decimal(cp) {
        Some(v) => Ok(w_int_new(v as i64)),
        None => default.ok_or_else(|| PyError::value_error("not a decimal")),
    }
}

fn numeric_impl(
    db: &ucd_core::Ucd,
    chr: PyObjectRef,
    default: Option<PyObjectRef>,
) -> Result<PyObjectRef, PyError> {
    let cp = extract_char("numeric", Some(1), chr)?;
    match db.numeric(cp) {
        Some(v) => Ok(w_float_new(v)),
        None => default.ok_or_else(|| PyError::value_error("not a numeric character")),
    }
}

/// Short general-category name of an unassigned code point.
const UNASSIGNED_CATEGORY: &str = "Cn";

fn name_impl(
    db: &ucd_core::Ucd,
    chr: PyObjectRef,
    default: Option<PyObjectRef>,
) -> Result<PyObjectRef, PyError> {
    let cp = extract_char("name", Some(1), chr)?;
    // A view has no name for a code point its own release leaves unassigned,
    // so the version's general category gates the name table: `ucd_3_2_0.name`
    // rejects characters assigned after Unicode 3.2.0.
    if db.category(cp) != UNASSIGNED_CATEGORY
        && let Some(name) = cp.to_char().and_then(ucd_core::character_name)
    {
        return Ok(w_str_new_managed(&name));
    }
    default.ok_or_else(|| PyError::value_error("no such name"))
}

// Version-independent queries: `normalize` / `is_normalized` do not depend
// on the database version, so the 3.2.0 instance binds the same callables.
// `lookup` is versioned: aliases and named sequences exist only on the
// modern UCD.

fn lookup_impl(db: &ucd_core::Ucd, name: PyObjectRef) -> Result<PyObjectRef, PyError> {
    if !unsafe { is_str(name) } {
        let ty = pyre_interpreter::baseobjspace::object_functionstr_type_name(name);
        return Err(PyError::type_error(format!(
            "lookup() argument must be str, not {ty}"
        )));
    }
    let name = unsafe { w_str_get_wtf8(name) };
    if let Ok(name) = name.as_str()
        && let Some(found) = db.lookup(name)
    {
        let text = match found {
            ucd_core::LookupResult::Character(ch) => {
                let mut buf = String::with_capacity(ch.len_utf8());
                buf.push(ch);
                buf
            }
            ucd_core::LookupResult::Sequence(seq) => seq.to_string(),
        };
        return Ok(w_str_new_managed(&text));
    }
    let mut msg = Wtf8Buf::from_string("undefined character name '".to_string());
    msg.push_wtf8(name);
    msg.push_str("'");
    Err(PyError::key_error(msg))
}

/// Parse the normalization-form argument (`NFC`/`NFKC`/`NFD`/`NFKD`).
fn normalize_form(func: &str, obj: PyObjectRef) -> Result<NormalizeForm, PyError> {
    if !unsafe { is_str(obj) } {
        let ty = pyre_interpreter::baseobjspace::object_functionstr_type_name(obj);
        return Err(PyError::type_error(format!(
            "{func}() argument 1 must be str, not {ty}"
        )));
    }
    let s = unsafe { w_str_get_wtf8(obj) };
    // `interp_ucd.py UCD.normalize` selects the four forms with an explicit
    // source-order string branch.  Keep that graph shape instead of routing
    // through Rust's generic `FromStr::from_str` + `Result::map_err`, which
    // has no RPython counterpart and hides the useful constant comparisons
    // behind two foreign generic calls.
    if s == "NFC" {
        Ok(NormalizeForm::Nfc)
    } else if s == "NFD" {
        Ok(NormalizeForm::Nfd)
    } else if s == "NFKC" {
        Ok(NormalizeForm::Nfkc)
    } else if s == "NFKD" {
        Ok(NormalizeForm::Nfkd)
    } else {
        Err(PyError::value_error("invalid normalization form"))
    }
}

/// Borrow the string argument to be normalized (`unistr`).
fn normalize_text(func: &str, obj: PyObjectRef) -> Result<&'static Wtf8, PyError> {
    if !unsafe { is_str(obj) } {
        let ty = pyre_interpreter::baseobjspace::object_functionstr_type_name(obj);
        return Err(PyError::type_error(format!(
            "{func}() argument 2 must be str, not {ty}"
        )));
    }
    Ok(unsafe { w_str_get_wtf8(obj) })
}

fn normalize_impl(
    db: &ucd_core::Ucd,
    form: PyObjectRef,
    unistr: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let form = normalize_form("normalize", form)?;
    let text = normalize_text("normalize", unistr)?;
    // interp_ucd.py returns `space.newutf8(content, strlen)` for
    // ASCII.  PyPy's W_UnicodeObject.is_w treats wrappers sharing that UTF-8
    // buffer as identical; returning the exact base str preserves that O(1)
    // identity without copying Pyre's owned Wtf8Buf.  A subclass must still
    // be converted to a base str, just like `space.newutf8`.
    if text.as_bytes().is_ascii()
        && unsafe { pyre_object::is_exact_type(unistr, &pyre_object::STR_TYPE) }
    {
        return Ok(unistr);
    }
    Ok(w_str_from_wtf8_managed(db.normalize(form, text)))
}

fn is_normalized_impl(
    db: &ucd_core::Ucd,
    form: PyObjectRef,
    unistr: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let form = normalize_form("is_normalized", form)?;
    let text = normalize_text("is_normalized", unistr)?;
    Ok(w_bool_from(db.is_normalized(form, text)))
}

/// Cursor for [`W_GraphemeBreakIterator`] (`GraphemePosition` in
/// `iter_graphemes`). `state.advance` reports a boundary *before* the
/// consumed code point.
struct GraphemePosition {
    start: usize,
    start_byte: usize,
    pos: usize,
    pos_byte: usize,
    end: usize,
    end_byte: usize,
    state: ucd_core::grapheme::GraphemeBreakState,
}

/// A grapheme cluster as code-point indices into the parent `str`.
/// Instantiation is refused (`w_type_set_disallow_instantiation`).
#[pyre_interpreter::pyre_class("unicodedata.Segment", cpython_heaptype)]
pub struct W_Segment {
    string: PyObjectRef,
    start: usize,
    end: usize,
    bytes: core::ops::Range<usize>,
}

pub(super) mod segment_class {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_Segment {
        #[getter]
        fn start(&self) -> usize {
            self.start
        }

        #[getter]
        fn end(&self) -> usize {
            self.end
        }

        fn __str__(&self) -> PyObjectRef {
            // `W_UnicodeObject(self._utf8[start:end], length)`: the slice roots its source across the allocation.
            let length = self.end - self.start;
            let utf8 = unsafe { w_str_storage(self.string) };
            let sliced = pyre_object::lowlevel_string::ll_stringslice_startstop(
                utf8,
                self.bytes.start as i64,
                self.bytes.end as i64,
            );
            w_str_from_storage_and_length(sliced, length)
        }

        fn __repr__(&self) -> String {
            format!("<Segment {}:{}>", self.start, self.end)
        }
    }
}

/// Extended-grapheme-cluster iterator over a `str` window.
/// Instantiation is refused (`w_type_set_disallow_instantiation`).
#[pyre_interpreter::pyre_class("unicodedata.GraphemeBreakIterator", cpython_heaptype)]
pub struct W_GraphemeBreakIterator {
    string: PyObjectRef,
    position: GraphemePosition,
}

pub(super) mod grapheme_iter_class {
    use super::*;

    #[pyre_interpreter::pyre_methods]
    impl W_GraphemeBreakIterator {
        fn __iter__(&self, args: &[PyObjectRef]) -> PyObjectRef {
            args[0]
        }

        fn __next__(&mut self) -> Result<PyObjectRef, PyError> {
            grapheme_iter_next(self as *mut W_GraphemeBreakIterator as PyObjectRef)
        }
    }
}

fn grapheme_iter_next(self_obj: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let _ = pyre_object::gc_roots::pin_root(self_obj);
    let self_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    let this =
        W_GraphemeBreakIterator::from_obj(pyre_object::gc_roots::shadow_stack_get(self_slot))
            .expect("GraphemeBreakIterator payload");
    if this.position.start >= this.position.end {
        return Err(PyError::stop_iteration());
    }
    let start = this.position.start;
    let start_byte = this.position.start_byte;
    let scan_byte = this.position.pos_byte;
    let string = pyre_object::gc_roots::pin_root(this.string);
    let string_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    // Pinning `string` may have moved the iterator: read its payload again.
    let this =
        W_GraphemeBreakIterator::from_obj(pyre_object::gc_roots::shadow_stack_get(self_slot))
            .expect("GraphemeBreakIterator payload");
    let wtf8 = unsafe { w_str_get_wtf8(string) };
    let mut points = wtf8[scan_byte..this.position.end_byte]
        .code_point_indices()
        .peekable();
    let (end, end_byte) = loop {
        let Some((offset, point)) = points.next() else {
            this.position.start = this.position.pos;
            this.position.start_byte = this.position.end_byte;
            break (this.position.pos, this.position.end_byte);
        };
        let byte = scan_byte + offset;
        let index = this.position.pos;
        let boundary = this.position.state.advance(point);
        this.position.pos += 1;
        this.position.pos_byte = points
            .peek()
            .map_or(this.position.end_byte, |(offset, _)| scan_byte + offset);
        if boundary {
            this.position.start = index;
            this.position.start_byte = byte;
            break (index, byte);
        }
    };
    let string = pyre_object::gc_roots::shadow_stack_get(string_slot);
    let _ = segment_class::type_object();
    Ok(W_Segment::allocate_stable(W_Segment {
        ob: PyObject {
            ob_type: std::ptr::null(),
            w_class: std::ptr::null_mut(),
        },
        string,
        start,
        end,
        bytes: start_byte..end_byte,
    }))
}

/// Convert `start`/`end` through `__index__` (`space_index` then `int_w`).
fn ssize_index(obj: PyObjectRef, default: i64) -> Result<i64, PyError> {
    if obj.is_null() {
        return Ok(default);
    }
    let mut w_index = pyre_interpreter::baseobjspace::space_index(obj)?;
    pyre_object::with_roots!(w_index => pyre_interpreter::baseobjspace::int_w(w_index))
}

/// Module-level callables. Nested so `#[pyre_function]` companions
/// do not collide with `W_UCD`'s `#[pyre_methods]` wrappers.
pub(super) mod functions {
    use super::*;

    #[pyre_interpreter::pyre_function]
    pub fn category(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        category_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn bidirectional(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        bidirectional_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn east_asian_width(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        east_asian_width_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn combining(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        combining_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn mirrored(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        mirrored_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn decomposition(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        decomposition_impl(ucd(false), chr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn digit(
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        digit_impl(ucd(false), chr, default)
    }

    #[pyre_interpreter::pyre_function]
    pub fn decimal(
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        decimal_impl(ucd(false), chr, default)
    }

    #[pyre_interpreter::pyre_function]
    pub fn numeric(
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        numeric_impl(ucd(false), chr, default)
    }

    #[pyre_interpreter::pyre_function]
    pub fn name(
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        name_impl(ucd(false), chr, default)
    }

    #[pyre_interpreter::pyre_function]
    pub fn lookup(name: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        lookup_impl(ucd(false), name)
    }

    #[pyre_interpreter::pyre_function]
    pub fn normalize(
        form: PyObjectRef,
        unistr: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        normalize_impl(ucd(false), form, unistr)
    }

    #[pyre_interpreter::pyre_function]
    pub fn is_normalized(
        form: PyObjectRef,
        unistr: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        is_normalized_impl(ucd(false), form, unistr)
    }

    /// `unicodedata.isxidstart` — `XID_Start`. A lone surrogate is not a `char`,
    /// so the predicate is false (`CodePoint::to_char`).
    #[pyre_interpreter::pyre_function]
    pub fn isxidstart(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_bool_from(
            extract_char("isxidstart", None, chr)?
                .to_char()
                .map(ucd_core::identifier::is_xid_start)
                .unwrap_or(false),
        ))
    }

    /// `unicodedata.isxidcontinue` — `XID_Continue`. Same lone-surrogate rule as
    /// [`isxidstart`].
    #[pyre_interpreter::pyre_function]
    pub fn isxidcontinue(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_bool_from(
            extract_char("isxidcontinue", None, chr)?
                .to_char()
                .map(ucd_core::identifier::is_xid_continue)
                .unwrap_or(false),
        ))
    }

    /// `unicodedata.block` — the block the character is assigned to
    /// (`unicodedata_block_impl`).
    #[pyre_interpreter::pyre_function]
    pub fn block(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_str_new_managed(ucd_core::data::block(extract_char(
            "block", None, chr,
        )?)))
    }

    #[pyre_interpreter::pyre_function]
    pub fn grapheme_cluster_break(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_str_new_managed(
            ucd_core::grapheme::grapheme_cluster_break(extract_char(
                "grapheme_cluster_break",
                None,
                chr,
            )?),
        ))
    }

    #[pyre_interpreter::pyre_function]
    pub fn indic_conjunct_break(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_str_new_managed(ucd_core::grapheme::indic_conjunct_break(
            extract_char("indic_conjunct_break", None, chr)?,
        )))
    }

    #[pyre_interpreter::pyre_function]
    pub fn extended_pictographic(chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        Ok(w_bool_from(ucd_core::grapheme::extended_pictographic(
            extract_char("extended_pictographic", None, chr)?,
        )))
    }

    /// `unicodedata.iter_graphemes(unistr, start=0, end=sys.maxsize, /)`.
    #[pyre_interpreter::pyre_function]
    pub fn iter_graphemes(
        mut unistr: PyObjectRef,
        start: Option<PyObjectRef>,
        end: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        if !unsafe { is_str(unistr) } {
            let ty = pyre_interpreter::baseobjspace::object_functionstr_type_name(unistr);
            return Err(PyError::type_error(format!(
                "iter_graphemes() argument 1 must be str, not {ty}"
            )));
        }
        let mut start_obj = start.unwrap_or(PY_NULL);
        let mut end_obj = end.unwrap_or(PY_NULL);
        // Convert in argument order, including overflow, before adjusting bounds
        // (`iter_graphemes`).
        let mut start =
            pyre_object::with_roots!(unistr, start_obj, end_obj => ssize_index(start_obj, 0))?;
        let mut end = pyre_object::with_roots!(unistr, end_obj => ssize_index(end_obj, i64::MAX))?;
        let len = unsafe { w_str_len(unistr) } as i64;
        if end > len {
            end = len;
        } else if end < 0 {
            end = (end + len).max(0);
        }
        if start < 0 {
            start = (start + len).max(0);
        }
        let start = start as usize;
        let end = end as usize;
        let len_u = unsafe { w_str_len(unistr) };
        let start_byte = pyre_object::with_roots!(unistr => unsafe { w_str_index_to_byte(unistr, start.min(len_u)) });
        let end_byte = pyre_object::with_roots!(unistr => unsafe { w_str_index_to_byte(unistr, end.min(len_u)) });
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(unistr);
        let unistr_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let _ = grapheme_iter_class::type_object();
        let unistr = pyre_object::gc_roots::shadow_stack_get(unistr_slot);
        Ok(W_GraphemeBreakIterator::allocate_stable(
            W_GraphemeBreakIterator {
                ob: PyObject {
                    ob_type: std::ptr::null(),
                    w_class: std::ptr::null_mut(),
                },
                string: unistr,
                position: GraphemePosition {
                    start,
                    start_byte,
                    pos: start,
                    pos_byte: start_byte,
                    end,
                    end_byte,
                    state: ucd_core::grapheme::GraphemeBreakState::default(),
                },
            },
        ))
    }
}

/// PyPy `interp_ucd.py:UCD` — a Unicode database view whose methods are
/// descriptors on the type, rather than entries in an instance dictionary.
// CPython 3.14 Modules/unicodedata.c:PyInit_unicodedata uses PyType_FromSpec;
// ucd_type_spec carries IMMUTABLETYPE.
#[pyre_interpreter::pyre_class("unicodedata.UCD", cpython_heaptype)]
pub struct W_UCD {
    legacy: bool,
}

#[pyre_interpreter::pyre_methods(doc = "Unicode character database.")]
impl W_UCD {
    fn category(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        category_impl(ucd(self.legacy), chr)
    }
    fn bidirectional(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        bidirectional_impl(ucd(self.legacy), chr)
    }
    fn east_asian_width(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        east_asian_width_impl(ucd(self.legacy), chr)
    }
    fn combining(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        combining_impl(ucd(self.legacy), chr)
    }
    fn mirrored(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        mirrored_impl(ucd(self.legacy), chr)
    }
    fn decomposition(&self, chr: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        decomposition_impl(ucd(self.legacy), chr)
    }
    fn digit(
        &self,
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        digit_impl(ucd(self.legacy), chr, default)
    }
    fn decimal(
        &self,
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        decimal_impl(ucd(self.legacy), chr, default)
    }
    fn numeric(
        &self,
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        numeric_impl(ucd(self.legacy), chr, default)
    }
    fn name(
        &self,
        chr: PyObjectRef,
        default: Option<PyObjectRef>,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        name_impl(ucd(self.legacy), chr, default)
    }
    fn lookup(&self, name: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, PyError> {
        lookup_impl(ucd(self.legacy), name)
    }
    fn normalize(
        &self,
        form: PyObjectRef,
        unistr: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        normalize_impl(ucd(self.legacy), form, unistr)
    }
    fn is_normalized(
        &self,
        form: PyObjectRef,
        unistr: PyObjectRef,
        __slash__: (),
    ) -> Result<PyObjectRef, PyError> {
        is_normalized_impl(ucd(self.legacy), form, unistr)
    }

    #[getter]
    fn unidata_version(&self) -> PyObjectRef {
        w_str_new(if self.legacy {
            ucd_core::UNICODE_VERSION_LEGACY
        } else {
            ucd_core::UNICODE_VERSION
        })
    }
}

/// `interp_ucd.py ucd_3_2_0`: the prebuilt `UCD` instance pinned to the
/// Unicode 3.2.0 database.  The caller roots it before storing it.
pub(super) fn ucd_3_2_0() -> PyObjectRef {
    W_UCD::allocate_stable(W_UCD {
        ob: PyObject {
            ob_type: std::ptr::null(),
            w_class: std::ptr::null_mut(),
        },
        legacy: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ucd_legacy_instance_uses_typed_descriptors() {
        pyre_interpreter::test_hooks::install_hash_hook();
        pyre_interpreter::typedef::init_typeobjects();
        let _ = type_object();
        let obj = W_UCD::allocate_stable(W_UCD {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            legacy: true,
        });
        let category = W_UCD::from_obj(obj)
            .expect("typed UCD instance")
            .category(w_str_new("A"))
            .expect("category");
        assert_eq!(unsafe { w_str_get_wtf8(category) }.to_string(), "Lu");
        assert_eq!(
            unsafe { w_str_get_wtf8(W_UCD::from_obj(obj).unwrap().unidata_version()) }.to_string(),
            "3.2.0"
        );
    }

    #[test]
    fn ucd_legacy_normalize_uses_3_2_decomposition() {
        pyre_interpreter::test_hooks::install_hash_hook();
        pyre_interpreter::typedef::init_typeobjects();
        let _ = type_object();
        let legacy = W_UCD::allocate_stable(W_UCD {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            legacy: true,
        });
        let modern = W_UCD::allocate_stable(W_UCD {
            ob: PyObject {
                ob_type: std::ptr::null(),
                w_class: std::ptr::null_mut(),
            },
            legacy: false,
        });
        // U+1D2C is unassigned in 3.2.0, so the 3.2 view leaves it alone;
        // the current tables compatibility-decompose it to 'A'.
        let nfkd = w_str_new("NFKD");
        let ch = w_str_new("\u{1d2c}");
        let legacy_out = W_UCD::from_obj(legacy)
            .unwrap()
            .normalize(nfkd, ch)
            .expect("legacy normalize");
        let modern_out = W_UCD::from_obj(modern)
            .unwrap()
            .normalize(nfkd, ch)
            .expect("modern normalize");
        assert_eq!(
            unsafe { w_str_get_wtf8(legacy_out) }.to_string(),
            "\u{1d2c}"
        );
        assert_eq!(unsafe { w_str_get_wtf8(modern_out) }.to_string(), "A");
    }
}
