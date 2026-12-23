//! Data-pointer and length offsets of a fat pointer (`Box<[T]>`, `Box<str>`,
//! `Box<dyn Trait>`).
//!
//! The two words are the data address and the metadata. Charon does not
//! record that split, and a `Vec<T>`'s `(capacity, pointer, length)` order
//! is a different value. The word index is measured on the host the way
//! [`crate::vec_layout`] measures `Vec`; the byte offset is that index
//! times [`crate::layout::target_word_size`].

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FatPtrLayout {
    pub data_offset: usize,
    pub len_offset: usize,
}

impl FatPtrLayout {
    /// Index of the metadata (`true`) or data (`false`) word in the
    /// two-word fat value `two_word_fat_struct` / `dyn_fat_field_annotation`
    /// spell as a tuple. `rtuple.py` `rtype_getitem` uses this index.
    pub fn word_index(self, metadata: bool) -> i64 {
        let len_first = self.len_offset < self.data_offset;
        match (metadata, len_first) {
            (true, true) | (false, false) => 0,
            (true, false) | (false, true) => 1,
        }
    }
}

pub fn probe() -> FatPtrLayout {
    static CELL: OnceLock<FatPtrLayout> = OnceLock::new();
    *CELL.get_or_init(|| layout_for_word(crate::layout::target_word_size()))
}

/// Fat-pointer component offsets for a target whose pointer is `word` bytes.
pub fn layout_for_word(word: usize) -> FatPtrLayout {
    let (data_index, len_index) = component_indices();
    FatPtrLayout {
        data_offset: data_index * word,
        len_offset: len_index * word,
    }
}

/// `&dyn Trait` / `&mut dyn Trait` / `Box<dyn Trait>` occupy two words:
/// the data pointer and the vtable (metadata) pointer.
///
/// `get_type_flag` uses this arm. Raw `*mut dyn` / `Option<*mut dyn>` stay
/// off it: those spellings are two-word `lltype.Struct` fields in the
/// bookkeeper, not FLAG_POINTER descrs of size two words.
///
/// A lifetime on the reference (`&'static dyn DictStrategy`) is the same
/// two-word value: [`pointer_pointee`] strips it the way `spelling_is_fat_ptr`
/// already does. `Arc<dyn Trait>` / `Rc<dyn Trait>` are the same two-word
/// fat value.
pub fn spelling_is_dyn_fat_ptr(s: &str) -> bool {
    let s = s.trim();
    if s.starts_with("*const ") || s.starts_with("*mut ") {
        return false;
    }
    if let Some(inner) = wrapper_inner(s, &["Box", "Arc", "Rc"]) {
        return is_dyn_pointee(inner);
    }
    if pointer_pointee(s).is_some_and(is_dyn_pointee) {
        return true;
    }
    // Layout rows may spell a `&dyn Trait` field as the pointee after
    // `charon_dyn_trait_to_ast_string` (`dyn DictStrategy`): the field is
    // still the two-word fat pointer.
    is_dyn_pointee(s)
}

/// Fat-dyn *field value*: the two-word pair [`spelling_is_dyn_fat_ptr`]
/// already accepts, plus a raw `*const dyn Trait` / `*mut dyn Trait`
/// field. Layout of those fields is `two_word_fat_struct`; the annotator
/// follows that type (`llannotation.py` `lltype_to_annotation`;
/// `rptr.py` `PtrRepr.rtype_getattr`).
///
/// [`spelling_is_dyn_fat_ptr`] stays the `get_type_flag` FLAG_POINTER
/// arm and still rejects raw spellings (those are FLAG_STRUCT fields).
/// `Option<*mut dyn Trait>` is not this predicate.
pub fn spelling_is_dyn_fat_field(s: &str) -> bool {
    if spelling_is_dyn_fat_ptr(s) {
        return true;
    }
    let s = s.trim();
    let Some(rest) = s
        .strip_prefix("*const ")
        .or_else(|| s.strip_prefix("*mut "))
    else {
        return false;
    };
    is_dyn_pointee(rest)
}

/// A pointer to an unsized pointee (`dyn Trait`, `[T]`, `str`) is two
/// words: data then metadata (`lltype` models that as a struct).
/// `Option` of a leftover-F1 / window slice keeps that two-word value.
/// `Option<&str>` is one `Ptr(STR)` word (`rstr.py` `STR`).
pub fn spelling_is_fat_ptr(s: &str) -> bool {
    !spelling_is_option_of_shared_str_ref(s) && unsized_pointee(s).is_some()
}

/// Payload of a `Cell<T>` / `UnsafeCell<T>` field. Both are
/// `repr(transparent)` over `T`; lltype has no cell. A pointer or
/// reference to a cell is the pointer field, not the payload.
pub fn peel_transparent_cell_spelling(s: &str) -> &str {
    let mut s = s.trim();
    if s.starts_with('*') || s.starts_with('&') {
        return s;
    }
    while let Some((head, _)) = s.split_once('<') {
        if !is_transparent_cell_path(head.trim()) {
            break;
        }
        match wrapper_inner(s, &["Cell", "UnsafeCell"]) {
            Some(inner) => s = inner,
            None => break,
        }
    }
    s
}

/// `core::cell::Cell` / `core::cell::UnsafeCell`, or the bare leaf a field
/// spelling carries. A same-named type of another module is an ordinary
/// struct with fields of its own.
pub(crate) fn is_transparent_cell_path(path: &str) -> bool {
    matches!(
        path,
        "Cell"
            | "UnsafeCell"
            | "core::cell::Cell"
            | "core::cell::UnsafeCell"
            | "std::cell::Cell"
            | "std::cell::UnsafeCell"
    )
}

/// Exclusive `&mut [T]` / `&mut str` (and `Option` of those). Those are
/// two-word fat values in Rust; the translator models them as a list
/// header (`tyref_is_u8_list` / `rlist.py`), not the F1 pair ABI.
fn spelling_is_mut_unsized_ref(s: &str) -> bool {
    let inner = wrapper_inner(s, &["Option"]).unwrap_or(s.trim());
    let Some(rest) = inner.strip_prefix("&mut ") else {
        return false;
    };
    is_unsized_pointee(rest.trim())
}

/// Bare `&str` / `&'a str` is one `Ptr(STR)` word (`rstr.py` `STR` /
/// `StringRepr`). `Box<str>` / `NonNull<str>` / `*const str` keep two
/// words: `pointer_pointee` peels `NonNull`, so the wrapper list must
/// refuse it here.
pub fn spelling_is_w1_str_ref(s: &str) -> bool {
    let s = s.trim();
    if wrapper_inner(s, &["Option", "Box", "Arc", "Rc", "NonNull"]).is_some() {
        return false;
    }
    if s.starts_with("*const ") || s.starts_with("*mut ") || s.starts_with("&mut ") {
        return false;
    }
    pointer_pointee(s).is_some_and(|p| p.trim() == "str")
}

/// `Option<&str>` / `Option<&'a str>` / Charon-peeled `Option<str>` is
/// one `Ptr(STR)` word (`tyref_is_option_of_w1_str`). Does not peel
/// `Box` / `Arc` / `Rc` / `NonNull` and does not suffix-match `::str`,
/// so `Option<Box<str>>` / `Option<NonNull<str>>` stay two-word F1.
pub fn spelling_is_option_of_shared_str_ref(s: &str) -> bool {
    let Some(inner) = wrapper_inner(s, &["Option"]) else {
        return false;
    };
    let inner = inner.trim();
    if wrapper_inner(inner, &["Box", "Arc", "Rc", "NonNull"]).is_some() {
        return false;
    }
    inner == "str" || spelling_is_w1_str_ref(inner)
}

/// F1 fat-pointer field storage: a two-word slice/str fat (`&[T]`,
/// `*const [T]`, `*mut [T]`, `Box<[T]>`, `Box<str>`, `Option<&[T]>`),
/// including a transparent `Cell` / `UnsafeCell` wrapper. Bare `&str`
/// and `Option<&str>` are W1 STR. Dyn fat (`&dyn`, `Box<dyn>`,
/// `*const dyn`) is F2 and is not this predicate.
/// `rtuple.py` `TupleRepr.getitem_internal` / `rtype_getitem` reads
/// `two_word_fat_struct` one item at a time.
pub fn spelling_is_f1_fat_field(s: &str) -> bool {
    let s = peel_transparent_cell_spelling(s);
    spelling_is_fat_ptr(s)
        && !spelling_is_dyn_fat_field(s)
        && !spelling_is_mut_unsized_ref(s)
        && !spelling_is_w1_str_ref(s)
        && !spelling_is_option_of_shared_str_ref(s)
}

/// Charon field spelling of a shared `&[u8]` after `Ref` is peeled to
/// the referent (`charon_type_value_to_ast_string`). No field holds an
/// unsized slice by value (`spelling_pair_field_kind`).
pub fn spelling_is_peeled_u8_window(s: &str) -> bool {
    let s = peel_transparent_cell_spelling(s).trim();
    s == "[u8]" || s == "Slice<u8>"
}

/// Charon field spelling of `&[T]` after `Ref` is peeled (`[T]` /
/// `Slice<T>`). Not `str` (W1 `Ptr(STR)`) and not `dyn` (F2).
/// `[u8]` is the window referent [`spelling_is_peeled_u8_window`].
pub fn spelling_is_peeled_f1_slice(s: &str) -> bool {
    let s = peel_transparent_cell_spelling(s).trim();
    if spelling_is_peeled_u8_window(s) || s == "str" || s.ends_with("::str") || is_dyn_pointee(s) {
        return false;
    }
    if s.starts_with("Slice<") && s.ends_with('>') {
        return true;
    }
    is_unsized_pointee(s) && s.starts_with('[')
}

/// Field spelling whose jitcode ops are `FatData` then `FatLen` of
/// `two_word_fat_struct` (`rtuple.py` `TupleRepr.getitem_internal` /
/// `rtype_getitem`). F1 storage, Charon-peeled `[T]` / `Slice<T>` (and
/// `Option` of those), including the `&[u8]` window. A `[PyObjectRef]`
/// / `Slice<*mut PyObject>` field is one GcArray word.
pub fn spelling_is_f1_item_ops(s: &str) -> bool {
    let s = peel_transparent_cell_spelling(s).trim();
    // A slice of object pointers is one GcArray word. An owned
    // `Box<[PyObjectRef]>` / `Arc` / `Rc` of that slice is
    // `two_word_fat_struct` (`fat_box_field_lltype`).
    if f1_slice_item(s).is_some_and(object_pointer_item_spelling) {
        let inner = wrapper_inner(s, &["Option"]).unwrap_or(s);
        if wrapper_inner(inner, &["Box", "Arc", "Rc"]).is_none() {
            return false;
        }
    }
    if spelling_is_f1_fat_field(s)
        || spelling_is_peeled_u8_window(s)
        || spelling_is_peeled_f1_slice(s)
    {
        return true;
    }
    wrapper_inner(s, &["Option"]).is_some_and(|inner| {
        spelling_is_peeled_u8_window(inner) || spelling_is_peeled_f1_slice(inner)
    })
}

/// Item class of a slice, the part of its declared type that decides
/// whether the items are GC-managed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceItem {
    /// An item with a GC Repr of its own: an rstr `STR`, an object pointer,
    /// or an instance that contains one (`rlist.py`: a GcArray of `Ptr`s).
    ListInterned,
    /// `u8`.
    Byte,
    /// A one-word item of a harvested pair slice (`i64`, `usize`, `f64`,
    /// `*const T`; `majit_ir::rvec::VecItemKind`).
    Word,
    /// Any other item, inline in memory the GC does not move.
    Raw,
}

/// Representation of a slice value (`rmodel.py` `getrepr`: one Repr per
/// annotation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceRepr {
    /// One GcArray `Ref`; the length is the array's (`rlist.py`
    /// `FixedSizeListRepr`).
    List,
    /// Shared `&[u8]`: `{data: CCHARP, len}` (`rffi.get_nonmovingbuffer`).
    Window,
    /// Data and length words whose slot is annotated as the `SomeList` of
    /// its items: the length is the list's.
    ListPair,
    /// `{data: Address, len}`: a `rffi.py` `CArrayPtr` with its length.
    AddressPair,
}

/// The one representation of a slice with item class `item`. `shared` is
/// a borrowed `&[T]` / `*const [T]`; an owned `Box<[T]>` is not shared.
pub(crate) fn slice_repr(item: SliceItem, shared: bool) -> SliceRepr {
    match item {
        SliceItem::ListInterned => SliceRepr::List,
        SliceItem::Byte if shared => SliceRepr::Window,
        SliceItem::Byte => SliceRepr::ListPair,
        SliceItem::Word if shared => SliceRepr::ListPair,
        SliceItem::Word | SliceItem::Raw => SliceRepr::AddressPair,
    }
}

/// [`SliceItem`] of a slice spelling ([`f1_slice_item`]).
pub(crate) fn spelling_slice_item(s: &str) -> Option<SliceItem> {
    let item = f1_slice_item(s)?;
    let list_interned = crate::front::mir::is_str_family_class_root(item)
        || spelling_is_w1_str_ref(item)
        || object_pointer_item_spelling(wrapper_inner(item, &["Option"]).unwrap_or(item).trim());
    Some(if list_interned {
        SliceItem::ListInterned
    } else if item == "u8" {
        SliceItem::Byte
    } else if majit_ir::rvec::vec_item_kind_for_spelling(item, crate::layout::target_word_size())
        .is_some()
    {
        SliceItem::Word
    } else {
        SliceItem::Raw
    })
}

/// [`slice_repr`] of a declared-type spelling. `None` for a type that is
/// not a slice pointer (`str`, `dyn Trait`, `[T; N]`, `&&[T]`), for a bare
/// `[T]`, whose pointer is unknown, and for the exclusive `&mut [T]` /
/// `*mut [T]`, which is a list header.
pub(crate) fn spelling_slice_repr(s: &str) -> Option<SliceRepr> {
    let s = peel_transparent_cell_spelling(s);
    let inner = wrapper_inner(s, &["Option"]).unwrap_or(s).trim();
    if inner.starts_with("&mut ") || inner.starts_with("*mut ") {
        return None;
    }
    pointer_pointee(inner)?;
    let item = spelling_slice_item(inner)?;
    let owned = wrapper_inner(inner, &["Box", "Arc", "Rc"]).is_some();
    Some(slice_repr(item, !owned))
}

/// `PyObjectRef` / `*mut PyObject` / `*const PyObject`: the item of the
/// length-prefixed object array, not of a `(ptr, len)` pair.
pub(crate) fn object_pointer_item_spelling(item: &str) -> bool {
    let item = item.trim();
    if item == "PyObjectRef" || item.ends_with("::PyObjectRef") {
        return true;
    }
    let Some(pointee) = item
        .strip_prefix("*mut ")
        .or_else(|| item.strip_prefix("*const "))
    else {
        return false;
    };
    let pointee = pointee.trim();
    pointee == "PyObject" || pointee.ends_with("::PyObject")
}

/// Item of `&[T]` / `Box<[T]>` / `[T]` / `Slice<T>` (and `Option` of
/// those). `[T; N]` is not a slice.
pub(crate) fn f1_slice_item(s: &str) -> Option<&str> {
    let s = peel_transparent_cell_spelling(s).trim();
    let s = wrapper_inner(s, &["Option"]).unwrap_or(s);
    let s = pointer_pointee(s).unwrap_or(s).trim();
    if let Some(body) = s
        .strip_prefix("Slice<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        return Some(body.trim());
    }
    s.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .filter(|body| !has_top_level_semicolon(body))
        .map(str::trim)
}

fn unsized_pointee(s: &str) -> Option<&str> {
    let s = s.trim();
    let inner = wrapper_inner(s, &["Option"]).unwrap_or(s);
    let pointee = pointer_pointee(inner)?;
    is_unsized_pointee(pointee).then_some(pointee)
}

pub(crate) fn wrapper_inner<'a>(s: &'a str, leaves: &[&str]) -> Option<&'a str> {
    let (head, rest) = s.split_once('<')?;
    if !rest.ends_with('>') {
        return None;
    }
    let leaf = head.trim().rsplit("::").next().unwrap_or(head.trim());
    if !leaves.contains(&leaf) {
        return None;
    }
    let inner = &rest[..rest.len() - 1];
    if top_level_comma(inner) {
        return None;
    }
    Some(inner.trim())
}

/// Pointee of a one-word pointer spelling: `*const T` / `*mut T` /
/// `&mut T` / `&T` / `Box<T>` / `Arc<T>` / `Rc<T>` / `NonNull<T>` /
/// `AtomicPtr<T>` (qualified paths included). Fat spellings still
/// peel; the caller declines them with [`spelling_is_fat_ptr`].
pub(crate) fn pointer_pointee(s: &str) -> Option<&str> {
    let s = s.trim();
    if let Some(rest) = s
        .strip_prefix("*const ")
        .or_else(|| s.strip_prefix("*mut "))
    {
        return Some(rest.trim());
    }
    if let Some(rest) = s.strip_prefix("&mut ") {
        return Some(rest.trim());
    }
    if let Some(rest) = s.strip_prefix('&') {
        let rest = rest.trim();
        if let Some(after_life) = rest.strip_prefix('\'') {
            return Some(
                after_life
                    .split_once(char::is_whitespace)
                    .map(|(_, rhs)| rhs.trim())
                    .unwrap_or(after_life),
            );
        }
        return Some(rest);
    }
    wrapper_inner(s, &["Box", "NonNull", "Arc", "Rc", "AtomicPtr"])
}

/// Pointee of a fat `&dyn Trait`. Charon's DynTrait fallback
/// (`charon_dyn_trait_to_ast_string`) emits `"dyn"` when the trait id is
/// unresolved; `tyref_to_field_layout_string` then keeps the `&` as
/// `"&dyn"`. Both are `two_word_fat_struct`.
fn is_dyn_pointee(inner: &str) -> bool {
    let inner = inner.trim();
    inner == "dyn" || inner.starts_with("dyn ") || inner.starts_with("(dyn ")
}

/// `(char, depth)` over a type spelling. `depth` is the nesting `step`
/// reports before `char` (`1` opens, `-1` closes).
///
/// The `>` of a `->` return arrow is not yielded and does not change
/// depth. It is not a closing `<`; counting it drops the surrounding
/// brackets one level early (`[fn() -> u8; N]`, `fn(A) -> B<C, D>`).
fn bracket_depth<F>(s: &str, step: F) -> BracketDepth<'_, F>
where
    F: Fn(char) -> i32,
{
    BracketDepth {
        chars: s.chars(),
        depth: 0,
        prev_dash: false,
        step,
    }
}

struct BracketDepth<'a, F> {
    chars: std::str::Chars<'a>,
    depth: usize,
    prev_dash: bool,
    step: F,
}

impl<F> Iterator for BracketDepth<'_, F>
where
    F: Fn(char) -> i32,
{
    type Item = (char, usize);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let ch = self.chars.next()?;
            if self.prev_dash && ch == '>' {
                self.prev_dash = false;
                continue;
            }
            self.prev_dash = ch == '-';
            let depth = self.depth;
            match (self.step)(ch) {
                1 => self.depth += 1,
                -1 => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
            return Some((ch, depth));
        }
    }
}

fn is_unsized_pointee(inner: &str) -> bool {
    let inner = inner.trim();
    if inner == "str" || inner.ends_with("::str") || is_dyn_pointee(inner) {
        return true;
    }
    inner
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .is_some_and(|body| !has_top_level_semicolon(body))
}

/// `[T; N]`: a sized array. A semicolon inside the element
/// (`[[u16; 4]]`) does not make the outer pointee sized. `()`, `[]`, and
/// `<>` can each wrap that element.
fn has_top_level_semicolon(body: &str) -> bool {
    bracket_depth(body, |ch| match ch {
        '[' | '(' | '<' => 1,
        ']' | ')' | '>' => -1,
        _ => 0,
    })
    .any(|(ch, depth)| ch == ';' && depth == 0)
}

/// A comma that is not nested in `<…>` / `(…)` / `[…]` is a second generic
/// argument (`Box<T, A>`). A comma inside a slice or tuple
/// (`Box<[(T, U)]>`) is still one type argument: that spelling is the
/// unsized pointee [`spelling_is_fat_ptr`] already names. The `>` of a
/// `->` return arrow does not close a level ([`bracket_depth`]).
fn top_level_comma(s: &str) -> bool {
    bracket_depth(s, |ch| match ch {
        '<' | '(' | '[' => 1,
        '>' | ')' | ']' => -1,
        _ => 0,
    })
    .any(|(ch, depth)| ch == ',' && depth == 0)
}

fn component_indices() -> (usize, usize) {
    static CELL: OnceLock<(usize, usize)> = OnceLock::new();
    *CELL.get_or_init(measure_indices)
}

fn measure_indices() -> (usize, usize) {
    const WORD: usize = std::mem::size_of::<usize>();
    const {
        assert!(std::mem::size_of::<Box<[u8]>>() == 2 * WORD);
        assert!(std::mem::align_of::<Box<[u8]>>() == WORD);
    }
    let sample: Box<[u8]> = vec![1u8, 2, 3, 4, 5].into_boxed_slice();
    assert_ne!(sample.len(), sample.as_ptr() as usize);
    let words =
        unsafe { std::slice::from_raw_parts((&sample as *const Box<[u8]>).cast::<usize>(), 2) };
    let data = sample.as_ptr() as usize;
    let len = sample.len();
    let mut data_index = None;
    let mut len_index = None;
    for (index, word) in words.iter().copied().enumerate() {
        if word == data {
            data_index = Some(index);
        } else if word == len {
            len_index = Some(index);
        }
    }
    let data_index = data_index.expect("fat-pointer data word");
    let len_index = len_index.expect("fat-pointer length word");
    assert_ne!(data_index, len_index);
    (data_index, len_index)
}

#[cfg(test)]
mod tests {
    use super::layout_for_word;

    /// Any number of `core::cell` wrappers keeps the payload's storage; a
    /// type of another module that is named `Cell` is not a wrapper.
    #[test]
    fn cell_wrappers_are_core_cell_types_at_any_depth() {
        let nested = format!("{}&[u32]{}", "Cell<".repeat(6), ">".repeat(6));
        for spelling in [
            nested.as_str(),
            "core::cell::UnsafeCell<&[u32]>",
            "Cell<core::cell::Cell<&[u32]>>",
        ] {
            assert_eq!(
                super::peel_transparent_cell_spelling(spelling),
                "&[u32]",
                "{spelling}"
            );
            assert!(super::spelling_is_f1_fat_field(spelling), "{spelling}");
        }
        let other = "fixture::Cell<&[u32]>";
        assert_eq!(super::peel_transparent_cell_spelling(other), other);
        assert!(!super::spelling_is_f1_fat_field(other));
    }

    #[test]
    fn dyn_trait_spellings_are_fat() {
        assert!(super::spelling_is_dyn_fat_ptr("&dyn"));
        assert!(super::spelling_is_dyn_fat_ptr("&dyn Storage"));
        assert!(super::spelling_is_dyn_fat_ptr("&mut dyn Storage"));
        assert!(super::spelling_is_dyn_fat_ptr("Box<dyn Storage>"));
        assert!(super::spelling_is_dyn_fat_ptr("&'static dyn DictStrategy"));
        assert!(super::spelling_is_dyn_fat_ptr("&'a dyn Storage"));
        assert!(super::spelling_is_dyn_fat_ptr("dyn DictStrategy"));
        assert!(super::spelling_is_dyn_fat_ptr("dyn"));
        assert!(super::spelling_is_dyn_fat_ptr("&dyn"));
        assert!(super::spelling_is_dyn_fat_ptr("Box<dyn>"));
        assert!(super::spelling_is_dyn_fat_ptr("&'static dyn"));
        assert!(!super::spelling_is_dyn_fat_ptr("*mut dyn Storage"));
        assert!(!super::spelling_is_dyn_fat_ptr(
            "Option<*mut dyn AsyncActionOps>"
        ));
        assert!(!super::spelling_is_dyn_fat_ptr("&Holder"));
        assert!(!super::spelling_is_dyn_fat_ptr("Box<Holder>"));
    }

    #[test]
    fn dyn_fat_field_spellings_include_raw_pointers() {
        assert!(super::spelling_is_dyn_fat_field("&dyn Storage"));
        assert!(super::spelling_is_dyn_fat_field("Box<dyn Storage>"));
        assert!(super::spelling_is_dyn_fat_field("*const dyn Trait"));
        assert!(super::spelling_is_dyn_fat_field("*mut dyn Storage"));
        assert!(super::spelling_is_dyn_fat_field("*const dyn"));
        assert!(!super::spelling_is_dyn_fat_field(
            "Option<*mut dyn AsyncActionOps>"
        ));
        assert!(!super::spelling_is_dyn_fat_field("&[i64]"));
        assert!(!super::spelling_is_dyn_fat_field("*mut Holder"));
    }

    #[test]
    fn slice_repr_of_declared_types() {
        use super::SliceRepr::{AddressPair, List, ListPair, Window};
        for (spelling, expected) in [
            ("&[CodeUnit]", Some(AddressPair)),
            ("&'static [u32]", Some(AddressPair)),
            ("&[&Holder]", Some(AddressPair)),
            ("*const [u16]", Some(AddressPair)),
            ("&[f64]", Some(ListPair)),
            ("&[i64]", Some(ListPair)),
            ("*const [usize]", Some(ListPair)),
            ("&[*const Holder]", Some(ListPair)),
            ("Box<[i64]>", Some(AddressPair)),
            ("Option<&[u32]>", Some(AddressPair)),
            ("Box<[ConstantData]>", Some(AddressPair)),
            ("alloc::boxed::Box<[u8]>", Some(ListPair)),
            (
                "core::cell::UnsafeCell<Box<[bytecode::CodeUnit]>>",
                Some(AddressPair),
            ),
            ("&[[u16; 4]]", Some(AddressPair)),
            ("&[u8]", Some(Window)),
            ("*const [u8]", Some(Window)),
            ("Option<&[u8]>", Some(Window)),
            ("&[PyObjectRef]", Some(List)),
            ("&[Option<PyObjectRef>]", Some(List)),
            ("&[*mut PyObject]", Some(List)),
            ("Box<[PyObjectRef]>", Some(List)),
            ("Box<[String]>", Some(List)),
            ("&'static [&'static str]", Some(List)),
            ("Option<Box<[String]>>", Some(List)),
            ("&mut [f64]", None),
            ("*mut [f64]", None),
            ("&&[u32]", None),
            ("[u32]", None),
            ("&[u32; 4]", None),
            ("Box<[u32; 4]>", None),
            ("&str", None),
            ("Box<str>", None),
            ("&dyn Storage", None),
            ("Vec<u32>", None),
            ("i64", None),
        ] {
            assert_eq!(super::spelling_slice_repr(spelling), expected, "{spelling}");
        }
    }

    #[test]
    fn f1_fat_field_spellings() {
        assert!(super::spelling_is_f1_fat_field("&[u8]"));
        assert!(!super::spelling_is_f1_fat_field("&'static str"));
        assert!(!super::spelling_is_f1_fat_field("Option<&'static str>"));
        assert!(!super::spelling_is_f1_fat_field(
            "core::option::Option<&'static str>"
        ));
        assert!(!super::spelling_is_f1_fat_field("Option<str>"));
        assert!(super::spelling_is_f1_fat_field("Option<&[u32]>"));
        assert!(super::spelling_is_f1_fat_field("Option<Box<str>>"));
        assert!(super::spelling_is_f1_fat_field(
            "core::option::Option<&[u8]>"
        ));
        assert!(super::spelling_is_f1_fat_field("*const [u8]"));
        assert!(super::spelling_is_f1_fat_field("Box<[u64]>"));
        assert!(super::spelling_is_f1_fat_field(
            "core::cell::UnsafeCell<Box<[CodeUnit]>>"
        ));
        assert!(!super::spelling_is_f1_fat_field("&&[u8]"));
        assert!(!super::spelling_is_f1_fat_field("&mut [u8]"));
        assert!(!super::spelling_is_f1_fat_field("&dyn Storage"));
        assert!(!super::spelling_is_f1_fat_field("Box<dyn Trait>"));
        assert!(!super::spelling_is_f1_fat_field("*const dyn Trait"));
        assert!(!super::spelling_is_f1_fat_field("Option<usize>"));
        assert!(!super::spelling_is_f1_fat_field("Option<fn()>"));
        assert!(!super::spelling_is_f1_fat_field("[u8]"));
        assert!(super::spelling_is_peeled_u8_window("[u8]"));
        assert!(super::spelling_is_peeled_u8_window("Slice<u8>"));
        assert!(!super::spelling_is_peeled_u8_window("&[u8]"));
        assert!(super::spelling_is_peeled_f1_slice("[u64]"));
        assert!(super::spelling_is_peeled_f1_slice("Slice<u64>"));
        assert!(!super::spelling_is_peeled_f1_slice("[u8]"));
        assert!(!super::spelling_is_peeled_f1_slice("str"));
        assert!(!super::spelling_is_peeled_f1_slice("dyn Trait"));
        assert!(super::spelling_is_f1_item_ops("&[u8]"));
        assert!(super::spelling_is_f1_item_ops("[u8]"));
        assert!(super::spelling_is_f1_item_ops("Option<[u8]>"));
        assert!(super::spelling_is_f1_item_ops("Box<[u64]>"));
        assert!(!super::spelling_is_f1_item_ops("Option<&'static str>"));
        assert!(!super::spelling_is_f1_item_ops(
            "core::option::Option<&'static str>"
        ));
        assert!(super::spelling_is_f1_item_ops("Option<&[u32]>"));
        assert!(super::spelling_is_f1_item_ops("[u64]"));
        assert!(!super::spelling_is_f1_item_ops("&&[u8]"));
        assert!(!super::spelling_is_f1_item_ops("i64"));
        assert!(!super::spelling_is_f1_item_ops("PyError"));
        assert!(!super::spelling_is_f1_item_ops("&[PyObjectRef]"));
        assert!(super::spelling_is_f1_item_ops("Box<[PyObjectRef]>"));
        assert!(super::spelling_is_f1_item_ops("Option<Box<str>>"));
        assert!(!super::spelling_is_f1_item_ops("Slice<*mut PyObject>"));
        assert!(!super::spelling_is_f1_item_ops("&dyn Storage"));
    }

    #[test]
    fn unsized_raw_pointers_are_fat() {
        assert!(super::spelling_is_fat_ptr("*const [u8]"));
        assert!(super::spelling_is_fat_ptr("*const [[u16; 4]]"));
        assert!(!super::spelling_is_fat_ptr("*const [u16; 4]"));
        assert!(super::spelling_is_fat_ptr("&[String]"));
        assert!(super::spelling_is_fat_ptr("Box<[u8]>"));
        assert!(super::spelling_is_fat_ptr("Box<[(u64, u64)]>"));
        assert_eq!(
            super::wrapper_inner("Box<[(u64, u64)]>", &["Box"]),
            Some("[(u64, u64)]")
        );
        assert!(super::wrapper_inner("Box<u8, Global>", &["Box"]).is_none());
        assert!(!super::spelling_is_fat_ptr("Box<(u64, u64)>"));
        assert!(super::spelling_is_fat_ptr("&dyn"));
        assert!(super::spelling_is_fat_ptr("*mut dyn Storage"));
        assert!(super::spelling_is_fat_ptr(
            "Option<*mut dyn AsyncActionOps>"
        ));
        assert!(super::spelling_is_fat_ptr("Option<&dyn Storage>"));
        assert!(super::spelling_is_fat_ptr("Option<&[u32]>"));
        assert!(super::spelling_is_fat_ptr("Option<Box<str>>"));
        assert!(!super::spelling_is_fat_ptr("Option<&'static str>"));
        assert!(!super::spelling_is_fat_ptr(
            "core::option::Option<&'static str>"
        ));
        assert!(!super::spelling_is_fat_ptr("Option<str>"));
        assert!(super::spelling_is_option_of_shared_str_ref(
            "Option<&'static str>"
        ));
        assert!(super::spelling_is_option_of_shared_str_ref("Option<str>"));
        assert!(!super::spelling_is_option_of_shared_str_ref(
            "Option<Box<str>>"
        ));
        assert!(super::spelling_is_fat_ptr("NonNull<str>"));
        assert!(super::spelling_is_fat_ptr("Option<NonNull<str>>"));
        assert!(super::spelling_is_fat_ptr("*const str"));
        assert!(!super::spelling_is_w1_str_ref("NonNull<str>"));
        assert!(!super::spelling_is_w1_str_ref("*const str"));
        assert!(!super::spelling_is_option_of_shared_str_ref(
            "Option<NonNull<str>>"
        ));
        assert!(super::spelling_is_fat_ptr("&dyn"));
        assert!(!super::spelling_is_fat_ptr("*mut u8"));
        assert!(!super::spelling_is_fat_ptr("Option<*mut u8>"));
        assert!(!super::spelling_is_fat_ptr("&Holder"));
    }

    #[test]
    fn component_offsets_follow_the_target_word() {
        let wide = layout_for_word(8);
        assert_eq!(
            (wide.data_offset, wide.len_offset),
            (0, 8),
            "a 64-bit target places the data pointer then the length"
        );
        let wasm = layout_for_word(4);
        assert_eq!(
            (wasm.data_offset, wasm.len_offset),
            (0, 4),
            "a wasm32 target places the data pointer then the length"
        );
        assert_eq!(wide.word_index(false), 0, "data word is item 0");
        assert_eq!(wide.word_index(true), 1, "metadata word is item 1");
        assert_eq!(wasm.word_index(false), 0);
        assert_eq!(wasm.word_index(true), 1);
    }

    #[test]
    fn return_arrow_does_not_close_bracket_depth() {
        assert!(super::spelling_is_fat_ptr("*const [[fn() -> u8; 4]]"));
        assert!(super::spelling_is_fat_ptr("&[[fn() -> u8; 4]]"));
        assert!(!super::spelling_is_fat_ptr("*const [fn() -> u8; 4]"));
        assert!(super::spelling_is_fat_ptr("&[fn(u8) -> Option<u8>]"));
        assert_eq!(
            super::pointer_pointee("Box<fn(A) -> B>"),
            Some("fn(A) -> B")
        );
        assert_eq!(
            super::pointer_pointee("Box<fn(A) -> B<C, D>>"),
            Some("fn(A) -> B<C, D>")
        );
        assert_eq!(super::pointer_pointee("Box<fn(A) -> B<C>, D>"), None);
    }
}
