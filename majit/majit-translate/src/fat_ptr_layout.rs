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
/// `Option` of such a pointer keeps the same two-word value.
pub fn spelling_is_fat_ptr(s: &str) -> bool {
    unsized_pointee(s).is_some()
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
        // A semicolon inside the element (`[[u16; 4]]`) does not
        // make the outer pointee sized. Only `[T; N]` is sized.
        // `()`, `[]`, and `<>` can each wrap that element.
        .is_some_and(|body| {
            !bracket_depth(body, |ch| match ch {
                '[' | '(' | '<' => 1,
                ']' | ')' | '>' => -1,
                _ => 0,
            })
            .any(|(ch, depth)| ch == ';' && depth == 0)
        })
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
