//! Raw JSON text of a `FunDecl` body, owned or as a range into the
//! artefact's read-only file mapping.

use serde::Deserialize;
use serde_json::value::RawValue;
use std::cell::RefCell;
use std::fs::File;
use std::sync::{Arc, Mutex};

pub(crate) enum Backing {
    Mapped(memmap2::Mmap),
}

impl std::fmt::Debug for Backing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backing::Mapped(map) => f.debug_tuple("Mapped").field(&map.len()).finish(),
        }
    }
}

impl Backing {
    /// Release clean page-table entries for the read-only `.ullbc` mapping
    /// once metadata parsing finishes. Lazy `RawBody` reads fault pages back
    /// from the kernel page cache on demand instead of pinning ~1.55 GiB in
    /// `ru_maxrss`.
    #[allow(unsafe_code)]
    pub(crate) fn advise_dont_need(&self) {
        #[cfg(unix)]
        {
            let Backing::Mapped(map) = self;
            // SAFETY: `RawBody` holds only `(Arc<Backing>, start, len)` with
            // no live slice borrows at this point, the mapping is read-only,
            // and the `.ullbc` artefact is published atomically via rename and
            // never rewritten in place, so re-faulting pages returns the
            // exact same bytes from the OS page cache.
            unsafe {
                let _ = map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
            }
        }
    }
}

impl std::ops::Deref for Backing {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Backing::Mapped(map) => map.as_ref(),
        }
    }
}

pub struct RawBody(Repr);

enum Repr {
    Owned(Box<RawValue>),
    Mapped {
        file: Arc<File>,
        start: usize,
        len: usize,
        backing: Mutex<Option<Arc<Backing>>>,
    },
}

impl RawBody {
    /// A body holding `value`'s JSON text.
    pub(crate) fn from_value(value: &serde_json::Value) -> Self {
        RawBody(Repr::Owned(
            serde_json::value::to_raw_value(value).expect("a JSON value serializes"),
        ))
    }

    /// Byte length of the body's JSON text.
    pub fn len(&self) -> usize {
        match &self.0 {
            Repr::Owned(raw) => raw.get().len(),
            Repr::Mapped { len, .. } => *len,
        }
    }

    /// Run `f` on the body's JSON text.
    ///
    /// A live file mapping is borrowed; after [`Self::release_mapping`] the
    /// range is read from the file handle opened at load (`translator.py`
    /// keeps the function object, not a copy of its bytecode).
    pub fn with_json<R>(&self, f: impl FnOnce(&str) -> R) -> R {
        self.with_json_prefix(None, f)
    }

    /// Run `f` on a prefix of the body's JSON, long enough for the
    /// externally tagged variant key.
    pub fn with_prefix<R>(&self, n: usize, f: impl FnOnce(&str) -> R) -> R {
        self.with_json_prefix(Some(n), f)
    }

    /// The body's raw JSON text. Prefer [`Self::with_json`] when a borrow is
    /// enough: this copies.
    pub fn get(&self) -> String {
        self.with_json(str::to_owned)
    }

    /// Drop a live file mapping so the artefact mmap can munmap once every
    /// range has released it. Later [`Self::with_json`] re-reads the range.
    pub fn release_mapping(&self) {
        if let Repr::Mapped { backing, .. } = &self.0 {
            *backing.lock().unwrap() = None;
        }
    }

    #[allow(unsafe_code)]
    fn with_json_prefix<R>(&self, prefix: Option<usize>, f: impl FnOnce(&str) -> R) -> R {
        match &self.0 {
            Repr::Owned(raw) => f(clip_prefix(raw.get(), prefix)),
            Repr::Mapped {
                file,
                start,
                len,
                backing,
            } => {
                let mapped = backing.lock().unwrap().clone();
                if let Some(map) = mapped {
                    // SAFETY: the range was taken from a `&str` the JSON parser
                    // borrowed out of these same bytes, and the mapping is
                    // read-only; it relies on the same invariant as the
                    // `Mmap::map` call in `Llbc::load` (the artefact is
                    // replaced by rename, never rewritten in place).
                    let s = unsafe { std::str::from_utf8_unchecked(&map[*start..*start + *len]) };
                    return f(clip_prefix(s, prefix));
                }
                let n = prefix.unwrap_or(*len).min(*len);
                let buf = read_range(file, *start, n);
                let owned = if prefix.is_some() {
                    utf8_prefix(buf)
                } else {
                    String::from_utf8(buf)
                        .unwrap_or_else(|_| panic!("LLBC body at {start}+{n} is not UTF-8"))
                };
                f(&owned)
            }
        }
    }
}

fn clip_prefix(s: &str, prefix: Option<usize>) -> &str {
    let Some(n) = prefix else {
        return s;
    };
    let n = n.min(s.len());
    &s[..s.floor_char_boundary(n)]
}

/// Offset read that does not move a shared file cursor.
fn read_exact_offset(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = file.seek_read(&mut buf[filled..], offset + filled as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            filled += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "offset read requires unix or windows FileExt",
        ))
    }
}

fn read_range(file: &File, start: usize, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    read_exact_offset(file, &mut buf, start as u64)
        .unwrap_or_else(|e| panic!("reread LLBC body at {start}+{len}: {e}"));
    buf
}

fn utf8_prefix(mut buf: Vec<u8>) -> String {
    if let Err(e) = std::str::from_utf8(&buf) {
        buf.truncate(e.valid_up_to());
    }
    String::from_utf8(buf).unwrap_or_else(|_| panic!("truncated prefix is UTF-8"))
}

impl std::fmt::Debug for RawBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.with_json(|s| {
            f.debug_tuple("RawBody")
                .field(&format_args!("{s}"))
                .finish()
        })
    }
}

// serde's `Deserialize` has no seed path through
// `LlbcFile -> Translated -> Vec<Option<FunDecl>>`, so the mapping a
// borrowed body range belongs to is passed through this parse-scoped
// slot; it is set only for the duration of one `serde_json::from_slice`
// call on the current thread and holds no semantic state.
thread_local! {
    static PARSE_BACKING: RefCell<Option<(Arc<File>, Arc<Backing>)>> = const { RefCell::new(None) };
}

struct ParseBackingRestore(Option<(Arc<File>, Arc<Backing>)>);

impl Drop for ParseBackingRestore {
    fn drop(&mut self) {
        PARSE_BACKING.with(|slot| {
            *slot.borrow_mut() = self.0.take();
        });
    }
}

pub(crate) fn with_parse_backing<R>(
    file: &Arc<File>,
    backing: &Arc<Backing>,
    f: impl FnOnce() -> R,
) -> R {
    let prev =
        PARSE_BACKING.with(|slot| slot.borrow_mut().replace((file.clone(), backing.clone())));
    let _restore = ParseBackingRestore(prev);
    f()
}

impl<'de> Deserialize<'de> for RawBody {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let parsed = PARSE_BACKING.with(|slot| slot.borrow().clone());
        if let Some((file, backing)) = parsed {
            let raw = <&'de RawValue>::deserialize(deserializer)?;
            let s = raw.get();
            // Bind the mapping as `[u8]` so `as_ptr` is the file bytes,
            // not `Arc::as_ptr`.
            let bytes: &[u8] = &backing;
            let base = bytes.as_ptr() as usize;
            let ptr = s.as_ptr() as usize;
            let end = ptr + s.len();
            if ptr >= base && end <= base + bytes.len() {
                let start = ptr - base;
                Ok(RawBody(Repr::Mapped {
                    file,
                    start,
                    len: s.len(),
                    backing: Mutex::new(Some(backing)),
                }))
            } else {
                Ok(RawBody(Repr::Owned(
                    RawValue::from_string(s.to_owned()).map_err(serde::de::Error::custom)?,
                )))
            }
        } else {
            Ok(RawBody(Repr::Owned(Box::<RawValue>::deserialize(
                deserializer,
            )?)))
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Llbc;
    use std::path::PathBuf;

    fn temp_ullbc(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "llbc-m46b-{tag}-{}-{}.ullbc",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn artefact(body: &str) -> String {
        format!(
            r#"{{"charon_version":"t","has_errors":false,"translated":{{"crate_name":"c","fun_decls":[{{"def_id":0,"item_meta":{{"name":[{{"Ident":["f",0]}}],"span":{{"Deduplicated":0}},"source_text":null,"attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},"is_local":true}},"signature":{{"is_unsafe":false,"inputs":[],"output":{{"Deduplicated":0}}}},"body":{body}}}]}}}}"#
        )
    }

    fn mapped_llbc(tag: &str, body: &str) -> (Llbc, PathBuf) {
        let path = temp_ullbc(tag);
        std::fs::write(&path, artefact(body)).unwrap();
        let llbc = Llbc::load(&path).expect("load");
        (llbc, path)
    }

    #[test]
    fn released_read_uses_the_opened_file_not_the_replaced_path() {
        let body_json = r#"{"Unstructured":{"span":{"Deduplicated":0},"locals":{"arg_count":0,"locals":[]},"body":[{"statements":[],"terminator":{"span":{"Deduplicated":0},"kind":"Return"},"kind":"Regular"}]}}"#;
        let (llbc, path) = mapped_llbc("rename", body_json);
        let body = llbc.fn_by_id(0).unwrap().body.as_ref().unwrap();
        let original = body.with_json(str::to_owned);
        body.release_mapping();
        let len = std::fs::metadata(&path).unwrap().len() as usize;
        let repl = path.with_extension("repl");
        std::fs::write(&repl, vec![b'X'; len]).unwrap();
        std::fs::rename(&repl, &path).unwrap();
        assert_eq!(body.with_json(str::to_owned), original);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&repl);
    }

    #[test]
    fn released_prefix_clips_a_multibyte_character() {
        let (llbc, path) = mapped_llbc("utf8", r#"{"k":"é"}"#);
        let body = llbc.fn_by_id(0).unwrap().body.as_ref().unwrap();
        let full = body.get();
        let pos = full.find('é').expect("multibyte in body");
        let n = pos + 1;
        let before = body.with_prefix(n, str::to_owned);
        body.release_mapping();
        let after = body.with_prefix(n, str::to_owned);
        assert_eq!(before, after);
        assert_eq!(before, full[..full.floor_char_boundary(n)]);
        let _ = std::fs::remove_file(&path);
    }
}
