//! RPython `rpython/rtyper/debug.py` parity module.
//!
//! The upstream file contains runtime helpers plus `ExtRegistryEntry`
//! specializers that lower `ll_assert` and `ll_assert_not_none` to
//! `debug_assert*` low-level ops.  The op descriptors live in
//! [`crate::translator::rtyper::lltypesystem::lloperation`]. The methods of
//! the entries are here; the tables that find them by name are in
//! `annotator/builtin.rs` and `extregistry.rs`. The functions that translated
//! code calls are in `majit-rlib/src/debug.rs`.

use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use crate::annotator::bookkeeper::Bookkeeper;
use crate::annotator::builtin::arg_at;
use crate::annotator::model::{AnnotatorError, SomeObjectTrait, SomeValue, s_none};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::extregistry::{bind_args, read_arg};
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::rbuiltin::takes_only_hop;
use crate::translator::rtyper::rmodel::RTypeResult;
use crate::translator::rtyper::rtyper::{ConvertedTo, GenopResult, HighLevelOp};

/// RPython `ll_assert(x, msg)` (`debug.py`).
pub fn ll_assert(x: bool, msg: &str) {
    assert!(x, "{msg}");
}

/// `rtyper/debug.py` `Entry(_about_=ll_assert).compute_result_annotation`:
///
/// ```python
/// def compute_result_annotation(self, s_x, s_msg):
///     assert s_msg.is_constant(), ("ll_assert(x, msg): "
///                                  "the msg must be constant")
///     return None
/// ```
pub(crate) fn rtyper_ll_assert(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<(), AnnotatorError> {
    let [_s_x, s_msg] = bind_args(["s_x", "s_msg"], args_s, kwds_s)?;
    if !read_arg("s_msg", s_msg)?.is_constant() {
        return Err(AnnotatorError::new(
            "AssertionError: ll_assert(x, msg): the msg must be constant",
        ));
    }
    Ok(())
}

/// `rtyper/debug.py` `Entry(_about_=ll_assert).specialize_call`:
///
/// ```python
/// def specialize_call(self, hop):
///     vlist = hop.inputargs(lltype.Bool, lltype.Void)
///     hop.exception_cannot_occur()
///     hop.genop('debug_assert', vlist)
/// ```
pub(super) fn rtype_ll_assert(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    takes_only_hop("specialize_call", kwds_i)?;
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Bool),
        ConvertedTo::LowLevelType(&LowLevelType::Void),
    ])?;
    hop.exception_cannot_occur()?;
    let _ = hop.genop("debug_assert", vlist, GenopResult::Void);
    Ok(None)
}

/// RPython `ll_assert_not_none(x)` (`debug.py`).
pub fn ll_assert_not_none<T>(x: Option<T>) -> T {
    x.unwrap_or_else(|| panic!("ll_assert_not_none(None)"))
}

/// `rtyper/debug.py` `Entry(_about_=ll_assert_not_none).compute_result_annotation`:
///
/// ```python
/// def compute_result_annotation(self, s_x):
///     return s_x.nonnoneify()
/// ```
pub(crate) fn rtyper_ll_assert_not_none(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let s_arg = arg_at(args_s, 0, "debug.ll_assert_not_none");
    Ok(s_arg.nonnoneify())
}

/// `rtyper/debug.py` `Entry(_about_=ll_assert_not_none).specialize_call`:
///
/// ```python
/// def specialize_call(self, hop):
///     from rpython.annotator import model as annmodel
///     from rpython.rtyper.error import TyperError
///     if annmodel.s_None.contains(hop.args_s[0]):
///         raise TyperError("ll_assert_not_none(None) detected.  This might "
///                          "come from something that annotates as "
///                          "'raise None'.")
///     [v0] = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     hop.genop('debug_assert_not_none', [v0])
///     return v0
/// ```
pub(super) fn rtype_ll_assert_not_none(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    takes_only_hop("specialize_call", kwds_i)?;
    let s_x = hop.args_s.borrow()[0].clone();
    if s_none().contains(&s_x) {
        return Err(TyperError::message(
            "ll_assert_not_none(None) detected.  This might come from something that annotates as 'raise None'.".to_string(),
        ));
    }
    let r0 = hop
        .args_r
        .borrow()
        .first()
        .and_then(Clone::clone)
        .ok_or_else(|| {
            TyperError::message("rtype_ll_assert_not_none: missing argument repr".to_string())
        })?;
    let mut vlist = hop.inputargs(vec![ConvertedTo::Repr(r0.as_ref())])?;
    let v0 = vlist.pop().ok_or_else(|| {
        TyperError::message("rtype_ll_assert_not_none: inputargs returned no value".to_string())
    })?;
    hop.exception_cannot_occur()?;
    let _ = hop.genop("debug_assert_not_none", vec![v0.clone()], GenopResult::Void);
    Ok(Some(v0))
}

/// RPython `class FatalError(Exception)` (`debug.py`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FatalError {
    pub msg: String,
}

impl FatalError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }
}

impl fmt::Display for FatalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.msg)
    }
}

impl std::error::Error for FatalError {}

/// RPython `fatalerror(msg)` (`debug.py`).
///
/// Pyre runs this helper in the untranslated Rust host, so it follows
/// upstream's `not we_are_translated()` branch and returns `FatalError`.
pub fn fatalerror(msg: impl Into<String>) -> Result<(), FatalError> {
    Err(FatalError::new(msg))
}

/// RPython `fatalerror_notb(msg)` (`debug.py`).
pub fn fatalerror_notb(msg: impl Into<String>) -> Result<(), FatalError> {
    Err(FatalError::new(msg))
}

/// RPython `debug_print_traceback()` (`debug.py`).
///
/// The untranslated helper is intentionally side-effect free locally; the
/// translated operation is represented by the `debug_print_traceback` llop.
pub fn debug_print_traceback() {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translator::rtyper::lltypesystem::lloperation::ll_operations;

    #[test]
    fn debug_helpers_match_untranslated_runtime_surface() {
        ll_assert(true, "ok");
        assert_eq!(ll_assert_not_none(Some(3)), 3);

        let err = fatalerror("boom").unwrap_err();
        assert_eq!(err.msg, "boom");
        assert_eq!(
            fatalerror_notb("no traceback").unwrap_err().msg,
            "no traceback"
        );
        debug_print_traceback();
    }

    #[test]
    fn debug_module_lines_up_with_low_level_debug_ops() {
        let ops = ll_operations();
        assert!(ops.contains_key("debug_assert"));
        assert!(ops.contains_key("debug_assert_not_none"));
        assert!(ops.contains_key("debug_fatalerror"));
        assert!(ops.contains_key("debug_print_traceback"));
    }
}
