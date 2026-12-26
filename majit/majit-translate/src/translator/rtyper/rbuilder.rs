//! RPython `rpython/rtyper/rbuilder.py` parity module.
//!
//! `AbstractStringBuilderRepr` carries the `rtype_*` bodies; the `ll_*`
//! helpers and the piece reprs come from
//! `rpython/rtyper/lltypesystem/rbuilder.py`.

use std::sync::Arc;

use crate::annotator::model::SomeValue;
use crate::flowspace::model::{ConstValue, Constant, Hlvalue};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, nullptr};
use crate::translator::rtyper::rmodel::{RTypeResult, Repr};
use crate::translator::rtyper::rtyper::{ConvertedTo, HighLevelOp, LowLevelFunction, RPythonTyper};

/// RPython `rpython.rlib.rstring.INIT_SIZE`.
///
/// `AbstractStringBuilderRepr.rtyper_new` uses this default when the
/// high-level constructor receives no explicit initial size.
pub const INIT_SIZE: i64 = 100;

type LLFunctionResult = Result<LowLevelFunction, TyperError>;

/// RPython `class AbstractStringBuilderRepr(Repr)`.
pub trait AbstractStringBuilderRepr: Repr + Sized {
    fn string_repr(&self) -> Arc<dyn Repr>;
    fn char_repr(&self) -> Arc<dyn Repr>;
    fn raw_ptr_repr(&self) -> Arc<dyn Repr>;

    fn ll_new(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_append(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_append_char(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_append_slice(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_append_multiple_char(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_append_charpsize(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_getlength(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_build(&self, rtyper: &RPythonTyper) -> LLFunctionResult;
    fn ll_bool(&self, rtyper: &RPythonTyper) -> LLFunctionResult;

    fn rtyper_new(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_arg = if hop.nb_args() == 0 {
            Hlvalue::Constant(HighLevelOp::inputconst(
                ConvertedTo::LowLevelType(&LowLevelType::Signed),
                &ConstValue::Int(INIT_SIZE),
            )?)
        } else {
            hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 0)?
        };
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_new(&hop.rtyper)?, vec![v_arg])
    }

    fn rtype_method_append(&self, hop: &HighLevelOp) -> RTypeResult {
        let is_char = matches!(
            hop.args_s.borrow().get(1),
            Some(SomeValue::Char(_) | SomeValue::UnicodeCodePoint(_))
        );
        let piece_repr = if is_char {
            self.char_repr()
        } else {
            self.string_repr()
        };
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::Repr(piece_repr.as_ref()),
        ])?;
        let func = if is_char {
            self.ll_append_char(&hop.rtyper)?
        } else {
            self.ll_append(&hop.rtyper)?
        };
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&func, vlist)
    }

    fn rtype_method_append_slice(&self, hop: &HighLevelOp) -> RTypeResult {
        let string_repr = self.string_repr();
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::Repr(string_repr.as_ref()),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_append_slice(&hop.rtyper)?, vlist)
    }

    fn rtype_method_append_multiple_char(&self, hop: &HighLevelOp) -> RTypeResult {
        let char_repr = self.char_repr();
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::Repr(char_repr.as_ref()),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_append_multiple_char(&hop.rtyper)?, vlist)
    }

    fn rtype_method_append_charpsize(&self, hop: &HighLevelOp) -> RTypeResult {
        let raw_ptr_repr = self.raw_ptr_repr();
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::Repr(raw_ptr_repr.as_ref()),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_append_charpsize(&hop.rtyper)?, vlist)
    }

    fn rtype_method_getlength(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_getlength(&hop.rtyper)?, vlist)
    }

    fn rtype_method_build(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_build(&hop.rtyper)?, vlist)
    }

    /// `AbstractStringBuilderRepr.rtype_bool`.
    fn rtype_builder_bool(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_cannot_occur()?;
        hop.gendirectcall(&self.ll_bool(&hop.rtyper)?, vlist)
    }

    /// `getattr(self, 'rtype_method_' + name)`.
    fn rtype_builder_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            "append" => self.rtype_method_append(hop),
            "append_slice" => self.rtype_method_append_slice(hop),
            "append_multiple_char" => self.rtype_method_append_multiple_char(hop),
            "append_charpsize" => self.rtype_method_append_charpsize(hop),
            "getlength" => self.rtype_method_getlength(hop),
            "build" => self.rtype_method_build(hop),
            _ => Err(TyperError::message(format!(
                "missing {}.rtype_method_{method_name}",
                self.class_name()
            ))),
        }
    }

    /// `AbstractStringBuilderRepr.convert_const`. A prebuilt builder has no
    /// host value here, so `None` is the only constant.
    fn convert_builder_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        if !matches!(value, ConstValue::None) {
            return Err(TyperError::message(format!(
                "{}.convert_const: not a string builder: {value:?}",
                self.class_name()
            )));
        }
        let LowLevelType::Ptr(ptr) = self.lowleveltype() else {
            return Err(TyperError::message("a builder repr is not a Ptr"));
        };
        let empty = nullptr(ptr.TO.clone().into()).map_err(TyperError::message)?;
        Ok(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(empty)),
            self.lowleveltype().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::INIT_SIZE;

    #[test]
    fn init_size_matches_rlib_rstring_default() {
        assert_eq!(INIT_SIZE, 100);
    }
}
