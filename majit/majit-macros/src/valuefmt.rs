//! `error.py` `get_operr_class` for a format literal.
//!
//! `oefmt` is `@specialize.arg(1)` and `get_operr_class` is
//! `@specialize.memo()`: `decompose_valuefmt` runs during translation, and the
//! program holds only its result. The macro runs the same split while the call
//! site is expanded.

use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, ExprCall, LitStr, Token};

/// `error.py _FMTS`.
const FMTS: &str = "8NRSTds";

/// The conversions a call site defers through its format literal.
const DEFERRED_FMTS: &str = "NTs";

/// `callee(leading, ...), "format", operand, ...`
struct SplitValuefmt {
    callee: ExprCall,
    valuefmt: LitStr,
    operands: Punctuated<Expr, Token![,]>,
}

impl Parse for SplitValuefmt {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let callee = input.parse()?;
        input.parse::<Token![,]>()?;
        let valuefmt = input.parse()?;
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
        let operands = Punctuated::parse_terminated(input)?;
        Ok(Self {
            callee,
            valuefmt,
            operands,
        })
    }
}

/// `error.py decompose_valuefmt`: the literal parts, `%%` folded to `%`, and
/// the format characters between them. There is one more part than formats.
fn decompose_valuefmt(valuefmt: &str) -> Result<(Vec<String>, Vec<char>), &'static str> {
    let mut strings = Vec::new();
    let mut formats = Vec::new();
    let mut current = String::new();
    let mut chars = valuefmt.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            current.push(ch);
            continue;
        }
        match chars.next() {
            Some('%') => current.push('%'),
            Some(code) if FMTS.contains(code) => {
                strings.push(std::mem::take(&mut current));
                formats.push(code);
            }
            _ => {
                return Err("invalid format string (only %8, %N, %R, %S, %T, %d or %s supported)");
            }
        }
    }
    strings.push(current);
    if formats.is_empty() {
        return Err("unsupported: no % command found");
    }
    Ok((strings, formats))
}

pub(crate) fn expand_split_valuefmt(
    input: proc_macro2::TokenStream,
) -> syn::Result<proc_macro2::TokenStream> {
    let SplitValuefmt {
        callee,
        valuefmt,
        operands,
    } = syn::parse2(input)?;
    let error = |message: String| syn::Error::new(valuefmt.span(), message);
    let (strings, formats) =
        decompose_valuefmt(&valuefmt.value()).map_err(|message| error(message.to_string()))?;
    if formats.len() != operands.len() {
        return Err(error(format!(
            "argument count mismatch: {} format codes but {} arguments",
            formats.len(),
            operands.len()
        )));
    }
    let ([format], [xstring0, xstring1], Some(operand)) =
        (&formats[..], &strings[..], operands.first())
    else {
        return Err(error(format!(
            "the deferred error stores one operand, the format has {}",
            formats.len()
        )));
    };
    if !DEFERRED_FMTS.contains(*format) {
        return Err(error(format!(
            "%{format} is not a deferred conversion (only %N, %T and %s are)"
        )));
    }
    let code = proc_macro2::Literal::byte_character(*format as u8);
    let xstring0 = LitStr::new(xstring0, valuefmt.span());
    let xstring1 = LitStr::new(xstring1, valuefmt.span());
    let ExprCall { func, args, .. } = callee;
    let leading = args.iter();
    Ok(quote! {
        #func(#(#leading,)* #operand, #code, #xstring0, #xstring1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(input: proc_macro2::TokenStream) -> Result<String, String> {
        expand_split_valuefmt(input)
            .map(|tokens| tokens.to_string())
            .map_err(|error| error.to_string())
    }

    #[test]
    fn the_split_is_literal_tokens_after_the_operand() {
        let cases = [
            (
                quote!(a::f(kind, w_type), "'%T' object", obj),
                quote!(a::f(kind, w_type, obj, b'T', "'", "' object")),
            ),
            (
                quote!(f(), "%s leads", x,),
                quote!(f(x, b's', "", " leads")),
            ),
            (
                quote!(f(a), "create '%N'", x),
                quote!(f(a, x, b'N', "create '", "'")),
            ),
            (
                quote!(f(a), "trails %T", x),
                quote!(f(a, x, b'T', "trails ", "")),
            ),
            (
                quote!(f(a), "100%% of %T is 50%%", x),
                quote!(f(a, x, b'T', "100% of ", " is 50%")),
            ),
        ];
        for (input, want) in cases {
            let shown = input.to_string();
            assert_eq!(expand(input), Ok(want.to_string()), "for {shown}");
        }
    }

    #[test]
    fn malformed_calls_are_compile_errors() {
        let invalid = "invalid format string (only %8, %N, %R, %S, %T, %d or %s supported)";
        let cases = [
            (quote!(f(a), "bad %Q", x), invalid),
            (quote!(f(a), "bad %", x), invalid),
            (quote!(f(a), "none", x), "unsupported: no % command found"),
            (
                quote!(f(a), "%T"),
                "argument count mismatch: 1 format codes but 0 arguments",
            ),
            (
                quote!(f(a), "%T", x, y),
                "argument count mismatch: 1 format codes but 2 arguments",
            ),
            (
                quote!(f(a), "%T and %T", x, y),
                "the deferred error stores one operand, the format has 2",
            ),
            (
                quote!(f(a), "%d", x),
                "%d is not a deferred conversion (only %N, %T and %s are)",
            ),
            (
                quote!(f(a), "%R", x),
                "%R is not a deferred conversion (only %N, %T and %s are)",
            ),
        ];
        for (input, want) in cases {
            let shown = input.to_string();
            assert_eq!(expand(input), Err(want.to_string()), "for {shown}");
        }
        assert!(expand(quote!(f(a), FORMAT, x)).is_err(), "not a literal");
        assert!(expand(quote!(f, "%T", x)).is_err(), "not a call");
    }
}
