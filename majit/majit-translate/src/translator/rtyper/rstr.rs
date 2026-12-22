//! RPython `rpython/rtyper/rstr.py` — Char / UniChar Repr (minimal slice).
//!
//! Upstream rstr.py is ~1500 LOC covering `AbstractCharRepr`,
//! `AbstractUniCharRepr`, `AbstractStringRepr`, `AbstractUnicodeRepr`,
//! plus their lltypesystem / ootypesystem realisations and the dense
//! pairtype dispatch surface (eq/ne/lt/le/gt/ge/add/mul/contains/in
//! /str/repr/encode/decode/...). Pyre lands the **minimal slice**
//! required to unblock tuple eq/hash with Char/UniChar items:
//!
//! | upstream | Rust mirror |
//! |---|---|
//! | `class AbstractCharRepr` (`rstr.py:483-541`) | [`CharRepr`] |
//! | `class AbstractUniCharRepr` (`rstr.py:758-775`) | [`UniCharRepr`] |
//! | `AbstractCharRepr.get_ll_eq_function` (`rstr.py`) | [`Repr::get_ll_eq_function`] impl |
//! | `AbstractCharRepr.get_ll_hash_function` (`rstr.py`) | [`Repr::get_ll_hash_function`] impl + [`build_ll_char_hash_helper_graph`] |
//! | `AbstractUniCharRepr.get_ll_hash_function` (`rstr.py`) | [`Repr::get_ll_hash_function`] impl + [`build_ll_unichar_hash_helper_graph`] |
//! | `ll_char_hash` / `ll_unichar_hash` (`rstr.py`) | helper graph: `cast_char_to_int(ch)` / `cast_unichar_to_int(ch)` |
//! | `SomeChar.rtyper_makerepr` / `SomeUnicodeCodePoint.rtyper_makerepr` (`rstr.py`) | wired in [`super::rmodel::rtyper_makerepr`] |
//!
//! ## Deferred to follow-up commits
//!
//! * `rtype_chr` / `rtype_unichr` / `rtype_int` / `rtype_float`
//!   (rstr.py:516-541, 772-784) — char-side conversions that lower
//!   non-trivial usages and have no caller on the tuple eq/hash path.
//! * `AbstractStringRepr` / `AbstractUnicodeRepr` method bodies
//!   (`rtype_len`, `rtype_bool`, `rtype_method_*`, pairtype `rtype_eq`
//!   / `rtype_add` / `rtype_getitem`, `rtype_int` / `rtype_float`,
//!   etc., rstr.py:119-449 + 651-737). The struct skeletons and
//!   module-global singletons land here today; method bodies arrive
//!   incrementally.
//! * `LLHelpers.ll_*` helper graphs (`ll_str2int` / `ll_str2float`,
//!   `ll_startswith` / `ll_endswith` / `ll_find` / `ll_strip` /
//!   `ll_lower` / `ll_upper` / `ll_split` / `ll_join` / `ll_replace`)
//!   live in `lltypesystem/rstr.rs` and land incrementally.

use std::sync::Arc;
use std::sync::OnceLock;

use crate::annotator::model::{SomeObjectTrait, SomeValue};
use crate::flowspace::model::{
    Block, BlockRef, BlockRefExt, ConstValue, Constant, FunctionGraph, GraphFunc, Hlvalue, Link,
    SpaceOperation, Variable,
};
use crate::flowspace::pygraph::PyGraph;
use crate::rlib::rstring::{
    StringKind, blk, bool_const, branch, emit_bin, emit_direct_call, emit_getitem, emit_len,
    emit_ord, emit_un, goto, hl, ret, signed_const, v,
};
use crate::rlib::runicode::{
    self, emit_cmp, emit_int, finish_named_graph, hls, new_graph, with_args,
};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::llmemory::sizeof_wchar_t;
use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
use crate::translator::rtyper::lltypesystem::rbuilder::{UNICODEBUILDERPTR, UnicodeBuilderRepr};
use crate::translator::rtyper::lltypesystem::rbytearray::{
    BYTEARRAYPTR, build_ll_str2bytearray_helper_graph,
};
use crate::translator::rtyper::lltypesystem::rstr::{
    ConstUnicodeCacheKey, ConvertChars, STRPTR, UNICODEPTR, build_ll_chr2str_helper_graph,
    build_ll_convert_chars_helper_graph, build_ll_count_char_helper_graph,
    build_ll_endswith_char_helper_graph, build_ll_endswith_helper_graph,
    build_ll_find_char_helper_graph, build_ll_find_helper_graph_on, build_ll_int_helper_graph,
    build_ll_join_chars_helper_graph_for, build_ll_join_chars_isvirtual_helper_graph,
    build_ll_join_chars_look_inside_iff_helper_graph_for,
    build_ll_join_chars_trampoline_helper_graph_for, build_ll_join_helper_graph,
    build_ll_join_strs_helper_graph_for, build_ll_join_strs_look_inside_iff_helper_graph_for,
    build_ll_join_strs_trampoline_helper_graph_for, build_ll_replace_chr_chr_helper_graph,
    build_ll_rfind_char_helper_graph, build_ll_rfind_helper_graph_on,
    build_ll_startswith_char_helper_graph, build_ll_startswith_helper_graph,
    build_ll_str_is_true_helper_graph, build_ll_str_string_helper_graph,
    build_ll_str2unicode_helper_graph, build_ll_strcmp_helper_graph,
    build_ll_strconcat_helper_graph, build_ll_streq_helper_graph,
    build_ll_strfasthash_helper_graph, build_ll_strhash_helper_graph,
    build_ll_string_casefold_helper_graph, build_ll_string_isxxx_helper_graph,
    build_ll_stringslice_helper_graph, build_ll_stritem_checked_helper_graph,
    build_ll_stritem_helper_graph, build_ll_stritem_nonneg_checked_helper_graph,
    build_ll_stritem_nonneg_helper_graph, build_ll_strlen_helper_graph,
    build_ll_unichr2str_helper_graph, close_assert_ptr_not_none, const_str_cache_llstr,
    const_unicode_cache_llunicode, null_str_ptr, null_unicode_ptr, temp_ptr_lltype,
};
use crate::translator::rtyper::rlist::{
    ListLengthItems, build_ll_alloc_and_set_isconstant_helper_graph,
    build_ll_fixed_items_helper_graph, build_ll_fixed_length_helper_graph,
    build_ll_items_helper_graph, build_ll_length_helper_graph, list_length_items_view,
};
use crate::translator::rtyper::rmodel::{RTypeResult, Repr, ReprState, hop_arg_const_string};
use crate::translator::rtyper::rtyper::{
    ConvertedTo, GenopResult, HighLevelOp, LowLevelFunction, LowLevelOpList, RPythonTyper,
    constant_with_lltype, exception_args, functionptr_const, helper_pygraph_from_graph,
    variable_with_lltype,
};

/// RPython `str_decode_utf8(s)` (`rstr.py`).
///
/// `UnicodeDecodeError('utf8', s, pos, pos + 1, 'whatever')` is the
/// prebuilt instance of the class: the rtyper drops the arguments of a
/// builtin exception.
fn build_str_decode_utf8_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
) -> Result<PyGraph, TyperError> {
    let kind = StringKind::from_ptr(STRPTR.clone())?;
    let funcptr = |helper: LowLevelFunction| -> Result<Hlvalue, TyperError> {
        functionptr_const(rtyper, &helper).map(Hlvalue::Constant)
    };
    let ll_new = funcptr(UnicodeBuilderRepr::ll_new(rtyper)?)?;
    let ll_build = funcptr(UnicodeBuilderRepr::ll_build(rtyper)?)?;
    let ll_append_char = funcptr(UnicodeBuilderRepr::ll_append_char(rtyper)?)?;
    let invalid_cont_byte = runicode::funcptr_invalid_cont_byte(rtyper)?;
    let invalid_byte_2_of_3 = runicode::funcptr_invalid_byte_2_of_3(rtyper)?;
    let invalid_byte_2_of_4 = runicode::funcptr_invalid_byte_2_of_4(rtyper)?;

    let signed = |name: &str| v(name, LowLevelType::Signed);
    let s = v("s", STRPTR.clone());
    let size = signed("size");
    let result = v("result", UNICODEBUILDERPTR.clone());
    let pos = signed("pos");
    let ordch: [Variable; 4] = std::array::from_fn(|i| signed(&format!("ordch{}", i + 1)));
    // `s, size, result, pos`, then the bytes read so far.
    let c = vec![s.clone(), size.clone(), result.clone(), pos.clone()];
    let c_ord = |n: usize| [&c[..], &ordch[..n]].concat();

    let (graph, start) = new_graph(name, vec![s.clone()], UNICODEPTR.clone());
    let returnblock = graph.returnblock.clone();
    let exceptblock = graph.exceptblock.clone();
    let decode_error = exception_args("UnicodeDecodeError")?;

    // result.append(unichr(code))
    let append = |block: &BlockRef, code: Hlvalue| {
        let ch = emit_un(
            block,
            "cast_int_to_unichar",
            code,
            "ch",
            LowLevelType::UniChar,
        );
        emit_direct_call(
            block,
            ll_append_char.clone(),
            vec![hl(&result), hl(&ch)],
            "v",
            LowLevelType::Void,
        );
    };
    // ord(s[pos + delta])
    let read = |block: &BlockRef, delta: i64| {
        let index = if delta == 0 {
            pos.clone()
        } else {
            emit_int(block, "int_add", hl(&pos), delta)
        };
        let ch = emit_getitem(&kind, block, &s, hl(&index));
        emit_ord(&kind, block, ch)
    };
    // if <callee>(*args): raise UnicodeDecodeError(...)
    let reject = |block: &BlockRef, callee: &Hlvalue, args: Vec<Hlvalue>, live: &[Variable]| {
        let next = blk(live.to_vec());
        let invalid = emit_direct_call(block, callee.clone(), args, "invalid", LowLevelType::Bool);
        branch(
            block,
            invalid,
            decode_error.clone(),
            exceptblock.clone(),
            hls(live),
            next.clone(),
        );
        next
    };
    // Sum of `(byte & mask) << shift`.
    let combine = |block: &BlockRef, parts: &[(&Variable, i64, i64)]| {
        let mut total: Option<Variable> = None;
        for &(byte, mask, shift) in parts {
            let mut bits = emit_int(block, "int_and", hl(byte), mask);
            if shift != 0 {
                bits = emit_int(block, "int_lshift", hl(&bits), shift);
            }
            total = Some(match total {
                None => bits,
                Some(total) => emit_bin(
                    block,
                    "int_add",
                    hl(&total),
                    hl(&bits),
                    "code",
                    LowLevelType::Signed,
                ),
            });
        }
        total.expect("at least one byte")
    };

    // size = len(s); if size == 0: return u''
    let new = blk(vec![s.clone(), size.clone()]);
    let loop_ = blk(c.clone());
    let n = emit_len(&kind, &start, &s);
    let is_empty = emit_cmp(&start, "int_eq", &n, 0);
    let empty = const_unicode_cache_llunicode(&ConstUnicodeCacheKey::from_unicode(""))
        .map_err(TyperError::message)?;
    branch(
        &start,
        is_empty,
        vec![constant_with_lltype(
            ConstValue::LLPtr(Box::new(empty)),
            UNICODEPTR.clone(),
        )],
        returnblock.clone(),
        vec![hl(&s), hl(&n)],
        new.clone(),
    );
    // result = UnicodeBuilder(size); pos = 0
    let builder = emit_direct_call(
        &new,
        ll_new,
        vec![hl(&size)],
        "result",
        UNICODEBUILDERPTR.clone(),
    );
    goto(
        &new,
        vec![hl(&s), hl(&size), hl(&builder), signed_const(0)],
        loop_.clone(),
    );
    // pos += n; the head of the next iteration
    let advance = |block: &BlockRef, n: i64| {
        let next = emit_int(block, "int_add", hl(&pos), n);
        goto(block, with_args(&c[..3], &[&next]), loop_.clone());
    };

    // while pos < size:
    let body = blk(c.clone());
    let done = blk(vec![result.clone()]);
    let more = emit_bin(
        &loop_,
        "int_lt",
        hl(&pos),
        hl(&size),
        "more",
        LowLevelType::Bool,
    );
    branch(
        &loop_,
        more,
        hls(&c),
        body.clone(),
        vec![hl(&result)],
        done.clone(),
    );
    // return result.build()
    let built = emit_direct_call(
        &done,
        ll_build,
        vec![hl(&result)],
        "res",
        UNICODEPTR.clone(),
    );
    ret(&done, hl(&built), returnblock);

    // ordch1 = ord(s[pos]); if ordch1 < 0x80:
    let ascii = blk(c_ord(1));
    let multi = blk(c_ord(1));
    let ordch1 = read(&body, 0);
    let is_ascii = emit_cmp(&body, "int_lt", &ordch1, 0x80);
    let args = with_args(&c, &[&ordch1]);
    branch(
        &body,
        is_ascii,
        args.clone(),
        ascii.clone(),
        args,
        multi.clone(),
    );
    append(&ascii, hl(&ordch[0]));
    advance(&ascii, 1);

    // n = ord(runicode._utf8_code_length[ordch1 - 0x80])
    // if pos + n > size: raise UnicodeDecodeError(...)
    let n = signed("n");
    let c_n = [&c_ord(1)[..], &[n.clone()]].concat();
    let table = const_str_cache_llstr(&runicode::UTF8_CODE_LENGTH).map_err(TyperError::message)?;
    let table_chars = v("table", kind.chars_array_ptr_lltype.clone());
    multi.borrow_mut().operations.push(SpaceOperation::new(
        "getsubstruct",
        vec![
            constant_with_lltype(ConstValue::LLPtr(Box::new(table)), STRPTR.clone()),
            constant_with_lltype(ConstValue::byte_str("chars"), LowLevelType::Void),
        ],
        hl(&table_chars),
    ));
    let index = emit_int(&multi, "int_sub", hl(&ordch[0]), 0x80);
    let length = emit_bin(
        &multi,
        "getarrayitem",
        hl(&table_chars),
        hl(&index),
        "length",
        LowLevelType::Char,
    );
    let length = emit_ord(&kind, &multi, length);
    let end = emit_bin(
        &multi,
        "int_add",
        hl(&pos),
        hl(&length),
        "end",
        LowLevelType::Signed,
    );
    let truncated = emit_bin(
        &multi,
        "int_gt",
        hl(&end),
        hl(&size),
        "truncated",
        LowLevelType::Bool,
    );
    let mut dispatch = blk(c_n.clone());
    branch(
        &multi,
        truncated,
        decode_error.clone(),
        exceptblock.clone(),
        with_args(&c_ord(1), &[&length]),
        dispatch.clone(),
    );
    // if n == 0: raise ... elif n == 1: assert 0 ... elif n == 2: ...
    let mut arm = |value: i64, args: Vec<Hlvalue>, target: BlockRef| {
        let is_value = emit_cmp(&dispatch, "int_eq", &n, value);
        let next = blk(c_n.clone());
        branch(&dispatch, is_value, args, target, hls(&c_n), next.clone());
        dispatch = next;
    };
    let two = blk(c_ord(1));
    let three = blk(c_ord(1));
    let four = blk(c_ord(1));
    arm(0, decode_error.clone(), exceptblock.clone());
    arm(1, exception_args("AssertionError")?, exceptblock.clone());
    arm(2, hls(&c_ord(1)), two.clone());
    arm(3, hls(&c_ord(1)), three.clone());
    arm(4, hls(&c_ord(1)), four.clone());
    goto(&dispatch, hls(&c), loop_.clone());

    // n == 2
    let ordch2 = read(&two, 1);
    let read_two = blk(c_ord(2));
    goto(&two, with_args(&c_ord(1), &[&ordch2]), read_two.clone());
    let two = reject(
        &read_two,
        &invalid_cont_byte,
        vec![hl(&ordch[1])],
        &c_ord(2),
    );
    let code = combine(&two, &[(&ordch[0], 0x1F, 6), (&ordch[1], 0x3F, 0)]);
    append(&two, hl(&code));
    advance(&two, 2);

    // n == 3
    let ordch2 = read(&three, 1);
    let ordch3 = read(&three, 2);
    let read_three = blk(c_ord(3));
    goto(
        &three,
        with_args(&c_ord(1), &[&ordch2, &ordch3]),
        read_three.clone(),
    );
    let three = reject(
        &read_three,
        &invalid_byte_2_of_3,
        vec![hl(&ordch[0]), hl(&ordch[1]), bool_const(true)],
        &c_ord(3),
    );
    let three = reject(&three, &invalid_cont_byte, vec![hl(&ordch[2])], &c_ord(3));
    let code = combine(
        &three,
        &[
            (&ordch[0], 0x0F, 12),
            (&ordch[1], 0x3F, 6),
            (&ordch[2], 0x3F, 0),
        ],
    );
    append(&three, hl(&code));
    advance(&three, 3);

    // n == 4
    let ordch2 = read(&four, 1);
    let ordch3 = read(&four, 2);
    let ordch4 = read(&four, 3);
    let read_four = blk(c_ord(4));
    goto(
        &four,
        with_args(&c_ord(1), &[&ordch2, &ordch3, &ordch4]),
        read_four.clone(),
    );
    let four = reject(
        &read_four,
        &invalid_byte_2_of_4,
        vec![hl(&ordch[0]), hl(&ordch[1])],
        &c_ord(4),
    );
    let four = reject(&four, &invalid_cont_byte, vec![hl(&ordch[2])], &c_ord(4));
    let four = reject(&four, &invalid_cont_byte, vec![hl(&ordch[3])], &c_ord(4));
    let code = combine(
        &four,
        &[
            (&ordch[0], 0x07, 18),
            (&ordch[1], 0x3F, 12),
            (&ordch[2], 0x3F, 6),
            (&ordch[3], 0x3F, 0),
        ],
    );
    // if rffi.sizeof(UniChar) == 4 or c <= 0xFFFF:
    if sizeof_wchar_t() == 4 {
        append(&four, hl(&code));
        advance(&four, 4);
    } else {
        let codepoint = signed("c");
        let live = [&c[..], &[codepoint.clone()]].concat();
        let bmp = blk(live.clone());
        let pair = blk(live);
        let is_bmp = emit_cmp(&four, "int_le", &code, 0xFFFF);
        let args = with_args(&c, &[&code]);
        branch(&four, is_bmp, args.clone(), bmp.clone(), args, pair.clone());
        append(&bmp, hl(&codepoint));
        advance(&bmp, 4);
        // The two surrogates of c - 0x10000.
        let offset = emit_int(&pair, "int_sub", hl(&codepoint), 0x10000);
        let high = emit_int(&pair, "int_rshift", hl(&offset), 10);
        let high = emit_int(&pair, "int_add", hl(&high), 0xD800);
        append(&pair, hl(&high));
        let low = emit_int(&pair, "int_and", hl(&offset), 0x03FF);
        let low = emit_int(&pair, "int_add", hl(&low), 0xDC00);
        append(&pair, hl(&low));
        advance(&pair, 4);
    }

    Ok(finish_named_graph(graph, name, &["s"], false))
}

/// `assert value is not None`, then the converted value of `convert`; the
/// shape of `AbstractStringRepr.ll_decode_utf8` and
/// `AbstractUnicodeRepr.ll_encode_utf8` (`rstr.py`), both `@jit.elidable`.
fn build_ll_utf8_codec_helper_graph(
    name: &str,
    argname: &str,
    arg: LowLevelType,
    result: LowLevelType,
    convert: impl FnOnce(&BlockRef, &Variable) -> Result<Variable, TyperError>,
) -> Result<PyGraph, TyperError> {
    let value = v(argname, arg);
    let (graph, start) = new_graph(name, vec![value.clone()], result);
    let body = blk(vec![value.clone()]);
    close_assert_ptr_not_none(
        &start,
        &value,
        vec![hl(&value)],
        body.clone(),
        graph.exceptblock.clone(),
        exception_args("AssertionError")?,
    );
    let converted = convert(&body, &value)?;
    ret(&body, hl(&converted), graph.returnblock.clone());
    Ok(finish_named_graph(graph, name, &[argname], true))
}

/// RPython `AbstractStringRepr.ll_decode_utf8` (`rstr.py`).
fn ll_decode_utf8_function(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    rtyper.lowlevel_helper_function_with_builder(
        "ll_decode_utf8".to_string(),
        vec![STRPTR.clone()],
        UNICODEPTR.clone(),
        |rtyper, _args, _result| {
            let str_decode_utf8 = rtyper.lowlevel_helper_function_with_builder(
                "str_decode_utf8".to_string(),
                vec![STRPTR.clone()],
                UNICODEPTR.clone(),
                |rtyper, _args, _result| {
                    build_str_decode_utf8_helper_graph(rtyper, "str_decode_utf8")
                },
            )?;
            let str_decode_utf8 = functionptr_const(rtyper, &str_decode_utf8)?;
            build_ll_utf8_codec_helper_graph(
                "ll_decode_utf8",
                "llvalue",
                STRPTR.clone(),
                UNICODEPTR.clone(),
                |block, value| {
                    Ok(emit_direct_call(
                        block,
                        Hlvalue::Constant(str_decode_utf8),
                        vec![hl(value)],
                        "u",
                        UNICODEPTR.clone(),
                    ))
                },
            )
        },
    )
}

/// RPython `AbstractUnicodeRepr.ll_encode_utf8` (`rstr.py`).
fn ll_encode_utf8_function(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    rtyper.lowlevel_helper_function_with_builder(
        "ll_encode_utf8".to_string(),
        vec![UNICODEPTR.clone()],
        STRPTR.clone(),
        |rtyper, _args, _result| {
            let encode = runicode::unicode_encode_utf_8_elidable(rtyper)?;
            let encode = functionptr_const(rtyper, &encode)?;
            let strict = const_str_cache_llstr(b"strict").map_err(TyperError::message)?;
            let strict = constant_with_lltype(ConstValue::LLPtr(Box::new(strict)), STRPTR.clone());
            let kind = StringKind::from_ptr(UNICODEPTR.clone())?;
            build_ll_utf8_codec_helper_graph(
                "ll_encode_utf8",
                "ll_s",
                UNICODEPTR.clone(),
                STRPTR.clone(),
                |block, s| {
                    let size = emit_len(&kind, block, s);
                    Ok(emit_direct_call(
                        block,
                        Hlvalue::Constant(encode),
                        vec![hl(s), hl(&size), strict, bool_const(true)],
                        "bytes",
                        STRPTR.clone(),
                    ))
                },
            )
        },
    )
}

/// `StringRepr.ll_decode_latin1`, `UnicodeRepr.ll_str` and
/// `UnicodeRepr.ll_encode_latin1` (`lltypesystem/rstr.py`).
fn ll_convert_chars_function(
    rtyper: &RPythonTyper,
    name: &'static str,
    src: LowLevelType,
    dst: LowLevelType,
    spec: ConvertChars,
) -> Result<LowLevelFunction, TyperError> {
    rtyper.lowlevel_helper_function_with_builder(
        name.to_string(),
        vec![src.clone()],
        dst.clone(),
        move |_rtyper, _args, _result| build_ll_convert_chars_helper_graph(name, src, dst, spec),
    )
}

/// `UnicodeRepr.ll_str` (`lltypesystem/rstr.py`), the ASCII encoder.
fn ll_unicode_str_function(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    ll_convert_chars_function(
        rtyper,
        "ll_str",
        UNICODEPTR.clone(),
        STRPTR.clone(),
        ConvertChars {
            limit: Some(127),
            null_is_none: true,
            elidable: true,
        },
    )
}

/// RPython `AbstractStringRepr.rtype_method_decode` (`rstr.py`).
fn rtype_method_decode(self_repr: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    let encoding = constant_encoding(hop, "encoding must be a constant")?;
    let v_self = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
    hop.exception_is_here()?;
    let helper = match encoding.as_str() {
        "ascii" => lowlevel_str2unicode_function(&hop.rtyper)?,
        "latin-1" => ll_convert_chars_function(
            &hop.rtyper,
            "ll_decode_latin1",
            STRPTR.clone(),
            UNICODEPTR.clone(),
            ConvertChars {
                limit: None,
                null_is_none: false,
                elidable: false,
            },
        )?,
        "utf-8" | "utf8" => ll_decode_utf8_function(&hop.rtyper)?,
        _ => {
            return Err(TyperError::message(format!(
                "encoding {encoding} not implemented"
            )));
        }
    };
    hop.gendirectcall(&helper, vec![v_self])
}

/// RPython `AbstractUnicodeRepr.rtype_method_encode` (`rstr.py`), for a
/// regular unicode string. [`UniCharRepr`] takes the
/// `unichar.encode('ascii')` arm itself, where `self.ll_str` is its own.
fn rtype_method_encode(self_repr: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    let encoding = constant_encoding(hop, "encoding must be constant")?;
    let v_self = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
    hop.exception_is_here()?;
    let helper = match encoding.as_str() {
        "ascii" => ll_unicode_str_function(&hop.rtyper)?,
        "latin-1" => ll_convert_chars_function(
            &hop.rtyper,
            "ll_encode_latin1",
            UNICODEPTR.clone(),
            STRPTR.clone(),
            ConvertChars {
                limit: Some(255),
                null_is_none: false,
                elidable: true,
            },
        )?,
        "utf-8" | "utf8" => ll_encode_utf8_function(&hop.rtyper)?,
        _ => {
            return Err(TyperError::message(format!(
                "encoding {encoding} not implemented"
            )));
        }
    };
    hop.gendirectcall(&helper, vec![v_self])
}

/// `hop.args_s[1].const`, or `TyperError(message)` when it is not constant.
fn constant_encoding(hop: &HighLevelOp, message: &str) -> Result<String, TyperError> {
    let is_constant = hop
        .args_s
        .borrow()
        .get(1)
        .is_some_and(SomeValue::is_constant);
    if !is_constant {
        return Err(TyperError::message(message));
    }
    hop_arg_const_string(hop, 1)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AbstractStringIteratorRepr;

impl AbstractStringIteratorRepr {
    /// RPython `AbstractStringIteratorRepr.newiter(self, hop)` (`rstr.py`).
    pub fn newiter(&self, _hop: &HighLevelOp) -> RTypeResult {
        Err(TyperError::missing_rtype_operation(
            "AbstractStringIteratorRepr.newiter",
        ))
    }

    /// RPython `AbstractStringIteratorRepr.rtype_next(self, hop)` (`rstr.py`).
    pub fn rtype_next(&self, _hop: &HighLevelOp) -> RTypeResult {
        Err(TyperError::missing_rtype_operation(
            "AbstractStringIteratorRepr.rtype_next",
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AbstractLLHelpers;

impl AbstractLLHelpers {
    pub fn ll_char_isspace(ch: u32) -> bool {
        ch == 32 || (9..=13).contains(&ch)
    }

    pub fn ll_char_isdigit(ch: u32) -> bool {
        (48..=57).contains(&ch)
    }

    pub fn ll_char_isalpha(ch: u32) -> bool {
        (65..=90).contains(&ch) || (97..=122).contains(&ch)
    }

    pub fn ll_char_isalnum(ch: u32) -> bool {
        Self::ll_char_isalpha(ch) || Self::ll_char_isdigit(ch)
    }
}

// ____________________________________________________________
// StringRepr / UnicodeRepr — `rpython/rtyper/lltypesystem/rstr.py`
// + `:247`. The upstream class hierarchy splits over two files:
// `rstr.py` `class AbstractStringRepr(Repr)` carries the abstract
// method surface (`rtype_len`, `rtype_bool`, `rtype_method_startswith`
// / `endswith` / `find` / `count` / `strip` / `lower` / `upper` /
// `split` / `join` / `replace` / `format`, `rtype_int` / `rtype_float`,
// pairtype `rtype_eq` / `rtype_add` / `rtype_getitem`); the
// lltypesystem subclasses bind `lowleveltype = Ptr(STR)` / `Ptr(UNICODE)`
// and dispatch to `LLHelpers.ll_*` graphs.
//
// Pyre lands the **struct skeleton + module-global singletons** today
// (struct skeleton + module-global singletons).
// Method bodies arrive in slices 4-12 alongside the `LLHelpers.ll_*`
// helper graphs in `lltypesystem/rstr.rs`. Until then the trait
// methods inherit `Repr`'s default `rtype_*` impls, which surface
// `MissingRTypeOperation` errors with the upstream method name.

/// RPython `class AbstractStringRepr(Repr)` (`rstr.py`), collapsed
/// with the lltypesystem `StringRepr` lowleveltype binding. The upstream
/// concrete name is re-exposed from `lltypesystem/rstr.rs`.
///
/// ```python
/// class StringRepr(BaseLLStringRepr, AbstractStringRepr):
///     lowleveltype = Ptr(STR)
///     basetype = str
///     base = Char
///     CACHE = CONST_STR_CACHE
/// ```
///
/// The `basetype` / `base` / `CACHE` attributes only matter for
/// `BaseLLStringRepr.convert_const` (`lltypesystem/rstr.py`)
/// which lands later. Today the struct just carries
/// `lowleveltype = Ptr(STR)` so [`super::rmodel::rtyper_makerepr`]
/// can return the singleton when `SomeString` shows up. Per-method
/// `rtype_*` calls fall through `Repr`'s default `MissingRTypeOperation`
/// stubs until each method body lands.
#[derive(Debug)]
pub struct AbstractStringRepr {
    state: ReprState,
    lltype: LowLevelType,
}

pub(crate) type StringRepr = AbstractStringRepr;

impl StringRepr {
    pub fn new() -> Self {
        StringRepr {
            state: ReprState::new(),
            lltype: STRPTR.clone(),
        }
    }

    /// RPython `StringRepr.char_repr = char_repr` (`lltypesystem/rstr.py`)
    /// class-level attribute. Pyre exposes the link as a method that
    /// returns the module-global [`char_repr`] singleton.
    pub fn char_repr(&self) -> Arc<CharRepr> {
        char_repr()
    }
}

impl Default for StringRepr {
    fn default() -> Self {
        Self::new()
    }
}

/// `PtrRepr.rtype_setattr` (`rptr.py`) on `StringRepr.lowleveltype = Ptr(STR)`
/// (`rstr.py`). High-level strings have no setattr; pyre dest-Str unifies a
/// `Ptr(STR)` allocation with `SomeString`, so `mallocstr`'s `r.hash = 0` and
/// the varsize length word of `_arrayfld` (`len(s.chars)`) arrive here.
fn rtype_str_gcstruct_setattr(repr: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    let attr = hop_arg_const_string(hop, 1)?;
    let value_is_integer = hop
        .args_s
        .borrow()
        .get(2)
        .is_some_and(|s| matches!(s, SomeValue::Integer(_)));
    let field_type = str_gcstruct_setattr_field_type(repr.lowleveltype(), &attr, value_is_integer)?;
    assert!(
        !field_type.is_container_type(),
        "StringRepr.rtype_setattr: field {attr:?} is a container"
    );
    let r_value = hop
        .args_r
        .borrow()
        .get(2)
        .and_then(|r| r.as_ref())
        .cloned()
        .ok_or_else(|| TyperError::message("StringRepr.rtype_setattr missing value repr"))?;
    let void = LowLevelType::Void;
    let vlist = hop.inputargs(vec![
        ConvertedTo::from(repr),
        ConvertedTo::from(&void),
        ConvertedTo::from(&r_value),
    ])?;
    hop.genop("setfield", vlist, GenopResult::Void);
    Ok(None)
}

fn str_gcstruct_setattr_field_type(
    lltype: &LowLevelType,
    attr: &str,
    value_is_integer: bool,
) -> Result<LowLevelType, TyperError> {
    let LowLevelType::Ptr(ptr) = lltype else {
        return Err(TyperError::message(format!(
            "StringRepr.rtype_setattr expected Ptr, got {lltype:?}"
        )));
    };
    let struct_t = match &ptr.TO {
        PtrTarget::Struct(s) => s.clone(),
        PtrTarget::ForwardReference(fwd) => match fwd.resolved() {
            Some(LowLevelType::Struct(s)) => *s,
            _ => {
                return Err(TyperError::message(ptr._nofield(attr)));
            }
        },
        _ => return Err(TyperError::message(ptr._nofield(attr))),
    };
    if let Some(field_type) = struct_t.getattr_field_type(attr) {
        return Ok(field_type);
    }
    // rstr STR/UNICODE = `{hash, chars: Array}`; the Array length word is
    // `len(s.chars)` (`ll_strlen`), not a `_flds` name. Pyre's overlay
    // stores that word as `length` (`LowlevelStringHeader.length` /
    // `Utf8Str.length`). `PtrRepr.rtype_setattr` (`rptr.py`) looks up
    // the declared field and rejects every other name.
    if attr == "length" && struct_t._arrayfld.is_some() && value_is_integer {
        return Ok(LowLevelType::Unsigned);
    }
    Err(TyperError::message(struct_t._nofield(attr)))
}

impl Repr for StringRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "StringRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::StringRepr
    }

    /// `BaseLLStringRepr.convert_const` (`lltypesystem/rstr.py`):
    /// `None` → `nullptr(self.lowleveltype.TO)`, a `str` value → the
    /// prebuilt ll string (`self.ll.llstr(value)`, cached in
    /// `CONST_STR_CACHE`).  The cache exists upstream so one host
    /// string maps to one prebuilt container identity; pyre's
    /// `CONST_STR_CACHE` mirror keys the interned `_ptr` by the byte
    /// payload.
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        match value {
            ConstValue::None => Ok(Constant::with_concretetype(
                ConstValue::LLPtr(Box::new(null_str_ptr())),
                self.lltype.clone(),
            )),
            ConstValue::ByteStr(s) => {
                let p = const_str_cache_llstr(s).map_err(TyperError::message)?;
                Ok(Constant::with_concretetype(
                    ConstValue::LLPtr(Box::new(p)),
                    self.lltype.clone(),
                ))
            }
            other => Err(TyperError::message(format!("not a str: {other:?}"))),
        }
    }

    /// RPython `AbstractStringRepr.rtype_len(self, hop)` (`rstr.py`).
    fn rtype_len(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_len(self, hop, "ll_strlen", STRPTR.clone())
    }

    /// `PtrRepr.rtype_setattr` on `Ptr(STR)` (`rptr.py` / `mallocstr`).
    fn rtype_setattr(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_str_gcstruct_setattr(self, hop)
    }

    /// RPython `AbstractStringRepr.rtype_bool(self, hop)`
    /// (`rstr.py:124-132`).
    fn rtype_bool(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_bool(self, hop, "ll_str_is_true", STRPTR.clone())
    }

    /// RPython `AbstractStringRepr.rtype_unicode` (`rstr.py`):
    /// non-constant byte strings lower through `LLHelpers.ll_str2unicode`.
    fn rtype_unicode(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_unicode(self, hop)
    }

    /// RPython `AbstractStringRepr.rtype_bytearray` (`rstr.py`).
    fn rtype_bytearray(&self, hop: &HighLevelOp) -> RTypeResult {
        hop.exception_is_here()?;
        let v_str = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_str2bytearray".to_string(),
            vec![STRPTR.clone()],
            BYTEARRAYPTR.clone(),
            move |_rtyper, _args, _result| build_ll_str2bytearray_helper_graph("ll_str2bytearray"),
        )?;
        hop.gendirectcall(&helper, vec![v_str])
    }

    /// RPython `AbstractStringRepr.rtype_int` (`rstr.py`):
    /// dispatch to `LLHelpers.ll_int(s, base)`.
    fn rtype_int(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_int(self, hop, "ll_int", STRPTR.clone())
    }

    /// RPython `Repr.rtype_str` (`rmodel.py`):
    /// `return hop.gendirectcall(self.ll_str, v_self)`.  For `Ptr(STR)`,
    /// `ll_str` returns the receiver unchanged when non-null, else the
    /// constant `'None'`.
    fn rtype_str(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_str(self, hop, "ll_str", STRPTR.clone())
    }

    /// RPython `AbstractStringRepr.rtype_getslice` (`rstr.py`).
    fn rtype_getslice(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_getslice(self, hop, "ll_stringslice", STRPTR.clone())
    }

    /// RPython `AbstractStringRepr.rtype_method_*` dispatch table
    /// (`rstr.py:134-449`). Pyre lands methods incrementally; today
    /// `startswith` (rstr.py:134-145) and `endswith` (rstr.py:147-158)
    /// lower.
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            "startswith" => rtype_abstract_string_method_startswith(
                self,
                hop,
                "ll_startswith",
                "ll_startswith_char",
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            "endswith" => rtype_abstract_string_method_endswith(
                self,
                hop,
                "ll_endswith",
                "ll_endswith_char",
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            "find" => rtype_abstract_string_method_find(
                self,
                hop,
                false,
                "ll_find",
                "ll_find_char",
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            "rfind" => rtype_abstract_string_method_find(
                self,
                hop,
                true,
                "ll_rfind",
                "ll_rfind_char",
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            "count" => rtype_abstract_string_method_findlike_char(
                self,
                hop,
                "ll_count_char",
                FindLikeCharKind::Count,
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            "isdigit" => rtype_abstract_string_method_isdigit(
                self,
                hop,
                "ll_isdigit",
                "ll_char_isdigit",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
            ),
            "isalpha" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_isalpha",
                "ll_char_isalpha",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
                StringIsxxxPredicate::OrConditions(ISALPHA_CONDITIONS),
            ),
            "isalnum" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_isalnum",
                "ll_char_isalnum",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
                StringIsxxxPredicate::OrConditions(ISALNUM_CONDITIONS),
            ),
            "isspace" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_isspace",
                "ll_char_isspace",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
                StringIsxxxPredicate::OrConditions(ISSPACE_CONDITIONS),
            ),
            "isupper" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_isupper",
                "ll_char_isupper",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
                StringIsxxxPredicate::InRange(65, 90),
            ),
            "islower" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_islower",
                "ll_char_islower",
                STRPTR.clone(),
                LowLevelType::Char,
                "cast_char_to_int",
                StringIsxxxPredicate::InRange(97, 122),
            ),
            "upper" => rtype_abstract_string_method_casefold(
                self,
                hop,
                "ll_upper",
                "ll_upper_char",
                97,
                122,
                -32,
            ),
            "lower" => rtype_abstract_string_method_casefold(
                self,
                hop,
                "ll_lower",
                "ll_lower_char",
                65,
                90,
                32,
            ),
            "replace" => rtype_abstract_string_method_replace(
                self,
                hop,
                "ll_replace_chr_chr",
                STRPTR.clone(),
                LowLevelType::Char,
            ),
            // `AbstractStringRepr.rtype_method_join` (`rstr.py`).
            "join" => rtype_method_join(hop),
            "decode" => rtype_method_decode(self, hop),
            _ => Err(TyperError::message(format!(
                "missing StringRepr.rtype_method_{method_name}"
            ))),
        }
    }

    /// RPython `AbstractStringRepr.get_ll_eq_function` (`rstr.py`):
    ///
    /// ```python
    /// def get_ll_eq_function(self):
    ///     return self.ll.ll_streq
    /// ```
    fn get_ll_eq_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let name = "ll_streq".to_string();
        let ptr_for_builder = STRPTR.clone();
        rtyper
            .lowlevel_helper_function_with_builder(
                name.clone(),
                vec![STRPTR.clone(), STRPTR.clone()],
                LowLevelType::Bool,
                move |_rtyper, _args, _result| build_ll_streq_helper_graph(&name, ptr_for_builder),
            )
            .map(Some)
    }

    /// RPython `AbstractStringRepr.get_ll_hash_function` (`rstr.py`):
    ///
    /// ```python
    /// def get_ll_hash_function(self):
    ///     return self.ll.ll_strhash
    /// ```
    fn get_ll_hash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        rtyper
            .lowlevel_helper_function_with_builder(
                "ll_strhash".to_string(),
                vec![STRPTR.clone()],
                LowLevelType::Signed,
                move |rtyper_inner, _args, _result| {
                    build_ll_strhash_helper_graph(
                        rtyper_inner,
                        "ll_strhash",
                        STRPTR.clone(),
                        "_ll_strhash",
                        "_hash_string",
                    )
                },
            )
            .map(Some)
    }

    /// rstr.py `return self.ll.ll_strfasthash`
    fn get_ll_fasthash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let ptr_for_builder = STRPTR.clone();
        rtyper
            .lowlevel_helper_function_with_builder(
                "ll_strfasthash".to_string(),
                vec![STRPTR.clone()],
                LowLevelType::Signed,
                move |_rtyper, _args, _result| {
                    build_ll_strfasthash_helper_graph("ll_strfasthash", ptr_for_builder)
                },
            )
            .map(Some)
    }
}

/// RPython `class AbstractUnicodeRepr(AbstractStringRepr)` (`rstr.py`),
/// collapsed with the lltypesystem `UnicodeRepr` lowleveltype binding. The
/// upstream concrete name is re-exposed from `lltypesystem/rstr.rs`.
///
/// ```python
/// class UnicodeRepr(BaseLLStringRepr, AbstractUnicodeRepr):
///     lowleveltype = Ptr(UNICODE)
///     basetype = basestring
///     base = UniChar
///     CACHE = CONST_UNICODE_CACHE
/// ```
///
/// Mirror of [`StringRepr`] swapping `Ptr(STR)` → `Ptr(UNICODE)` and
/// the char-side backlink to `unichar_repr`.
#[derive(Debug)]
pub struct AbstractUnicodeRepr {
    state: ReprState,
    lltype: LowLevelType,
}

pub(crate) type UnicodeRepr = AbstractUnicodeRepr;

impl UnicodeRepr {
    pub fn new() -> Self {
        UnicodeRepr {
            state: ReprState::new(),
            lltype: UNICODEPTR.clone(),
        }
    }

    /// RPython `UnicodeRepr.char_repr = unichar_repr`
    /// (`lltypesystem/rstr.py`).
    pub fn char_repr(&self) -> Arc<UniCharRepr> {
        unichar_repr()
    }
}

impl Default for UnicodeRepr {
    fn default() -> Self {
        Self::new()
    }
}

impl Repr for UnicodeRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "UnicodeRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::UnicodeRepr
    }

    /// `BaseLLStringRepr.convert_const` (`lltypesystem/rstr.py`) for
    /// `UnicodeRepr` (`basetype = basestring`, `base = UniChar`,
    /// `CACHE = CONST_UNICODE_CACHE`, `malloc = mallocunicode`).
    /// `None` is a typed null. A `str` or `unicode` constant is keyed
    /// by the host basestring (`CONST_UNICODE_CACHE`): an ASCII `str`
    /// compares equal to the `unicode` it decodes to (`'a' == u'a'`),
    /// and a non-ASCII `str` does not (`'\xff' != u'\xff'`). Each
    /// character is stored as `UniChar`
    /// (`cast_primitive(UniChar, value[i])`; a byte character is
    /// `unichr(ord(ch))`) and `ll_strhash` fills `hash`.
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        let key = match value {
            ConstValue::None => {
                return Ok(Constant::with_concretetype(
                    ConstValue::LLPtr(Box::new(null_unicode_ptr())),
                    self.lltype.clone(),
                ));
            }
            ConstValue::UniStr(s) => ConstUnicodeCacheKey::from_unicode(s),
            ConstValue::ByteStr(bytes) => ConstUnicodeCacheKey::from_bytes(bytes),
            other => {
                return Err(TyperError::message(format!("not a str: {other:?}")));
            }
        };
        let p = const_unicode_cache_llunicode(&key).map_err(TyperError::message)?;
        Ok(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(p)),
            self.lltype.clone(),
        ))
    }

    /// RPython `AbstractUnicodeRepr.rtype_len` inherits the
    /// `AbstractStringRepr.rtype_len` body (`rstr.py`); the
    /// only delta is the helper-graph identity (`ll_unilen`) and the
    /// pointer lltype (`Ptr(UNICODE)`).
    fn rtype_len(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_len(self, hop, "ll_unilen", UNICODEPTR.clone())
    }

    /// `PtrRepr.rtype_setattr` on `Ptr(UNICODE)` (`rptr.py` / `mallocunicode`).
    fn rtype_setattr(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_str_gcstruct_setattr(self, hop)
    }

    /// RPython `AbstractUnicodeRepr.rtype_bool` inherits
    /// `AbstractStringRepr.rtype_bool` (`rstr.py`); only the
    /// `is_true` helper identity (`ll_unicode_is_true`) and the
    /// pointer lltype differ.
    fn rtype_bool(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_bool(self, hop, "ll_unicode_is_true", UNICODEPTR.clone())
    }

    /// RPython `AbstractStringRepr.rtype_unicode` identity branch for
    /// values whose repr already equals the result UnicodeRepr.
    fn rtype_unicode(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_unicode(self, hop)
    }

    /// `Repr.rtype_str` (`rmodel.py`) with `UnicodeRepr.ll_str`
    /// (`lltypesystem/rstr.py`).
    fn rtype_str(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        let helper = ll_unicode_str_function(&hop.rtyper)?;
        hop.gendirectcall(&helper, vlist)
    }

    /// `AbstractStringRepr.rtype_int`, inherited by UnicodeRepr with
    /// the unicode-specialised helper graph.
    fn rtype_int(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_int(self, hop, "ll_unicode_int", UNICODEPTR.clone())
    }

    /// Inherited `AbstractStringRepr.rtype_getslice`, specialized to
    /// `Ptr(UNICODE)` and the unicode helper family.
    fn rtype_getslice(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_abstract_string_getslice(self, hop, "ll_unicode_slice", UNICODEPTR.clone())
    }

    /// RPython `AbstractUnicodeRepr.rtype_method_*` dispatch table
    /// (`rstr.py` inherited via `AbstractUnicodeRepr(AbstractStringRepr)`).
    /// Pyre lands methods incrementally; today `startswith` and
    /// `endswith` lower with helper-graph identities
    /// `ll_unicode_startswith` / `ll_unicode_endswith` (Ptr(UNICODE)).
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            "startswith" => rtype_abstract_string_method_startswith(
                self,
                hop,
                "ll_unicode_startswith",
                "ll_unicode_startswith_char",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            "endswith" => rtype_abstract_string_method_endswith(
                self,
                hop,
                "ll_unicode_endswith",
                "ll_unicode_endswith_char",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            "find" => rtype_abstract_string_method_find(
                self,
                hop,
                false,
                "ll_unicode_find",
                "ll_unicode_find_char",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            "rfind" => rtype_abstract_string_method_find(
                self,
                hop,
                true,
                "ll_unicode_rfind",
                "ll_unicode_rfind_char",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            "count" => rtype_abstract_string_method_findlike_char(
                self,
                hop,
                "ll_unicode_count_char",
                FindLikeCharKind::Count,
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            "isdigit" => rtype_abstract_string_method_isdigit(
                self,
                hop,
                "ll_unicode_isdigit",
                "ll_unichar_isdigit",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
            ),
            "isalpha" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_unicode_isalpha",
                "ll_unichar_isalpha",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                StringIsxxxPredicate::OrConditions(ISALPHA_CONDITIONS),
            ),
            "isalnum" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_unicode_isalnum",
                "ll_unichar_isalnum",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                StringIsxxxPredicate::OrConditions(ISALNUM_CONDITIONS),
            ),
            "isspace" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_unicode_isspace",
                "ll_unichar_isspace",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                StringIsxxxPredicate::OrConditions(ISSPACE_CONDITIONS),
            ),
            "isupper" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_unicode_isupper",
                "ll_unichar_isupper",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                StringIsxxxPredicate::InRange(65, 90),
            ),
            "islower" => rtype_abstract_string_method_isxxx(
                self,
                hop,
                "ll_unicode_islower",
                "ll_unichar_islower",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                StringIsxxxPredicate::InRange(97, 122),
            ),
            // `AbstractUnicodeRepr.rtype_method_upper` /
            // `rtype_method_lower` (`rstr.py`) raise TyperError instead of
            // inheriting `AbstractStringRepr.rtype_method_upper` /
            // `rtype_method_lower`.
            "upper" => Err(TyperError::message("Cannot do toupper on unicode string")),
            "lower" => Err(TyperError::message("Cannot do tolower on unicode string")),
            "replace" => rtype_abstract_string_method_replace(
                self,
                hop,
                "ll_unicode_replace_chr_chr",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            // `AbstractUnicodeRepr` inherits `AbstractStringRepr.rtype_method_join`.
            "join" => rtype_method_join(hop),
            "encode" => rtype_method_encode(self, hop),
            _ => Err(TyperError::message(format!(
                "missing UnicodeRepr.rtype_method_{method_name}"
            ))),
        }
    }

    /// Mirror of `StringRepr::get_ll_eq_function` for the Unicode pair —
    /// helper-cache key `ll_unicode_eq` (Ptr(UNICODE)).
    fn get_ll_eq_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let name = "ll_unicode_eq".to_string();
        let ptr_for_builder = UNICODEPTR.clone();
        rtyper
            .lowlevel_helper_function_with_builder(
                name.clone(),
                vec![UNICODEPTR.clone(), UNICODEPTR.clone()],
                LowLevelType::Bool,
                move |_rtyper, _args, _result| build_ll_streq_helper_graph(&name, ptr_for_builder),
            )
            .map(Some)
    }

    /// Mirror of `StringRepr::get_ll_hash_function` for the Unicode
    /// pair — helper-cache key `ll_unicode_hash` (Ptr(UNICODE)).
    fn get_ll_hash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        rtyper
            .lowlevel_helper_function_with_builder(
                "ll_unicode_hash".to_string(),
                vec![UNICODEPTR.clone()],
                LowLevelType::Signed,
                move |rtyper_inner, _args, _result| {
                    build_ll_strhash_helper_graph(
                        rtyper_inner,
                        "ll_unicode_hash",
                        UNICODEPTR.clone(),
                        "_ll_unicode_strhash",
                        "_hash_unicode_string",
                    )
                },
            )
            .map(Some)
    }

    /// rstr.py `return self.ll.ll_strfasthash` (unicode variant)
    fn get_ll_fasthash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let ptr_for_builder = UNICODEPTR.clone();
        rtyper
            .lowlevel_helper_function_with_builder(
                "ll_unicode_fasthash".to_string(),
                vec![UNICODEPTR.clone()],
                LowLevelType::Signed,
                move |_rtyper, _args, _result| {
                    build_ll_strfasthash_helper_graph("ll_unicode_fasthash", ptr_for_builder)
                },
            )
            .map(Some)
    }
}

/// RPython `string_repr = StringRepr()` (`lltypesystem/rstr.py`)
/// module-global. Pyre mirrors the upstream singleton via [`OnceLock`]
/// so every `SomeString.rtyper_makerepr(rtyper)` call returns the same
/// `Arc`.
pub(crate) fn string_repr() -> Arc<StringRepr> {
    static REPR: OnceLock<Arc<StringRepr>> = OnceLock::new();
    REPR.get_or_init(|| Arc::new(StringRepr::new())).clone()
}

/// RPython `unicode_repr = UnicodeRepr()` (`lltypesystem/rstr.py`)
/// module-global.
pub(crate) fn unicode_repr() -> Arc<UnicodeRepr> {
    static REPR: OnceLock<Arc<UnicodeRepr>> = OnceLock::new();
    REPR.get_or_init(|| Arc::new(UnicodeRepr::new())).clone()
}

/// RPython `AbstractStringRepr.rtype_len(self, hop)` (`rstr.py`):
///
/// ```python
/// def rtype_len(self, hop):
///     string_repr = self.repr
///     v_str, = hop.inputargs(string_repr)
///     return hop.gendirectcall(self.ll.ll_strlen, v_str)
/// ```
///
/// Shared body for the StringRepr / UnicodeRepr `rtype_len` impls —
/// both reprs carry the same `len(s.chars)` lowering, only the
/// pointer lltype (`Ptr(STR)` vs `Ptr(UNICODE)`) and helper-graph
/// identity differ.
fn rtype_abstract_string_len(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(self_repr)])?;
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype],
        LowLevelType::Signed,
        move |_rtyper, _args, _result| {
            build_ll_strlen_helper_graph(&helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `AbstractStringRepr.rtype_bool(self, hop)` (`rstr.py`):
///
/// ```python
/// def rtype_bool(self, hop):
///     s_str = hop.args_s[0]
///     if s_str.can_be_None:
///         string_repr = hop.args_r[0].repr
///         v_str, = hop.inputargs(string_repr)
///         return hop.gendirectcall(self.ll.ll_str_is_true, v_str)
///     else:
///         # defaults to checking the length
///         return super(AbstractStringRepr, self).rtype_bool(hop)
/// ```
///
/// The `super().rtype_bool` fallback is the `Repr.rtype_bool` default
/// at `rmodel.py` — `int_is_true(self.rtype_len(hop))`. Rust
/// trait defaults can't be invoked from an override, so the fallback
/// is replicated inline. The non-None path emits the
/// `ll_str_is_true`/`ll_unicode_is_true` helper graph.
fn rtype_abstract_string_bool(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    is_true_helper_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    let can_be_none = match hop.args_s.borrow().first() {
        Some(SomeValue::String(s)) => s.inner.can_be_none,
        Some(SomeValue::UnicodeString(s)) => s.inner.can_be_none,
        _ => false,
    };
    if can_be_none {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self_repr)])?;
        let helper_name_owned = is_true_helper_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name_owned.clone(),
            vec![ptr_lltype],
            LowLevelType::Bool,
            move |_rtyper, _args, _result| {
                build_ll_str_is_true_helper_graph(&helper_name_owned, ptr_for_builder)
            },
        )?;
        hop.gendirectcall(&helper, vlist)
    } else {
        // Replicates `Repr.rtype_bool` (`rmodel.py`):
        // `gendirectcall(rtype_len)` then wrap with `int_is_true`.
        let v_len = self_repr.rtype_len(hop)?.ok_or_else(|| {
            TyperError::message(format!(
                "rtype_bool({}) returned no length value",
                self_repr.repr_string()
            ))
        })?;
        Ok(hop.genop(
            "int_is_true",
            vec![v_len],
            GenopResult::LLType(LowLevelType::Bool),
        ))
    }
}

fn lowlevel_str2unicode_function(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    rtyper.lowlevel_helper_function_with_builder(
        "ll_str2unicode".to_string(),
        vec![STRPTR.clone()],
        UNICODEPTR.clone(),
        move |_rtyper, _args, _result| build_ll_str2unicode_helper_graph("ll_str2unicode"),
    )
}

/// `AbstractStringRepr.rtype_method_join` (`rstr.py`).
///
/// `exception_cannot_occur`, then a constant `s_result`, then a
/// `BaseListRepr` argument. `lltypesystem/rstr.py` `_list_length_items`
/// is `ll_length` / `ll_items` (resized) or `ll_fixed_length` /
/// `ll_fixed_items` (fixed). An empty constant separator calls
/// `ll_join_strs` when `external_item_repr` is the receiver, or
/// `ll_join_chars` when `item_repr` is `char_repr` / `unichar_repr`.
/// Any other separator calls `LLHelpers.ll_join`.
///
/// `ll_join_chars` takes a Void `RES` (`self.lowleveltype`). That
/// constant is specialised into the helper result (`Ptr(STR)` or
/// `Ptr(UNICODE)`). `ll_join_strs` drops Void `TYP` the same way:
/// `TYP.TO == STR` selects `mallocstr` / `copy_string_contents`, and
/// the other arm selects `mallocunicode` / `copy_unicode_contents`.
/// `ll_join` specialises `typeOf(s)` (`s.malloc` / `s.copy_contents` /
/// `s.empty()`).
fn rtype_method_join(hop: &HighLevelOp) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r_str = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("string.join: args_r[0] missing"))?;
    let s_result = hop.s_result.borrow().clone();
    if s_result.as_ref().is_some_and(|s| s.is_constant()) {
        let value = s_result
            .as_ref()
            .and_then(SomeValue::const_)
            .cloned()
            .ok_or_else(|| TyperError::message("string.join: constant s_result has no const"))?;
        let c = HighLevelOp::inputconst(r_str.as_ref(), &value)?;
        return Ok(Some(Hlvalue::Constant(c)));
    }
    let r_lst = hop
        .args_r
        .borrow()
        .get(1)
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("string.join: args_r[1] missing"))?;
    let Some(view) = list_length_items_view(r_lst.as_ref()) else {
        return Err(TyperError::message(format!(
            "string.join of non-list: {}",
            r_lst.repr_string()
        )));
    };
    let empty_sep = hop.args_s.borrow().first().is_some_and(|s| {
        s.is_constant()
            && s.const_()
                .and_then(ConstValue::as_text)
                .is_some_and(|text| text.is_empty())
    });
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r_str.as_ref()),
        ConvertedTo::Repr(r_lst.as_ref()),
    ])?;
    let v_str = vlist[0].clone();
    let v_lst = vlist[1].clone();
    let (v_length, v_items) = list_length_items(hop, v_lst, &view)?;
    if empty_sep {
        if repr_data_eq(view.external_item_repr.as_ref(), r_str.as_ref()) {
            let helper = ll_join_strs_helper_for(
                hop.rtyper.as_ref(),
                view.items_ll.clone(),
                r_str.lowleveltype().clone(),
            )?;
            return hop.gendirectcall(&helper, vec![v_length, v_items]);
        } else if repr_data_eq(view.item_repr.as_ref(), char_repr().as_ref())
            || repr_data_eq(view.item_repr.as_ref(), unichar_repr().as_ref())
        {
            let helper = ll_join_chars_helper(
                hop.rtyper.as_ref(),
                view.items_ll.clone(),
                r_str.lowleveltype().clone(),
            )?;
            return hop.gendirectcall(&helper, vec![v_length, v_items]);
        } else {
            return Err(TyperError::message(format!(
                "'\'.join() of non-string list: {}",
                r_lst.repr_string()
            )));
        }
    }
    if repr_data_eq(view.external_item_repr.as_ref(), r_str.as_ref()) {
        let helper = ll_join_helper(
            hop.rtyper.as_ref(),
            view.items_ll.clone(),
            r_str.lowleveltype().clone(),
        )?;
        hop.gendirectcall(&helper, vec![v_str, v_length, v_items])
    } else {
        Err(TyperError::message(format!(
            "sep.join() of non-string list: {}",
            r_lst.repr_string()
        )))
    }
}

/// Data-pointer identity of two reprs. `std::ptr::eq` on `&dyn Repr`
/// also compares the vtable, so the cast matches `convertvar`.
fn repr_data_eq(a: &dyn Repr, b: &dyn Repr) -> bool {
    std::ptr::eq(
        a as *const dyn Repr as *const (),
        b as *const dyn Repr as *const (),
    )
}

fn direct_list_helper<F>(
    hop: &HighLevelOp,
    name: &str,
    arg_ll: LowLevelType,
    result_ll: LowLevelType,
    v_lst: Hlvalue,
    builder: F,
) -> Result<Hlvalue, TyperError>
where
    F: FnOnce(&RPythonTyper, &[LowLevelType], &LowLevelType) -> Result<PyGraph, TyperError>,
{
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        name.to_string(),
        vec![arg_ll],
        result_ll,
        builder,
    )?;
    hop.gendirectcall(&helper, vec![v_lst])?
        .ok_or_else(|| TyperError::message(format!("{name} returned no value")))
}

/// `_list_length_items` (`lltypesystem/rstr.py`).
fn list_length_items(
    hop: &HighLevelOp,
    v_lst: Hlvalue,
    view: &ListLengthItems,
) -> Result<(Hlvalue, Hlvalue), TyperError> {
    if view.fixed {
        let length_ptr = view.list_ll.clone();
        let items_ptr = view.list_ll.clone();
        let v_length = direct_list_helper(
            hop,
            "ll_fixed_length",
            view.list_ll.clone(),
            LowLevelType::Signed,
            v_lst.clone(),
            move |_rtyper, _args, _result| {
                build_ll_fixed_length_helper_graph("ll_fixed_length", length_ptr)
            },
        )?;
        let v_items = direct_list_helper(
            hop,
            "ll_fixed_items",
            view.list_ll.clone(),
            view.items_ll.clone(),
            v_lst,
            move |_rtyper, _args, _result| {
                build_ll_fixed_items_helper_graph("ll_fixed_items", items_ptr)
            },
        )?;
        Ok((v_length, v_items))
    } else {
        let length_ptr = view.list_ll.clone();
        let items_list = view.list_ll.clone();
        let items_field = view.items_ll.clone();
        let v_length = direct_list_helper(
            hop,
            "ll_length",
            view.list_ll.clone(),
            LowLevelType::Signed,
            v_lst.clone(),
            move |_rtyper, _args, _result| build_ll_length_helper_graph("ll_length", length_ptr),
        )?;
        let v_items = direct_list_helper(
            hop,
            "ll_items",
            view.list_ll.clone(),
            view.items_ll.clone(),
            v_lst,
            move |_rtyper, _args, _result| {
                build_ll_items_helper_graph("ll_items", items_list, items_field)
            },
        )?;
        Ok((v_length, v_items))
    }
}

/// `LLHelpers.ll_join` (`lltypesystem/rstr.py`). A bare static method:
/// no `@jit.look_inside_iff` and no `@signature`. `items_ptr` is the
/// list's `ll_items` result (`Ptr(GcArray(GCREF))` for a list of str
/// or unicode). `str_ptr` is `typeOf(s)`: `Ptr(STR)` uses `mallocstr`
/// / `copy_string_contents` / `emptystrfun`, `Ptr(UNICODE)` uses
/// `mallocunicode` / `copy_unicode_contents` / `emptyunicodefun`.
/// The `(name, args, result)` cache keeps the two apart: `args[0]`
/// and `result` are `str_ptr`, and a list of either string kind shares
/// the same `GcArray(GCREF)` items pointer.
fn ll_join_helper(
    rtyper: &RPythonTyper,
    items_ptr: LowLevelType,
    str_ptr: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let items_for_builder = items_ptr.clone();
    let str_for_builder = str_ptr.clone();
    rtyper.lowlevel_helper_function_with_builder(
        "ll_join".to_string(),
        vec![str_ptr.clone(), LowLevelType::Signed, items_ptr],
        str_ptr,
        move |rtyper, _args, _result| {
            build_ll_join_helper_graph(rtyper, "ll_join", items_for_builder, str_for_builder)
        },
    )
}

/// Mint `LLHelpers.ll_join_strs` (`lltypesystem/rstr.py`) through
/// `look_inside_iff` (`rlib/jit.py`) with `loop_unrolling_heuristic`
/// (`cutoff=2`). `look_inside_iff` keeps the body's `__name__`
/// (`ll_join_strs`, `unroll_safe` + `specialize:call_location`), names
/// the `dont_look_inside` trampoline `ll_join_strs_trampoline`, and
/// names the wrapper `ll_join_strs_look_inside_iff`. Returns the wrapper:
/// `rtype_method_join` `gendirectcall`s the decorated object. The items
/// pointer is `TEMP` (`do_stringformat`); a list of str passes its own
/// items pointer to [`ll_join_strs_helper_for`] because
/// `@jit.look_inside_iff` is on the function and each specialization
/// keeps it. `do_stringformat` passes `TEMP` (`GcArray(Ptr(STR))`),
/// so its `str_ptr` is `Ptr(STR)`.
pub(crate) fn ll_join_strs_helper(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    ll_join_strs_helper_for(rtyper, temp_ptr_lltype(), STRPTR.clone())
}

/// `str_ptr` is the specialised Void `TYP` (`LLHelpers.ll_join_strs`).
/// `Ptr(STR)` selects `mallocstr` / `copy_string_contents`;
/// `Ptr(UNICODE)` selects `mallocunicode` / `copy_unicode_contents`.
/// Result of every minted graph is `str_ptr`, so the
/// `(name, args, result)` cache does not share a `GcArray(GCREF)` list
/// of str with a list of unicode (`specialize:call_location` plus the
/// Void `TYP` constant split the same way upstream).
fn ll_join_strs_helper_for(
    rtyper: &RPythonTyper,
    items_ptr: LowLevelType,
    str_ptr: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    // `look_inside_iff` (`rlib/jit.py`): body keeps `func.__name__`,
    // trampoline is `func.__name__ + "_trampoline"`, wrapper `f` is
    // `func.__name__ + "_look_inside_iff"`.
    let body_name = "ll_join_strs";
    let trampoline_name = "ll_join_strs_trampoline";
    let wrapper_name = "ll_join_strs_look_inside_iff";
    let orig_args = vec![LowLevelType::Signed, items_ptr.clone()];
    let items_for_orig = items_ptr.clone();
    let str_for_orig = str_ptr.clone();
    let orig = rtyper.lowlevel_helper_function_with_builder(
        body_name.to_string(),
        orig_args.clone(),
        str_ptr.clone(),
        move |rtyper, _a, _res| {
            build_ll_join_strs_helper_graph_for(rtyper, body_name, items_for_orig, str_for_orig)
        },
    )?;
    let trampoline = {
        let orig_fn = functionptr_const(rtyper, &orig)?;
        let items_for_trampoline = items_ptr.clone();
        let str_for_trampoline = str_ptr.clone();
        rtyper.lowlevel_helper_function_with_builder(
            trampoline_name.to_string(),
            orig_args.clone(),
            str_ptr.clone(),
            move |_r, _a, _res| {
                build_ll_join_strs_trampoline_helper_graph_for(
                    trampoline_name,
                    orig_fn,
                    items_for_trampoline,
                    str_for_trampoline,
                )
            },
        )?
    };
    // `rlib/jit.py isconstant`. Shared with alloc_and_set / ll_join_chars:
    // the `(name, args, result)` cache hits on the second mint.
    let isconstant = rtyper.lowlevel_helper_function_with_builder(
        "_ll_alloc_and_set_isconstant".to_string(),
        vec![LowLevelType::Signed],
        LowLevelType::Bool,
        |rtyper, _a, _res| {
            build_ll_alloc_and_set_isconstant_helper_graph(rtyper, "_ll_alloc_and_set_isconstant")
        },
    )?;
    let isvirtual = {
        let items_for_virtual = items_ptr.clone();
        rtyper.lowlevel_helper_function_with_builder(
            "ll_join_strs_isvirtual".to_string(),
            vec![items_ptr.clone()],
            LowLevelType::Bool,
            move |rtyper, _a, _res| {
                build_ll_join_chars_isvirtual_helper_graph(
                    rtyper,
                    "ll_join_strs_isvirtual",
                    items_for_virtual,
                )
            },
        )?
    };
    let orig_fn = functionptr_const(rtyper, &orig)?;
    let trampoline_fn = functionptr_const(rtyper, &trampoline)?;
    let isconstant_fn = functionptr_const(rtyper, &isconstant)?;
    let isvirtual_fn = functionptr_const(rtyper, &isvirtual)?;
    let items_for_wrapper = items_ptr;
    let str_for_wrapper = str_ptr.clone();
    rtyper.lowlevel_helper_function_with_builder(
        wrapper_name.to_string(),
        orig_args,
        str_ptr,
        move |_r, _a, _res| {
            build_ll_join_strs_look_inside_iff_helper_graph_for(
                wrapper_name,
                orig_fn,
                trampoline_fn,
                isconstant_fn,
                isvirtual_fn,
                items_for_wrapper,
                str_for_wrapper,
            )
        },
    )
}

/// Mint `LLHelpers.ll_join_chars` (`lltypesystem/rstr.py`) through
/// `look_inside_iff` (`rlib/jit.py`) with
/// `isconstant(length) and isvirtual(chars)`. `look_inside_iff` keeps
/// the body's `__name__` (`ll_join_chars`, `unroll_safe` +
/// `specialize:call_location`), names the `dont_look_inside` trampoline
/// `ll_join_chars_trampoline`, and names the wrapper
/// `ll_join_chars_look_inside_iff`. Returns the wrapper;
/// `rtype_method_join` `gendirectcall`s that decorated object.
/// `result_ptr` is the specialised Void `RES`
/// (`StringRepr.lowleveltype` or `UnicodeRepr.lowleveltype`).
fn ll_join_chars_helper(
    rtyper: &RPythonTyper,
    items_ptr: LowLevelType,
    result_ptr: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    // `look_inside_iff` (`rlib/jit.py`): body keeps `func.__name__`,
    // trampoline is `func.__name__ + "_trampoline"`, wrapper `f` is
    // `func.__name__ + "_look_inside_iff"`.
    let body_name = "ll_join_chars";
    let trampoline_name = "ll_join_chars_trampoline";
    let wrapper_name = "ll_join_chars_look_inside_iff";
    let orig_args = vec![LowLevelType::Signed, items_ptr.clone()];
    let items_for_orig = items_ptr.clone();
    let result_for_orig = result_ptr.clone();
    let orig = rtyper.lowlevel_helper_function_with_builder(
        body_name.to_string(),
        orig_args.clone(),
        result_ptr.clone(),
        move |_r, _a, _res| {
            build_ll_join_chars_helper_graph_for(body_name, items_for_orig, result_for_orig)
        },
    )?;
    let trampoline = {
        let orig_fn = functionptr_const(rtyper, &orig)?;
        let items_for_trampoline = items_ptr.clone();
        let result_for_trampoline = result_ptr.clone();
        rtyper.lowlevel_helper_function_with_builder(
            trampoline_name.to_string(),
            orig_args.clone(),
            result_ptr.clone(),
            move |_r, _a, _res| {
                build_ll_join_chars_trampoline_helper_graph_for(
                    trampoline_name,
                    orig_fn,
                    items_for_trampoline,
                    result_for_trampoline,
                )
            },
        )?
    };
    // `rlib/jit.py isconstant`. Shared with alloc_and_set / ll_join_strs:
    // the `(name, args, result)` cache hits on the second mint.
    let isconstant = rtyper.lowlevel_helper_function_with_builder(
        "_ll_alloc_and_set_isconstant".to_string(),
        vec![LowLevelType::Signed],
        LowLevelType::Bool,
        |rtyper, _a, _res| {
            build_ll_alloc_and_set_isconstant_helper_graph(rtyper, "_ll_alloc_and_set_isconstant")
        },
    )?;
    let isvirtual = {
        let items_for_virtual = items_ptr.clone();
        rtyper.lowlevel_helper_function_with_builder(
            "ll_join_chars_isvirtual".to_string(),
            vec![items_ptr.clone()],
            LowLevelType::Bool,
            move |rtyper, _a, _res| {
                build_ll_join_chars_isvirtual_helper_graph(
                    rtyper,
                    "ll_join_chars_isvirtual",
                    items_for_virtual,
                )
            },
        )?
    };
    let orig_fn = functionptr_const(rtyper, &orig)?;
    let trampoline_fn = functionptr_const(rtyper, &trampoline)?;
    let isconstant_fn = functionptr_const(rtyper, &isconstant)?;
    let isvirtual_fn = functionptr_const(rtyper, &isvirtual)?;
    let items_for_wrapper = items_ptr;
    let result_for_wrapper = result_ptr.clone();
    rtyper.lowlevel_helper_function_with_builder(
        wrapper_name.to_string(),
        orig_args,
        result_ptr,
        move |_r, _a, _res| {
            build_ll_join_chars_look_inside_iff_helper_graph_for(
                wrapper_name,
                orig_fn,
                trampoline_fn,
                isconstant_fn,
                isvirtual_fn,
                items_for_wrapper,
                result_for_wrapper,
            )
        },
    )
}

fn lowlevel_int_function(
    rtyper: &RPythonTyper,
    helper_name: &str,
    ptr_lltype: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype, LowLevelType::Signed],
        LowLevelType::Signed,
        move |_rtyper, _args, _result| {
            build_ll_int_helper_graph(&helper_name_owned, ptr_for_builder.clone())
        },
    )
}

/// RPython `AbstractStringRepr.rtype_int` (`rstr.py`).
/// The helper itself implements the upstream base parser
/// (`LLHelpers.ll_int(s, base)`) including base range validation,
/// leading/trailing spaces, sign handling, and ValueError exits.
fn rtype_abstract_string_int(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    hop.has_implicit_exception("ValueError");
    let helper = lowlevel_int_function(hop.rtyper.as_ref(), helper_name, ptr_lltype)?;
    match hop.nb_args() {
        1 => {
            let v_str = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
            let c_base = Hlvalue::Constant(HighLevelOp::inputconst(
                ConvertedTo::LowLevelType(&LowLevelType::Signed),
                &ConstValue::Int(10),
            )?);
            hop.exception_is_here()?;
            hop.gendirectcall(&helper, vec![v_str, c_base])
        }
        2 => {
            let r_base = hop
                .args_r
                .borrow()
                .get(1)
                .cloned()
                .flatten()
                .ok_or_else(|| TyperError::message("rtype_int: args_r[1] missing"))?;
            if r_base.lowleveltype() != &LowLevelType::Signed {
                return Err(TyperError::message("base needs to be an int"));
            }
            let vlist = hop.inputargs(vec![
                ConvertedTo::Repr(self_repr),
                ConvertedTo::LowLevelType(&LowLevelType::Signed),
            ])?;
            hop.exception_is_here()?;
            hop.gendirectcall(&helper, vlist)
        }
        other => Err(TyperError::message(format!(
            "rtype_int: expected 1 or 2 args, got {other}"
        ))),
    }
}

/// RPython `Repr.rtype_str` (`rmodel.py`):
/// `[v_self] = hop.inputargs(self); return hop.gendirectcall(self.ll_str,
/// v_self)`.  The string reprs bind `self.ll_str` to the identity-or-
/// `'None'` `ll_str` helper, so `str(s)` needs no allocation.
fn rtype_abstract_string_str(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(self_repr)])?;
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone()],
        ptr_lltype,
        move |_rtyper, _args, _result| {
            build_ll_str_string_helper_graph(&helper_name_owned, ptr_for_builder.clone())
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `AbstractStringRepr.rtype_unicode` (`rstr.py`).
/// The same body is inherited by UnicodeRepr: constants are returned as
/// constants, already-unicode values are identity, byte strings call
/// `ll_str2unicode` and can raise `UnicodeDecodeError`.
fn rtype_abstract_string_unicode(self_repr: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    if let Some(result_const) = hop
        .s_result
        .borrow()
        .as_ref()
        .and_then(|s| s.const_().cloned())
    {
        hop.exception_cannot_occur()?;
        let r_result = hop
            .r_result
            .borrow()
            .clone()
            .ok_or_else(|| TyperError::message("rtype_unicode: r_result missing"))?;
        return HighLevelOp::inputconst(ConvertedTo::Repr(r_result.as_ref()), &result_const)
            .map(Hlvalue::Constant)
            .map(Some);
    }

    let v_str = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_unicode: r_result missing"))?;
    if self_repr.lowleveltype() == r_result.lowleveltype() {
        hop.exception_cannot_occur()?;
        return Ok(Some(v_str));
    }

    hop.exception_is_here()?;
    let helper = lowlevel_str2unicode_function(hop.rtyper.as_ref())?;
    hop.gendirectcall(&helper, vec![v_str])
}

fn lowlevel_chr2str_function(
    rtyper: &RPythonTyper,
    helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let elem_for_builder = elem_lltype.clone();
    rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![elem_lltype],
        ptr_lltype,
        move |_rtyper, _args, _result| {
            build_ll_chr2str_helper_graph(&helper_name_owned, ptr_for_builder, elem_for_builder)
        },
    )
}

fn lowlevel_unichr2str_function(rtyper: &RPythonTyper) -> Result<LowLevelFunction, TyperError> {
    rtyper.lowlevel_helper_function_with_builder(
        "ll_unichr2str".to_string(),
        vec![LowLevelType::UniChar],
        STRPTR.clone(),
        move |_rtyper, _args, _result| build_ll_unichr2str_helper_graph("ll_unichr2str"),
    )
}

/// RPython `AbstractCharRepr.ll_str(ch) -> ll_chr2str(ch)` and the
/// UniChar→Unicode half of `pairtype(AbstractUniCharRepr,
/// AbstractUnicodeRepr).convert_from_to` (`rstr.py, 805-814`).
fn rtype_charlike_chr2str(
    hop: &HighLevelOp,
    helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&elem_lltype)])?;
    hop.exception_cannot_occur()?;
    let helper =
        lowlevel_chr2str_function(hop.rtyper.as_ref(), helper_name, ptr_lltype, elem_lltype)?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `pairtype(AbstractCharRepr, AbstractStringRepr)` and
/// `pairtype(AbstractUniCharRepr, AbstractUnicodeRepr).convert_from_to`
/// (`rstr.py:805-814`): char-to-one-character-string conversion.
pub(crate) fn pair_charlike_string_convert_from_to(
    r_from: &dyn Repr,
    r_to: &dyn Repr,
    v: &Hlvalue,
    llops: &mut LowLevelOpList,
) -> Result<Option<Hlvalue>, TyperError> {
    let (helper_name, ptr_lltype, elem_lltype) =
        match (r_from.repr_class_id(), r_to.repr_class_id()) {
            (super::pairtype::ReprClassId::CharRepr, super::pairtype::ReprClassId::StringRepr) => {
                ("ll_chr2str", STRPTR.clone(), LowLevelType::Char)
            }
            (
                super::pairtype::ReprClassId::UniCharRepr,
                super::pairtype::ReprClassId::UnicodeRepr,
            ) => (
                "ll_unichr2unicode",
                UNICODEPTR.clone(),
                LowLevelType::UniChar,
            ),
            _ => return Ok(None),
        };

    // PyPy `rstr.py convert_from_to` calls
    // `llops.gendirectcall(r_from.ll.ll_chr2str, v)` with a host helper
    // function — `llops` consults its own `self.rtyper` internally.
    // Pyre routes the helper build through the same `LowLevelOpList`
    // entry (`lowlevel_helper_function_with_builder`) so the caller
    // never reaches for `llops.rtyper` directly.
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let elem_for_builder = elem_lltype.clone();
    let helper = llops.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![elem_lltype],
        ptr_lltype,
        move |_rtyper, _args, _result| {
            build_ll_chr2str_helper_graph(&helper_name_owned, ptr_for_builder, elem_for_builder)
        },
    )?;
    let result = llops.gendirectcall(&helper, vec![v.clone()])?;
    Ok(result.map(Hlvalue::Variable))
}

/// RPython `pairtype(AbstractStringRepr, AbstractCharRepr).convert_from_to`
/// (`rstr.py`): `string_repr -> char_repr` extracts index 0
/// through `ll_stritem_nonneg`.
pub(crate) fn pair_string_char_convert_from_to(
    r_from: &dyn Repr,
    r_to: &dyn Repr,
    v: &Hlvalue,
    llops: &mut LowLevelOpList,
) -> Result<Option<Hlvalue>, TyperError> {
    if r_from.repr_class_id() != super::pairtype::ReprClassId::StringRepr
        || r_to.repr_class_id() != super::pairtype::ReprClassId::CharRepr
    {
        return Ok(None);
    }
    // PyPy `rstr.py convert_from_to` calls
    // `llops.gendirectcall(r_from.ll.ll_stritem_nonneg, v, c_zero)` —
    // the rtyper lives behind `llops`, never at the call site. Pyre
    // routes the helper build through `LowLevelOpList::
    // lowlevel_helper_function_with_builder` for the same effect.
    let helper = llops.lowlevel_helper_function_with_builder(
        "ll_stritem_nonneg".to_string(),
        vec![STRPTR.clone(), LowLevelType::Signed],
        LowLevelType::Char,
        move |_rtyper, _args, _result| {
            build_ll_stritem_nonneg_helper_graph("ll_stritem_nonneg", STRPTR.clone())
        },
    )?;
    let zero = Hlvalue::Constant(HighLevelOp::inputconst(
        &LowLevelType::Signed,
        &ConstValue::Int(0),
    )?);
    let result = llops.gendirectcall(&helper, vec![v.clone(), zero])?;
    Ok(result.map(Hlvalue::Variable))
}

// ____________________________________________________________
// CharRepr — `rstr.py:483-541` (lltypesystem-bound `AbstractCharRepr`).

/// RPython `class BaseCharReprMixin(object)` (`rstr.py`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaseCharReprMixin;

/// RPython `class AbstractCharRepr(AbstractStringRepr, AbstractCharRepr_)`
/// (`rstr.py`) — the lltypesystem `CharRepr` carries `lowleveltype = Char`.
///
/// Pyre lands a single concrete `CharRepr` since the
/// abstract/lltypesystem split is an upstream artefact of supporting
/// both `lltypesystem` and `ootypesystem`; pyre only targets
/// lltypesystem.
#[derive(Debug)]
pub struct AbstractCharRepr {
    state: ReprState,
    lltype: LowLevelType,
}

pub(crate) type CharRepr = AbstractCharRepr;

impl CharRepr {
    pub fn new() -> Self {
        CharRepr {
            state: ReprState::new(),
            lltype: LowLevelType::Char,
        }
    }

    /// RPython `CharRepr.char_repr = char_repr`
    /// (`lltypesystem/rstr.py`) class-level attribute — char-side
    /// backlink so the shared `BaseCharReprMixin._rtype_method_isxxx`
    /// helper (`rstr.py`) can read `hop.args_r[0].char_repr`.
    pub fn char_repr(&self) -> Arc<CharRepr> {
        char_repr()
    }

    /// RPython `class CharRepr(AbstractCharRepr, StringRepr)`
    /// (`lltypesystem/rstr.py`) — `CharRepr` MRO inherits
    /// `StringRepr.repr = string_repr` (`lltypesystem/rstr.py`).
    /// Method form so callers (`rstr.py` `string_repr = self.repr`)
    /// reach the parent string repr through `char_repr.repr()`.
    pub fn repr(&self) -> Arc<StringRepr> {
        string_repr()
    }
}

impl Default for CharRepr {
    fn default() -> Self {
        Self::new()
    }
}

impl Repr for CharRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "CharRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::CharRepr
    }

    /// RPython `BaseCharReprMixin.convert_const(self, value)`
    /// (`rstr.py:491-494`):
    ///
    /// ```python
    /// def convert_const(self, value):
    ///     if not isinstance(value, str) or len(value) != 1:
    ///         raise TyperError("not a character: %r" % (value,))
    ///     return value
    /// ```
    ///
    /// Pyre maps `Char` lltype to a one-byte
    /// [`ConstValue::ByteStr`]. Unicode constants are rejected here.
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        match value {
            ConstValue::ByteStr(s) if s.len() == 1 => Ok(Constant::with_concretetype(
                ConstValue::ByteStr(s.clone()),
                LowLevelType::Char,
            )),
            other => Err(TyperError::message(format!("not a character: {other:?}"))),
        }
    }

    /// RPython `AbstractCharRepr.get_ll_eq_function` (`rstr.py`):
    ///
    /// ```python
    /// def get_ll_eq_function(self):
    ///     return None
    /// ```
    ///
    /// Returning `None` instructs callers (`gen_eq_function` /
    /// `rtype_contains`) to fall back to the primitive `char_eq`
    /// inline op via `eq_funcs[i] or operator.eq`.
    fn get_ll_eq_function(
        &self,
        _rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        Ok(None)
    }

    /// RPython `AbstractCharRepr.get_ll_hash_function` (`rstr.py`):
    ///
    /// ```python
    /// def get_ll_hash_function(self):
    ///     return self.ll.ll_char_hash
    ///
    /// def ll_char_hash(ch):
    ///     return ord(ch)
    /// ```
    ///
    /// Synthesizes the `ll_char_hash(ch) -> Signed` helper graph.
    /// Body: single block, `cast_char_to_int(ch) -> hashed` then close
    /// to returnblock.
    fn get_ll_hash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let name = "ll_char_hash".to_string();
        rtyper
            .lowlevel_helper_function_with_builder(
                name.clone(),
                vec![LowLevelType::Char],
                LowLevelType::Signed,
                move |_rtyper, _args, _result| build_ll_char_hash_helper_graph(&name),
            )
            .map(Some)
    }

    /// rstr.py:502
    fn get_ll_fasthash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        self.get_ll_hash_function(rtyper)
    }

    /// RPython `BaseCharReprMixin.rtype_len(_, hop)` (`rstr.py`):
    /// `return hop.inputconst(Signed, 1)`. Single chars always carry
    /// length 1.
    fn rtype_len(&self, _hop: &HighLevelOp) -> RTypeResult {
        let c = HighLevelOp::inputconst(&LowLevelType::Signed, &ConstValue::Int(1))?;
        Ok(Some(Hlvalue::Constant(c)))
    }

    /// RPython `BaseCharReprMixin.rtype_bool(_, hop)` (`rstr.py`):
    /// `assert not hop.args_s[0].can_be_None; return hop.inputconst(Bool, True)`.
    /// Pyre's CharRepr has lltype `Char` (not nullable in the lltype
    /// sense — `NoneRepr` would be a separate static type), so the
    /// `can_be_None` assert is structurally satisfied.
    fn rtype_bool(&self, _hop: &HighLevelOp) -> RTypeResult {
        let c = HighLevelOp::inputconst(&LowLevelType::Bool, &ConstValue::Bool(true))?;
        Ok(Some(Hlvalue::Constant(c)))
    }

    /// RPython `AbstractCharRepr.ll_str(ch)` (`rstr.py:554-555`) plus
    /// the builtin `str(ch)` lowering path: allocate a one-character
    /// `Ptr(STR)` via `LLHelpers.ll_chr2str`.
    fn rtype_str(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_charlike_chr2str(hop, "ll_chr2str", STRPTR.clone(), LowLevelType::Char)
    }

    /// RPython `BaseCharReprMixin.rtype_ord(_, hop)` (`rstr.py`):
    ///
    /// ```python
    /// def rtype_ord(_, hop):
    ///     repr = hop.args_r[0].char_repr
    ///     vlist = hop.inputargs(repr)
    ///     return hop.genop('cast_char_to_int', vlist, resulttype=Signed)
    /// ```
    fn rtype_ord(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Char)])?;
        Ok(hop.genop(
            "cast_char_to_int",
            vlist,
            GenopResult::LLType(LowLevelType::Signed),
        ))
    }

    /// RPython `BaseCharReprMixin._rtype_method_isxxx(_, llfn, hop)`
    /// dispatch (`rstr.py:516-538`) — routes by method name to the
    /// per-predicate `ll_char_*` helper graph.
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        // Simple inrange predicates (rstr.py:891-922).
        if let Some((llfn_name, lo, hi)) = match method_name {
            "isdigit" => Some(("ll_char_isdigit", 48, 57)),
            "isupper" => Some(("ll_char_isupper", 65, 90)),
            "islower" => Some(("ll_char_islower", 97, 122)),
            _ => None,
        } {
            return char_predicate_inrange_method(
                hop,
                llfn_name.to_string(),
                LowLevelType::Char,
                "cast_char_to_int",
                lo,
                hi,
            );
        }

        // OR-of-conditions predicates (rstr.py:886-912).
        if let Some((llfn_name, conditions)) = match method_name {
            "isspace" => Some(("ll_char_isspace", ISSPACE_CONDITIONS)),
            "isalpha" => Some(("ll_char_isalpha", ISALPHA_CONDITIONS)),
            "isalnum" => Some(("ll_char_isalnum", ISALNUM_CONDITIONS)),
            _ => None,
        } {
            return char_predicate_or_of_conditions_method(
                hop,
                llfn_name.to_string(),
                LowLevelType::Char,
                "cast_char_to_int",
                conditions,
            );
        }

        // ASCII case-folding (rstr.py:542-552 + 925-934). lower: 'A'..='Z'
        // → +32; upper: 'a'..='z' → -32. UniCharRepr does NOT define
        // these — Unicode case-folding semantics are out of scope.
        if let Some((llfn_name, lo, hi, offset)) = match method_name {
            "lower" => Some(("ll_lower_char", 65, 90, 32)),
            "upper" => Some(("ll_upper_char", 97, 122, -32)),
            _ => None,
        } {
            return char_case_fold_method(hop, llfn_name.to_string(), lo, hi, offset);
        }

        // `class CharRepr(AbstractCharRepr, StringRepr)`
        // (`lltypesystem/rstr.py`). `rtype_method_startswith` lives on
        // `AbstractStringRepr` and reads `hop.args_r[0].repr` =
        // `string_repr`, converting the char through `ll_chr2str`.
        string_repr().rtype_method(method_name, hop)
    }
}

/// RPython `char_repr = CharRepr()` (`rstr.py`) module-global.
pub(crate) fn char_repr() -> Arc<CharRepr> {
    static REPR: OnceLock<Arc<CharRepr>> = OnceLock::new();
    REPR.get_or_init(|| Arc::new(CharRepr::new())).clone()
}

/// Synthesizes the `ll_char_hash(ch)` helper graph (`rstr.py`):
/// single block, `cast_char_to_int(ch) -> hashed` then return.
pub(crate) fn build_ll_char_hash_helper_graph(name: &str) -> Result<PyGraph, TyperError> {
    build_ll_charlike_hash_helper_graph(name, LowLevelType::Char, "cast_char_to_int")
}

// ____________________________________________________________
// UniCharRepr — `rstr.py:758-775` (lltypesystem-bound `AbstractUniCharRepr`).

/// RPython `class AbstractUniCharRepr(AbstractUnicodeRepr,
/// AbstractCharRepr_)` (`rstr.py`) — lltypesystem `UniCharRepr`
/// carries `lowleveltype = UniChar`.
#[derive(Debug)]
pub struct AbstractUniCharRepr {
    state: ReprState,
    lltype: LowLevelType,
}

pub(crate) type UniCharRepr = AbstractUniCharRepr;

impl UniCharRepr {
    /// RPython `UniCharRepr.char_repr = unichar_repr`
    /// (`lltypesystem/rstr.py`) — UniCharRepr's char-side backlink
    /// is itself; mirrors `CharRepr.char_repr = char_repr`
    /// (`lltypesystem/rstr.py`).
    pub fn char_repr(&self) -> Arc<UniCharRepr> {
        unichar_repr()
    }

    /// RPython `class UniCharRepr(AbstractUniCharRepr, UnicodeRepr)`
    /// (`lltypesystem/rstr.py`) — `UniCharRepr` MRO inherits
    /// `UniCharRepr.repr = unicode_repr` (`lltypesystem/rstr.py`).
    pub fn repr(&self) -> Arc<UnicodeRepr> {
        unicode_repr()
    }

    pub fn new() -> Self {
        UniCharRepr {
            state: ReprState::new(),
            lltype: LowLevelType::UniChar,
        }
    }
}

impl Default for UniCharRepr {
    fn default() -> Self {
        Self::new()
    }
}

impl Repr for UniCharRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "UniCharRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::UniCharRepr
    }

    /// RPython `AbstractUniCharRepr.convert_const` (`rstr.py:759-766`):
    ///
    /// ```python
    /// def convert_const(self, value):
    ///     if isinstance(value, str):
    ///         value = unicode(value)
    ///     if not isinstance(value, unicode) or len(value) != 1:
    ///         raise TyperError("not a unicode character: %r" % (value,))
    ///     return value
    /// ```
    ///
    /// Python2's `unicode(value)` for a `str` runs the default codec
    /// (ASCII) — non-ASCII bytes raise `UnicodeDecodeError`. Pyre
    /// mirrors that: a one-byte ASCII [`ConstValue::ByteStr`] is
    /// promoted to a [`ConstValue::UniStr`] holding the same scalar
    /// (codepoint < 0x80, so byte value == codepoint), while non-ASCII
    /// or multi-byte byte strings are rejected. Native `UniStr` of
    /// length 1 passes through unchanged.
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        match value {
            ConstValue::UniStr(s) if s.chars().count() == 1 => Ok(Constant::with_concretetype(
                ConstValue::UniStr(s.clone()),
                LowLevelType::UniChar,
            )),
            ConstValue::UniChar(cp) if *cp <= 0x10FFFF => Ok(Constant::with_concretetype(
                ConstValue::UniChar(*cp),
                LowLevelType::UniChar,
            )),
            ConstValue::ByteStr(b) if b.len() == 1 && b[0] < 0x80 => {
                Ok(Constant::with_concretetype(
                    ConstValue::UniStr((b[0] as char).to_string()),
                    LowLevelType::UniChar,
                ))
            }
            other => Err(TyperError::message(format!(
                "not a unicode character: {other:?}"
            ))),
        }
    }

    /// RPython `AbstractUniCharRepr.get_ll_eq_function` (`rstr.py`):
    /// `return None` — callers fall back to primitive `unichar_eq`.
    fn get_ll_eq_function(
        &self,
        _rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        Ok(None)
    }

    /// RPython `AbstractUniCharRepr.get_ll_hash_function` (`rstr.py`):
    ///
    /// ```python
    /// def get_ll_hash_function(self):
    ///     return self.ll.ll_unichar_hash
    ///
    /// def ll_unichar_hash(ch):
    ///     return ord(ch)
    /// ```
    fn get_ll_hash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        let name = "ll_unichar_hash".to_string();
        rtyper
            .lowlevel_helper_function_with_builder(
                name.clone(),
                vec![LowLevelType::UniChar],
                LowLevelType::Signed,
                move |_rtyper, _args, _result| build_ll_unichar_hash_helper_graph(&name),
            )
            .map(Some)
    }

    /// rstr.py:770
    fn get_ll_fasthash_function(
        &self,
        rtyper: &RPythonTyper,
    ) -> Result<Option<LowLevelFunction>, TyperError> {
        self.get_ll_hash_function(rtyper)
    }

    /// `BaseCharReprMixin.rtype_len` (`rstr.py`).
    fn rtype_len(&self, _hop: &HighLevelOp) -> RTypeResult {
        let c = HighLevelOp::inputconst(&LowLevelType::Signed, &ConstValue::Int(1))?;
        Ok(Some(Hlvalue::Constant(c)))
    }

    /// `BaseCharReprMixin.rtype_bool` (`rstr.py`).
    fn rtype_bool(&self, _hop: &HighLevelOp) -> RTypeResult {
        let c = HighLevelOp::inputconst(&LowLevelType::Bool, &ConstValue::Bool(true))?;
        Ok(Some(Hlvalue::Constant(c)))
    }

    /// RPython `AbstractUniCharRepr.ll_unicode(ch)` (`rstr.py:564-565`):
    /// `return unicode(ch)`. In lltypesystem this is the same
    /// one-character allocation shape as `ll_chr2str`, specialised to
    /// `UniChar -> Ptr(UNICODE)`.
    fn rtype_unicode(&self, hop: &HighLevelOp) -> RTypeResult {
        rtype_charlike_chr2str(
            hop,
            "ll_unichr2unicode",
            UNICODEPTR.clone(),
            LowLevelType::UniChar,
        )
    }

    /// RPython `AbstractUniCharRepr.ll_str(ch)` (`rstr.py:560-562`):
    /// `str(unicode(ch))`. The helper implements the single-codepoint
    /// ASCII encode path and raises `UnicodeEncodeError` for
    /// non-ASCII, matching the upstream unicode-to-str conversion
    /// surface for this narrowed input.
    fn rtype_str(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::UniChar)])?;
        hop.exception_is_here()?;
        let helper = lowlevel_unichr2str_function(hop.rtyper.as_ref())?;
        hop.gendirectcall(&helper, vlist)
    }

    /// `BaseCharReprMixin.rtype_ord` (`rstr.py`) — UniChar variant
    /// uses the `cast_unichar_to_int` op.
    fn rtype_ord(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::UniChar)])?;
        Ok(hop.genop(
            "cast_unichar_to_int",
            vlist,
            GenopResult::LLType(LowLevelType::Signed),
        ))
    }

    /// RPython `BaseCharReprMixin._rtype_method_isxxx(_, llfn, hop)`
    /// dispatch (`rstr.py`) — UniCharRepr inherits the same
    /// mixin, so the predicate routes go through `cast_unichar_to_int`
    /// per-predicate `ll_unichar_*` helpers.
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        if let Some((llfn_name, lo, hi)) = match method_name {
            "isdigit" => Some(("ll_unichar_isdigit", 48, 57)),
            "isupper" => Some(("ll_unichar_isupper", 65, 90)),
            "islower" => Some(("ll_unichar_islower", 97, 122)),
            _ => None,
        } {
            return char_predicate_inrange_method(
                hop,
                llfn_name.to_string(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                lo,
                hi,
            );
        }

        if let Some((llfn_name, conditions)) = match method_name {
            "isspace" => Some(("ll_unichar_isspace", ISSPACE_CONDITIONS)),
            "isalpha" => Some(("ll_unichar_isalpha", ISALPHA_CONDITIONS)),
            "isalnum" => Some(("ll_unichar_isalnum", ISALNUM_CONDITIONS)),
            _ => None,
        } {
            return char_predicate_or_of_conditions_method(
                hop,
                llfn_name.to_string(),
                LowLevelType::UniChar,
                "cast_unichar_to_int",
                conditions,
            );
        }

        // `AbstractUnicodeRepr.rtype_method_encode`: only
        // `unichar.encode('ascii')` keeps the UniChar and calls
        // `AbstractUniCharRepr.ll_str`.
        if method_name == "encode"
            && constant_encoding(hop, "encoding must be constant")? == "ascii"
        {
            let v_self = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::UniChar), 0)?;
            hop.exception_is_here()?;
            let helper = lowlevel_unichr2str_function(&hop.rtyper)?;
            return hop.gendirectcall(&helper, vec![v_self]);
        }

        // `class UniCharRepr(AbstractUniCharRepr, UnicodeRepr)`
        // (`lltypesystem/rstr.py`) — same MRO inherit as CharRepr.
        unicode_repr().rtype_method(method_name, hop)
    }
}

/// RPython `unichar_repr = UniCharRepr()` (`rstr.py`) module-global.
pub(crate) fn unichar_repr() -> Arc<UniCharRepr> {
    static REPR: OnceLock<Arc<UniCharRepr>> = OnceLock::new();
    REPR.get_or_init(|| Arc::new(UniCharRepr::new())).clone()
}

/// Synthesizes the `ll_unichar_hash(ch)` helper graph (`rstr.py`):
/// single block, `cast_unichar_to_int(ch) -> hashed` then return.
pub(crate) fn build_ll_unichar_hash_helper_graph(name: &str) -> Result<PyGraph, TyperError> {
    build_ll_charlike_hash_helper_graph(name, LowLevelType::UniChar, "cast_unichar_to_int")
}

// ____________________________________________________________
// pairtype(AbstractCharRepr, AbstractCharRepr) — `rstr.py`.
// Six comparison ops (eq/ne/lt/le/gt/ge) all dispatch to the
// per-name lloperation `char_<func>`.

/// RPython `_rtype_compare_template(hop, func)` (`rstr.py`):
///
/// ```python
/// def _rtype_compare_template(hop, func):
///     vlist = hop.inputargs(char_repr, char_repr)
///     return hop.genop('char_' + func, vlist, resulttype=Bool)
/// ```
pub(crate) fn pair_char_char_rtype_compare(hop: &HighLevelOp, func: &str) -> RTypeResult {
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Char),
        ConvertedTo::LowLevelType(&LowLevelType::Char),
    ])?;
    let opname = format!("char_{func}");
    Ok(hop.genop(&opname, vlist, GenopResult::LLType(LowLevelType::Bool)))
}

// ____________________________________________________________
// pairtype(AbstractUniCharRepr, AbstractUniCharRepr) — `rstr.py`.
// `rtype_eq` / `rtype_ne` use the lloperations `unichar_eq` /
// `unichar_ne`; `rtype_lt|le|gt|ge` cast both args through
// `cast_unichar_to_int` and dispatch to `int_<func>`.

/// RPython `_rtype_unchr_compare_template(hop, func)` (`rstr.py`):
///
/// ```python
/// def _rtype_unchr_compare_template(hop, func):
///     vlist = hop.inputargs(unichar_repr, unichar_repr)
///     return hop.genop('unichar_' + func, vlist, resulttype=Bool)
/// ```
pub(crate) fn pair_unichar_unichar_rtype_compare_eqne(
    hop: &HighLevelOp,
    func: &str,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::UniChar),
        ConvertedTo::LowLevelType(&LowLevelType::UniChar),
    ])?;
    let opname = format!("unichar_{func}");
    Ok(hop.genop(&opname, vlist, GenopResult::LLType(LowLevelType::Bool)))
}

/// RPython `_rtype_unchr_compare_template_ord(hop, func)` (`rstr.py`):
///
/// ```python
/// def _rtype_unchr_compare_template_ord(hop, func):
///     vlist = hop.inputargs(*hop.args_r)
///     vlist2 = []
///     for v in vlist:
///         v = hop.genop('cast_unichar_to_int', [v], resulttype=lltype.Signed)
///         vlist2.append(v)
///     return hop.genop('int_' + func, vlist2, resulttype=Bool)
/// ```
pub(crate) fn pair_unichar_unichar_rtype_compare_ord(hop: &HighLevelOp, func: &str) -> RTypeResult {
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::UniChar),
        ConvertedTo::LowLevelType(&LowLevelType::UniChar),
    ])?;
    let mut vlist2 = Vec::with_capacity(vlist.len());
    for v in vlist {
        let casted = hop
            .genop(
                "cast_unichar_to_int",
                vec![v],
                GenopResult::LLType(LowLevelType::Signed),
            )
            .ok_or_else(|| {
                TyperError::message("cast_unichar_to_int genop did not produce a value")
            })?;
        vlist2.push(casted);
    }
    let opname = format!("int_{func}");
    Ok(hop.genop(&opname, vlist2, GenopResult::LLType(LowLevelType::Bool)))
}

// ____________________________________________________________
// pairtype(AbstractStringRepr, AbstractStringRepr) and
// pairtype(AbstractUnicodeRepr, AbstractUnicodeRepr) — `rstr.py`.
// Six compare ops (eq/ne/lt/le/gt/ge) all flow through the same body
// modulo the helper-graph identity (`ll_streq` / `ll_strcmp` for
// String, `ll_unicode_eq` / `ll_unicode_cmp` for Unicode).

/// RPython pair compare body shared between
/// `pairtype(AbstractStringRepr, AbstractStringRepr)` and
/// `pairtype(AbstractUnicodeRepr, AbstractUnicodeRepr)` (`rstr.py`):
///
/// ```python
/// def rtype_eq((r_str1, r_str2), hop):
///     v_str1, v_str2 = hop.inputargs(r_str1.repr, r_str2.repr)
///     return hop.gendirectcall(r_str1.ll.ll_streq, v_str1, v_str2)
///
/// def rtype_ne((r_str1, r_str2), hop):
///     v_str1, v_str2 = hop.inputargs(r_str1.repr, r_str2.repr)
///     vres = hop.gendirectcall(r_str1.ll.ll_streq, v_str1, v_str2)
///     return hop.genop('bool_not', [vres], resulttype=Bool)
///
/// def rtype_lt((r_str1, r_str2), hop):
///     v_str1, v_str2 = hop.inputargs(r_str1.repr, r_str2.repr)
///     vres = hop.gendirectcall(r_str1.ll.ll_strcmp, v_str1, v_str2)
///     return hop.genop('int_lt', [vres, hop.inputconst(Signed, 0)],
///                      resulttype=Bool)
/// # rtype_le / rtype_gt / rtype_ge mirror rtype_lt with their respective
/// # int_<func> ops.
/// ```
///
/// `func` is one of `eq`, `ne`, `lt`, `le`, `gt`, `ge`. `ptr_lltype`
/// is `Ptr(STR)` for String pair, `Ptr(UNICODE)` for Unicode pair.
/// `eq_helper_name` / `cmp_helper_name` are the cache keys for the
/// `ll_streq` / `ll_strcmp` synthesizer registrations (`ll_streq`
/// `ll_strcmp` for String, `ll_unicode_eq` `ll_unicode_cmp` for
/// Unicode), so the two pair surfaces stay distinct in the helper
/// cache even though both lower to structurally identical CFGs
/// (parametrised by `ptr_lltype`).
fn pair_abstract_string_rtype_compare(
    hop: &HighLevelOp,
    func: &str,
    ptr_lltype: LowLevelType,
    eq_helper_name: &str,
    cmp_helper_name: &str,
) -> RTypeResult {
    let r0_arc = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("pair compare: args_r[0] missing"))?;
    let r1_arc = hop
        .args_r
        .borrow()
        .get(1)
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("pair compare: args_r[1] missing"))?;
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r0_arc.as_ref()),
        ConvertedTo::Repr(r1_arc.as_ref()),
    ])?;
    string_compare_tail(
        hop,
        func,
        vlist,
        ptr_lltype,
        eq_helper_name,
        cmp_helper_name,
    )
}

/// Lower an already-coerced `(v_str1, v_str2)` string pair to the compare
/// result: `eq`/`ne` via `ll_streq` (+ `bool_not`), `lt`/`le`/`gt`/`ge` via
/// `ll_strcmp` + `int_<func>(diff, 0)` (rstr.py).
fn string_compare_tail(
    hop: &HighLevelOp,
    func: &str,
    vlist: Vec<Hlvalue>,
    ptr_lltype: LowLevelType,
    eq_helper_name: &str,
    cmp_helper_name: &str,
) -> RTypeResult {
    match func {
        "eq" => {
            let v_eq = call_ll_streq_helper(hop, vlist, ptr_lltype, eq_helper_name)?;
            Ok(Some(v_eq))
        }
        "ne" => {
            let v_eq = call_ll_streq_helper(hop, vlist, ptr_lltype, eq_helper_name)?;
            Ok(hop.genop(
                "bool_not",
                vec![v_eq],
                GenopResult::LLType(LowLevelType::Bool),
            ))
        }
        "lt" | "le" | "gt" | "ge" => {
            let v_diff = call_ll_strcmp_helper(hop, vlist, ptr_lltype, cmp_helper_name)?;
            let zero = constant_with_lltype(ConstValue::Int(0), LowLevelType::Signed);
            let opname = format!("int_{func}");
            Ok(hop.genop(
                &opname,
                vec![v_diff, zero],
                GenopResult::LLType(LowLevelType::Bool),
            ))
        }
        _ => Err(TyperError::message(format!(
            "pair_abstract_string_rtype_compare unsupported func '{func}'"
        ))),
    }
}

/// RPython resolves a `String <op> Char` comparison through the pair MRO to
/// `pairtype(AbstractStringRepr, AbstractStringRepr)` (rstr.py) because
/// `CharRepr(AbstractCharRepr, StringRepr)` inherits `StringRepr.repr =
/// string_repr` (lltypesystem/rstr.py). That body does
/// `hop.inputargs(r_str1.repr, r_str2.repr)`, i.e. coerces BOTH operands to the
/// string repr — the Char operand becomes a 1-char string via `ll_chr2str`
/// (rstr.py) — then runs `ll_streq`/`ll_strcmp`. Pyre's `CharRepr`
/// pair_mro is `[CharRepr, Repr]` (explicit per-class arms, no String MRO
/// fallback), so the mixed pair needs its own arm. `str_arg_idx` names which
/// operand is already the string repr; both are coerced to it.
pub(crate) fn pair_string_char_rtype_compare(
    hop: &HighLevelOp,
    func: &str,
    str_arg_idx: usize,
) -> RTypeResult {
    let str_repr = hop
        .args_r
        .borrow()
        .get(str_arg_idx)
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message("pair string/char compare: string-side args_r missing")
        })?;
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(str_repr.as_ref()),
        ConvertedTo::Repr(str_repr.as_ref()),
    ])?;
    string_compare_tail(hop, func, vlist, STRPTR.clone(), "ll_streq", "ll_strcmp")
}

fn call_ll_streq_helper(
    hop: &HighLevelOp,
    vlist: Vec<Hlvalue>,
    ptr_lltype: LowLevelType,
    helper_name: &str,
) -> Result<Hlvalue, TyperError> {
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), ptr_lltype],
        LowLevelType::Bool,
        move |_rtyper, _args, _result| {
            build_ll_streq_helper_graph(&helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)?
        .ok_or_else(|| TyperError::message("ll_streq gendirectcall produced no value"))
}

fn call_ll_strcmp_helper(
    hop: &HighLevelOp,
    vlist: Vec<Hlvalue>,
    ptr_lltype: LowLevelType,
    helper_name: &str,
) -> Result<Hlvalue, TyperError> {
    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), ptr_lltype],
        LowLevelType::Signed,
        move |_rtyper, _args, _result| {
            build_ll_strcmp_helper_graph(&helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)?
        .ok_or_else(|| TyperError::message("ll_strcmp gendirectcall produced no value"))
}

/// RPython `pairtype(AbstractStringRepr, AbstractStringRepr)` compare
/// dispatch — String pair, all six ops route through `ll_streq` /
/// `ll_strcmp` (rstr.py). Mirror of
/// [`pair_unichar_unichar_rtype_compare_ord`] for the StringRepr
/// surface.
pub(crate) fn pair_string_string_rtype_compare(hop: &HighLevelOp, func: &str) -> RTypeResult {
    pair_abstract_string_rtype_compare(hop, func, STRPTR.clone(), "ll_streq", "ll_strcmp")
}

/// RPython `pairtype(AbstractStringRepr, AbstractStringRepr).rtype_contains`
/// (`rstr.py`):
///
/// ```python
/// def rtype_contains(args, hop):
///     r_str1, r_str2 = args
///     v_str1, v_str2 = hop.inputargs(r_str1.repr, r_str2.repr)
///     v_end = hop.gendirectcall(r_str1.ll.ll_strlen, v_str1)
///     vres = hop.gendirectcall(r_str1.ll.ll_find, v_str1, v_str2,
///                              hop.inputconst(Signed, 0), v_end)
///     hop.exception_cannot_occur()
///     return hop.genop('int_ne', [vres, hop.inputconst(Signed, -1)],
///                      resulttype=Bool)
/// ```
pub(crate) fn pair_string_string_rtype_contains(hop: &HighLevelOp) -> RTypeResult {
    pair_same_string_rtype_contains(
        hop,
        string_repr().as_ref(),
        "ll_strlen",
        "ll_find",
        STRPTR.clone(),
    )
}

/// Unicode surface of [`pair_string_string_rtype_contains`] —
/// `ll_unicode_strlen` / `ll_unicode_find` against `Ptr(UNICODE)`.
pub(crate) fn pair_unicode_unicode_rtype_contains(hop: &HighLevelOp) -> RTypeResult {
    pair_same_string_rtype_contains(
        hop,
        unicode_repr().as_ref(),
        "ll_unicode_strlen",
        "ll_unicode_find",
        UNICODEPTR.clone(),
    )
}

/// Abstract pairtype entry used when dispatch reaches
/// `pair(AbstractStringRepr, AbstractStringRepr)` through the repr MRO.
pub(crate) fn pair_abstract_string_rtype_contains(
    r1: &dyn Repr,
    r2: &dyn Repr,
    hop: &HighLevelOp,
) -> RTypeResult {
    let (strlen_name, find_name) = match r1.repr_class_id() {
        super::pairtype::ReprClassId::StringRepr => ("ll_strlen", "ll_find"),
        super::pairtype::ReprClassId::UnicodeRepr => ("ll_unicode_strlen", "ll_unicode_find"),
        other => {
            return Err(TyperError::message(format!(
                "rtype_contains: expected string-family left repr, got {other:?}"
            )));
        }
    };
    let ptr_lltype = r1.lowleveltype().clone();
    if r2.lowleveltype() != &ptr_lltype {
        return Err(TyperError::message(format!(
            "rtype_contains: mixed string-family pair requires conversion before lowering: left={:?}, right={:?}",
            r1.lowleveltype(),
            r2.lowleveltype()
        )));
    }
    pair_same_string_rtype_contains(hop, r1, strlen_name, find_name, ptr_lltype)
}

fn pair_same_string_rtype_contains(
    hop: &HighLevelOp,
    self_repr: &dyn Repr,
    strlen_name: &str,
    find_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::Repr(self_repr),
    ])?;
    let v_str1 = vlist
        .first()
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_contains: missing v_str1"))?;
    let v_str2 = vlist
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_contains: missing v_str2"))?;

    let strlen_name_owned = strlen_name.to_string();
    let ptr_for_strlen = ptr_lltype.clone();
    let strlen = hop.rtyper.lowlevel_helper_function_with_builder(
        strlen_name_owned.clone(),
        vec![ptr_lltype.clone()],
        LowLevelType::Signed,
        move |_rtyper, _args, _result| {
            build_ll_strlen_helper_graph(&strlen_name_owned, ptr_for_strlen)
        },
    )?;
    let v_end = hop
        .gendirectcall(&strlen, vec![v_str1.clone()])?
        .ok_or_else(|| TyperError::message("ll_strlen returned Void"))?;

    let find_name_owned = find_name.to_string();
    let ptr_for_find = ptr_lltype.clone();
    let find = hop.rtyper.lowlevel_helper_function_with_builder(
        find_name_owned.clone(),
        vec![
            ptr_lltype.clone(),
            ptr_lltype,
            LowLevelType::Signed,
            LowLevelType::Signed,
        ],
        LowLevelType::Signed,
        // `RPythonTyper.annotate_helper` annotates helpers with
        // `self.annotator`, so callee graphs live on this rtyper's
        // translator (`getannmixlevel` / `cachedgraph`).
        move |rtyper, _args, _result| {
            build_ll_find_helper_graph_on(rtyper, &find_name_owned, ptr_for_find)
        },
    )?;
    let zero = constant_with_lltype(ConstValue::Int(0), LowLevelType::Signed);
    let vres = hop
        .gendirectcall(&find, vec![v_str1, v_str2, zero, v_end])?
        .ok_or_else(|| TyperError::message("ll_find returned Void"))?;

    hop.exception_cannot_occur()?;
    let neg1 = constant_with_lltype(ConstValue::Int(-1), LowLevelType::Signed);
    Ok(hop.genop(
        "int_ne",
        vec![vres, neg1],
        GenopResult::LLType(LowLevelType::Bool),
    ))
}

/// RPython `pairtype(AbstractUnicodeRepr, AbstractUnicodeRepr)`
/// compare dispatch — Unicode pair, all six ops route through
/// `ll_unicode_eq` / `ll_unicode_cmp` (rstr.py:651-692 inherited via
/// `AbstractUnicodeRepr(AbstractStringRepr)`). Helper-graph identity
/// is distinct from the String pair so the two pairs stay separate
/// entries in the helper cache.
pub(crate) fn pair_unicode_unicode_rtype_compare(hop: &HighLevelOp, func: &str) -> RTypeResult {
    pair_abstract_string_rtype_compare(
        hop,
        func,
        UNICODEPTR.clone(),
        "ll_unicode_eq",
        "ll_unicode_cmp",
    )
}

/// RPython `pair(AbstractStringRepr, AbstractStringRepr).rtype_add`
/// (`rstr.py:651-659`):
///
/// ```python
/// def rtype_add((r_str1, r_str2), hop):
///     str1_repr = r_str1.repr
///     str2_repr = r_str2.repr
///     if hop.s_result.is_constant():
///         return hop.inputconst(str1_repr, hop.s_result.const)
///     v_str1, v_str2 = hop.inputargs(str1_repr, str2_repr)
///     return hop.gendirectcall(r_str1.ll.ll_strconcat, v_str1, v_str2)
/// rtype_inplace_add = rtype_add
/// ```
///
/// Pyre mirrors the constant-result fast path first, then lowers the
/// non-constant case to `direct_call(ll_strconcat, v_s1, v_s2)`.
/// Helper-cache identity diverges per pair (`ll_strconcat` for STR +
/// STR, `ll_unicode_concat` for UNICODE + UNICODE) so the two helper
/// families do not collide.
fn pair_same_string_rtype_add(
    hop: &HighLevelOp,
    self_repr: &dyn Repr,
    helper_name: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    if let Some(s_result) = hop.s_result.borrow().as_ref()
        && s_result.is_constant()
    {
        let value = s_result
            .const_()
            .ok_or_else(|| TyperError::message("rtype_add: constant s_result missing const"))?;
        return HighLevelOp::inputconst(ConvertedTo::Repr(self_repr), value)
            .map(Hlvalue::Constant)
            .map(Some);
    }

    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::Repr(self_repr),
    ])?;

    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), ptr_lltype.clone()],
        ptr_lltype,
        move |rtyper, _args, _result| {
            build_ll_strconcat_helper_graph(rtyper, &helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// Abstract pairtype entry used when dispatch reaches
/// `pair(AbstractStringRepr, AbstractStringRepr)` through the repr MRO.
pub(crate) fn pair_abstract_string_rtype_add(
    r1: &dyn Repr,
    r2: &dyn Repr,
    hop: &HighLevelOp,
) -> RTypeResult {
    let helper_name = match r1.repr_class_id() {
        super::pairtype::ReprClassId::StringRepr => "ll_strconcat",
        super::pairtype::ReprClassId::UnicodeRepr => "ll_unicode_concat",
        other => {
            return Err(TyperError::message(format!(
                "rtype_add: expected string-family left repr, got {other:?}"
            )));
        }
    };
    let ptr_lltype = r1.lowleveltype().clone();
    if r2.lowleveltype() != &ptr_lltype {
        return Err(TyperError::message(format!(
            "rtype_add: mixed string-family concat requires conversion before lowering: left={:?}, right={:?}",
            r1.lowleveltype(),
            r2.lowleveltype()
        )));
    }
    pair_same_string_rtype_add(hop, r1, helper_name, ptr_lltype)
}

/// `pair(StringRepr, StringRepr).rtype_add` — STR surface.
pub(crate) fn pair_string_string_rtype_add(hop: &HighLevelOp) -> RTypeResult {
    pair_same_string_rtype_add(hop, string_repr().as_ref(), "ll_strconcat", STRPTR.clone())
}

/// `pair(UnicodeRepr, UnicodeRepr).rtype_add` — UNICODE surface.
pub(crate) fn pair_unicode_unicode_rtype_add(hop: &HighLevelOp) -> RTypeResult {
    pair_same_string_rtype_add(
        hop,
        unicode_repr().as_ref(),
        "ll_unicode_concat",
        UNICODEPTR.clone(),
    )
}

/// Per-pair helper-name bundle for
/// [`pair_abstract_string_int_rtype_getitem`]. Mirrors the
/// `r_str.ll.ll_stritem*` lookup table at upstream `rstr.py`:
/// the four helpers differ along (checkidx × nonneg) axes, and the
/// String/Unicode pair surfaces choose between two distinct
/// helper-cache families (`ll_stritem*` vs `ll_unicode_stritem*`).
struct StritemHelperNames {
    nonneg: &'static str,
    neg: &'static str,
    nonneg_checked: &'static str,
    neg_checked: &'static str,
}

/// RPython `pair(AbstractStringRepr, IntegerRepr).rtype_getitem`
/// (`rstr.py:614-632`):
///
/// ```python
/// def rtype_getitem((r_str, r_int), hop, checkidx=False):
///     string_repr = r_str.repr
///     v_str, v_index = hop.inputargs(string_repr, Signed)
///     if checkidx:
///         if hop.args_s[1].nonneg:
///             llfn = r_str.ll.ll_stritem_nonneg_checked
///         else:
///             llfn = r_str.ll.ll_stritem_checked
///     else:
///         if hop.args_s[1].nonneg:
///             llfn = r_str.ll.ll_stritem_nonneg
///         else:
///             llfn = r_str.ll.ll_stritem
///     if checkidx:
///         hop.exception_is_here()
///     else:
///         hop.exception_cannot_occur()
///     return hop.gendirectcall(llfn, v_str, v_index)
/// ```
///
/// All four (checkidx × nonneg) combinations are wired:
/// - `checkidx=False, nonneg=True`  → `ll_stritem_nonneg`
/// - `checkidx=False, nonneg=False` → `ll_stritem` (inlines neg-fix +
///   sub-helper direct_call to `ll_stritem_nonneg`)
/// - `checkidx=True,  nonneg=True`  → `ll_stritem_nonneg_checked`
///   (raise IndexError when `i >= length`)
/// - `checkidx=True,  nonneg=False` → `ll_stritem_checked`
///   (full neg-fix + bound-check, raise IndexError on out-of-range)
fn pair_abstract_string_int_rtype_getitem(
    hop: &HighLevelOp,
    self_repr: &dyn Repr,
    helper_names: StritemHelperNames,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
    checkidx: bool,
) -> RTypeResult {
    use crate::annotator::model::SomeValue;

    let s1 = hop
        .args_s
        .borrow()
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_getitem: args_s[1] missing"))?;
    let nonneg = match &s1 {
        SomeValue::Integer(i) => i.nonneg,
        other => {
            return Err(TyperError::message(format!(
                "rtype_getitem: args_s[1] must be SomeInteger, got {other:?}"
            )));
        }
    };

    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;

    // rstr.py:629-632 — `hop.exception_is_here()` for the checkidx
    // branch (which raises IndexError from inside
    // ll_stritem*_checked); `hop.exception_cannot_occur()` otherwise.
    if checkidx {
        hop.exception_is_here()?;
    } else {
        hop.exception_cannot_occur()?;
    }

    let helper = match (checkidx, nonneg) {
        (false, true) => {
            let helper_name_owned = helper_names.nonneg.to_string();
            let ptr_for_builder = ptr_lltype.clone();
            hop.rtyper.lowlevel_helper_function_with_builder(
                helper_name_owned.clone(),
                vec![ptr_lltype, LowLevelType::Signed],
                elem_lltype,
                move |_rtyper, _args, _result| {
                    build_ll_stritem_nonneg_helper_graph(&helper_name_owned, ptr_for_builder)
                },
            )?
        }
        (false, false) => {
            let neg_name_owned = helper_names.neg.to_string();
            let nonneg_name_owned = helper_names.nonneg.to_string();
            let ptr_for_builder = ptr_lltype.clone();
            hop.rtyper.lowlevel_helper_function_with_builder(
                neg_name_owned.clone(),
                vec![ptr_lltype, LowLevelType::Signed],
                elem_lltype,
                move |rtyper_inner, _args, _result| {
                    build_ll_stritem_helper_graph(
                        rtyper_inner,
                        &neg_name_owned,
                        ptr_for_builder,
                        &nonneg_name_owned,
                    )
                },
            )?
        }
        (true, true) => {
            let checked_name_owned = helper_names.nonneg_checked.to_string();
            let nonneg_name_owned = helper_names.nonneg.to_string();
            let ptr_for_builder = ptr_lltype.clone();
            hop.rtyper.lowlevel_helper_function_with_builder(
                checked_name_owned.clone(),
                vec![ptr_lltype, LowLevelType::Signed],
                elem_lltype,
                move |rtyper_inner, _args, _result| {
                    build_ll_stritem_nonneg_checked_helper_graph(
                        rtyper_inner,
                        &checked_name_owned,
                        ptr_for_builder,
                        &nonneg_name_owned,
                    )
                },
            )?
        }
        (true, false) => {
            let checked_name_owned = helper_names.neg_checked.to_string();
            let nonneg_name_owned = helper_names.nonneg.to_string();
            let ptr_for_builder = ptr_lltype.clone();
            hop.rtyper.lowlevel_helper_function_with_builder(
                checked_name_owned.clone(),
                vec![ptr_lltype, LowLevelType::Signed],
                elem_lltype,
                move |rtyper_inner, _args, _result| {
                    build_ll_stritem_checked_helper_graph(
                        rtyper_inner,
                        &checked_name_owned,
                        ptr_for_builder,
                        &nonneg_name_owned,
                    )
                },
            )?
        }
    };
    hop.gendirectcall(&helper, vlist)
}

/// Helper-name bundles for the STR and UNICODE pair surfaces. Distinct
/// caches keep the two helper families from colliding in the helper
/// registry (`ll_stritem` vs `ll_unicode_stritem`, etc.).
const STR_STRITEM_HELPER_NAMES: StritemHelperNames = StritemHelperNames {
    nonneg: "ll_stritem_nonneg",
    neg: "ll_stritem",
    nonneg_checked: "ll_stritem_nonneg_checked",
    neg_checked: "ll_stritem_checked",
};

const UNICODE_STRITEM_HELPER_NAMES: StritemHelperNames = StritemHelperNames {
    nonneg: "ll_unicode_stritem_nonneg",
    neg: "ll_unicode_stritem",
    nonneg_checked: "ll_unicode_stritem_nonneg_checked",
    neg_checked: "ll_unicode_stritem_checked",
};

/// `pair(StringRepr, IntegerRepr).rtype_getitem` — STR surface.
pub(crate) fn pair_string_int_rtype_getitem(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_string_int_rtype_getitem(
        hop,
        string_repr().as_ref(),
        STR_STRITEM_HELPER_NAMES,
        STRPTR.clone(),
        LowLevelType::Char,
        /* checkidx */ false,
    )
}

/// `pair(StringRepr, IntegerRepr).rtype_getitem_idx` — STR surface,
/// rstr.py dispatches via `pair(r_str, r_int).rtype_getitem(hop,
/// checkidx=True)`.
pub(crate) fn pair_string_int_rtype_getitem_idx(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_string_int_rtype_getitem(
        hop,
        string_repr().as_ref(),
        STR_STRITEM_HELPER_NAMES,
        STRPTR.clone(),
        LowLevelType::Char,
        /* checkidx */ true,
    )
}

/// `pair(UnicodeRepr, IntegerRepr).rtype_getitem` — UNICODE surface.
pub(crate) fn pair_unicode_int_rtype_getitem(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_string_int_rtype_getitem(
        hop,
        unicode_repr().as_ref(),
        UNICODE_STRITEM_HELPER_NAMES,
        UNICODEPTR.clone(),
        LowLevelType::UniChar,
        /* checkidx */ false,
    )
}

/// `pair(UnicodeRepr, IntegerRepr).rtype_getitem_idx` — UNICODE surface.
pub(crate) fn pair_unicode_int_rtype_getitem_idx(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_string_int_rtype_getitem(
        hop,
        unicode_repr().as_ref(),
        UNICODE_STRITEM_HELPER_NAMES,
        UNICODEPTR.clone(),
        LowLevelType::UniChar,
        /* checkidx */ true,
    )
}

/// RPython `pair(AbstractCharRepr|AbstractUniCharRepr, IntegerRepr).rtype_getitem`
/// (`rstr.py:723-730`):
///
/// ```python
/// def rtype_getitem((r_char, r_int), hop, checkidx=False):
///     if hop.args_s[1].is_constant() and hop.args_s[1].const == 0:
///         hop.exception_cannot_occur()
///         return hop.inputarg(hop.r_result, arg=0)
///     # do the slow thing (super would be cool)
///     paircls = pairtype(AbstractStringRepr, IntegerRepr)
///     return paircls.rtype_getitem(pair(r_char, r_int), hop, checkidx)
/// ```
///
/// The constant-0 branch returns the char itself via
/// `hop.inputarg(r_result, 0)`. Other indexes fall through exactly as
/// upstream: convert the char to a one-character STR/UNICODE via
/// `ll_chr2str`, then reuse the AbstractStringRepr+IntegerRepr getitem
/// dispatcher (including the checked `getitem_idx` variant).
fn pair_abstract_char_int_rtype_getitem(hop: &HighLevelOp, checkidx: bool) -> RTypeResult {
    let s1 = hop
        .args_s
        .borrow()
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_getitem (Char, Int): args_s[1] missing"))?;

    if matches!(s1.const_(), Some(ConstValue::Int(0))) {
        // rstr.py — `hop.exception_cannot_occur()` precedes the inputarg.
        hop.exception_cannot_occur()?;

        // rstr.py — `return hop.inputarg(hop.r_result, arg=0)` —
        // identity-coerce the char arg into the result repr (CharRepr or
        // UniCharRepr). The result repr equals args_r[0] for the constant-0
        // case since `c[0] == c`.
        let r_result =
            hop.r_result.borrow().clone().ok_or_else(|| {
                TyperError::message("rtype_getitem (Char, Int): r_result missing")
            })?;
        return hop
            .inputarg(ConvertedTo::Repr(r_result.as_ref()), 0)
            .map(Some);
    }

    let r_char = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("rtype_getitem (Char, Int): args_r[0] missing"))?;
    match r_char.repr_class_id() {
        super::pairtype::ReprClassId::CharRepr => pair_abstract_string_int_rtype_getitem(
            hop,
            string_repr().as_ref(),
            STR_STRITEM_HELPER_NAMES,
            STRPTR.clone(),
            LowLevelType::Char,
            checkidx,
        ),
        super::pairtype::ReprClassId::UniCharRepr => pair_abstract_string_int_rtype_getitem(
            hop,
            unicode_repr().as_ref(),
            UNICODE_STRITEM_HELPER_NAMES,
            UNICODEPTR.clone(),
            LowLevelType::UniChar,
            checkidx,
        ),
        other => Err(TyperError::message(format!(
            "rtype_getitem (Char, Int): unsupported char repr {other:?}"
        ))),
    }
}

/// `pair(CharRepr, IntegerRepr).rtype_getitem` — Char surface.
pub(crate) fn pair_char_int_rtype_getitem(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_char_int_rtype_getitem(hop, false)
}

/// `pair(CharRepr, IntegerRepr).rtype_getitem_idx` — checked Char surface.
pub(crate) fn pair_char_int_rtype_getitem_idx(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_char_int_rtype_getitem(hop, true)
}

/// `pair(UniCharRepr, IntegerRepr).rtype_getitem` — UniChar surface.
pub(crate) fn pair_unichar_int_rtype_getitem(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_char_int_rtype_getitem(hop, false)
}

/// `pair(UniCharRepr, IntegerRepr).rtype_getitem_idx` — checked UniChar surface.
pub(crate) fn pair_unichar_int_rtype_getitem_idx(hop: &HighLevelOp) -> RTypeResult {
    pair_abstract_char_int_rtype_getitem(hop, true)
}

/// RPython `AbstractStringRepr.rtype_method_isdigit(self, hop)`
/// (`rstr.py:253-257`):
///
/// ```python
/// def rtype_method_isdigit(self, hop):
///     string_repr = hop.args_r[0].repr
///     [v_str] = hop.inputargs(string_repr)
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(self.ll.ll_isdigit, v_str)
/// ```
///
/// Pyre lowers `ll_isdigit` to a chars-loop helper that
/// `direct_call`s the matching per-char `ll_char_isdigit` /
/// `ll_unichar_isdigit` predicate (rstr.py:891-922 inrange shape,
/// `48..=57`).
fn rtype_abstract_string_method_isdigit(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    inner_predicate_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
    cast_op: &'static str,
) -> RTypeResult {
    rtype_abstract_string_method_isxxx(
        self_repr,
        hop,
        helper_name,
        inner_predicate_name,
        ptr_lltype,
        elem_lltype,
        cast_op,
        StringIsxxxPredicate::InRange(48, 57),
    )
}

#[derive(Clone, Copy)]
enum StringIsxxxPredicate {
    InRange(i64, i64),
    OrConditions(&'static [CharCondition]),
}

#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn rtype_abstract_string_method_isxxx(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    inner_predicate_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
    cast_op: &'static str,
    predicate: StringIsxxxPredicate,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(self_repr)])?;
    // rstr.py:256 — hop.exception_cannot_occur() before gendirectcall.
    hop.exception_cannot_occur()?;

    let helper_name_owned = helper_name.to_string();
    let inner_name_owned = inner_predicate_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype],
        LowLevelType::Bool,
        move |rtyper_inner, _args, _result| {
            // Inner helper closure consumes once at sub-helper miss.
            let inner_for_predicate = inner_name_owned.clone();
            let elem_for_predicate = elem_lltype.clone();
            build_ll_string_isxxx_helper_graph(
                rtyper_inner,
                &helper_name_owned,
                ptr_for_builder,
                &inner_name_owned,
                move |_inner_name| match predicate {
                    StringIsxxxPredicate::InRange(lo, hi) => {
                        build_ll_charlike_predicate_inrange_helper_graph(
                            &inner_for_predicate,
                            elem_for_predicate,
                            cast_op,
                            lo,
                            hi,
                        )
                    }
                    StringIsxxxPredicate::OrConditions(conditions) => {
                        build_ll_charlike_or_of_conditions_helper_graph(
                            &inner_for_predicate,
                            elem_for_predicate,
                            cast_op,
                            conditions,
                        )
                    }
                },
            )
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `AbstractStringRepr.rtype_method_upper/lower`
/// (`rstr.py:241-251`): byte strings dispatch to
/// `LLHelpers.ll_upper/lower`; UnicodeRepr overrides these methods and
/// never reaches this helper.
fn rtype_abstract_string_method_casefold(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    inner_helper_name: &str,
    lo: i64,
    hi: i64,
    offset: i64,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(self_repr)])?;
    // rstr.py:244/250 — hop.exception_cannot_occur() before gendirectcall.
    hop.exception_cannot_occur()?;

    let helper_name_owned = helper_name.to_string();
    let inner_name_owned = inner_helper_name.to_string();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![STRPTR.clone()],
        STRPTR.clone(),
        move |rtyper_inner, _args, _result| {
            let inner_for_builder = inner_name_owned.clone();
            build_ll_string_casefold_helper_graph(
                rtyper_inner,
                &helper_name_owned,
                STRPTR.clone(),
                &inner_name_owned,
                move |_inner_name| {
                    build_ll_char_case_fold_helper_graph(&inner_for_builder, lo, hi, offset)
                },
            )
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `AbstractStringRepr.rtype_method_replace`
/// (`rstr.py:363-369`): currently only the `(str-or-unicode, char,
/// char)` form is supported upstream here; non-char arguments raise
/// `TyperError('replace only works for char args')`.
fn rtype_abstract_string_method_replace(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    use super::pairtype::ReprClassId;

    let expected = match elem_lltype {
        LowLevelType::Char => ReprClassId::CharRepr,
        LowLevelType::UniChar => ReprClassId::UniCharRepr,
        ref other => {
            return Err(TyperError::message(format!(
                "rtype_method_replace unsupported char element type {other:?}"
            )));
        }
    };
    for idx in [1usize, 2usize] {
        let r_arg = hop
            .args_r
            .borrow()
            .get(idx)
            .cloned()
            .flatten()
            .ok_or_else(|| {
                TyperError::message(format!("rtype_method_replace: args_r[{idx}] missing"))
            })?;
        if r_arg.repr_class_id() != expected {
            return Err(TyperError::message("replace only works for char args"));
        }
    }

    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::LowLevelType(&elem_lltype),
        ConvertedTo::LowLevelType(&elem_lltype),
    ])?;
    // rstr.py:368 — hop.exception_cannot_occur() before gendirectcall.
    hop.exception_cannot_occur()?;

    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let elem_for_builder = elem_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), elem_lltype.clone(), elem_lltype],
        ptr_lltype,
        move |_rtyper, _args, _result| {
            build_ll_replace_chr_chr_helper_graph(
                &helper_name_owned,
                ptr_for_builder,
                elem_for_builder,
            )
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

// ____________________________________________________________
// AbstractStringRepr / AbstractUnicodeRepr method dispatch
// (`rstr.py:134-449`). Pyre lands the methods incrementally; today
// only `startswith` (rstr.py:134-145) lowers in the
// `args_r[1]` is-a-String/Unicode branch. The Char-side branch
// (`ll_startswith_char` for char-keyed startswith) is deferred since
// its synthesizer has not landed yet.

/// RPython `AbstractStringRepr.rtype_method_startswith(self, hop)`
/// (`rstr.py:134-145`):
///
/// ```python
/// def rtype_method_startswith(self, hop):
///     str1_repr = hop.args_r[0].repr
///     str2_repr = hop.args_r[1]
///     v_str = hop.inputarg(str1_repr, arg=0)
///     if str2_repr == str2_repr.char_repr:
///         v_value = hop.inputarg(str2_repr.char_repr, arg=1)
///         fn = self.ll.ll_startswith_char
///     else:
///         v_value = hop.inputarg(str2_repr, arg=1)
///         fn = self.ll.ll_startswith
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(fn, v_str, v_value)
/// ```
///
/// Pyre slice today: only the String/String (or Unicode/Unicode)
/// branch — `args_r[1].repr_class_id()` must equal `self_repr`'s
/// id. The Char-side branch (`ll_startswith_char`) is a follow-up.
fn rtype_abstract_string_method_startswith(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    char_helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    use super::pairtype::ReprClassId;

    let r1_arc = hop
        .args_r
        .borrow()
        .get(1)
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("rtype_method_startswith: args_r[1] missing"))?;
    // Char-side branch (`ll_startswith_char`, rstr.py): when
    // args_r[1] is a CharRepr/UniCharRepr, gendirectcall the
    // single-char helper instead of `ll_startswith`.
    //
    // `elem_lltype` is the chars-Array element type of the self repr
    // (Char for STR, UniChar for UNICODE). Both the helper signature
    // (`vec![ptr_lltype, elem_lltype]`) and the second-arg conversion
    // (`ConvertedTo::LowLevelType(&elem_lltype)`) draw from this single
    // source so the dispatcher and `build_ll_startswith_char_helper_graph`
    // agree on the `ch` lltype. A mismatched pair (e.g.
    // `str.startswith(unichar)`) surfaces immediately at
    // `hop.inputargs(...)` rather than later as a helper-cache or
    // gendirectcall mismatch.
    if matches!(
        r1_arc.repr_class_id(),
        ReprClassId::CharRepr | ReprClassId::UniCharRepr
    ) {
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self_repr),
            ConvertedTo::LowLevelType(&elem_lltype),
        ])?;
        // rstr.py:144 — hop.exception_cannot_occur() before gendirectcall.
        hop.exception_cannot_occur()?;
        let char_name_owned = char_helper_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            char_name_owned.clone(),
            vec![ptr_lltype, elem_lltype],
            LowLevelType::Bool,
            move |_rtyper, _args, _result| {
                build_ll_startswith_char_helper_graph(&char_name_owned, ptr_for_builder)
            },
        )?;
        return hop.gendirectcall(&helper, vlist);
    }

    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::Repr(r1_arc.as_ref()),
    ])?;
    // rstr.py:144 — hop.exception_cannot_occur() before gendirectcall.
    hop.exception_cannot_occur()?;

    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), ptr_lltype],
        LowLevelType::Bool,
        move |_rtyper, _args, _result| {
            build_ll_startswith_helper_graph(&helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// RPython `AbstractStringRepr.rtype_method_endswith(self, hop)`
/// (`rstr.py:147-158`):
///
/// ```python
/// def rtype_method_endswith(self, hop):
///     str1_repr = hop.args_r[0].repr
///     str2_repr = hop.args_r[1]
///     v_str = hop.inputarg(str1_repr, arg=0)
///     if str2_repr == str2_repr.char_repr:
///         v_value = hop.inputarg(str2_repr.char_repr, arg=1)
///         fn = self.ll.ll_endswith_char
///     else:
///         v_value = hop.inputarg(str2_repr, arg=1)
///         fn = self.ll.ll_endswith
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(fn, v_str, v_value)
/// ```
///
/// Mirror of [`rtype_abstract_string_method_startswith`] — only the
/// helper-graph builder (`build_ll_endswith_helper_graph`) and the
/// char-side helper name (`ll_endswith_char`) differ. The Char-side
/// branch is deferred just like startswith.
fn rtype_abstract_string_method_endswith(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    char_helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    use super::pairtype::ReprClassId;

    let r1_arc = hop
        .args_r
        .borrow()
        .get(1)
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("rtype_method_endswith: args_r[1] missing"))?;
    // See `rtype_abstract_string_method_startswith` for the rationale on
    // sourcing `elem_lltype` from the self repr (ptr_lltype.chars elem)
    // rather than args_r[1].
    if matches!(
        r1_arc.repr_class_id(),
        ReprClassId::CharRepr | ReprClassId::UniCharRepr
    ) {
        let vlist = hop.inputargs(vec![
            ConvertedTo::Repr(self_repr),
            ConvertedTo::LowLevelType(&elem_lltype),
        ])?;
        // rstr.py:157 — hop.exception_cannot_occur() before gendirectcall.
        hop.exception_cannot_occur()?;
        let char_name_owned = char_helper_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            char_name_owned.clone(),
            vec![ptr_lltype, elem_lltype],
            LowLevelType::Bool,
            move |_rtyper, _args, _result| {
                build_ll_endswith_char_helper_graph(&char_name_owned, ptr_for_builder)
            },
        )?;
        return hop.gendirectcall(&helper, vlist);
    }

    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::Repr(r1_arc.as_ref()),
    ])?;
    // rstr.py:157 — hop.exception_cannot_occur() before gendirectcall.
    hop.exception_cannot_occur()?;

    let helper_name_owned = helper_name.to_string();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name_owned.clone(),
        vec![ptr_lltype.clone(), ptr_lltype],
        LowLevelType::Bool,
        move |_rtyper, _args, _result| {
            build_ll_endswith_helper_graph(&helper_name_owned, ptr_for_builder)
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

#[derive(Clone, Copy)]
enum FindLikeCharKind {
    Find,
    RFind,
    Count,
}

/// RPython `AbstractStringRepr.rtype_method_find(self, hop, reverse=False)`
/// (`rstr.py`). `rtype_method_rfind` is `reverse=True`.
///
/// Char needle (`hop.args_r[1]` is Char/UniChar) → `ll_find_char` /
/// `ll_rfind_char`. Otherwise the needle converts to the haystack
/// string repr and routes to `ll_find` / `ll_rfind`. Optional start/end
/// must be proven non-negative; defaults are `0` and `ll_strlen(v_str)`.
fn rtype_abstract_string_method_find(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    reverse: bool,
    string_helper_name: &str,
    char_helper_name: &str,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    let kind = if reverse {
        FindLikeCharKind::RFind
    } else {
        FindLikeCharKind::Find
    };
    rtype_abstract_string_method_findlike(
        self_repr,
        hop,
        Some(string_helper_name),
        char_helper_name,
        kind,
        ptr_lltype,
        elem_lltype,
    )
}

/// Char-needle slice of RPython `rtype_method_count` (`rstr.py`).
/// String-needle `ll_count` is not ported; non-char needles fail closed.
fn rtype_abstract_string_method_findlike_char(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_name: &str,
    kind: FindLikeCharKind,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    rtype_abstract_string_method_findlike(
        self_repr,
        hop,
        None,
        helper_name,
        kind,
        ptr_lltype,
        elem_lltype,
    )
}

fn rtype_abstract_string_method_findlike(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    string_helper_name: Option<&str>,
    char_helper_name: &str,
    kind: FindLikeCharKind,
    ptr_lltype: LowLevelType,
    elem_lltype: LowLevelType,
) -> RTypeResult {
    use super::pairtype::ReprClassId;

    let method_name = match kind {
        FindLikeCharKind::Find => "find",
        FindLikeCharKind::RFind => "rfind",
        FindLikeCharKind::Count => "count",
    };
    let r1_arc = hop
        .args_r
        .borrow()
        .get(1)
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message(format!("rtype_method_{method_name}: args_r[1] missing"))
        })?;
    let char_needle = matches!(
        r1_arc.repr_class_id(),
        ReprClassId::CharRepr | ReprClassId::UniCharRepr
    );
    if !char_needle && string_helper_name.is_none() {
        return Err(TyperError::message(format!(
            "rtype_method_{method_name}: substring helper is not ported yet"
        )));
    }
    let nb_args = hop.nb_args();
    if !(2..=4).contains(&nb_args) {
        return Err(TyperError::message(format!(
            "rtype_method_{method_name}: expected 2 to 4 arguments, got {nb_args}"
        )));
    }

    let v_str = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
    let v_value = if char_needle {
        hop.inputarg(ConvertedTo::LowLevelType(&elem_lltype), 1)?
    } else {
        hop.inputarg(ConvertedTo::Repr(self_repr), 1)?
    };
    let v_start = if nb_args >= 3 {
        hop_findlike_bound_must_be_nonneg(hop, 2, method_name, "start")?;
        hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 2)?
    } else {
        constant_with_lltype(ConstValue::Int(0), LowLevelType::Signed)
    };
    let v_end = if nb_args >= 4 {
        hop_findlike_bound_must_be_nonneg(hop, 3, method_name, "end")?;
        hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 3)?
    } else {
        let strlen_name = if ptr_lltype == STRPTR.clone() {
            "ll_strlen"
        } else {
            "ll_unicode_strlen"
        };
        let strlen_name_owned = strlen_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let strlen = hop.rtyper.lowlevel_helper_function_with_builder(
            strlen_name_owned.clone(),
            vec![ptr_lltype.clone()],
            LowLevelType::Signed,
            move |_rtyper, _args, _result| {
                build_ll_strlen_helper_graph(&strlen_name_owned, ptr_for_builder)
            },
        )?;
        hop.gendirectcall(&strlen, vec![v_str.clone()])?
            .ok_or_else(|| TyperError::message("ll_strlen returned Void"))?
    };

    hop.exception_cannot_occur()?;
    if char_needle {
        let helper_name_owned = char_helper_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name_owned.clone(),
            vec![
                ptr_lltype.clone(),
                elem_lltype,
                LowLevelType::Signed,
                LowLevelType::Signed,
            ],
            LowLevelType::Signed,
            move |_rtyper, _args, _result| match kind {
                FindLikeCharKind::Find => {
                    build_ll_find_char_helper_graph(&helper_name_owned, ptr_for_builder)
                }
                FindLikeCharKind::RFind => {
                    build_ll_rfind_char_helper_graph(&helper_name_owned, ptr_for_builder)
                }
                FindLikeCharKind::Count => {
                    build_ll_count_char_helper_graph(&helper_name_owned, ptr_for_builder)
                }
            },
        )?;
        hop.gendirectcall(&helper, vec![v_str, v_value, v_start, v_end])
    } else {
        let string_helper_name = string_helper_name.expect("string needle helper");
        let reverse = matches!(kind, FindLikeCharKind::RFind);
        let helper_name_owned = string_helper_name.to_string();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name_owned.clone(),
            vec![
                ptr_lltype.clone(),
                ptr_lltype.clone(),
                LowLevelType::Signed,
                LowLevelType::Signed,
            ],
            LowLevelType::Signed,
            move |rtyper, _args, _result| {
                if reverse {
                    build_ll_rfind_helper_graph_on(rtyper, &helper_name_owned, ptr_for_builder)
                } else {
                    build_ll_find_helper_graph_on(rtyper, &helper_name_owned, ptr_for_builder)
                }
            },
        )?;
        hop.gendirectcall(&helper, vec![v_str, v_value, v_start, v_end])
    }
}

fn hop_findlike_bound_must_be_nonneg(
    hop: &HighLevelOp,
    arg: usize,
    method_name: &str,
    bound: &str,
) -> Result<(), TyperError> {
    use crate::annotator::model::SomeValue;
    let s = hop.args_s.borrow().get(arg).cloned().ok_or_else(|| {
        TyperError::message(format!("str.{method_name}() {bound} annotation missing"))
    })?;
    match s {
        SomeValue::Integer(i) if i.nonneg => Ok(()),
        SomeValue::Integer(_) => Err(TyperError::message(format!(
            "str.{method_name}() {bound} must be proven non-negative"
        ))),
        other => Err(TyperError::message(format!(
            "str.{method_name}() {bound} must be SomeInteger, got {other:?}"
        ))),
    }
}

/// RPython `AbstractStringRepr.rtype_getslice` (`rstr.py`).
fn rtype_abstract_string_getslice(
    self_repr: &dyn Repr,
    hop: &HighLevelOp,
    helper_prefix: &str,
    ptr_lltype: LowLevelType,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::SliceKind;

    let v_str = hop.inputarg(ConvertedTo::Repr(self_repr), 0)?;
    let (kind, mut bounds) = hop.decompose_slice_args()?;
    let suffix = match kind {
        SliceKind::MinusOne => "minusone",
        SliceKind::StartOnly => "startonly",
        SliceKind::StartStop => "startstop",
    };
    let helper_name = format!("{helper_prefix}_{suffix}");
    let mut arg_types = vec![ptr_lltype.clone()];
    arg_types.extend((0..bounds.len()).map(|_| LowLevelType::Signed));
    let name_for_builder = helper_name.clone();
    let ptr_for_builder = ptr_lltype.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name,
        arg_types,
        ptr_lltype,
        move |rtyper, _args, _result| {
            build_ll_stringslice_helper_graph(rtyper, &name_for_builder, ptr_for_builder, kind)
        },
    )?;
    let mut args = vec![v_str];
    args.append(&mut bounds);
    hop.gendirectcall(&helper, args)
}

// ____________________________________________________________
// Shared single-cast hash helper synthesizer — used by both CharRepr
// and UniCharRepr since their helper graphs are structurally identical
// modulo the cast op + arg lltype.

/// Shared `rtype_method_<predicate>` wrapper for the inrange-pattern
/// helpers (`isdigit/isupper/islower`). RPython
/// `BaseCharReprMixin._rtype_method_isxxx(_, llfn, hop)`
/// (`rstr.py:516-520`):
///
/// ```python
/// def _rtype_method_isxxx(_, llfn, hop):
///     repr = hop.args_r[0].char_repr
///     vlist = hop.inputargs(repr)
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(llfn, vlist[0])
/// ```
fn char_predicate_inrange_method(
    hop: &HighLevelOp,
    llfn_name: String,
    arg_lltype: LowLevelType,
    cast_op: &'static str,
    lo: i64,
    hi: i64,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&arg_lltype)])?;
    hop.exception_cannot_occur()?;
    let helper_name = llfn_name.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        llfn_name,
        vec![arg_lltype.clone()],
        LowLevelType::Bool,
        move |_rtyper, _args, _result| {
            build_ll_charlike_predicate_inrange_helper_graph(
                &helper_name,
                arg_lltype.clone(),
                cast_op,
                lo,
                hi,
            )
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// Shared `rtype_method_<predicate>` wrapper for `isspace/isalpha/
/// isalnum` — same call-site shape as `char_predicate_inrange_method`
/// but the helper synthesizer chains an OR of conditions (see
/// [`build_ll_charlike_or_of_conditions_helper_graph`]).
fn char_predicate_or_of_conditions_method(
    hop: &HighLevelOp,
    llfn_name: String,
    arg_lltype: LowLevelType,
    cast_op: &'static str,
    conditions: &'static [CharCondition],
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&arg_lltype)])?;
    hop.exception_cannot_occur()?;
    let helper_name = llfn_name.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        llfn_name,
        vec![arg_lltype.clone()],
        LowLevelType::Bool,
        move |_rtyper, _args, _result| {
            build_ll_charlike_or_of_conditions_helper_graph(
                &helper_name,
                arg_lltype.clone(),
                cast_op,
                conditions,
            )
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// Shared `rtype_method_<predicate>` wrapper for `lower/upper`. Mirrors
/// `AbstractCharRepr.rtype_method_lower/upper` (`rstr.py`):
///
/// ```python
/// def rtype_method_lower(self, hop):
///     char_repr = hop.args_r[0].char_repr
///     v_chr, = hop.inputargs(char_repr)
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(self.ll.ll_lower_char, v_chr)
/// ```
fn char_case_fold_method(
    hop: &HighLevelOp,
    llfn_name: String,
    lo: i64,
    hi: i64,
    offset: i64,
) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Char)])?;
    hop.exception_cannot_occur()?;
    let helper_name = llfn_name.clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        llfn_name,
        vec![LowLevelType::Char],
        LowLevelType::Char,
        move |_rtyper, _args, _result| {
            build_ll_char_case_fold_helper_graph(&helper_name, lo, hi, offset)
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

// rstr.py:886-912 — predicate condition tables.
// `ll_char_isspace`: `c == 32 or 9 <= c <= 13`.
const ISSPACE_CONDITIONS: &[CharCondition] =
    &[CharCondition::Eq(32), CharCondition::InRange(9, 13)];
// `ll_char_isalpha`: `c >= 97 ? c <= 122 : 65 <= c <= 90`.
// Equivalent OR form: `97 <= c <= 122 or 65 <= c <= 90`.
const ISALPHA_CONDITIONS: &[CharCondition] = &[
    CharCondition::InRange(97, 122),
    CharCondition::InRange(65, 90),
];
// `ll_char_isalnum`: digit or upper-alpha or lower-alpha (rstr.py nested form).
const ISALNUM_CONDITIONS: &[CharCondition] = &[
    CharCondition::InRange(48, 57),
    CharCondition::InRange(65, 90),
    CharCondition::InRange(97, 122),
];

/// One condition in an OR-of-predicates check (`ll_char_isspace`,
/// `ll_char_isalpha`, `ll_char_isalnum`, ...).
///
/// - `Eq(n)` — `ord(ch) == n`. One check block (1 `int_eq`).
/// - `InRange(lo, hi)` — `lo <= ord(ch) <= hi`. Two check blocks
///   (`int_ge` then `int_le`).
#[derive(Clone, Copy, Debug)]
enum CharCondition {
    Eq(i64),
    InRange(i64, i64),
}

/// Synthesizes a `ll_<charlike>_<predicate>(ch) -> Bool` helper graph
/// whose body is a left-to-right short-circuit `c0 OR c1 OR ...` over
/// per-condition checks against `cast_<arg>_to_int(ch)`. Mirrors
/// RPython source-level short-circuit `or` (`rstr.py:886-912`).
///
/// CFG layout:
/// - **start**: `c = cast(ch)`, then evaluate `predicates[0]`
///   (`int_eq` or `int_ge`).
/// - For each `predicates[i]`, on True branch return `Bool(true)`;
///   on False branch fall through to `predicates[i+1]`'s entry
///   block (taking `c` as link arg) or, for the last predicate,
///   return `Bool(false)`.
/// - `InRange(lo, hi)` predicates have a secondary check block
///   `block_check_hi` for the `int_le(c, hi)` test.
fn build_ll_charlike_or_of_conditions_helper_graph(
    name: &str,
    arg_lltype: LowLevelType,
    cast_op: &'static str,
    predicates: &[CharCondition],
) -> Result<PyGraph, TyperError> {
    assert!(
        !predicates.is_empty(),
        "or-of-predicates helper requires at least one condition"
    );

    let arg = variable_with_lltype("ch", arg_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let bool_true = || constant_with_lltype(ConstValue::Bool(true), LowLevelType::Bool);
    let bool_false = || constant_with_lltype(ConstValue::Bool(false), LowLevelType::Bool);
    let signed_const = |n: i64| constant_with_lltype(ConstValue::Int(n), LowLevelType::Signed);

    // Compute `c = cast(ch)` once at the entry; carry it as a link
    // arg through to subsequent check blocks.
    let c0 = variable_with_lltype("c", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        cast_op,
        vec![Hlvalue::Variable(arg)],
        Hlvalue::Variable(c0.clone()),
    ));

    // Pre-create entry blocks for predicates[1..N-1] so each falls
    // through to the next on False.
    let next_entry_blocks: Vec<(crate::flowspace::model::BlockRef, _)> = (1..predicates.len())
        .map(|_| {
            let c_in = variable_with_lltype("c", LowLevelType::Signed);
            (Block::shared(vec![Hlvalue::Variable(c_in.clone())]), c_in)
        })
        .collect();

    let mut current_block = startblock.clone();
    let mut current_c = c0;
    for (i, pred) in predicates.iter().enumerate() {
        let last = i + 1 == predicates.len();
        let false_target = if last {
            graph.returnblock.clone()
        } else {
            next_entry_blocks[i].0.clone()
        };
        let false_link_args = || -> Vec<Hlvalue> {
            if last {
                vec![bool_false()]
            } else {
                vec![Hlvalue::Variable(current_c.clone())]
            }
        };

        match pred {
            CharCondition::Eq(n) => {
                let eq_var = variable_with_lltype("eq", LowLevelType::Bool);
                current_block
                    .borrow_mut()
                    .operations
                    .push(SpaceOperation::new(
                        "int_eq",
                        vec![Hlvalue::Variable(current_c.clone()), signed_const(*n)],
                        Hlvalue::Variable(eq_var.clone()),
                    ));
                current_block.borrow_mut().exitswitch = Some(Hlvalue::Variable(eq_var));
                let true_link = Link::new(
                    vec![bool_true()],
                    Some(graph.returnblock.clone()),
                    Some(bool_true()),
                )
                .into_ref();
                let false_link =
                    Link::new(false_link_args(), Some(false_target), Some(bool_false())).into_ref();
                current_block.closeblock(vec![true_link, false_link]);
            }
            CharCondition::InRange(lo, hi) => {
                let ge_var = variable_with_lltype("ge", LowLevelType::Bool);
                current_block
                    .borrow_mut()
                    .operations
                    .push(SpaceOperation::new(
                        "int_ge",
                        vec![Hlvalue::Variable(current_c.clone()), signed_const(*lo)],
                        Hlvalue::Variable(ge_var.clone()),
                    ));
                current_block.borrow_mut().exitswitch = Some(Hlvalue::Variable(ge_var));

                let c_for_hi = variable_with_lltype("c", LowLevelType::Signed);
                let block_check_hi = Block::shared(vec![Hlvalue::Variable(c_for_hi.clone())]);
                let ge_true_link = Link::new(
                    vec![Hlvalue::Variable(current_c.clone())],
                    Some(block_check_hi.clone()),
                    Some(bool_true()),
                )
                .into_ref();
                let ge_false_link = Link::new(
                    false_link_args(),
                    Some(false_target.clone()),
                    Some(bool_false()),
                )
                .into_ref();
                current_block.closeblock(vec![ge_true_link, ge_false_link]);

                let le_var = variable_with_lltype("le", LowLevelType::Bool);
                block_check_hi
                    .borrow_mut()
                    .operations
                    .push(SpaceOperation::new(
                        "int_le",
                        vec![Hlvalue::Variable(c_for_hi), signed_const(*hi)],
                        Hlvalue::Variable(le_var.clone()),
                    ));
                block_check_hi.borrow_mut().exitswitch = Some(Hlvalue::Variable(le_var));
                let le_true_link = Link::new(
                    vec![bool_true()],
                    Some(graph.returnblock.clone()),
                    Some(bool_true()),
                )
                .into_ref();
                let le_false_link =
                    Link::new(false_link_args(), Some(false_target), Some(bool_false())).into_ref();
                block_check_hi.closeblock(vec![le_true_link, le_false_link]);
            }
        }

        if !last {
            current_block = next_entry_blocks[i].0.clone();
            current_c = next_entry_blocks[i].1.clone();
        }
    }

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["ch".to_string()],
        func,
    ))
}

/// Synthesizes the `ll_<charlike>_<predicate>(ch) -> Bool` helper graph
/// for predicates of the form `lo <= ord(ch) <= hi` (RPython
/// `rstr.py` `ll_char_isdigit/isupper/islower`).
///
/// 3-block CFG (mirrors RPython source-level short-circuit `and`):
/// - **start**: `c = cast_<arg>_to_int(ch); ge = int_ge(c, lo)`. Branches
///   on `ge`: True → `block_check_hi`, False → `returnblock` (carrying
///   `Bool(false)` constant via the link).
/// - **block_check_hi**: `le = int_le(c, hi)`. Closes to `returnblock`
///   carrying `le` as the function result.
fn build_ll_charlike_predicate_inrange_helper_graph(
    name: &str,
    arg_lltype: LowLevelType,
    cast_op: &'static str,
    lo: i64,
    hi: i64,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("ch", arg_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let c_for_hi = variable_with_lltype("c", LowLevelType::Signed);
    let block_check_hi = Block::shared(vec![Hlvalue::Variable(c_for_hi.clone())]);

    let bool_true = || constant_with_lltype(ConstValue::Bool(true), LowLevelType::Bool);
    let bool_false = || constant_with_lltype(ConstValue::Bool(false), LowLevelType::Bool);
    let signed_const = |n: i64| constant_with_lltype(ConstValue::Int(n), LowLevelType::Signed);

    // start block: cast then compare against `lo`.
    let c = variable_with_lltype("c", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        cast_op,
        vec![Hlvalue::Variable(arg)],
        Hlvalue::Variable(c.clone()),
    ));
    let ge = variable_with_lltype("ge", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(c.clone()), signed_const(lo)],
        Hlvalue::Variable(ge.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(ge));
    let start_true_link = Link::new(
        vec![Hlvalue::Variable(c)],
        Some(block_check_hi.clone()),
        Some(bool_true()),
    )
    .into_ref();
    let start_false_link = Link::new(
        vec![bool_false()],
        Some(graph.returnblock.clone()),
        Some(bool_false()),
    )
    .into_ref();
    startblock.closeblock(vec![start_true_link, start_false_link]);

    // block_check_hi: compare against `hi`, return result.
    let le = variable_with_lltype("le", LowLevelType::Bool);
    block_check_hi
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_le",
            vec![Hlvalue::Variable(c_for_hi), signed_const(hi)],
            Hlvalue::Variable(le.clone()),
        ));
    block_check_hi.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(le)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["ch".to_string()],
        func,
    ))
}

/// Synthesizes the `ll_lower_char(ch) -> Char` /
/// `ll_upper_char(ch) -> Char` helper graph (RPython `rstr.py`):
///
/// ```python
/// def ll_lower_char(ch):
///     if 'A' <= ch <= 'Z':
///         ch = chr(ord(ch) + 32)
///     return ch
/// ```
///
/// 4-block CFG:
/// - **start**: `c = cast_char_to_int(ch); ge = int_ge(c, lo)`. True →
///   `block_check_hi` (link args `[ch, c]`); False → returnblock with
///   original `ch`.
/// - **block_check_hi**: `le = int_le(c, hi)`. True → `block_offset`
///   (link arg `[c]`); False → returnblock with original `ch`.
/// - **block_offset**: `c2 = int_add(c, offset); ch2 = cast_int_to_char(c2)`.
///   Link to returnblock with `ch2`.
fn build_ll_char_case_fold_helper_graph(
    name: &str,
    lo: i64,
    hi: i64,
    offset: i64,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("ch", LowLevelType::Char);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Char);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let bool_true = || constant_with_lltype(ConstValue::Bool(true), LowLevelType::Bool);
    let bool_false = || constant_with_lltype(ConstValue::Bool(false), LowLevelType::Bool);
    let signed_const = |n: i64| constant_with_lltype(ConstValue::Int(n), LowLevelType::Signed);

    // block_check_hi inputargs: ch_in (carries through unchanged), c_in.
    let ch_for_hi = variable_with_lltype("ch", LowLevelType::Char);
    let c_for_hi = variable_with_lltype("c", LowLevelType::Signed);
    let block_check_hi = Block::shared(vec![
        Hlvalue::Variable(ch_for_hi.clone()),
        Hlvalue::Variable(c_for_hi.clone()),
    ]);

    // block_offset inputargs: c (already in range; offset applied here).
    let c_for_offset = variable_with_lltype("c", LowLevelType::Signed);
    let block_offset = Block::shared(vec![Hlvalue::Variable(c_for_offset.clone())]);

    // start: cast + range-lo check.
    let c = variable_with_lltype("c", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "cast_char_to_int",
        vec![Hlvalue::Variable(arg.clone())],
        Hlvalue::Variable(c.clone()),
    ));
    let ge = variable_with_lltype("ge", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(c.clone()), signed_const(lo)],
        Hlvalue::Variable(ge.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(ge));
    let start_true_link = Link::new(
        vec![Hlvalue::Variable(arg.clone()), Hlvalue::Variable(c)],
        Some(block_check_hi.clone()),
        Some(bool_true()),
    )
    .into_ref();
    let start_false_link = Link::new(
        vec![Hlvalue::Variable(arg)],
        Some(graph.returnblock.clone()),
        Some(bool_false()),
    )
    .into_ref();
    startblock.closeblock(vec![start_true_link, start_false_link]);

    // block_check_hi: range-hi check.
    let le = variable_with_lltype("le", LowLevelType::Bool);
    block_check_hi
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_le",
            vec![Hlvalue::Variable(c_for_hi.clone()), signed_const(hi)],
            Hlvalue::Variable(le.clone()),
        ));
    block_check_hi.borrow_mut().exitswitch = Some(Hlvalue::Variable(le));
    let hi_true_link = Link::new(
        vec![Hlvalue::Variable(c_for_hi)],
        Some(block_offset.clone()),
        Some(bool_true()),
    )
    .into_ref();
    let hi_false_link = Link::new(
        vec![Hlvalue::Variable(ch_for_hi)],
        Some(graph.returnblock.clone()),
        Some(bool_false()),
    )
    .into_ref();
    block_check_hi.closeblock(vec![hi_true_link, hi_false_link]);

    // block_offset: int_add(c, offset); cast_int_to_char.
    let c2 = variable_with_lltype("c2", LowLevelType::Signed);
    block_offset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(c_for_offset), signed_const(offset)],
            Hlvalue::Variable(c2.clone()),
        ));
    let ch2 = variable_with_lltype("ch2", LowLevelType::Char);
    block_offset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "cast_int_to_char",
            vec![Hlvalue::Variable(c2)],
            Hlvalue::Variable(ch2.clone()),
        ));
    block_offset.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(ch2)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["ch".to_string()],
        func,
    ))
}

fn build_ll_charlike_hash_helper_graph(
    name: &str,
    arg_lltype: LowLevelType,
    cast_op: &'static str,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("ch", arg_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Signed);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let hashed = variable_with_lltype("hashed", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        cast_op,
        vec![Hlvalue::Variable(arg)],
        Hlvalue::Variable(hashed.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(hashed)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["ch".to_string()],
        func,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::translator::backendopt::constfold::WE_ARE_JITTED_TAG_ID;

    /// `AbstractStringRepr.rtype_getslice` (`rstr.py`) selects the
    /// start/stop helper and preserves string representation on the result.
    #[test]
    fn string_repr_rtype_getslice_emits_stringslice_helpers() {
        use crate::annotator::model::{SomeInteger, SomeString, SomeValue};
        use crate::flowspace::model::{Hlvalue, SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::Arc;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_str: Arc<dyn Repr> = string_repr();
        let r_int: Arc<dyn Repr> = signed_repr();
        let string = Variable::new();
        string.set_concretetype(Some(STRPTR.clone()));
        let start = Variable::new();
        start.set_concretetype(Some(LowLevelType::Signed));
        let stop = Variable::new();
        stop.set_concretetype(Some(LowLevelType::Signed));
        let result = Variable::new();
        let args = vec![
            Hlvalue::Variable(string),
            Hlvalue::Variable(start),
            Hlvalue::Variable(stop),
        ];
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new("getslice", args.clone(), Hlvalue::Variable(result)),
            Vec::new(),
            llops,
        );
        hop.args_v.borrow_mut().extend(args);
        hop.args_s.borrow_mut().extend([
            SomeValue::String(SomeString::new(false, false)),
            SomeValue::Integer(SomeInteger::new(true, false)),
            SomeValue::Integer(SomeInteger::new(true, false)),
        ]);
        hop.args_r
            .borrow_mut()
            .extend([Some(r_str.clone()), Some(r_int.clone()), Some(r_int)]);
        *hop.r_result.borrow_mut() = Some(r_str);

        rtyper
            .translate_operation(&hop)
            .expect("string getslice must rtype")
            .expect("string getslice returns a variable");
        assert_eq!(
            hop.llops
                .borrow()
                .ops
                .iter()
                .filter(|op| op.opname == "direct_call")
                .count(),
            1
        );
        let names = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|graph| graph.borrow().name.clone())
            .collect::<Vec<_>>();
        assert!(names.iter().any(|name| name == "ll_stringslice_startstop"));
        assert!(names.iter().any(|name| name == "_ll_stringslice"));

        let wrapper = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .find(|graph| graph.borrow().name == "ll_stringslice_startstop")
            .cloned()
            .expect("startstop wrapper graph");
        let wrapper = wrapper.borrow();
        assert!(matches!(
            wrapper.startblock.borrow().exitswitch,
            Some(Hlvalue::Constant(ref c))
                if c.value == ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID)
        ));
        let branch_ops = wrapper
            .startblock
            .borrow()
            .exits
            .iter()
            .map(|link| {
                link.borrow()
                    .target
                    .as_ref()
                    .expect("branch target")
                    .borrow()
                    .operations
                    .first()
                    .expect("branch comparison")
                    .opname
                    .clone()
            })
            .collect::<Vec<_>>();
        assert!(branch_ops.contains(&"int_gt".to_string()));
        assert!(branch_ops.contains(&"int_ge".to_string()));
    }

    fn codec_test_rtyper() -> (std::rc::Rc<RPythonAnnotator>, std::rc::Rc<RPythonTyper>) {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        (ann, rtyper)
    }

    /// Lower `s.<method>(encoding)` and return the helper it calls.
    fn codec_helper(
        rtyper: &std::rc::Rc<RPythonTyper>,
        repr: Arc<dyn Repr>,
        s_arg: SomeValue,
        method: &str,
        encoding: Option<&str>,
    ) -> Result<LoweredCodec, TyperError> {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let result = if method == "encode" {
            STRPTR.clone()
        } else {
            UNICODEPTR.clone()
        };
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            method,
            repr.lowleveltype().clone(),
            result,
            repr.clone(),
            s_arg,
        );
        let mut s_enc = SomeString::new(false, true);
        s_enc.inner.base.const_box = encoding.map(|text| Constant::new(ConstValue::byte_str(text)));
        let v_enc = Variable::new();
        v_enc.set_concretetype(Some(STRPTR.clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_enc));
        hop.args_s.borrow_mut().push(SomeValue::String(s_enc));
        hop.args_r.borrow_mut().push(Some(string_repr()));

        repr.rtype_method(method, &hop)?;
        let ops = llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        let call = ops.ops.last().expect("direct_call");
        assert_eq!(call.opname, "direct_call");
        let Hlvalue::Constant(c) = &call.args[0] else {
            panic!("expected Constant funcptr");
        };
        let ConstValue::LLPtr(funcptr) = &c.value else {
            panic!("expected LLPtr funcptr, got {:?}", c.value);
        };
        Ok(LoweredCodec {
            graph: graph_of_funcptr(funcptr),
            opnames: ops.ops.iter().map(|op| op.opname.clone()).collect(),
        })
    }

    struct LoweredCodec {
        graph: crate::flowspace::model::GraphRef,
        opnames: Vec<String>,
    }

    fn graph_of_funcptr(
        funcptr: &crate::translator::rtyper::lltypesystem::lltype::_ptr,
    ) -> crate::flowspace::model::GraphRef {
        use crate::translator::rtyper::lltypesystem::lltype::_ptr_obj;
        let Ok(Some(_ptr_obj::Func(func))) = funcptr._obj0_value() else {
            panic!("expected a function pointer");
        };
        func.graph_ref().expect("helper graph")
    }

    fn some_string() -> SomeValue {
        SomeValue::String(crate::annotator::model::SomeString::new(false, false))
    }

    fn some_unicode() -> SomeValue {
        SomeValue::UnicodeString(crate::annotator::model::SomeUnicodeString::new(
            false, false,
        ))
    }

    /// The standard exception class whose vtable is `etype`.
    fn exception_name(
        rtyper: &RPythonTyper,
        etype: &crate::translator::rtyper::lltypesystem::lltype::_ptr,
    ) -> String {
        let ed = rtyper.exceptiondata().expect("exceptiondata");
        crate::annotator::exception::standard_exception_classes()
            .into_iter()
            .find(|cls| {
                let vtable = crate::translator::rtyper::rmodel::inputconst(
                    ed.r_exception_type.as_ref(),
                    &ConstValue::HostObject(cls.clone()),
                )
                .expect("exception vtable");
                matches!(&vtable.value, ConstValue::LLPtr(p) if **p == *etype)
            })
            .expect("standard exception")
            .qualname()
            .to_string()
    }

    /// Run a codec helper in the LLInterpreter. The result is the UTF-8
    /// text of a `Ptr(UNICODE)` or the bytes of a `Ptr(STR)`; `Err` is the
    /// raised class.
    fn run_codec(
        rtyper: &std::rc::Rc<RPythonTyper>,
        graph: &crate::flowspace::model::GraphRef,
        arg: crate::translator::rtyper::lltypesystem::lltype::LowLevelValue,
    ) -> Result<Vec<u8>, String> {
        use crate::translator::rtyper::llinterp::{FrameError, LLInterpreter, LLValue};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelValue;
        use crate::translator::rtyper::lltypesystem::rstr::{
            prebuilt_str_bytes_and_hash, prebuilt_unicode_bytes_and_hash,
        };
        use std::any::Any;
        use std::rc::Rc;

        let interp = Rc::new(LLInterpreter::new(rtyper.clone(), false, None));
        match interp.eval_graph(
            graph.clone() as Rc<dyn Any>,
            vec![Rc::new(arg) as Rc<dyn Any>],
            false,
        ) {
            Ok(value) => {
                let Some(LowLevelValue::Ptr(ptr)) = value.downcast_ref::<LowLevelValue>() else {
                    panic!("codec must return a string pointer");
                };
                Ok(prebuilt_str_bytes_and_hash(ptr)
                    .or_else(|| prebuilt_unicode_bytes_and_hash(ptr))
                    .expect("string container")
                    .0)
            }
            Err(FrameError::LLException { etype, .. }) => {
                let LLValue::Ptr(etype) = etype else {
                    panic!("etype must be a vtable pointer, got {etype:?}");
                };
                Err(exception_name(rtyper, &etype))
            }
            Err(FrameError::Task(e)) => panic!("llinterp: {}", e.message),
        }
    }

    /// `rtype_method_decode` (`rstr.py`): every encoding's helper agrees
    /// with the codec it names, and raises `UnicodeDecodeError` otherwise.
    #[test]
    fn string_decode_helpers_decode_or_raise() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelValue;

        let (_ann, rtyper) = codec_test_rtyper();
        let decode = |encoding: &str, bytes: &[u8]| {
            let lowered = codec_helper(
                &rtyper,
                string_repr(),
                some_string(),
                "decode",
                Some(encoding),
            )
            .expect("rtype_method_decode");
            assert_eq!(lowered.opnames, ["direct_call"]);
            let arg = const_str_cache_llstr(bytes).expect("llstr");
            run_codec(&rtyper, &lowered.graph, LowLevelValue::Ptr(Box::new(arg)))
        };
        let error = || Err("UnicodeDecodeError".to_string());

        assert_eq!(decode("ascii", b"abc"), Ok(b"abc".to_vec()));
        assert_eq!(decode("ascii", b"ab\x80"), error());
        assert_eq!(decode("latin-1", b""), Ok(Vec::new()));
        assert_eq!(
            decode("latin-1", b"a\x80\xff"),
            Ok("a\u{80}\u{ff}".as_bytes().to_vec())
        );

        let decode_utf8 = |encoding: &str, bytes: &[u8]| {
            let lowered = codec_helper(
                &rtyper,
                string_repr(),
                some_string(),
                "decode",
                Some(encoding),
            )
            .expect("rtype_method_decode");
            let items = bytes.iter().copied().map(i64::from).collect();
            run_utf8(&rtyper, &lowered.graph, items)
        };
        // Both ends of every UTF-8 length.
        let boundaries = "a\u{7f}\u{80}\u{7ff}\u{800}\u{d7ff}\u{e000}\u{ffff}\u{10000}\u{10ffff}";
        for text in ["", "abc", boundaries] {
            for encoding in ["utf-8", "utf8"] {
                assert_eq!(
                    decode_utf8(encoding, text.as_bytes()),
                    Ok(unichars(text)),
                    "{text:?}"
                );
            }
        }
        let invalid: [&[u8]; 17] = [
            b"\x80",
            b"\xc1\x81",
            b"\xf5\x80\x80\x80",
            b"\xff",
            // truncated
            b"a\xc3",
            b"\xe2\x98",
            b"\xf0\x9f\x98",
            // not a continuation byte
            b"\xc3a",
            b"\xe2a\x83",
            b"\xe2\x98a",
            b"\xf0a\x98\x80",
            b"\xf0\x9fa\x80",
            b"\xf0\x9f\x98a",
            // overlong, or above 0x10ffff
            b"\xe0\x9f\xbf",
            b"\xf0\x8f\xbf\xbf",
            b"\xf4\x90\x80\x80",
            b"ok\xf4\xbf\xbf\xbf",
        ];
        for bytes in invalid {
            assert_eq!(
                decode_utf8("utf-8", bytes),
                Err("UnicodeDecodeError".to_string()),
                "{bytes:x?}"
            );
        }
    }

    /// `rtype_method_encode` (`rstr.py`), with `UnicodeEncodeError` for a
    /// character outside the encoding's range.
    #[test]
    fn unicode_encode_helpers_encode_or_raise() {
        use crate::annotator::model::SomeUnicodeCodePoint;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelValue;

        let (_ann, rtyper) = codec_test_rtyper();
        let encode = |encoding: &str, text: &str| {
            let lowered = codec_helper(
                &rtyper,
                unicode_repr(),
                some_unicode(),
                "encode",
                Some(encoding),
            )
            .expect("rtype_method_encode");
            assert_eq!(lowered.opnames, ["direct_call"]);
            let arg = const_unicode_cache_llunicode(&ConstUnicodeCacheKey::from_unicode(text))
                .expect("llunicode");
            run_codec(&rtyper, &lowered.graph, LowLevelValue::Ptr(Box::new(arg)))
        };
        let error = || Err("UnicodeEncodeError".to_string());

        assert_eq!(encode("ascii", "a\u{7f}"), Ok(b"a\x7f".to_vec()));
        assert_eq!(encode("ascii", "a\u{80}"), error());
        assert_eq!(encode("latin-1", "a\u{ff}"), Ok(b"a\xff".to_vec()));
        assert_eq!(encode("latin-1", "a\u{100}"), error());
        let boundaries = "a\u{7f}\u{80}\u{7ff}\u{800}\u{d7ff}\u{e000}\u{ffff}\u{10000}\u{10ffff}";
        for text in ["", "abc", boundaries] {
            for encoding in ["utf-8", "utf8"] {
                let lowered = codec_helper(
                    &rtyper,
                    unicode_repr(),
                    some_unicode(),
                    "encode",
                    Some(encoding),
                )
                .expect("rtype_method_encode");
                let bytes: Vec<i64> = text.bytes().map(i64::from).collect();
                assert_eq!(
                    run_utf8(&rtyper, &lowered.graph, unichars(text)),
                    Ok(bytes),
                    "{text:?}"
                );
            }
        }

        // `unichar.encode('ascii')` keeps the UniChar; any other encoding
        // converts it to a unicode string first.
        let unichar = |encoding: &str| {
            codec_helper(
                &rtyper,
                unichar_repr(),
                SomeValue::UnicodeCodePoint(SomeUnicodeCodePoint::new(false)),
                "encode",
                Some(encoding),
            )
            .expect("UniCharRepr.rtype_method_encode")
        };
        let ascii = unichar("ascii");
        assert_eq!(ascii.opnames, ["direct_call"]);
        assert_eq!(
            run_codec(&rtyper, &ascii.graph, LowLevelValue::UniChar('a')),
            Ok(b"a".to_vec())
        );
        assert_eq!(
            run_codec(&rtyper, &ascii.graph, LowLevelValue::UniChar('\u{80}')),
            error()
        );
        assert_eq!(unichar("utf-8").opnames, ["direct_call", "direct_call"]);
    }

    /// `UnicodeRepr.ll_str` returns `'None'` for a null unicode.
    #[test]
    fn unicode_ll_str_of_null_is_none() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelValue;
        let (_ann, rtyper) = codec_test_rtyper();
        let helper = ll_unicode_str_function(&rtyper).expect("ll_str");
        let graph = helper.graph.expect("graph").graph.clone();
        assert_eq!(
            run_codec(
                &rtyper,
                &graph,
                LowLevelValue::Ptr(Box::new(null_unicode_ptr()))
            ),
            Ok(b"None".to_vec())
        );
    }

    #[test]
    fn codec_methods_reject_other_encodings() {
        let (_ann, rtyper) = codec_test_rtyper();
        let error = |repr: Arc<dyn Repr>, s_arg, method, encoding| {
            codec_helper(&rtyper, repr, s_arg, method, encoding)
                .map(|_| ())
                .expect_err("must be rejected")
                .to_string()
        };
        for (encoding, decode, encode) in [
            (
                None,
                "encoding must be a constant",
                "encoding must be constant",
            ),
            (
                Some("utf-16"),
                "encoding utf-16 not implemented",
                "encoding utf-16 not implemented",
            ),
        ] {
            let got = error(string_repr(), some_string(), "decode", encoding);
            assert!(got.contains(decode), "{got}");
            let got = error(unicode_repr(), some_unicode(), "encode", encoding);
            assert!(got.contains(encode), "{got}");
        }
    }

    /// A value of [`eval_code_points`].
    #[derive(Clone, Debug)]
    enum CodePoints {
        Int(i64),
        Chars(std::rc::Rc<Vec<i64>>),
        Builder(std::rc::Rc<std::cell::RefCell<Vec<i64>>>),
    }

    /// Evaluate a codec graph over plain code points. The LLInterpreter
    /// holds a `UniChar` in a `char`, which has no surrogates, and
    /// `ll_shrink_array` is a stub outside the runtime, so the string builder
    /// calls are answered here. Every other callee is evaluated. `Err` is the
    /// raised class.
    fn eval_code_points(
        rtyper: &RPythonTyper,
        graph: &crate::flowspace::model::GraphRef,
        args: Vec<CodePoints>,
    ) -> Result<CodePoints, String> {
        use crate::translator::rtyper::lltypesystem::rstr::{
            prebuilt_str_bytes_and_hash, prebuilt_unicode_bytes_and_hash,
        };
        use CodePoints::{Builder, Chars, Int};

        let graph = graph.borrow();
        let mut block = graph.startblock.clone();
        let mut args = args;
        loop {
            if std::rc::Rc::ptr_eq(&block, &graph.returnblock) {
                return Ok(args.remove(0));
            }
            let current = block.borrow();
            let mut env: Vec<(Variable, CodePoints)> = current
                .inputargs
                .iter()
                .cloned()
                .zip(args)
                .map(|(arg, value)| match arg {
                    Hlvalue::Variable(var) => (var, value),
                    Hlvalue::Constant(c) => panic!("constant inputarg {c:?}"),
                })
                .collect();
            let read = |env: &[(Variable, CodePoints)], value: &Hlvalue| match value {
                Hlvalue::Variable(var) => env
                    .iter()
                    .rev()
                    .find(|(name, _)| name == var)
                    .map(|(_, value)| value.clone())
                    .expect("defined variable"),
                Hlvalue::Constant(c) => match &c.value {
                    ConstValue::Int(n) => Int(*n),
                    ConstValue::Bool(b) => Int(i64::from(*b)),
                    ConstValue::LLPtr(p) => {
                        let items = if let Some((bytes, _)) = prebuilt_str_bytes_and_hash(p) {
                            bytes.into_iter().map(i64::from).collect()
                        } else {
                            let (text, _) =
                                prebuilt_unicode_bytes_and_hash(p).expect("string constant");
                            unichars(std::str::from_utf8(&text).expect("UTF-8 text"))
                        };
                        Chars(std::rc::Rc::new(items))
                    }
                    ConstValue::None => Int(0),
                    other => panic!("constant {other:?}"),
                },
            };
            let int = |value: CodePoints| match value {
                Int(n) => n,
                other => panic!("expected Int, got {other:?}"),
            };
            for op in &current.operations {
                let arg = |n: usize| read(&env, &op.args[n]);
                let binary = |f: fn(i64, i64) -> i64| Int(f(int(arg(0)), int(arg(1))));
                let result = match op.opname.as_str() {
                    "getsubstruct"
                    | "cast_int_to_char"
                    | "cast_int_to_unichar"
                    | "cast_char_to_int"
                    | "cast_unichar_to_int" => arg(0),
                    "getarraysize" => match arg(0) {
                        Chars(chars) => Int(chars.len() as i64),
                        other => panic!("getarraysize({other:?})"),
                    },
                    "getarrayitem" => match arg(0) {
                        Chars(chars) => Int(chars[int(arg(1)) as usize]),
                        other => panic!("getarrayitem({other:?})"),
                    },
                    "ptr_nonzero" => Int(1),
                    "bool_not" => Int(1 - int(arg(0))),
                    "int_add" => binary(|a, b| a + b),
                    "int_sub" => binary(|a, b| a - b),
                    "int_and" => binary(|a, b| a & b),
                    "int_or" => binary(|a, b| a | b),
                    "int_lshift" => binary(|a, b| a << b),
                    "int_rshift" => binary(|a, b| a >> b),
                    "int_eq" => binary(|a, b| i64::from(a == b)),
                    "int_ne" => binary(|a, b| i64::from(a != b)),
                    "int_lt" => binary(|a, b| i64::from(a < b)),
                    "int_le" => binary(|a, b| i64::from(a <= b)),
                    "int_gt" => binary(|a, b| i64::from(a > b)),
                    "int_ge" => binary(|a, b| i64::from(a >= b)),
                    "direct_call" => {
                        let Hlvalue::Constant(Constant {
                            value: ConstValue::LLPtr(funcptr),
                            ..
                        }) = &op.args[0]
                        else {
                            panic!("direct_call of a non-constant");
                        };
                        let callee = graph_of_funcptr(funcptr);
                        let name = callee.borrow().name.clone();
                        match (name.as_str(), op.args.get(1).map(|_| arg(1))) {
                            ("ll_new", _) => Builder(Default::default()),
                            ("ll_append_char", Some(Builder(chars))) => {
                                chars.borrow_mut().push(int(arg(2)));
                                Int(0)
                            }
                            ("ll_build", Some(Builder(chars))) => {
                                Chars(std::rc::Rc::new(chars.borrow().clone()))
                            }
                            _ => {
                                let args = (1..op.args.len()).map(arg).collect();
                                eval_code_points(rtyper, &callee, args)?
                            }
                        }
                    }
                    other => panic!("unexpected op {other}"),
                };
                let Hlvalue::Variable(var) = &op.result else {
                    panic!("constant op result");
                };
                env.push((var.clone(), result));
            }
            let link = match &current.exitswitch {
                None => current.exits[0].clone(),
                Some(switch) => {
                    let taken = int(read(&env, switch)) != 0;
                    current
                        .exits
                        .iter()
                        .find(|link| {
                            matches!(
                                &link.borrow().exitcase,
                                Some(Hlvalue::Constant(c)) if c.value == ConstValue::Bool(taken)
                            )
                        })
                        .expect("matching exit")
                        .clone()
                }
            };
            let link = link.borrow();
            let target = link.target.clone().expect("link target");
            if std::rc::Rc::ptr_eq(&target, &graph.exceptblock) {
                let Some(Hlvalue::Constant(Constant {
                    value: ConstValue::LLPtr(etype),
                    ..
                })) = &link.args[0]
                else {
                    panic!("etype must be a vtable constant");
                };
                return Err(exception_name(rtyper, etype));
            }
            args = link
                .args
                .iter()
                .map(|arg| read(&env, arg.as_ref().expect("link arg")))
                .collect();
            drop(current);
            block = target;
        }
    }

    /// Evaluate a UTF-8 codec graph on the code points of its argument.
    fn run_utf8(
        rtyper: &RPythonTyper,
        graph: &crate::flowspace::model::GraphRef,
        items: Vec<i64>,
    ) -> Result<Vec<i64>, String> {
        let arg = CodePoints::Chars(std::rc::Rc::new(items));
        match eval_code_points(rtyper, graph, vec![arg])? {
            CodePoints::Chars(chars) => Ok(chars.to_vec()),
            other => panic!("expected Chars, got {other:?}"),
        }
    }

    /// The `UniChar` items of `text`: UTF-16 units where `wchar_t` is 2 bytes.
    fn unichars(text: &str) -> Vec<i64> {
        if sizeof_wchar_t() == 4 {
            text.chars().map(|c| i64::from(u32::from(c))).collect()
        } else {
            text.encode_utf16().map(i64::from).collect()
        }
    }

    /// `allow_surrogates=True` on both sides (`rstr.py` `ll_decode_utf8` /
    /// `ll_encode_utf8`): a lone surrogate is three bytes, and the encoder
    /// joins a valid pair into the four bytes of its code point.
    #[test]
    fn utf8_helpers_pass_surrogates() {
        use CodePoints::{Chars, Int};
        let (_ann, rtyper) = codec_test_rtyper();
        let chars = |items: &[i64]| Chars(std::rc::Rc::new(items.to_vec()));
        let ints = |value: Result<CodePoints, String>| match value.expect("no exception") {
            Chars(chars) => chars.to_vec(),
            other => panic!("expected Chars, got {other:?}"),
        };
        let encode = codec_helper(
            &rtyper,
            unicode_repr(),
            some_unicode(),
            "encode",
            Some("utf-8"),
        )
        .expect("encode")
        .graph;
        let decode = codec_helper(
            &rtyper,
            string_repr(),
            some_string(),
            "decode",
            Some("utf-8"),
        )
        .expect("decode")
        .graph;

        for (unicode, bytes) in [
            (vec![0xD800], vec![0xED, 0xA0, 0x80]),
            (vec![0xDFFF], vec![0xED, 0xBF, 0xBF]),
            (vec![0xD800, 0x61], vec![0xED, 0xA0, 0x80, 0x61]),
            // low before high is no pair
            (
                vec![0xDC00, 0xD800],
                vec![0xED, 0xB0, 0x80, 0xED, 0xA0, 0x80],
            ),
            // the unit after a pair is read on its own
            (
                vec![0xD800, 0xD800, 0x61],
                vec![0xED, 0xA0, 0x80, 0xED, 0xA0, 0x80, 0x61],
            ),
        ] {
            assert_eq!(
                ints(eval_code_points(&rtyper, &encode, vec![chars(&unicode)])),
                bytes
            );
            assert_eq!(
                ints(eval_code_points(&rtyper, &decode, vec![chars(&bytes)])),
                unicode
            );
        }
        // Both ends of the paired range.
        for (pair, code) in [([0xD800, 0xDC00], 0x10000u32), ([0xDBFF, 0xDFFF], 0x10FFFF)] {
            let text = format!("{}!", char::from_u32(code).unwrap());
            let expected: Vec<i64> = text.bytes().map(i64::from).collect();
            assert_eq!(
                ints(eval_code_points(
                    &rtyper,
                    &encode,
                    vec![chars(&[pair[0], pair[1], 0x21])]
                )),
                expected
            );
        }

        // `allow_surrogates=False` calls the error handler, which raises.
        let elidable = runicode::unicode_encode_utf_8_elidable(&rtyper).expect("encoder");
        let graph = elidable.graph.expect("graph").graph.clone();
        let run = |items: &[i64]| {
            eval_code_points(
                &rtyper,
                &graph,
                vec![chars(items), Int(items.len() as i64), chars(&[]), Int(0)],
            )
        };
        assert_eq!(ints(run(&[0x20AC])), [0xE2, 0x82, 0xAC]);
        assert_eq!(run(&[0xD800, 0xDC00]).unwrap_err(), "UnicodeEncodeError");
        assert_eq!(run(&[0xDC00]).unwrap_err(), "UnicodeEncodeError");
    }

    /// `checkgraph` over each new helper, and `@jit.elidable` on the ones
    /// upstream decorates.
    #[test]
    fn codec_helper_graphs_pass_checkgraph() {
        use crate::flowspace::model::checkgraph;
        let (_ann, rtyper) = codec_test_rtyper();
        for (method, encoding, elidable) in [
            ("decode", "latin-1", false),
            ("decode", "utf-8", true),
            ("encode", "ascii", true),
            ("encode", "latin-1", true),
            ("encode", "utf-8", true),
        ] {
            let (repr, s_arg): (Arc<dyn Repr>, SomeValue) = if method == "decode" {
                (string_repr(), some_string())
            } else {
                (unicode_repr(), some_unicode())
            };
            let lowered =
                codec_helper(&rtyper, repr, s_arg, method, Some(encoding)).expect("lowering");
            let graph = lowered.graph.borrow();
            checkgraph(&graph);
            let func = graph.func.as_ref().expect("func");
            assert_eq!(func._elidable_function_, elidable, "{method}({encoding:?})");
            // `mallocstr` / `mallocunicode` clear `hash` after the malloc.
            if encoding != "utf-8" {
                let clears_hash = graph.iterblocks().iter().any(|block| {
                    block.borrow().operations.iter().any(|op| {
                        op.opname == "setfield"
                            && matches!(
                                &op.args[1],
                                Hlvalue::Constant(c)
                                    if matches!(&c.value, ConstValue::ByteStr(b) if b == b"hash")
                            )
                    })
                });
                assert!(clears_hash, "{method}({encoding:?})");
            }
        }
        let str_decode =
            build_str_decode_utf8_helper_graph(&rtyper, "str_decode_utf8").expect("graph");
        checkgraph(&str_decode.graph.borrow());
        let encoder = runicode::unicode_encode_utf_8_elidable(&rtyper).expect("encoder");
        checkgraph(&encoder.graph.expect("graph").graph.borrow());
    }

    #[test]
    fn abstract_llhelpers_char_predicates_match_ascii_helpers() {
        assert!(AbstractLLHelpers::ll_char_isspace(b'\n' as u32));
        assert!(AbstractLLHelpers::ll_char_isspace(b' ' as u32));
        assert!(AbstractLLHelpers::ll_char_isdigit(b'7' as u32));
        assert!(!AbstractLLHelpers::ll_char_isdigit(b'x' as u32));
        assert!(AbstractLLHelpers::ll_char_isalpha(b'A' as u32));
        assert!(AbstractLLHelpers::ll_char_isalpha(b'z' as u32));
        assert!(AbstractLLHelpers::ll_char_isalnum(b'9' as u32));
        assert!(!AbstractLLHelpers::ll_char_isalnum(b'_' as u32));
        let _iter = AbstractStringIteratorRepr;
    }

    /// rstr.py:496-500 — `CharRepr.get_ll_eq_function` returns None;
    /// `get_ll_hash_function` returns `ll_char_hash` which casts to int.
    #[test]
    fn char_repr_get_ll_hash_function_emits_cast_char_to_int() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let r = char_repr();

        assert!(r.get_ll_eq_function(&rtyper).unwrap().is_none());

        let llfn = r
            .get_ll_hash_function(&rtyper)
            .unwrap()
            .expect("Some helper");
        assert_eq!(llfn.name, "ll_char_hash");
        assert_eq!(llfn.args, vec![LowLevelType::Char]);
        assert_eq!(llfn.result, LowLevelType::Signed);

        let graph = llfn.graph.as_ref().unwrap();
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["cast_char_to_int"]);
    }

    /// rstr.py:764-768 — `UniCharRepr.get_ll_eq_function` returns None;
    /// `get_ll_hash_function` returns `ll_unichar_hash` which casts to int.
    #[test]
    fn unichar_repr_get_ll_hash_function_emits_cast_unichar_to_int() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let r = unichar_repr();

        assert!(r.get_ll_eq_function(&rtyper).unwrap().is_none());

        let llfn = r
            .get_ll_hash_function(&rtyper)
            .unwrap()
            .expect("Some helper");
        assert_eq!(llfn.name, "ll_unichar_hash");
        assert_eq!(llfn.args, vec![LowLevelType::UniChar]);
        assert_eq!(llfn.result, LowLevelType::Signed);

        let graph = llfn.graph.as_ref().unwrap();
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["cast_unichar_to_int"]);
    }

    /// rstr.py — `AbstractStringRepr.get_ll_eq_function`
    /// returns `ll_streq`, `get_ll_hash_function` returns `ll_strhash`.
    /// StringRepr inherits both. The helper-cache materialises both
    /// graphs against `Ptr(STR)`.
    #[test]
    fn string_repr_get_ll_eq_function_returns_ll_streq_helper() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let r = string_repr();

        let llfn = r
            .get_ll_eq_function(&rtyper)
            .unwrap()
            .expect("StringRepr ll_streq helper");
        assert_eq!(llfn.name, "ll_streq");
        assert_eq!(llfn.args, vec![STRPTR.clone(), STRPTR.clone()]);
        assert_eq!(llfn.result, LowLevelType::Bool);
    }

    #[test]
    fn string_repr_get_ll_hash_function_returns_ll_strhash_helper() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let r = string_repr();

        let llfn = r
            .get_ll_hash_function(&rtyper)
            .unwrap()
            .expect("StringRepr ll_strhash helper");
        assert_eq!(llfn.name, "ll_strhash");
        assert_eq!(llfn.args, vec![STRPTR.clone()]);
        assert_eq!(llfn.result, LowLevelType::Signed);

        // Sanity: helper graph starts with the NULL guard; the lookup
        // block holds the inlined `conditional_call_elidable` switch.
        let graph = llfn.graph.as_ref().unwrap();
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["ptr_nonzero"]);
    }

    /// Mirror for UnicodeRepr — distinct helper-cache identities
    /// `ll_unicode_eq` / `ll_unicode_hash` (Ptr(UNICODE)).
    #[test]
    fn unicode_repr_get_ll_eq_and_hash_function_use_unicode_helper_identities() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let r = unicode_repr();

        let eq_fn = r
            .get_ll_eq_function(&rtyper)
            .unwrap()
            .expect("UnicodeRepr ll_unicode_eq helper");
        assert_eq!(eq_fn.name, "ll_unicode_eq");
        assert_eq!(eq_fn.args, vec![UNICODEPTR.clone(), UNICODEPTR.clone()]);
        assert_eq!(eq_fn.result, LowLevelType::Bool);

        let hash_fn = r
            .get_ll_hash_function(&rtyper)
            .unwrap()
            .expect("UnicodeRepr ll_unicode_hash helper");
        assert_eq!(hash_fn.name, "ll_unicode_hash");
        assert_eq!(hash_fn.args, vec![UNICODEPTR.clone()]);
        assert_eq!(hash_fn.result, LowLevelType::Signed);
    }

    /// rstr.py:491-494 / 759-762 — `convert_const` accepts only the
    /// matching byte/unicode one-character constant.
    #[test]
    fn char_repr_convert_const_accepts_single_char_only() {
        let r = char_repr();
        let c = r.convert_const(&ConstValue::byte_str(b"a")).unwrap();
        assert_eq!(c.value, ConstValue::byte_str(b"a"));
        assert_eq!(c.concretetype.as_ref(), Some(&LowLevelType::Char));

        let err = r.convert_const(&ConstValue::byte_str(b"ab")).unwrap_err();
        assert!(err.to_string().contains("not a character"));

        let err = r.convert_const(&ConstValue::Int(1)).unwrap_err();
        assert!(err.to_string().contains("not a character"));
    }

    #[test]
    fn char_convert_const_rejects_unistr() {
        let r = char_repr();
        let err = r.convert_const(&ConstValue::uni_str("a")).unwrap_err();
        assert!(err.to_string().contains("not a character"));
    }

    #[test]
    fn unichar_repr_convert_const_accepts_unichar_carrier_including_surrogate() {
        let r = unichar_repr();
        let c = r.convert_const(&ConstValue::UniChar(0xD800)).unwrap();
        assert_eq!(c.value, ConstValue::UniChar(0xD800));
        assert_eq!(c.concretetype.as_ref(), Some(&LowLevelType::UniChar));
        let bmp = r
            .convert_const(&ConstValue::UniChar(u32::from('A')))
            .unwrap();
        assert_eq!(bmp.value, ConstValue::UniChar(u32::from('A')));
    }

    #[test]
    fn unichar_repr_convert_const_accepts_single_unicode_only() {
        let r = unichar_repr();
        let c = r.convert_const(&ConstValue::uni_str("π")).unwrap();
        assert_eq!(c.value, ConstValue::uni_str("π"));
        assert_eq!(c.concretetype.as_ref(), Some(&LowLevelType::UniChar));

        let err = r.convert_const(&ConstValue::uni_str("πi")).unwrap_err();
        assert!(err.to_string().contains("not a unicode character"));
    }

    /// RPython `AbstractUniCharRepr.convert_const` (`rstr.py:759-766`)
    /// promotes a Python2 `str` of length 1 to `unicode(value)` —
    /// implicit ASCII decode. Pyre mirrors that for an ASCII-byte
    /// `ConstValue::ByteStr` of length 1.
    #[test]
    fn unichar_convert_const_promotes_ascii_byte_str_to_unistr() {
        let r = unichar_repr();
        let c = r.convert_const(&ConstValue::byte_str(b"a")).unwrap();
        assert_eq!(c.value, ConstValue::uni_str("a"));
        assert_eq!(c.concretetype.as_ref(), Some(&LowLevelType::UniChar));
    }

    /// `BaseLLStringRepr.convert_const` for `UnicodeRepr`: `None` is a
    /// typed null. `CONST_UNICODE_CACHE` is keyed by the host
    /// basestring: `'a'` and `u'a'` share one container, `'\xff'` and
    /// `u'\xff'` do not. Both of the latter carry the same `UniChar`
    /// payload and the same precomputed hash.
    #[test]
    fn unicode_repr_convert_const_caches_basestring() {
        use crate::translator::rtyper::lltypesystem::rstr::{
            ll_unicodehash_value, prebuilt_unicode_bytes_and_hash,
        };
        let r = unicode_repr();
        let first = r.convert_const(&ConstValue::uni_str("")).unwrap();
        let second = r.convert_const(&ConstValue::uni_str("")).unwrap();
        let ConstValue::LLPtr(first_ptr) = &first.value else {
            panic!("empty unicode const is an LLPtr, got {:?}", first.value);
        };
        let ConstValue::LLPtr(second_ptr) = &second.value else {
            panic!("second empty unicode const is an LLPtr");
        };
        assert_eq!(first_ptr.as_ref(), second_ptr.as_ref());
        assert_eq!(first.concretetype.as_ref(), Some(r.lowleveltype()));
        assert_eq!(
            prebuilt_unicode_bytes_and_hash(first_ptr),
            Some((Vec::new(), ll_unicodehash_value(&[])))
        );

        let latin = r.convert_const(&ConstValue::byte_str([0xff])).unwrap();
        let ConstValue::LLPtr(latin_ptr) = &latin.value else {
            panic!("latin-1 byte string is an LLPtr, got {:?}", latin.value);
        };
        let (bytes, hash) =
            prebuilt_unicode_bytes_and_hash(latin_ptr).expect("latin-1 unicode payload");
        assert_eq!(bytes, "\u{ff}".as_bytes());
        assert_eq!(hash, ll_unicodehash_value(&['\u{ff}']));
        let uni_ff = r.convert_const(&ConstValue::uni_str("\u{ff}")).unwrap();
        let ConstValue::LLPtr(uni_ff_ptr) = &uni_ff.value else {
            panic!("U+00FF unicode const is an LLPtr");
        };
        let (uni_bytes, uni_hash) =
            prebuilt_unicode_bytes_and_hash(uni_ff_ptr).expect("U+00FF unicode payload");
        assert_eq!(bytes, uni_bytes);
        assert_eq!(hash, uni_hash);
        assert_ne!(
            latin_ptr.as_ref(),
            uni_ff_ptr.as_ref(),
            r"'\xff' and u'\xff' are distinct CONST_UNICODE_CACHE keys"
        );
        let latin_again = r.convert_const(&ConstValue::byte_str([0xff])).unwrap();
        let ConstValue::LLPtr(latin_again_ptr) = &latin_again.value else {
            panic!("second latin-1 byte string is an LLPtr");
        };
        assert_eq!(latin_ptr.as_ref(), latin_again_ptr.as_ref());

        let ascii_bytes = r.convert_const(&ConstValue::byte_str(b"a")).unwrap();
        let ascii_uni = r.convert_const(&ConstValue::uni_str("a")).unwrap();
        let ConstValue::LLPtr(ascii_bytes_ptr) = &ascii_bytes.value else {
            panic!("ASCII byte string is an LLPtr, got {:?}", ascii_bytes.value);
        };
        let ConstValue::LLPtr(ascii_uni_ptr) = &ascii_uni.value else {
            panic!("ASCII unicode const is an LLPtr");
        };
        assert_eq!(
            ascii_bytes_ptr.as_ref(),
            ascii_uni_ptr.as_ref(),
            "'a' and u'a' share one CONST_UNICODE_CACHE container"
        );

        let none = r.convert_const(&ConstValue::None).unwrap();
        let ConstValue::LLPtr(none_ptr) = &none.value else {
            panic!("None is a null LLPtr, got {:?}", none.value);
        };
        assert!(!none_ptr.nonzero());
        assert_eq!(none.concretetype.as_ref(), Some(r.lowleveltype()));

        let err = r.convert_const(&ConstValue::Int(1)).unwrap_err();
        assert!(err.to_string().contains("not a str"), "{err}");
    }

    /// Non-ASCII bytes raise `UnicodeDecodeError` under Python2's
    /// default codec — pyre rejects the `ByteStr` outright.
    #[test]
    fn unichar_convert_const_rejects_non_ascii_byte_str() {
        let r = unichar_repr();
        let err = r.convert_const(&ConstValue::byte_str([0xff])).unwrap_err();
        assert!(err.to_string().contains("not a unicode character"));
    }

    /// `len(value) != 1` filter still applies to byte input — RPython
    /// promotes first then length-checks; pyre short-circuits on
    /// length since ASCII bytes preserve length 1:1 in unicode.
    #[test]
    fn unichar_convert_const_rejects_multibyte_byte_str() {
        let r = unichar_repr();
        let err = r.convert_const(&ConstValue::byte_str(b"ab")).unwrap_err();
        assert!(err.to_string().contains("not a unicode character"));
    }

    /// `char_repr` / `unichar_repr` are module-global singletons.
    #[test]
    fn char_and_unichar_repr_singletons_dedupe() {
        let a = char_repr();
        let b = char_repr();
        assert!(Arc::ptr_eq(&a, &b));
        let u1 = unichar_repr();
        let u2 = unichar_repr();
        assert!(Arc::ptr_eq(&u1, &u2));
    }

    /// `lltypesystem/rstr.py` — `string_repr = StringRepr()`
    /// module-global. Lowleveltype is `Ptr(STR)`; `class_name` /
    /// `repr_class_id` mirror the `StringRepr` upstream class.
    #[test]
    fn string_repr_singleton_lowleveltype_is_strptr() {
        let r = string_repr();
        assert_eq!(r.lowleveltype(), &*STRPTR);
        assert_eq!(r.class_name(), "StringRepr");
        assert_eq!(
            r.repr_class_id(),
            super::super::pairtype::ReprClassId::StringRepr
        );
        let r2 = string_repr();
        assert!(Arc::ptr_eq(&r, &r2));
    }

    fn string_setattr_hop(
        attr: &str,
        value_unsigned: bool,
    ) -> (
        HighLevelOp,
        std::rc::Rc<std::cell::RefCell<LowLevelOpList>>,
        std::sync::Arc<StringRepr>,
    ) {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::model::{SomeInteger, SomeString};
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::{signed_repr, unsigned_repr};
        use crate::translator::rtyper::rmodel::impossible_repr;
        use std::cell::RefCell;
        use std::rc::Rc;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_str = string_repr();
        let r_int: std::sync::Arc<dyn Repr> = if value_unsigned {
            unsigned_repr()
        } else {
            signed_repr()
        };
        let v_s = Variable::new();
        v_s.set_concretetype(Some(STRPTR.clone()));
        let v_n = Variable::new();
        v_n.set_concretetype(Some(if value_unsigned {
            LowLevelType::Unsigned
        } else {
            LowLevelType::Signed
        }));
        let args = vec![
            Hlvalue::Variable(v_s),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::byte_str(attr),
                LowLevelType::Void,
            )),
            Hlvalue::Variable(v_n),
        ];
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "setattr".to_string(),
                args.clone(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(args);
        hop.args_s.borrow_mut().extend([
            SomeValue::String(SomeString::new(false, true)),
            {
                let mut s_attr = SomeString::new(false, false);
                s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(attr)));
                SomeValue::String(s_attr)
            },
            SomeValue::Integer(SomeInteger::new(value_unsigned, value_unsigned)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(r_str.clone() as std::sync::Arc<dyn Repr>),
            Some(impossible_repr() as std::sync::Arc<dyn Repr>),
            Some(r_int),
        ]);
        (hop, llops, r_str)
    }

    /// `mallocstr` `r.hash = 0` (`rstr.py`): `StringRepr.lowleveltype` is
    /// `Ptr(STR)`, so setattr of the GcStruct prefix is `setfield`.
    #[test]
    fn string_repr_rtype_setattr_hash_emits_setfield() {
        let (hop, llops, r) = string_setattr_hop("hash", false);
        assert!(r.rtype_setattr(&hop).unwrap().is_none());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "setfield");
        assert_eq!(ops.ops[0].args.len(), 3);
    }

    /// Varsize length word of `_arrayfld` (`len(s.chars)` / `ll_strlen`).
    /// rstr STR does not name it in `_flds`; the store is still `setfield`.
    #[test]
    fn string_repr_rtype_setattr_arrayfld_length_emits_setfield() {
        let (hop, llops, r) = string_setattr_hop("length", true);
        assert!(r.rtype_setattr(&hop).unwrap().is_none());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "setfield");
        assert_eq!(ops.ops[0].args.len(), 3);
    }

    /// `PtrRepr.rtype_setattr` (`rptr.py`): `getattr(TO, attr)` rejects
    /// a name that is neither a declared `_flds` field nor the mapped
    /// `length` word of `_arrayfld`.
    #[test]
    fn string_repr_rtype_setattr_unknown_attr_is_nofield() {
        let (hop, llops, r) = string_setattr_hop("not_a_field", true);
        let err = r
            .rtype_setattr(&hop)
            .expect_err("unknown STR field must not emit setfield");
        let msg = err.to_string();
        assert!(
            msg.contains("has no field") && msg.contains("not_a_field"),
            "got {msg}"
        );
        assert!(llops.borrow().ops.is_empty());
    }

    /// `lltypesystem/rstr.py` — `unicode_repr = UnicodeRepr()`
    /// module-global with `Ptr(UNICODE)` lowleveltype.
    #[test]
    fn unicode_repr_singleton_lowleveltype_is_unicodeptr() {
        let r = unicode_repr();
        assert_eq!(r.lowleveltype(), &*UNICODEPTR);
        assert_eq!(r.class_name(), "UnicodeRepr");
        assert_eq!(
            r.repr_class_id(),
            super::super::pairtype::ReprClassId::UnicodeRepr
        );
        let r2 = unicode_repr();
        assert!(Arc::ptr_eq(&r, &r2));
    }

    /// `lltypesystem/rstr.py` — `CharRepr.char_repr = char_repr`;
    /// `lltypesystem/rstr.py` — `StringRepr.char_repr = char_repr`
    /// — both class-level attributes alias to the same singleton.
    #[test]
    fn string_repr_and_char_repr_char_repr_method_returns_char_repr() {
        let s = string_repr();
        let c_via_string = s.char_repr();
        assert!(Arc::ptr_eq(&c_via_string, &char_repr()));

        let c = char_repr();
        let c_via_char = c.char_repr();
        assert!(Arc::ptr_eq(&c_via_char, &char_repr()));
    }

    /// `lltypesystem/rstr.py` — `UniCharRepr.char_repr = unichar_repr`;
    /// `lltypesystem/rstr.py` — `UnicodeRepr.char_repr = unichar_repr`.
    #[test]
    fn unicode_repr_and_unichar_repr_char_repr_method_returns_unichar_repr() {
        let u = unicode_repr();
        let c_via_unicode = u.char_repr();
        assert!(Arc::ptr_eq(&c_via_unicode, &unichar_repr()));

        let uc = unichar_repr();
        let c_via_unichar = uc.char_repr();
        assert!(Arc::ptr_eq(&c_via_unichar, &unichar_repr()));
    }

    /// `lltypesystem/rstr.py` — `StringRepr.repr = string_repr`;
    /// `class CharRepr(AbstractCharRepr, StringRepr)` (`:291-292`)
    /// inherits the attribute. Pyre exposes both via `.repr()`.
    #[test]
    fn char_repr_repr_method_returns_string_repr() {
        let c = char_repr();
        let s_via_char = c.repr();
        assert!(Arc::ptr_eq(&s_via_char, &string_repr()));
    }

    /// `lltypesystem/rstr.py` — `UniCharRepr.repr = unicode_repr`;
    /// `class UniCharRepr(AbstractUniCharRepr, UnicodeRepr)` (`:294-295`)
    /// inherits the attribute.
    #[test]
    fn unichar_repr_repr_method_returns_unicode_repr() {
        let uc = unichar_repr();
        let u_via_unichar = uc.repr();
        assert!(Arc::ptr_eq(&u_via_unichar, &unicode_repr()));
    }

    fn build_pair_compare_hop(
        rtyper: std::rc::Rc<RPythonTyper>,
        llops: std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
        opname: &str,
        lltype: LowLevelType,
        repr: Arc<dyn Repr>,
        s_each: crate::annotator::model::SomeValue,
    ) -> HighLevelOp {
        use crate::flowspace::model::Variable;
        let v_left = Variable::new();
        v_left.set_concretetype(Some(lltype.clone()));
        let v_right = Variable::new();
        v_right.set_concretetype(Some(lltype.clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Bool));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                opname.to_string(),
                vec![Hlvalue::Variable(v_left), Hlvalue::Variable(v_right)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops,
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([s_each.clone(), s_each]);
        hop.args_r
            .borrow_mut()
            .extend([Some(repr.clone()), Some(repr)]);
        hop
    }

    /// rstr.py + 750-753 — `pairtype(AbstractCharRepr,
    /// AbstractCharRepr).rtype_<func>` emits `char_<func>` for each
    /// of the six compare operations.
    #[test]
    fn pair_char_char_rtype_compare_emits_char_func_op() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for func in ["eq", "ne", "lt", "le", "gt", "ge"] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let hop = build_pair_compare_hop(
                rtyper.clone(),
                llops.clone(),
                func,
                LowLevelType::Char,
                char_repr() as Arc<dyn Repr>,
                crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(
                    false,
                )),
            );
            let result = pair_char_char_rtype_compare(&hop, func)
                .unwrap_or_else(|err| panic!("char {func}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "char {func}: one llop");
            assert_eq!(ops.ops[0].opname, format!("char_{func}"));
        }
    }

    /// rstr.py + 789-792 — `pairtype(AbstractUniCharRepr,
    /// AbstractUniCharRepr).rtype_eq` / `rtype_ne` emit `unichar_eq`
    /// / `unichar_ne` directly.
    #[test]
    fn pair_unichar_unichar_rtype_eqne_emits_unichar_func_op() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for func in ["eq", "ne"] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let hop = build_pair_compare_hop(
                rtyper.clone(),
                llops.clone(),
                func,
                LowLevelType::UniChar,
                unichar_repr() as Arc<dyn Repr>,
                crate::annotator::model::SomeValue::UnicodeCodePoint(
                    crate::annotator::model::SomeUnicodeCodePoint::new(false),
                ),
            );
            let result = pair_unichar_unichar_rtype_compare_eqne(&hop, func)
                .unwrap_or_else(|err| panic!("unichar {func}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "unichar {func}: one llop");
            assert_eq!(ops.ops[0].opname, format!("unichar_{func}"));
        }
    }

    /// rstr.py + 794-800 — `pairtype(AbstractUniCharRepr,
    /// AbstractUniCharRepr).rtype_lt|le|gt|ge` cast both args via
    /// `cast_unichar_to_int` then dispatch to `int_<func>`.
    #[test]
    fn pair_unichar_unichar_rtype_ord_casts_then_int_func_op() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for func in ["lt", "le", "gt", "ge"] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let hop = build_pair_compare_hop(
                rtyper.clone(),
                llops.clone(),
                func,
                LowLevelType::UniChar,
                unichar_repr() as Arc<dyn Repr>,
                crate::annotator::model::SomeValue::UnicodeCodePoint(
                    crate::annotator::model::SomeUnicodeCodePoint::new(false),
                ),
            );
            let result = pair_unichar_unichar_rtype_compare_ord(&hop, func)
                .unwrap_or_else(|err| panic!("unichar ord {func}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 3, "unichar ord {func}: three llops");
            assert_eq!(ops.ops[0].opname, "cast_unichar_to_int");
            assert_eq!(ops.ops[1].opname, "cast_unichar_to_int");
            assert_eq!(ops.ops[2].opname, format!("int_{func}"));
        }
    }

    /// rstr.py — `pairtype(AbstractStringRepr,
    /// AbstractStringRepr).rtype_eq` lowers to a single `direct_call`
    /// against the `ll_streq` helper graph (Bool result).
    #[test]
    fn pair_string_string_rtype_eq_emits_direct_call_to_ll_streq() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "eq",
            STRPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        let result = pair_string_string_rtype_compare(&hop, "eq")
            .unwrap_or_else(|err| panic!("pair eq: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "string eq: one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_streq"), "expected 'll_streq' in {dbg}");
    }

    /// rstr.py — `pairtype(AbstractStringRepr,
    /// AbstractStringRepr).rtype_contains`: `ll_strlen` then
    /// `ll_find(s1, s2, 0, end)` then `int_ne(vres, -1)`.
    #[test]
    fn pair_string_string_rtype_contains_emits_ll_find_and_int_ne() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "contains",
            STRPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        let result = pair_string_string_rtype_contains(&hop)
            .unwrap_or_else(|err| panic!("pair contains: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_contains calls exception_cannot_occur"
        );
        assert_eq!(
            ops.ops.len(),
            3,
            "strlen + find + int_ne: {:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c_strlen) = &ops.ops[0].args[0] else {
            panic!("expected Constant strlen funcptr");
        };
        let dbg_strlen = format!("{:?}", c_strlen.value);
        assert!(
            dbg_strlen.contains("ll_strlen"),
            "expected 'll_strlen' in {dbg_strlen}"
        );
        assert_eq!(ops.ops[1].opname, "direct_call");
        let Hlvalue::Constant(c_find) = &ops.ops[1].args[0] else {
            panic!("expected Constant find funcptr");
        };
        let dbg_find = format!("{:?}", c_find.value);
        assert!(
            dbg_find.contains("ll_find"),
            "expected 'll_find' in {dbg_find}"
        );
        assert_eq!(ops.ops[2].opname, "int_ne");
    }

    /// rstr.py — `pairtype(AbstractStringRepr,
    /// AbstractStringRepr).rtype_ne` emits `direct_call(ll_streq)`
    /// then wraps with `bool_not`.
    #[test]
    fn pair_string_string_rtype_ne_emits_ll_streq_then_bool_not() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "ne",
            STRPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        let result = pair_string_string_rtype_compare(&hop, "ne")
            .unwrap_or_else(|err| panic!("pair ne: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 2, "string ne: direct_call + bool_not");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_streq"), "expected 'll_streq' in {dbg}");
        assert_eq!(ops.ops[1].opname, "bool_not");
    }

    /// rstr.py — `pairtype(AbstractStringRepr,
    /// AbstractStringRepr).rtype_<lt|le|gt|ge>` emits
    /// `direct_call(ll_strcmp)` then `int_<func>(diff, Signed(0))`.
    /// Walk all four ord ops in one loop.
    #[test]
    fn pair_string_string_rtype_ord_emits_ll_strcmp_then_int_func_against_zero() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for func in ["lt", "le", "gt", "ge"] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let hop = build_pair_compare_hop(
                rtyper.clone(),
                llops.clone(),
                func,
                STRPTR.clone(),
                string_repr() as Arc<dyn Repr>,
                crate::annotator::model::SomeValue::String(
                    crate::annotator::model::SomeString::new(false, false),
                ),
            );
            let result = pair_string_string_rtype_compare(&hop, func)
                .unwrap_or_else(|err| panic!("string ord {func}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 2, "string {func}: direct_call + int_{func}");
            assert_eq!(ops.ops[0].opname, "direct_call");
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(dbg.contains("ll_strcmp"), "expected 'll_strcmp' in {dbg}");
            assert_eq!(ops.ops[1].opname, format!("int_{func}"));
            // int_<func> 's second arg is Signed(0).
            let Hlvalue::Constant(c0) = &ops.ops[1].args[1] else {
                panic!("expected Constant zero arg");
            };
            assert!(matches!(
                c0.value,
                crate::flowspace::model::ConstValue::Int(0)
            ));
        }
    }

    /// rstr.py:651-692 inherited via
    /// `AbstractUnicodeRepr(AbstractStringRepr)` —
    /// `pairtype(AbstractUnicodeRepr, AbstractUnicodeRepr).rtype_eq`
    /// routes through `ll_unicode_eq`. Distinct from `ll_streq` so the
    /// helper-cache key separates the two pairs.
    #[test]
    fn pair_unicode_unicode_rtype_eq_emits_direct_call_to_ll_unicode_eq() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "eq",
            UNICODEPTR.clone(),
            unicode_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
        );
        let result = pair_unicode_unicode_rtype_compare(&hop, "eq")
            .unwrap_or_else(|err| panic!("pair unicode eq: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_eq"),
            "expected 'll_unicode_eq' in {dbg}"
        );
    }

    /// Mirror of `pair_string_string_rtype_ord_*` for UnicodeRepr —
    /// emits `direct_call(ll_unicode_cmp)` then `int_<func>(diff, 0)`.
    #[test]
    fn pair_unicode_unicode_rtype_ord_emits_ll_unicode_cmp_then_int_func_against_zero() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for func in ["lt", "le", "gt", "ge"] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let hop = build_pair_compare_hop(
                rtyper.clone(),
                llops.clone(),
                func,
                UNICODEPTR.clone(),
                unicode_repr() as Arc<dyn Repr>,
                crate::annotator::model::SomeValue::UnicodeString(
                    crate::annotator::model::SomeUnicodeString::new(false, false),
                ),
            );
            let result = pair_unicode_unicode_rtype_compare(&hop, func)
                .unwrap_or_else(|err| panic!("unicode ord {func}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 2);
            assert_eq!(ops.ops[0].opname, "direct_call");
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains("ll_unicode_cmp"),
                "expected 'll_unicode_cmp' in {dbg}"
            );
            assert_eq!(ops.ops[1].opname, format!("int_{func}"));
        }
    }

    /// rstr.py — `AbstractStringRepr.rtype_method_startswith`
    /// (String/String branch) lowers to a single `direct_call` against
    /// the `ll_startswith` helper graph (Bool result).
    #[test]
    fn string_repr_rtype_method_startswith_emits_direct_call_to_ll_startswith() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "startswith",
            STRPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        let result = string_repr()
            .rtype_method("startswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method startswith: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        // rstr.py — `hop.exception_cannot_occur()` precedes the
        // gendirectcall.
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_startswith must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_startswith"),
            "expected 'll_startswith' in {dbg}"
        );
    }

    /// `class CharRepr(AbstractCharRepr, StringRepr)` inherits
    /// `AbstractStringRepr.rtype_method_startswith`. The receiver is
    /// converted through `hop.args_r[0].repr` (`string_repr`) via
    /// `ll_chr2str`, then `ll_startswith`.
    #[test]
    fn char_repr_rtype_method_startswith_converts_via_chr2str_then_ll_startswith() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_ch = Variable::new();
        v_ch.set_concretetype(Some(LowLevelType::Char));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Bool));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "startswith".to_string(),
                vec![Hlvalue::Variable(v_ch), Hlvalue::Variable(v_str)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(char_repr() as Arc<dyn Repr>),
            Some(string_repr() as Arc<dyn Repr>),
        ]);

        let result = char_repr()
            .rtype_method("startswith", &hop)
            .unwrap_or_else(|err| panic!("CharRepr.rtype_method startswith: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_startswith must call hop.exception_cannot_occur()"
        );
        let dbg: Vec<String> = ops
            .ops
            .iter()
            .map(|op| format!("{} {:?}", op.opname, op.args))
            .collect();
        assert!(
            dbg.iter().any(|s| s.contains("ll_chr2str")),
            "Char receiver must convert via ll_chr2str: {dbg:?}"
        );
        assert!(
            dbg.iter().any(|s| s.contains("ll_startswith")),
            "expected ll_startswith after chr2str: {dbg:?}"
        );
    }

    fn const_some_string(text: &str) -> crate::annotator::model::SomeValue {
        use crate::annotator::model::SomeString;
        let mut value = SomeString::new(false, false);
        value.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(text)));
        SomeValue::String(value)
    }

    fn list_of(
        rtyper: &std::rc::Rc<RPythonTyper>,
        item: Arc<dyn Repr>,
        fixed: bool,
    ) -> Arc<dyn Repr> {
        use crate::translator::rtyper::rlist::{FixedSizeListRepr, ListRepr};
        if fixed {
            Arc::new(FixedSizeListRepr::new(rtyper, item).expect("FixedSizeListRepr"))
        } else {
            Arc::new(ListRepr::new(rtyper, item).expect("ListRepr"))
        }
    }

    fn run_method_join(
        rtyper: &std::rc::Rc<RPythonTyper>,
        sep_text: &str,
        sep_constant: bool,
        list_repr: Arc<dyn Repr>,
        s_result: Option<SomeValue>,
    ) -> (
        Result<Option<Hlvalue>, TyperError>,
        std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
    ) {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_repr.lowleveltype().clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(STRPTR.clone()));
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_lst)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        let sep = if sep_constant {
            const_some_string(sep_text)
        } else {
            SomeValue::String(SomeString::new(false, false))
        };
        hop.args_s
            .borrow_mut()
            .extend([sep, SomeValue::String(SomeString::new(false, false))]);
        hop.args_r
            .borrow_mut()
            .extend([Some(string_repr() as Arc<dyn Repr>), Some(list_repr)]);
        if let Some(s_result) = s_result {
            *hop.s_result.borrow_mut() = Some(s_result);
        }
        let result = string_repr().rtype_method("join", &hop);
        (result, llops)
    }

    fn direct_call_name(op: &SpaceOperation) -> String {
        let Hlvalue::Constant(func) = &op.args[0] else {
            panic!("direct_call function is a Constant");
        };
        format!("{:?}", func.value)
    }

    /// `AbstractStringRepr.rtype_method_join` (`rstr.py`): a list of str
    /// calls `ll_fixed_length`/`ll_fixed_items` or `ll_length`/`ll_items`,
    /// then `ll_join`. An empty constant separator calls `ll_join_strs`.
    #[test]
    fn string_repr_rtype_method_join_list_of_str_calls_ll_join() {
        use crate::translator::rtyper::rlist::list_of_str_lltype;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let item: Arc<dyn Repr> = string_repr();
        let cases = [
            (
                true,
                ", ",
                false,
                "ll_fixed_length",
                "ll_fixed_items",
                false,
            ),
            (false, ", ", false, "ll_length", "ll_items", false),
            (true, "", true, "ll_fixed_length", "ll_fixed_items", true),
        ];
        for (fixed, sep, sep_constant, length_name, items_name, empty_sep) in cases {
            let list = list_of(&rtyper, item.clone(), fixed);
            let (result, llops) = run_method_join(&rtyper, sep, sep_constant, list, None);
            result.unwrap_or_else(|err| panic!("join {sep:?} fixed={fixed}: {err}"));
            let ops = llops.borrow();
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "rtype_method_join calls exception_cannot_occur"
            );
            assert_eq!(
                ops.ops.len(),
                3,
                "length, items, join; {sep:?} fixed={fixed}"
            );
            let names: Vec<String> = ops.ops.iter().map(direct_call_name).collect();
            assert!(
                names[0].contains(length_name),
                "expected {length_name} in {}",
                names[0]
            );
            if length_name == "ll_length" {
                assert!(
                    !names[0].contains("ll_fixed_length"),
                    "resized list uses ll_length, got {}",
                    names[0]
                );
            }
            assert!(
                names[1].contains(items_name),
                "expected {items_name} in {}",
                names[1]
            );
            if items_name == "ll_items" {
                assert!(
                    !names[1].contains("ll_fixed_items"),
                    "resized list uses ll_items, got {}",
                    names[1]
                );
            }
            let Hlvalue::Variable(items_var) = &ops.ops[1].result else {
                panic!("ll_items result is a Variable");
            };
            assert_eq!(
                items_var.concretetype().as_ref(),
                Some(&list_of_str_lltype())
            );
            if empty_sep {
                assert!(
                    names[2].contains("ll_join_strs_look_inside_iff"),
                    "expected ll_join_strs_look_inside_iff in {}",
                    names[2]
                );
                assert_eq!(ops.ops[2].args.len(), 3);
            } else {
                assert!(
                    names[2].contains("ll_join") && !names[2].contains("ll_join_strs"),
                    "expected ll_join in {}",
                    names[2]
                );
                assert_eq!(ops.ops[2].args.len(), 4);
            }
        }
    }

    /// Constant `s_result` returns before the list check. A non-list
    /// and a non-string list each name the branch `rtype_method_join`
    /// refuses. Char and unichar lists call `ll_join_chars`.
    #[test]
    fn string_repr_rtype_method_join_constant_result_and_rejected_item_kinds() {
        use crate::translator::rtyper::lltypesystem::rstr::prebuilt_str_bytes_and_hash;
        use crate::translator::rtyper::rint::signed_repr;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let strings: Arc<dyn Repr> = string_repr();
        let fixed_str = list_of(&rtyper, strings, true);

        let (result, llops) = run_method_join(
            &rtyper,
            ", ",
            false,
            fixed_str.clone(),
            Some(const_some_string("joined")),
        );
        let value = result
            .expect("constant s_result")
            .expect("constant s_result value");
        let Hlvalue::Constant(constant) = value else {
            panic!("constant s_result is an LLPtr constant, got {value:?}");
        };
        let ConstValue::LLPtr(ptr) = &constant.value else {
            panic!("expected LLPtr, got {:?}", constant.value);
        };
        let (bytes, _) = prebuilt_str_bytes_and_hash(ptr).expect("joined ptr");
        assert_eq!(bytes, b"joined");
        let ops = llops.borrow();
        assert!(ops.ops.is_empty(), "constant s_result emits no direct_call");
        assert!(ops._called_exception_is_here_or_cannot_occur);
        drop(ops);

        let (err, llops) =
            run_method_join(&rtyper, ", ", false, signed_repr() as Arc<dyn Repr>, None);
        let err = err.expect_err("non-list");
        assert!(err.to_string().contains("string.join of non-list"), "{err}");
        let ops = llops.borrow();
        assert!(ops.ops.is_empty());
        assert!(ops._called_exception_is_here_or_cannot_occur);
        drop(ops);

        let signed_list = list_of(&rtyper, signed_repr() as Arc<dyn Repr>, true);
        let (err, llops) = run_method_join(&rtyper, "", true, signed_list.clone(), None);
        let text = err.expect_err("empty non-string").to_string();
        assert!(text.contains("''.join() of non-string list"), "{text}");
        assert_eq!(llops.borrow().ops.len(), 2, "{text}");

        let (err, llops) = run_method_join(&rtyper, ", ", false, signed_list, None);
        let text = err.expect_err("sep non-string").to_string();
        assert!(text.contains("sep.join() of non-string list"), "{text}");
        assert_eq!(llops.borrow().ops.len(), 2, "{text}");
    }

    fn const_some_unicode(text: &str) -> crate::annotator::model::SomeValue {
        use crate::annotator::model::SomeUnicodeString;
        let mut value = SomeUnicodeString::new(false, false);
        value.inner.base.const_box = Some(Constant::new(ConstValue::uni_str(text)));
        SomeValue::UnicodeString(value)
    }

    fn run_receiver_join(
        rtyper: &std::rc::Rc<RPythonTyper>,
        receiver: Arc<dyn Repr>,
        result_ll: LowLevelType,
        sep: crate::annotator::model::SomeValue,
        list_repr: Arc<dyn Repr>,
    ) -> (
        Result<Option<Hlvalue>, TyperError>,
        std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
    ) {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let v_str = Variable::new();
        v_str.set_concretetype(Some(receiver.lowleveltype().clone()));
        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_repr.lowleveltype().clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(result_ll));
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_lst)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .extend([sep, SomeValue::String(SomeString::new(false, false))]);
        hop.args_r
            .borrow_mut()
            .extend([Some(receiver.clone()), Some(list_repr)]);
        let result = receiver.rtype_method("join", &hop);
        (result, llops)
    }

    fn bool_exit(
        block: &crate::flowspace::model::BlockRef,
        is_true: bool,
    ) -> crate::flowspace::model::BlockRef {
        let borrowed = block.borrow();
        for exit in &borrowed.exits {
            let exit = exit.borrow();
            if matches!(
                &exit.exitcase,
                Some(Hlvalue::Constant(c)) if c.value == ConstValue::Bool(is_true)
            ) {
                return exit.target.clone().expect("bool exit target");
            }
        }
        panic!("missing bool exit {is_true}");
    }

    fn callee_name(op: &SpaceOperation) -> String {
        use crate::translator::rtyper::lltypesystem::rstr::funcobj_from_funcptr_constant;
        funcobj_from_funcptr_constant(&op.args[0])
            .expect("direct_call funcptr")
            ._name
    }

    /// `''.join(list_of_char)` (`AbstractStringRepr.rtype_method_join`)
    /// direct-calls the `look_inside_iff` wrapper
    /// `ll_join_chars_look_inside_iff` with `(length, items)` and result
    /// `Ptr(STR)`. The body keeps `__name__` `ll_join_chars`
    /// (`LLHelpers.ll_join_chars`): `mallocstr`, then
    /// `result.chars[i] = cast_primitive(Char, chars[i])`.
    fn assert_ll_join_chars_call(
        op: &SpaceOperation,
        length: &Hlvalue,
        items: &Hlvalue,
        result_ll: &LowLevelType,
        item_ll: &LowLevelType,
        casts: &[&str],
    ) {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        use crate::translator::rtyper::lltypesystem::rstr::{
            chars_array_ptr_lltype_from_strptr, direct_call_funcobjs,
            funcobj_from_funcptr_constant, struct_lltype_from_strptr,
        };
        assert_eq!(op.opname, "direct_call");
        assert_eq!(op.args.len(), 3, "func, length, items");
        assert_eq!(&op.args[1], length);
        assert_eq!(&op.args[2], items);
        let Hlvalue::Variable(result) = &op.result else {
            panic!("ll_join_chars result is a Variable");
        };
        assert_eq!(result.concretetype().as_ref(), Some(result_ll));
        let Hlvalue::Variable(length_var) = length else {
            panic!("length is a Variable");
        };
        assert_eq!(
            length_var.concretetype().as_ref(),
            Some(&LowLevelType::Signed)
        );
        let func = funcobj_from_funcptr_constant(&op.args[0]).expect("ll_join_chars funcptr");
        assert_eq!(func._name, "ll_join_chars_look_inside_iff");
        let Hlvalue::Variable(items_var) = items else {
            panic!("items is a Variable");
        };
        let items_ll = items_var.concretetype().expect("items concretetype");
        assert_eq!(func.TYPE.args, vec![LowLevelType::Signed, items_ll]);
        assert_eq!(&func.TYPE.result, result_ll);

        let wrapper_ref = func.graph_ref().expect("ll_join_chars graph");
        let wrapper = wrapper_ref.borrow();
        let wrapper_func = wrapper.func.as_ref().expect("wrapper func");
        assert_eq!(wrapper_func.annspecialcase, None);
        assert!(!wrapper_func._jit_unroll_safe_);
        let start = wrapper.startblock.borrow();
        assert!(
            matches!(
                &start.exitswitch,
                Some(Hlvalue::Constant(c)) if c.value == ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID)
            ),
            "we_are_jitted SpecTag exitswitch"
        );
        assert!(matches!(
            start.exits[0].borrow().exitcase,
            Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(true)
        ));
        assert!(matches!(
            start.exits[1].borrow().exitcase,
            Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(false)
        ));
        let jitted = start.exits[0].borrow().target.clone().expect("jitted");
        let not_jitted = start.exits[1].borrow().target.clone().expect("not jitted");
        drop(start);
        assert_eq!(
            callee_name(&jitted.borrow().operations[0]),
            "_ll_alloc_and_set_isconstant"
        );
        assert_eq!(
            callee_name(&not_jitted.borrow().operations[0]),
            "ll_join_chars"
        );
        let isvirtual = bool_exit(&jitted, true);
        let const_false = bool_exit(&jitted, false);
        assert_eq!(
            callee_name(&isvirtual.borrow().operations[0]),
            "ll_join_chars_isvirtual"
        );
        assert_eq!(
            callee_name(&const_false.borrow().operations[0]),
            "ll_join_chars_trampoline"
        );
        assert_eq!(
            callee_name(&bool_exit(&isvirtual, true).borrow().operations[0]),
            "ll_join_chars"
        );
        assert_eq!(
            callee_name(&bool_exit(&isvirtual, false).borrow().operations[0]),
            "ll_join_chars_trampoline"
        );
        let wrapper_ops: Vec<String> = wrapper
            .iterblocks()
            .iter()
            .flat_map(|block| {
                block
                    .borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(
            !wrapper_ops.iter().any(|name| name == "int_le"),
            "ll_join_chars predicate has no length cutoff: {wrapper_ops:?}"
        );
        let callee_names: Vec<String> = direct_call_funcobjs(&wrapper)
            .iter()
            .map(|func| func._name.clone())
            .collect();
        for name in [
            "ll_join_chars",
            "ll_join_chars_trampoline",
            "_ll_alloc_and_set_isconstant",
            "ll_join_chars_isvirtual",
        ] {
            assert!(
                callee_names.iter().any(|got| got == name),
                "wrapper calls {name}, got {callee_names:?}"
            );
        }
        let orig = direct_call_funcobjs(&wrapper)
            .into_iter()
            .find(|func| func._name == "ll_join_chars")
            .expect("orig");
        let trampoline = direct_call_funcobjs(&wrapper)
            .into_iter()
            .find(|func| func._name == "ll_join_chars_trampoline")
            .expect("trampoline");
        drop(wrapper);

        let orig_ref = orig.graph_ref().expect("orig graph");
        let orig_graph = orig_ref.borrow();
        crate::flowspace::model::checkgraph(&orig_graph);
        let orig_func = orig_graph.func.as_ref().expect("orig func");
        assert!(orig_func._jit_unroll_safe_);
        assert_eq!(
            orig_func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let chars_ptr = chars_array_ptr_lltype_from_strptr(result_ll).expect("chars ptr");
        let LowLevelType::Ptr(chars_ptr) = chars_ptr else {
            panic!("chars ptr");
        };
        let PtrTarget::Array(chars_array) = &chars_ptr.TO else {
            panic!("chars array");
        };
        let target = chars_array.OF.clone();
        let expected_struct = struct_lltype_from_strptr(result_ll).expect("struct");
        let mut saw_malloc = false;
        let mut saw_hash = false;
        let mut saw_chars = false;
        let mut saw_int_lt = false;
        let mut saw_int_add = false;
        let mut get_result = None;
        let mut set_value = None;
        let mut cast_ops = Vec::new();
        for block in orig_graph.iterblocks() {
            for op in &block.borrow().operations {
                match op.opname.as_str() {
                    "malloc_varsize" => {
                        let Hlvalue::Constant(c) = &op.args[0] else {
                            panic!("malloc_varsize type argument");
                        };
                        let ConstValue::LowLevelType(ty) = &c.value else {
                            panic!("malloc_varsize type is LowLevelType, got {:?}", c.value);
                        };
                        assert_eq!(ty.as_ref(), &expected_struct);
                        saw_malloc = true;
                    }
                    "setfield" => {
                        let Hlvalue::Constant(field) = &op.args[1] else {
                            panic!("setfield name");
                        };
                        assert_eq!(field.value, ConstValue::byte_str("hash"));
                        saw_hash = true;
                    }
                    "getsubstruct" => {
                        let Hlvalue::Constant(field) = &op.args[1] else {
                            panic!("getsubstruct name");
                        };
                        assert_eq!(field.value, ConstValue::byte_str("chars"));
                        saw_chars = true;
                    }
                    "getarrayitem" => {
                        get_result = Some(op.result.clone());
                        let Hlvalue::Variable(raw) = &op.result else {
                            panic!("getarrayitem result");
                        };
                        assert_eq!(raw.concretetype().as_ref(), Some(item_ll));
                    }
                    "setarrayitem" => {
                        set_value = Some(op.args[2].clone());
                        let Hlvalue::Variable(stored) = &op.args[2] else {
                            panic!("setarrayitem value");
                        };
                        assert_eq!(stored.concretetype().as_ref(), Some(&target));
                    }
                    "int_lt" => saw_int_lt = true,
                    "int_add" => saw_int_add = true,
                    other if other.starts_with("cast_") => cast_ops.push(other.to_string()),
                    _ => {}
                }
            }
        }
        assert!(saw_malloc, "ll_join_chars mallocs the result string");
        assert!(saw_hash && saw_chars, "mallocstr sets hash and reads chars");
        assert!(saw_int_lt && saw_int_add, "while i < length");
        let get_result = get_result.expect("getarrayitem");
        let set_value = set_value.expect("setarrayitem");
        assert_eq!(cast_ops, casts);
        if casts.is_empty() {
            assert_eq!(set_value, get_result, "identity gen_cast stores chars[i]");
        }
        drop(orig_graph);

        let tramp_ref = trampoline.graph_ref().expect("trampoline graph");
        let tramp_graph = tramp_ref.borrow();
        let tramp_func = tramp_graph.func.as_ref().expect("trampoline func");
        assert_eq!(tramp_func._jit_look_inside_, Some(false));
        assert_eq!(
            tramp_func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let tramp_calls: Vec<String> = direct_call_funcobjs(&tramp_graph)
            .iter()
            .map(|func| func._name.clone())
            .collect();
        assert_eq!(tramp_calls, vec!["ll_join_chars".to_string()]);
    }

    /// `''.join` of a char or unichar list (`rtype_method_join`).
    #[test]
    fn string_repr_rtype_method_join_char_list_calls_ll_join_chars() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let cases = [
            (
                true,
                char_repr() as Arc<dyn Repr>,
                LowLevelType::Char,
                &[][..],
            ),
            (
                false,
                char_repr() as Arc<dyn Repr>,
                LowLevelType::Char,
                &[][..],
            ),
            (
                true,
                unichar_repr() as Arc<dyn Repr>,
                LowLevelType::UniChar,
                &["cast_unichar_to_int", "cast_int_to_char"][..],
            ),
        ];
        for (fixed, item, item_ll, casts) in cases {
            let list = list_of(&rtyper, item, fixed);
            let (result, llops) = run_method_join(&rtyper, "", true, list, None);
            result.unwrap_or_else(|err| panic!("char join fixed={fixed}: {err}"));
            let ops = llops.borrow();
            assert!(ops._called_exception_is_here_or_cannot_occur);
            assert_eq!(ops.ops.len(), 3, "length, items, ll_join_chars");
            let length_name = if fixed {
                "ll_fixed_length"
            } else {
                "ll_length"
            };
            let items_name = if fixed { "ll_fixed_items" } else { "ll_items" };
            assert!(direct_call_name(&ops.ops[0]).contains(length_name));
            assert!(direct_call_name(&ops.ops[1]).contains(items_name));
            assert_ll_join_chars_call(
                &ops.ops[2],
                &ops.ops[0].result,
                &ops.ops[1].result,
                &STRPTR,
                &item_ll,
                casts,
            );
        }

        let chars = list_of(&rtyper, char_repr() as Arc<dyn Repr>, true);
        let (err, llops) = run_method_join(&rtyper, ",", false, chars, None);
        let text = err.expect_err("sep.join of chars").to_string();
        assert!(text.contains("sep.join() of non-string list"), "{text}");
        assert_eq!(llops.borrow().ops.len(), 2, "{text}");
    }

    /// `u''.join` of a char or unichar list. `RES` is `Ptr(UNICODE)`
    /// (`mallocunicode`, target `UniChar`).
    #[test]
    fn unicode_repr_rtype_method_join_char_list_calls_ll_join_chars() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let receiver: Arc<dyn Repr> = unicode_repr();
        let cases = [
            (
                unichar_repr() as Arc<dyn Repr>,
                LowLevelType::UniChar,
                &[][..],
            ),
            (
                char_repr() as Arc<dyn Repr>,
                LowLevelType::Char,
                &["cast_char_to_int", "cast_int_to_unichar"][..],
            ),
        ];
        for (item, item_ll, casts) in cases {
            let list = list_of(&rtyper, item, true);
            let (result, llops) = run_receiver_join(
                &rtyper,
                receiver.clone(),
                UNICODEPTR.clone(),
                const_some_unicode(""),
                list,
            );
            result.unwrap_or_else(|err| panic!("unicode char join: {err}"));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 3);
            assert_ll_join_chars_call(
                &ops.ops[2],
                &ops.ops[0].result,
                &ops.ops[1].result,
                &UNICODEPTR,
                &item_ll,
                casts,
            );
        }
    }

    /// Walk a `''.join` / `sep.join` `direct_call` into the helper that
    /// mallocs the result (`LLHelpers.ll_join_strs` body, or
    /// `LLHelpers.ll_join` itself). `call_name` is the object
    /// `rtype_method_join` calls; `body_name` is the graph whose
    /// `malloc_varsize` must be `malloc_struct` and whose copies are
    /// `copy_op` (`copy_string_contents` / `copy_unicode_contents`).
    fn assert_string_list_join(
        op: &SpaceOperation,
        call_name: &str,
        body_name: &str,
        result_ll: &LowLevelType,
        malloc_struct: &str,
        copy_op: &str,
        copy_count: usize,
        check_empty: bool,
    ) {
        use crate::translator::rtyper::lltypesystem::rstr::{
            direct_call_funcobjs, funcobj_from_funcptr_constant, prebuilt_str_bytes_and_hash,
            prebuilt_unicode_bytes_and_hash, struct_lltype_from_strptr,
        };
        assert_eq!(op.opname, "direct_call");
        let func = funcobj_from_funcptr_constant(&op.args[0]).expect("join funcptr");
        assert_eq!(func._name, call_name);
        assert_eq!(&func.TYPE.result, result_ll);
        let expected_argc = if call_name == "ll_join" { 4 } else { 3 };
        assert_eq!(op.args.len(), expected_argc, "{call_name} argc");
        let Hlvalue::Variable(result) = &op.result else {
            panic!("{call_name} result is a Variable");
        };
        assert_eq!(result.concretetype().as_ref(), Some(result_ll));

        let body = if call_name == body_name {
            func
        } else {
            let wrapper_ref = func.graph_ref().expect("wrapper graph");
            let wrapper = wrapper_ref.borrow();
            let callees = direct_call_funcobjs(&wrapper);
            let names: Vec<String> = callees.iter().map(|callee| callee._name.clone()).collect();
            for name in [
                "ll_join_strs",
                "ll_join_strs_trampoline",
                "_ll_alloc_and_set_isconstant",
                "ll_join_strs_isvirtual",
            ] {
                assert!(
                    names.iter().any(|got| got == name),
                    "wrapper calls {name}, got {names:?}"
                );
            }
            callees
                .into_iter()
                .find(|callee| callee._name == body_name)
                .unwrap_or_else(|| panic!("wrapper calls {body_name}, got {names:?}"))
        };
        assert_eq!(body._name, body_name);
        assert_eq!(&body.TYPE.result, result_ll);
        let expected_struct = struct_lltype_from_strptr(result_ll).expect("result struct");
        let body_ref = body.graph_ref().expect("body graph");
        let body_graph = body_ref.borrow();
        let mut malloc_ty = None;
        let mut copies = 0usize;
        let mut saw_inline_copy = false;
        for block in body_graph.iterblocks() {
            for body_op in &block.borrow().operations {
                match body_op.opname.as_str() {
                    "malloc_varsize" => {
                        let Hlvalue::Constant(c) = &body_op.args[0] else {
                            panic!("malloc_varsize type argument");
                        };
                        let ConstValue::LowLevelType(ty) = &c.value else {
                            panic!("malloc_varsize type is LowLevelType, got {:?}", c.value);
                        };
                        malloc_ty = Some(ty.clone());
                    }
                    "direct_call" => {
                        if let Some(func) = funcobj_from_funcptr_constant(&body_op.args[0]) {
                            if func._name == copy_op {
                                copies += 1;
                            }
                        }
                    }
                    "copystrcontent" | "copyunicodecontent" => saw_inline_copy = true,
                    _ => {}
                }
            }
        }
        let malloc_ty = malloc_ty.expect("body malloc_varsize");
        assert_eq!(malloc_ty.as_ref(), &expected_struct);
        let LowLevelType::Struct(st) = malloc_ty.as_ref() else {
            panic!("malloc_varsize type is a Struct, got {malloc_ty:?}");
        };
        assert_eq!(st._name, malloc_struct);
        assert_eq!(copies, copy_count, "{body_name} {copy_op}");
        assert!(
            !saw_inline_copy,
            "{body_name} must not contain copystrcontent or copyunicodecontent"
        );

        if check_empty {
            let start = body_graph.startblock.borrow();
            let true_link = start.exits[0].borrow();
            let Some(Hlvalue::Constant(empty)) = true_link.args[0].as_ref() else {
                panic!(
                    "zero-length join returns s.empty(), got {:?}",
                    true_link.args
                );
            };
            let ConstValue::LLPtr(ptr) = &empty.value else {
                panic!("s.empty() is an LLPtr, got {:?}", empty.value);
            };
            if malloc_struct == "rpy_unicode" {
                let (bytes, _) = prebuilt_unicode_bytes_and_hash(ptr).expect("emptyunicodefun");
                assert_eq!(bytes, b"");
                assert!(prebuilt_str_bytes_and_hash(ptr).is_none());
            } else {
                let (bytes, _) = prebuilt_str_bytes_and_hash(ptr).expect("emptystrfun");
                assert_eq!(bytes, b"");
            }
        }
    }

    /// `u''.join(list_of_unicode)` direct-calls
    /// `ll_join_strs_look_inside_iff` (`LLHelpers.ll_join_strs` through
    /// `look_inside_iff`) and the body mallocs `UNICODE`.
    /// `u','.join(list_of_unicode)` direct-calls `LLHelpers.ll_join`
    /// with result `Ptr(UNICODE)`. A list of str on the same rtyper
    /// still mallocs `STR`: both item arrays are `GcArray(GCREF)`, and
    /// the helper cache splits on the result (`specialize:call_location`
    /// plus Void `TYP` / `typeOf(s)`).
    #[test]
    fn unicode_repr_rtype_method_join_string_list_calls_ll_join() {
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rlist::list_of_str_lltype;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let receiver: Arc<dyn Repr> = unicode_repr();
        let list = list_of(&rtyper, unicode_repr() as Arc<dyn Repr>, true);

        let (result, llops) = run_receiver_join(
            &rtyper,
            receiver.clone(),
            UNICODEPTR.clone(),
            const_some_unicode(""),
            list.clone(),
        );
        result.unwrap_or_else(|err| panic!("unicode ''.join: {err}"));
        let ops = llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 3, "length, items, ll_join_strs");
        assert!(direct_call_name(&ops.ops[0]).contains("ll_fixed_length"));
        assert!(direct_call_name(&ops.ops[1]).contains("ll_fixed_items"));
        let Hlvalue::Variable(items_var) = &ops.ops[1].result else {
            panic!("ll_fixed_items result is a Variable");
        };
        assert_eq!(
            items_var.concretetype().as_ref(),
            Some(&list_of_str_lltype()),
            "list of unicode stores GcArray(GCREF), same as list of str"
        );
        assert_string_list_join(
            &ops.ops[2],
            "ll_join_strs_look_inside_iff",
            "ll_join_strs",
            &UNICODEPTR,
            "rpy_unicode",
            "copy_unicode_contents",
            1,
            false,
        );
        drop(ops);

        // Minted after the unicode helper, so a shared `GcArray(GCREF)`
        // cache key would hand back the UNICODE graph.
        let strings = list_of(&rtyper, string_repr() as Arc<dyn Repr>, true);
        let (result, llops) = run_method_join(&rtyper, "", true, strings, None);
        result.unwrap_or_else(|err| panic!("str ''.join after unicode: {err}"));
        let ops = llops.borrow();
        assert_string_list_join(
            &ops.ops[2],
            "ll_join_strs_look_inside_iff",
            "ll_join_strs",
            &STRPTR,
            "rpy_string",
            "copy_string_contents",
            1,
            false,
        );
        drop(ops);

        let (result, llops) = run_receiver_join(
            &rtyper,
            receiver.clone(),
            UNICODEPTR.clone(),
            const_some_unicode(","),
            list,
        );
        result.unwrap_or_else(|err| panic!("unicode sep.join: {err}"));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 3, "length, items, ll_join");
        assert_string_list_join(
            &ops.ops[2],
            "ll_join",
            "ll_join",
            &UNICODEPTR,
            "rpy_unicode",
            "copy_unicode_contents",
            3,
            true,
        );
        drop(ops);

        let signed_list = list_of(&rtyper, signed_repr() as Arc<dyn Repr>, true);
        let (err, llops) = run_receiver_join(
            &rtyper,
            receiver.clone(),
            UNICODEPTR.clone(),
            const_some_unicode(""),
            signed_list.clone(),
        );
        let text = err.expect_err("unicode empty non-string").to_string();
        assert!(text.contains("''.join() of non-string list"), "{text}");
        assert_eq!(llops.borrow().ops.len(), 2, "{text}");

        let (err, llops) = run_receiver_join(
            &rtyper,
            receiver,
            UNICODEPTR.clone(),
            const_some_unicode(","),
            signed_list,
        );
        let text = err.expect_err("unicode sep non-string").to_string();
        assert!(text.contains("sep.join() of non-string list"), "{text}");
        assert_eq!(llops.borrow().ops.len(), 2, "{text}");
    }

    /// Mirror for `UnicodeRepr.rtype_method_startswith` — distinct
    /// helper-cache identity (`ll_unicode_startswith`).
    #[test]
    fn unicode_repr_rtype_method_startswith_emits_direct_call_to_ll_unicode_startswith() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "startswith",
            UNICODEPTR.clone(),
            unicode_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
        );
        let result = unicode_repr()
            .rtype_method("startswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method startswith: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_startswith"),
            "expected 'll_unicode_startswith' in {dbg}"
        );
    }

    /// Char-side branch of `rtype_method_startswith` (`ll_startswith_char`,
    /// `rstr.py`) — when `args_r[1]` is a CharRepr, the
    /// dispatcher gendirectcalls the single-char helper instead of
    /// `ll_startswith`.
    #[test]
    fn string_repr_rtype_method_startswith_dispatches_to_ll_startswith_char_for_char_arg1() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_ch = Variable::new();
        v_ch.set_concretetype(Some(LowLevelType::Char));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Bool));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "startswith".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_ch)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(char_repr() as Arc<dyn Repr>),
        ]);

        let result = string_repr()
            .rtype_method("startswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method startswith char-side: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_startswith_char"),
            "expected 'll_startswith_char' in {dbg}"
        );
    }

    /// Char-side branch of `rtype_method_endswith` (`ll_endswith_char`,
    /// `rstr.py:151-153`) — analogous to the startswith char-side
    /// branch, dispatcher routes through `ll_endswith_char`.
    #[test]
    fn string_repr_rtype_method_endswith_dispatches_to_ll_endswith_char_for_char_arg1() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_ch = Variable::new();
        v_ch.set_concretetype(Some(LowLevelType::Char));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Bool));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "endswith".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_ch)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(char_repr() as Arc<dyn Repr>),
        ]);

        let result = string_repr()
            .rtype_method("endswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method endswith char-side: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_endswith_char"),
            "expected 'll_endswith_char' in {dbg}"
        );
    }

    /// rstr.py:160-207 — char-needle `find` / `rfind` / `count`
    /// dispatch to their single-char helpers; string-needle `find` /
    /// `rfind` dispatch to `ll_find` / `ll_rfind`. Start/end are
    /// proven non-negative.
    #[test]
    fn string_repr_rtype_method_findlike_dispatches_to_char_helpers_for_char_arg1() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        #[derive(Clone, Copy)]
        enum Needle {
            Char,
            Str,
        }
        for (method, needle, expected_helper) in [
            ("find", Needle::Char, "ll_find_char"),
            ("rfind", Needle::Char, "ll_rfind_char"),
            ("count", Needle::Char, "ll_count_char"),
            ("find", Needle::Str, "ll_find"),
            ("rfind", Needle::Str, "ll_rfind"),
        ] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_str = Variable::new();
            v_str.set_concretetype(Some(STRPTR.clone()));
            let v_needle = Variable::new();
            match needle {
                Needle::Char => v_needle.set_concretetype(Some(LowLevelType::Char)),
                Needle::Str => v_needle.set_concretetype(Some(STRPTR.clone())),
            }
            let v_start = Variable::new();
            v_start.set_concretetype(Some(LowLevelType::Signed));
            let v_end = Variable::new();
            v_end.set_concretetype(Some(LowLevelType::Signed));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(LowLevelType::Signed));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    method.to_string(),
                    vec![
                        Hlvalue::Variable(v_str),
                        Hlvalue::Variable(v_needle),
                        Hlvalue::Variable(v_start),
                        Hlvalue::Variable(v_end),
                    ],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            let s_needle = match needle {
                Needle::Char => crate::annotator::model::SomeValue::Char(
                    crate::annotator::model::SomeChar::new(false),
                ),
                Needle::Str => crate::annotator::model::SomeValue::String(
                    crate::annotator::model::SomeString::new(false, false),
                ),
            };
            hop.args_s.borrow_mut().extend([
                crate::annotator::model::SomeValue::String(
                    crate::annotator::model::SomeString::new(false, false),
                ),
                s_needle,
                crate::annotator::model::SomeValue::Integer(
                    crate::annotator::model::SomeInteger::new(true, false),
                ),
                crate::annotator::model::SomeValue::Integer(
                    crate::annotator::model::SomeInteger::new(true, false),
                ),
            ]);
            let r_needle: Arc<dyn Repr> = match needle {
                Needle::Char => char_repr() as Arc<dyn Repr>,
                Needle::Str => string_repr() as Arc<dyn Repr>,
            };
            hop.args_r.borrow_mut().extend([
                Some(string_repr() as Arc<dyn Repr>),
                Some(r_needle),
                Some(signed_repr() as Arc<dyn Repr>),
                Some(signed_repr() as Arc<dyn Repr>),
            ]);

            let result = string_repr()
                .rtype_method(method, &hop)
                .unwrap_or_else(|err| panic!("rtype_method {method} char-side: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "{method}: one direct_call");
            assert_eq!(ops.ops[0].opname, "direct_call");
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "{method}: must call hop.exception_cannot_occur()"
            );
            let func =
                crate::translator::rtyper::lltypesystem::rstr::funcobj_from_funcptr_constant(
                    &ops.ops[0].args[0],
                )
                .unwrap_or_else(|| panic!("{method}: expected Constant funcptr"));
            assert_eq!(func._name, expected_helper, "{method}: helper name");
        }
    }

    /// Audit fix #2 regression coverage — Unicode/UniChar matched-pair
    /// char-branch dispatch must use UniChar as the helper signature
    /// elem type so the dispatcher and `build_ll_startswith_char_helper_graph`
    /// (which derives elem from `ptr_lltype.chars`) agree.
    #[test]
    fn unicode_repr_rtype_method_startswith_dispatches_to_ll_unicode_startswith_char_for_unichar_arg1()
     {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_uni = Variable::new();
        v_uni.set_concretetype(Some(UNICODEPTR.clone()));
        let v_uch = Variable::new();
        v_uch.set_concretetype(Some(LowLevelType::UniChar));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Bool));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "startswith".to_string(),
                vec![Hlvalue::Variable(v_uni), Hlvalue::Variable(v_uch)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
            crate::annotator::model::SomeValue::UnicodeCodePoint(
                crate::annotator::model::SomeUnicodeCodePoint::new(false),
            ),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(unicode_repr() as Arc<dyn Repr>),
            Some(unichar_repr() as Arc<dyn Repr>),
        ]);

        let result = unicode_repr()
            .rtype_method("startswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method startswith unichar-side: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_startswith_char"),
            "expected 'll_unicode_startswith_char' in {dbg}"
        );
    }

    /// rstr.py — `AbstractStringRepr.rtype_method_endswith`
    /// (String/String branch) lowers to a single `direct_call` against
    /// the `ll_endswith` helper graph (Bool result).
    #[test]
    fn string_repr_rtype_method_endswith_emits_direct_call_to_ll_endswith() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "endswith",
            STRPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        let result = string_repr()
            .rtype_method("endswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method endswith: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        // rstr.py — `hop.exception_cannot_occur()` precedes the
        // gendirectcall.
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_endswith must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_endswith"),
            "expected 'll_endswith' in {dbg}"
        );
    }

    /// rstr.py:614-632 — `pair(StringRepr, IntegerRepr).rtype_getitem`
    /// nonneg branch lowers to a single `direct_call` against the
    /// `ll_stritem_nonneg` helper graph (returns Char).
    #[test]
    fn pair_string_int_rtype_getitem_nonneg_emits_direct_call_to_ll_stritem_nonneg() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Integer(crate::annotator::model::SomeInteger::new(
                /* nonneg */ true, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_string_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("pair getitem nonneg: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        // rstr.py (checkidx=False path) — `hop.exception_cannot_occur()`
        // precedes the gendirectcall.
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "pair_abstract_string_int_rtype_getitem (checkidx=False) must call \
             hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_stritem_nonneg"),
            "expected 'll_stritem_nonneg' in {dbg}"
        );
    }

    /// rstr.py:614-632 — neg-index branch (`args_s[1].nonneg = false`)
    /// dispatches to `ll_stritem` (which inlines neg-fix + direct_call
    /// ll_stritem_nonneg sub-helper).
    #[test]
    fn pair_string_int_rtype_getitem_dispatches_to_ll_stritem_for_neg_arg() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Integer(crate::annotator::model::SomeInteger::new(
                /* nonneg */ false, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_string_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("pair getitem neg-index: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_stritem"), "expected 'll_stritem' in {dbg}");
        // Crucially the funcptr must NOT be `ll_stritem_nonneg` — neg
        // dispatch goes through ll_stritem first.
        assert!(
            !dbg.contains("ll_stritem_nonneg"),
            "expected ll_stritem (not ll_stritem_nonneg) for neg-index path; \
             got {dbg}"
        );
    }

    /// rstr.py:614-635 — `pair(StringRepr, IntegerRepr).rtype_getitem_idx`
    /// dispatches to `rtype_getitem(hop, checkidx=True)`. With
    /// `args_s[1].nonneg=True` the helper is `ll_stritem_nonneg_checked`
    /// (raises IndexError on `i >= length`).
    #[test]
    fn pair_string_int_rtype_getitem_idx_nonneg_dispatches_to_ll_stritem_nonneg_checked() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem_idx".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Integer(crate::annotator::model::SomeInteger::new(
                /* nonneg */ true, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_string_int_rtype_getitem_idx(&hop)
            .unwrap_or_else(|err| panic!("pair getitem_idx nonneg: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        // rstr.py:629-630 — checkidx=True path uses
        // `hop.exception_is_here()`, which still sets the
        // `_called_exception_is_here_or_cannot_occur` flag.
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=True path must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_stritem_nonneg_checked"),
            "expected 'll_stritem_nonneg_checked' in {dbg}"
        );
    }

    /// rstr.py — `rtype_getitem_idx` with `nonneg=False`
    /// dispatches to `ll_stritem_checked` (full neg-fix + bound-check;
    /// raises IndexError when `i >= length` or `i < 0` after fix-up).
    #[test]
    fn pair_string_int_rtype_getitem_idx_neg_dispatches_to_ll_stritem_checked() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(STRPTR.clone()));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem_idx".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Integer(crate::annotator::model::SomeInteger::new(
                /* nonneg */ false, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_string_int_rtype_getitem_idx(&hop)
            .unwrap_or_else(|err| panic!("pair getitem_idx neg-index: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=True path must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_stritem_checked"),
            "expected 'll_stritem_checked' in {dbg}"
        );
        // Must NOT be `ll_stritem_nonneg_checked` — neg-index path
        // routes through `ll_stritem_checked`.
        assert!(
            !dbg.contains("ll_stritem_nonneg_checked"),
            "expected ll_stritem_checked (not ll_stritem_nonneg_checked) for neg-index path; \
             got {dbg}"
        );
    }

    /// rstr.py:651-659 — `pair(StringRepr, StringRepr).rtype_add`
    /// emits `direct_call(ll_strconcat, v_s1, v_s2)` returning Ptr(STR).
    #[test]
    fn pair_string_string_rtype_add_emits_direct_call_to_ll_strconcat() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_s1 = Variable::new();
        v_s1.set_concretetype(Some(STRPTR.clone()));
        let v_s2 = Variable::new();
        v_s2.set_concretetype(Some(STRPTR.clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(STRPTR.clone()));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "add".to_string(),
                vec![Hlvalue::Variable(v_s1), Hlvalue::Variable(v_s2)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        let s_str = crate::annotator::model::SomeValue::String(
            crate::annotator::model::SomeString::new(false, false),
        );
        hop.args_s.borrow_mut().extend([s_str.clone(), s_str]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(string_repr() as Arc<dyn Repr>),
        ]);

        let result =
            pair_string_string_rtype_add(&hop).unwrap_or_else(|err| panic!("pair add: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "string add: one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_strconcat"),
            "expected 'll_strconcat' in {dbg}"
        );
    }

    /// A Char operand concatenated with a String reaches the same
    /// `pair(AbstractStringRepr, AbstractStringRepr).rtype_add` body
    /// (rstr.py), because `CharRepr(AbstractCharRepr,
    /// StringRepr)` (lltypesystem/rstr.py) inherits
    /// `StringRepr.repr = string_repr` — so `str1_repr` is the
    /// string surface on both sides and the char coerces through
    /// `ll_chr2str` before the one `ll_strconcat`. No char pairtype
    /// defines an `rtype_add` of its own.
    #[test]
    fn pair_rtype_add_string_char_coerces_through_ll_chr2str_then_ll_strconcat() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_s = Variable::new();
        v_s.set_concretetype(Some(STRPTR.clone()));
        let v_c = Variable::new();
        v_c.set_concretetype(Some(LowLevelType::Char));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(STRPTR.clone()));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "add".to_string(),
                vec![Hlvalue::Variable(v_s), Hlvalue::Variable(v_c)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(string_repr() as Arc<dyn Repr>),
            Some(char_repr() as Arc<dyn Repr>),
        ]);

        let result = crate::translator::rtyper::pairtype::pair_rtype_add(
            string_repr().as_ref(),
            char_repr().as_ref(),
            &hop,
        )
        .unwrap_or_else(|err| panic!("pair add(str, char): {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        let called: Vec<String> = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .map(|op| format!("{:?}", op.args[0]))
            .collect();
        assert_eq!(
            called.len(),
            2,
            "one chr2str coercion, one concat: {called:?}"
        );
        assert!(
            called[0].contains("ll_chr2str"),
            "the char operand coerces first: {called:?}"
        );
        assert!(
            called[1].contains("ll_strconcat"),
            "then the shared string body runs: {called:?}"
        );
    }

    /// rstr.py (UnicodeRepr inherited) — UNICODE pair surface
    /// uses distinct helper-cache identity `ll_unicode_concat`.
    #[test]
    fn pair_unicode_unicode_rtype_add_emits_direct_call_to_ll_unicode_concat() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_s1 = Variable::new();
        v_s1.set_concretetype(Some(UNICODEPTR.clone()));
        let v_s2 = Variable::new();
        v_s2.set_concretetype(Some(UNICODEPTR.clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(UNICODEPTR.clone()));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "add".to_string(),
                vec![Hlvalue::Variable(v_s1), Hlvalue::Variable(v_s2)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        let s_uni = crate::annotator::model::SomeValue::UnicodeString(
            crate::annotator::model::SomeUnicodeString::new(false, false),
        );
        hop.args_s.borrow_mut().extend([s_uni.clone(), s_uni]);
        hop.args_r.borrow_mut().extend([
            Some(unicode_repr() as Arc<dyn Repr>),
            Some(unicode_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_unicode_unicode_rtype_add(&hop)
            .unwrap_or_else(|err| panic!("pair unicode add: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_concat"),
            "expected 'll_unicode_concat' in {dbg}"
        );
        // Helper-cache identity must NOT alias with the STR family.
        assert!(
            !dbg.contains("ll_strconcat"),
            "UNICODE add must use ll_unicode_concat, not ll_strconcat: {dbg}"
        );
    }

    /// rstr.py:253-269 isxxx batch —
    /// `AbstractStringRepr.rtype_method_isxxx` lowers to
    /// `direct_call(ll_isxxx, v_str)`. The helper graph itself
    /// sub-helper-direct-calls the per-char predicate.
    #[test]
    fn string_repr_rtype_method_isxxx_emit_direct_call_to_string_predicate_helpers() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for (method, expected_helper) in [
            ("isdigit", "ll_isdigit"),
            ("isalpha", "ll_isalpha"),
            ("isalnum", "ll_isalnum"),
            ("isspace", "ll_isspace"),
            ("isupper", "ll_isupper"),
            ("islower", "ll_islower"),
        ] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let s_str = crate::annotator::model::SomeValue::String(
                crate::annotator::model::SomeString::new(false, false),
            );
            let hop = build_string_unary_hop(
                rtyper.clone(),
                llops.clone(),
                method,
                STRPTR.clone(),
                LowLevelType::Bool,
                string_repr() as Arc<dyn Repr>,
                s_str,
            );
            let result = string_repr()
                .rtype_method(method, &hop)
                .unwrap_or_else(|err| panic!("rtype_method {method}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "{method}: one direct_call");
            assert_eq!(ops.ops[0].opname, "direct_call");
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "{method}: must call hop.exception_cannot_occur()"
            );
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains(expected_helper),
                "{method}: expected '{expected_helper}' in {dbg}"
            );
        }
    }

    /// rstr.py:241-251 — `str.upper/lower` dispatch to
    /// `LLHelpers.ll_upper/lower` and cannot raise.
    #[test]
    fn string_repr_rtype_method_casefold_emit_direct_call_to_string_helpers() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for (method, expected_helper) in [("upper", "ll_upper"), ("lower", "ll_lower")] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let s_str = crate::annotator::model::SomeValue::String(
                crate::annotator::model::SomeString::new(false, false),
            );
            let hop = build_string_unary_hop(
                rtyper.clone(),
                llops.clone(),
                method,
                STRPTR.clone(),
                STRPTR.clone(),
                string_repr() as Arc<dyn Repr>,
                s_str,
            );
            let result = string_repr()
                .rtype_method(method, &hop)
                .unwrap_or_else(|err| panic!("rtype_method {method}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "{method}: one direct_call");
            assert_eq!(ops.ops[0].opname, "direct_call");
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "{method}: must call hop.exception_cannot_occur()"
            );
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains(expected_helper),
                "{method}: expected '{expected_helper}' in {dbg}"
            );
        }
    }

    /// Mirror for UnicodeRepr — distinct helper-cache identities
    /// (`ll_unicode_isxxx`).
    #[test]
    fn unicode_repr_rtype_method_isxxx_emit_direct_call_to_unicode_predicate_helpers() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for (method, expected_helper) in [
            ("isdigit", "ll_unicode_isdigit"),
            ("isalpha", "ll_unicode_isalpha"),
            ("isalnum", "ll_unicode_isalnum"),
            ("isspace", "ll_unicode_isspace"),
            ("isupper", "ll_unicode_isupper"),
            ("islower", "ll_unicode_islower"),
        ] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let s_uni = crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            );
            let hop = build_string_unary_hop(
                rtyper.clone(),
                llops.clone(),
                method,
                UNICODEPTR.clone(),
                LowLevelType::Bool,
                unicode_repr() as Arc<dyn Repr>,
                s_uni,
            );
            let result = unicode_repr()
                .rtype_method(method, &hop)
                .unwrap_or_else(|err| panic!("rtype_method {method}: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "{method}: one direct_call");
            assert_eq!(ops.ops[0].opname, "direct_call");
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "{method}: must call hop.exception_cannot_occur()"
            );
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains(expected_helper),
                "{method}: expected '{expected_helper}' in {dbg}"
            );
        }
    }

    /// rstr.py — UnicodeRepr intentionally rejects
    /// `upper/lower` instead of using byte-string casefolding.
    #[test]
    fn unicode_repr_rtype_method_casefold_raises_typererror() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for (method, expected_message) in [
            ("upper", "Cannot do toupper on unicode string"),
            ("lower", "Cannot do tolower on unicode string"),
        ] {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let s_uni = crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            );
            let hop = build_string_unary_hop(
                rtyper.clone(),
                llops,
                method,
                UNICODEPTR.clone(),
                UNICODEPTR.clone(),
                unicode_repr() as Arc<dyn Repr>,
                s_uni,
            );
            let err = unicode_repr()
                .rtype_method(method, &hop)
                .expect_err("unicode upper/lower must be rejected");
            assert!(
                format!("{err:?}").contains(expected_message),
                "{method}: got {err:?}"
            );
        }
    }

    /// rstr.py:363-369 — `replace` accepts only char/unichar needle
    /// and replacement args, then dispatches to `ll_replace_chr_chr`.
    #[test]
    fn string_unicode_rtype_method_replace_emit_direct_call_to_chr_chr_helpers() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        struct Case<'a> {
            method_repr: Arc<dyn Repr>,
            ptr_lltype: LowLevelType,
            elem_lltype: LowLevelType,
            s_str: crate::annotator::model::SomeValue,
            s_char: crate::annotator::model::SomeValue,
            char_repr: Arc<dyn Repr>,
            expected_helper: &'a str,
        }

        let cases = [
            Case {
                method_repr: string_repr() as Arc<dyn Repr>,
                ptr_lltype: STRPTR.clone(),
                elem_lltype: LowLevelType::Char,
                s_str: crate::annotator::model::SomeValue::String(
                    crate::annotator::model::SomeString::new(false, false),
                ),
                s_char: crate::annotator::model::SomeValue::Char(
                    crate::annotator::model::SomeChar::new(false),
                ),
                char_repr: char_repr() as Arc<dyn Repr>,
                expected_helper: "ll_replace_chr_chr",
            },
            Case {
                method_repr: unicode_repr() as Arc<dyn Repr>,
                ptr_lltype: UNICODEPTR.clone(),
                elem_lltype: LowLevelType::UniChar,
                s_str: crate::annotator::model::SomeValue::UnicodeString(
                    crate::annotator::model::SomeUnicodeString::new(false, false),
                ),
                s_char: crate::annotator::model::SomeValue::UnicodeCodePoint(
                    crate::annotator::model::SomeUnicodeCodePoint::new(false),
                ),
                char_repr: unichar_repr() as Arc<dyn Repr>,
                expected_helper: "ll_unicode_replace_chr_chr",
            },
        ];

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for case in cases {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_str = Variable::new();
            v_str.set_concretetype(Some(case.ptr_lltype.clone()));
            let v_c1 = Variable::new();
            v_c1.set_concretetype(Some(case.elem_lltype.clone()));
            let v_c2 = Variable::new();
            v_c2.set_concretetype(Some(case.elem_lltype.clone()));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(case.ptr_lltype.clone()));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    "replace".to_string(),
                    vec![
                        Hlvalue::Variable(v_str),
                        Hlvalue::Variable(v_c1),
                        Hlvalue::Variable(v_c2),
                    ],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            hop.args_s
                .borrow_mut()
                .extend([case.s_str, case.s_char.clone(), case.s_char]);
            hop.args_r.borrow_mut().extend([
                Some(case.method_repr.clone()),
                Some(case.char_repr.clone()),
                Some(case.char_repr),
            ]);

            let result = case
                .method_repr
                .rtype_method("replace", &hop)
                .unwrap_or_else(|err| panic!("rtype_method replace: {err:?}"));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1);
            assert_eq!(ops.ops[0].opname, "direct_call");
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "replace must call hop.exception_cannot_occur()"
            );
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains(case.expected_helper),
                "expected '{}' in {dbg}",
                case.expected_helper
            );
        }
    }

    /// Mirror for UnicodeRepr — distinct helper-cache identity
    /// `ll_unicode_stritem_nonneg`, returns UniChar.
    #[test]
    fn pair_unicode_int_rtype_getitem_nonneg_emits_direct_call_to_ll_unicode_stritem_nonneg() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(UNICODEPTR.clone()));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::UniChar));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
            crate::annotator::model::SomeValue::Integer(crate::annotator::model::SomeInteger::new(
                /* nonneg */ true, false,
            )),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(unicode_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);

        let result = pair_unicode_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("pair unicode getitem: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_stritem_nonneg"),
            "expected 'll_unicode_stritem_nonneg' in {dbg}"
        );
    }

    /// Mirror for `UnicodeRepr.rtype_method_endswith` — distinct
    /// helper-cache identity (`ll_unicode_endswith`).
    #[test]
    fn unicode_repr_rtype_method_endswith_emits_direct_call_to_ll_unicode_endswith() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_pair_compare_hop(
            rtyper.clone(),
            llops.clone(),
            "endswith",
            UNICODEPTR.clone(),
            unicode_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
        );
        let result = unicode_repr()
            .rtype_method("endswith", &hop)
            .unwrap_or_else(|err| panic!("rtype_method endswith: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_endswith"),
            "expected 'll_unicode_endswith' in {dbg}"
        );
    }

    /// rstr.py ll_char_isdigit / ll_char_isupper /
    /// ll_char_islower bodies are all `lo <= ord(ch) <= hi`. Pyre
    /// synthesizes the same shape as a 3-block CFG: cast → int_ge →
    /// branch (False fallthrough to false-return / True to
    /// block_check_hi → int_le → return).
    #[test]
    fn build_ll_charlike_predicate_inrange_helper_graph_synthesizes_3_block_cfg() {
        let graph = build_ll_charlike_predicate_inrange_helper_graph(
            "ll_char_isdigit",
            LowLevelType::Char,
            "cast_char_to_int",
            48,
            57,
        )
        .expect("synthesize");
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["cast_char_to_int", "int_ge"]);
        assert!(startblock.exitswitch.is_some());
        assert_eq!(startblock.exits.len(), 2);

        // True branch leads to a block that runs int_le; False branch
        // leads directly to the returnblock with a Bool(false) link arg.
        let true_link = startblock
            .exits
            .iter()
            .find(|l| matches!(l.borrow().exitcase, Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(true)))
            .expect("True exit link present");
        let true_target = true_link.borrow().target.as_ref().unwrap().clone();
        let target_block = true_target.borrow();
        let target_ops: Vec<&str> = target_block
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(target_ops, vec!["int_le"]);
    }

    /// rstr.py — `ll_char_isspace` body is `c == 32 or 9 <= c
    /// <= 13`. Pyre synthesizes a 4-named-block CFG (start +
    /// inrange_check_hi + next-condition-entry + returnblock).
    #[test]
    fn build_ll_charlike_or_of_conditions_helper_graph_synthesizes_isspace_chain() {
        let graph = build_ll_charlike_or_of_conditions_helper_graph(
            "ll_char_isspace",
            LowLevelType::Char,
            "cast_char_to_int",
            ISSPACE_CONDITIONS,
        )
        .expect("synthesize");
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        // start: cast → int_eq(c, 32) → branch on int_eq result.
        assert_eq!(start_ops, vec!["cast_char_to_int", "int_eq"]);
        assert_eq!(startblock.exits.len(), 2);

        // True branch is direct return Bool(true).
        let true_link = startblock
            .exits
            .iter()
            .find(|l| matches!(l.borrow().exitcase, Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(true)))
            .expect("True exit link present");
        let true_link_borrow = true_link.borrow();
        let true_first_arg = true_link_borrow
            .args
            .first()
            .and_then(|opt| opt.as_ref())
            .expect("True link first arg present");
        assert!(matches!(
            true_first_arg,
            Hlvalue::Constant(c) if c.value == ConstValue::Bool(true)
        ));
        drop(true_link_borrow);

        // False branch falls through to the InRange(9, 13) entry block,
        // which emits int_ge(c, 9).
        let false_link = startblock
            .exits
            .iter()
            .find(|l| matches!(l.borrow().exitcase, Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(false)))
            .expect("False exit link present");
        let inrange_entry = false_link.borrow().target.as_ref().unwrap().clone();
        let entry_borrow = inrange_entry.borrow();
        let entry_ops: Vec<&str> = entry_borrow
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(entry_ops, vec!["int_ge"]);
    }

    /// rstr.py — `ll_lower_char(ch)` body is the conditional
    /// ASCII offset `if 'A' <= ch <= 'Z': ch = chr(ord(ch) + 32)`.
    /// Pyre synthesizes a 4-block CFG: start (cast + ge check),
    /// block_check_hi (le check), block_offset (int_add +
    /// cast_int_to_char), returnblock.
    #[test]
    fn build_ll_char_case_fold_helper_graph_synthesizes_4_block_cfg() {
        let graph =
            build_ll_char_case_fold_helper_graph("ll_lower_char", 65, 90, 32).expect("synthesize");
        let inner = graph.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["cast_char_to_int", "int_ge"]);
        assert_eq!(startblock.exits.len(), 2);

        // True branch carries [ch, c] to block_check_hi (which runs int_le).
        let true_link = startblock
            .exits
            .iter()
            .find(|l| matches!(l.borrow().exitcase, Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(true)))
            .expect("True exit link");
        let check_hi = true_link.borrow().target.as_ref().unwrap().clone();
        let check_hi_borrow = check_hi.borrow();
        let check_hi_ops: Vec<&str> = check_hi_borrow
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(check_hi_ops, vec!["int_le"]);

        // block_check_hi True branch leads to block_offset (int_add + cast_int_to_char).
        let hi_true = check_hi_borrow
            .exits
            .iter()
            .find(|l| matches!(l.borrow().exitcase, Some(Hlvalue::Constant(ref c)) if c.value == ConstValue::Bool(true)))
            .expect("hi True exit link");
        let offset_block = hi_true.borrow().target.as_ref().unwrap().clone();
        let offset_borrow = offset_block.borrow();
        let offset_ops: Vec<&str> = offset_borrow
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(offset_ops, vec!["int_add", "cast_int_to_char"]);
    }

    /// rstr.py — CharRepr/UniCharRepr inherit
    /// BaseCharReprMixin._rtype_method_isxxx; pyre's `rtype_method`
    /// dispatch routes isdigit/isupper/islower through
    /// `char_predicate_inrange_method`, which emits a single
    /// `direct_call` to the per-arg-type helper graph.
    #[test]
    fn char_unichar_rtype_method_predicates_emit_direct_call_to_per_predicate_helper() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        struct Case<'a> {
            method: &'a str,
            r: Arc<dyn Repr>,
            arg_lltype: LowLevelType,
            s_each: crate::annotator::model::SomeValue,
            expected_helper: &'a str,
        }
        let s_char = || {
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false))
        };
        let s_unichar = || {
            crate::annotator::model::SomeValue::UnicodeCodePoint(
                crate::annotator::model::SomeUnicodeCodePoint::new(false),
            )
        };
        let cases = [
            Case {
                method: "isdigit",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_isdigit",
            },
            Case {
                method: "isupper",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_isupper",
            },
            Case {
                method: "islower",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_islower",
            },
            Case {
                method: "isspace",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_isspace",
            },
            Case {
                method: "isalpha",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_isalpha",
            },
            Case {
                method: "isalnum",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_char_isalnum",
            },
            Case {
                method: "isdigit",
                r: unichar_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::UniChar,
                s_each: s_unichar(),
                expected_helper: "ll_unichar_isdigit",
            },
            Case {
                method: "isspace",
                r: unichar_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::UniChar,
                s_each: s_unichar(),
                expected_helper: "ll_unichar_isspace",
            },
            Case {
                method: "lower",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_lower_char",
            },
            Case {
                method: "upper",
                r: char_repr() as Arc<dyn Repr>,
                arg_lltype: LowLevelType::Char,
                s_each: s_char(),
                expected_helper: "ll_upper_char",
            },
        ];

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        for case in cases {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_arg = Variable::new();
            v_arg.set_concretetype(Some(case.arg_lltype.clone()));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(LowLevelType::Bool));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    case.method.to_string(),
                    vec![Hlvalue::Variable(v_arg)],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            hop.args_s.borrow_mut().push(case.s_each.clone());
            hop.args_r.borrow_mut().push(Some(case.r.clone()));

            let result = case
                .r
                .rtype_method(case.method, &hop)
                .unwrap_or_else(|err| panic!("{} {}: {err:?}", case.method, case.expected_helper));
            assert!(matches!(result, Some(Hlvalue::Variable(_))));
            let ops = llops.borrow();
            assert_eq!(ops.ops.len(), 1, "{}: one direct_call", case.method);
            assert_eq!(ops.ops[0].opname, "direct_call");
            // First arg of direct_call is the funcptr Constant whose
            // payload identifies the helper graph by name.
            let funcptr_arg = &ops.ops[0].args[0];
            let Hlvalue::Constant(c) = funcptr_arg else {
                panic!("expected Constant funcptr, got {funcptr_arg:?}");
            };
            let dbg = format!("{:?}", c.value);
            assert!(
                dbg.contains(case.expected_helper),
                "{}: expected funcptr '{}' in {dbg}",
                case.method,
                case.expected_helper
            );
        }
    }

    /// Build a single-arg HighLevelOp (`v_arg = OP(v_str)`) annotated
    /// with the supplied `s_arg` SomeValue and the supplied repr.
    /// `result_lltype` is the expected lowleveltype of the result
    /// variable (Signed for `len`, Bool for `bool`).
    fn build_string_unary_hop(
        rtyper: std::rc::Rc<RPythonTyper>,
        llops: std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
        opname: &str,
        arg_lltype: LowLevelType,
        result_lltype: LowLevelType,
        repr: Arc<dyn Repr>,
        s_arg: crate::annotator::model::SomeValue,
    ) -> HighLevelOp {
        use crate::flowspace::model::Variable;
        let v_arg = Variable::new();
        v_arg.set_concretetype(Some(arg_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(result_lltype));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                opname.to_string(),
                vec![Hlvalue::Variable(v_arg)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops,
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().push(s_arg);
        hop.args_r.borrow_mut().push(Some(repr));
        hop
    }

    /// rstr.py — `AbstractStringRepr.rtype_len` lowers to a
    /// single `direct_call` against the `ll_strlen` helper graph
    /// (Ptr(STR) → Signed). Mirrors upstream `gendirectcall(self.ll.ll_strlen, v_str)`.
    #[test]
    fn string_repr_rtype_len_emits_direct_call_to_ll_strlen() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_str = crate::annotator::model::SomeValue::String(
            crate::annotator::model::SomeString::new(false, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "len",
            STRPTR.clone(),
            LowLevelType::Signed,
            string_repr() as Arc<dyn Repr>,
            s_str,
        );

        let result = string_repr()
            .rtype_len(&hop)
            .unwrap_or_else(|err| panic!("rtype_len: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "rtype_len: one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let funcptr_arg = &ops.ops[0].args[0];
        let Hlvalue::Constant(c) = funcptr_arg else {
            panic!("expected Constant funcptr, got {funcptr_arg:?}");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_strlen"),
            "expected funcptr 'll_strlen' in {dbg}"
        );
    }

    /// rstr.py `STR` is `{hash: Signed, chars: Array(Char)}`.  The
    /// varsize `chars` length word sits immediately after `hash`, i.e.
    /// at offset 8 on a 64-bit target — the same word `ll_strlen`
    /// (`len(s.chars)`) / `bh_strlen` read.  That is the WTF-8 **byte**
    /// length, not a code-point `__len__`.
    #[test]
    fn ll_strlen_reads_str_chars_length_word_at_offset_8() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rstr::STR;

        let LowLevelType::ForwardReference(fwd) = STR.clone() else {
            panic!("STR must be a ForwardReference");
        };
        let body = fwd.resolved().expect("STR ForwardReference resolved");
        let LowLevelType::Struct(st) = body else {
            panic!("STR must resolve to Struct, got {body:?}");
        };
        assert_eq!(
            st._names,
            vec!["hash".to_string(), "chars".to_string()],
            "STR field order is hash then chars"
        );
        assert_eq!(
            st._flds.get("hash"),
            Some(&LowLevelType::Signed),
            "hash is a machine-word Signed"
        );
        assert_eq!(
            std::mem::size_of::<i64>(),
            8,
            "Signed is 8 bytes; chars length word is at offset 8"
        );
        let helper = build_ll_strlen_helper_graph("ll_strlen", STRPTR.clone())
            .expect("build_ll_strlen_helper_graph");
        let inner = helper.graph.borrow();
        let startblock = inner.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["getsubstruct", "getarraysize"]);
        let Hlvalue::Constant(c) = &startblock.operations[0].args[1] else {
            panic!("getsubstruct field name must be a Constant");
        };
        assert!(matches!(c.value, ConstValue::ByteStr(ref b) if b == b"chars"));
    }

    /// rstr.py mirror for UnicodeRepr — same shape, different
    /// helper identity (`ll_unilen`) and pointer lltype (Ptr(UNICODE)).
    #[test]
    fn unicode_repr_rtype_len_emits_direct_call_to_ll_unilen() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_uni = crate::annotator::model::SomeValue::UnicodeString(
            crate::annotator::model::SomeUnicodeString::new(false, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "len",
            UNICODEPTR.clone(),
            LowLevelType::Signed,
            unicode_repr() as Arc<dyn Repr>,
            s_uni,
        );

        let result = unicode_repr()
            .rtype_len(&hop)
            .unwrap_or_else(|err| panic!("rtype_len: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "rtype_len: one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unilen"),
            "expected funcptr 'll_unilen' in {dbg}"
        );
    }

    /// rstr.py — `AbstractStringRepr.rtype_bool` with
    /// `can_be_None == True` emits `gendirectcall(ll_str_is_true)`.
    #[test]
    fn string_repr_rtype_bool_when_can_be_none_emits_direct_call_to_ll_str_is_true() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_str = crate::annotator::model::SomeValue::String(
            crate::annotator::model::SomeString::new(true, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "bool",
            STRPTR.clone(),
            LowLevelType::Bool,
            string_repr() as Arc<dyn Repr>,
            s_str,
        );

        let result = string_repr()
            .rtype_bool(&hop)
            .unwrap_or_else(|err| panic!("rtype_bool: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "rtype_bool can_be_None: one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_str_is_true"),
            "expected funcptr 'll_str_is_true' in {dbg}"
        );
    }

    /// rstr.py mirror for UnicodeRepr — `can_be_None == True`
    /// path emits `gendirectcall(ll_unicode_is_true)`.
    #[test]
    fn unicode_repr_rtype_bool_when_can_be_none_emits_direct_call_to_ll_unicode_is_true() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_uni = crate::annotator::model::SomeValue::UnicodeString(
            crate::annotator::model::SomeUnicodeString::new(true, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "bool",
            UNICODEPTR.clone(),
            LowLevelType::Bool,
            unicode_repr() as Arc<dyn Repr>,
            s_uni,
        );

        let result = unicode_repr()
            .rtype_bool(&hop)
            .unwrap_or_else(|err| panic!("rtype_bool: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unicode_is_true"),
            "expected funcptr 'll_unicode_is_true' in {dbg}"
        );
    }

    /// rstr.py + rmodel.py rtype_bool — when `can_be_None ==
    /// False`, `rtype_bool` falls through to the `Repr.rtype_bool`
    /// default which calls `self.rtype_len(hop)` and wraps the result
    /// with `int_is_true`. Two llops emitted: `direct_call(ll_strlen)`
    /// then `int_is_true(v_len)`.
    #[test]
    fn string_repr_rtype_bool_when_not_can_be_none_falls_back_to_int_is_true_of_length() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_str = crate::annotator::model::SomeValue::String(
            crate::annotator::model::SomeString::new(false, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "bool",
            STRPTR.clone(),
            LowLevelType::Bool,
            string_repr() as Arc<dyn Repr>,
            s_str,
        );

        let result = string_repr()
            .rtype_bool(&hop)
            .unwrap_or_else(|err| panic!("rtype_bool: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(opnames, vec!["direct_call", "int_is_true"]);
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_strlen"),
            "expected funcptr 'll_strlen' in {dbg}"
        );
    }

    /// rstr.py + rmodel.py rtype_bool mirror for UnicodeRepr —
    /// same shape but the underlying length helper is `ll_unilen`.
    #[test]
    fn unicode_repr_rtype_bool_when_not_can_be_none_falls_back_to_int_is_true_of_length() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let s_uni = crate::annotator::model::SomeValue::UnicodeString(
            crate::annotator::model::SomeUnicodeString::new(false, false),
        );
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "bool",
            UNICODEPTR.clone(),
            LowLevelType::Bool,
            unicode_repr() as Arc<dyn Repr>,
            s_uni,
        );

        let result = unicode_repr()
            .rtype_bool(&hop)
            .unwrap_or_else(|err| panic!("rtype_bool: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(opnames, vec!["direct_call", "int_is_true"]);
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unilen"),
            "expected funcptr 'll_unilen' in {dbg}"
        );
    }

    /// rstr.py — `unicode(s)` for a byte string emits
    /// `direct_call(ll_str2unicode, s)` and marks the operation as
    /// exception-capable because non-ASCII bytes raise
    /// UnicodeDecodeError inside the helper graph.
    #[test]
    fn string_repr_rtype_unicode_emits_direct_call_to_ll_str2unicode() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "unicode",
            STRPTR.clone(),
            UNICODEPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );
        *hop.r_result.borrow_mut() = Some(unicode_repr() as Arc<dyn Repr>);

        let result = string_repr()
            .rtype_unicode(&hop)
            .unwrap_or_else(|err| panic!("StringRepr.rtype_unicode: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_str2unicode"),
            "expected ll_str2unicode in {dbg}"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// rstr.py:398-401 — `bytearray(s)` for a byte string emits
    /// `direct_call(ll_str2bytearray, s)` and marks the operation as
    /// exception-capable, matching upstream's unconditional
    /// `hop.exception_is_here()`.
    #[test]
    fn string_repr_rtype_bytearray_emits_direct_call_to_ll_str2bytearray() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "bytearray",
            STRPTR.clone(),
            BYTEARRAYPTR.clone(),
            string_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::String(crate::annotator::model::SomeString::new(
                false, false,
            )),
        );

        let result = string_repr()
            .rtype_bytearray(&hop)
            .unwrap_or_else(|err| panic!("StringRepr.rtype_bytearray: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_str2bytearray"),
            "expected ll_str2bytearray in {dbg}"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// Same upstream method, identity branch: if the source repr already
    /// matches `hop.r_result`, no helper call is emitted.
    #[test]
    fn unicode_repr_rtype_unicode_returns_identity_without_direct_call() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "unicode",
            UNICODEPTR.clone(),
            UNICODEPTR.clone(),
            unicode_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ),
        );
        *hop.r_result.borrow_mut() = Some(unicode_repr() as Arc<dyn Repr>);

        let result = unicode_repr()
            .rtype_unicode(&hop)
            .unwrap_or_else(|err| panic!("UnicodeRepr.rtype_unicode: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 0, "unicode identity path emits no llops");
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// rstr.py:371-383 — `int(s)` records ValueError and calls
    /// `LLHelpers.ll_int(s, 10)`.
    #[test]
    fn string_repr_rtype_int_default_base_emits_direct_call_to_ll_int() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_arg = Variable::new();
        v_arg.set_concretetype(Some(STRPTR.clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "int".to_string(),
                vec![Hlvalue::Variable(v_arg)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::String(
                crate::annotator::model::SomeString::new(false, false),
            ));
        hop.args_r
            .borrow_mut()
            .push(Some(string_repr() as Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(signed_repr() as Arc<dyn Repr>);

        let result = string_repr()
            .rtype_int(&hop)
            .unwrap_or_else(|err| panic!("StringRepr.rtype_int: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c_func) = &ops.ops[0].args[0] else {
            panic!("expected direct_call funcptr constant");
        };
        assert!(format!("{:?}", c_func.value).contains("ll_int"));
        assert!(matches!(
            ops.ops[0].args[2],
            Hlvalue::Constant(Constant {
                value: ConstValue::Int(10),
                ..
            })
        ));
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// Two-argument `int(u, base)` is inherited by UnicodeRepr and
    /// routes through the unicode-specialised `ll_unicode_int` helper.
    #[test]
    fn unicode_repr_rtype_int_with_base_emits_direct_call_to_ll_unicode_int() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_str = Variable::new();
        v_str.set_concretetype(Some(UNICODEPTR.clone()));
        let v_base = Variable::new();
        v_base.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "int".to_string(),
                vec![Hlvalue::Variable(v_str), Hlvalue::Variable(v_base)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::UnicodeString(
                crate::annotator::model::SomeUnicodeString::new(false, false),
            ));
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::Integer(
                crate::annotator::model::SomeInteger::new(false, false),
            ));
        hop.args_r
            .borrow_mut()
            .push(Some(unicode_repr() as Arc<dyn Repr>));
        hop.args_r
            .borrow_mut()
            .push(Some(signed_repr() as Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(signed_repr() as Arc<dyn Repr>);

        let result = unicode_repr()
            .rtype_int(&hop)
            .unwrap_or_else(|err| panic!("UnicodeRepr.rtype_int: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c_func) = &ops.ops[0].args[0] else {
            panic!("expected direct_call funcptr constant");
        };
        assert!(format!("{:?}", c_func.value).contains("ll_unicode_int"));
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// rstr.py:554-555 — `AbstractCharRepr.ll_str(ch)` delegates to
    /// `LLHelpers.ll_chr2str`, so `str(ch)` emits one direct_call to the
    /// one-character STR allocator helper.
    #[test]
    fn char_repr_rtype_str_emits_direct_call_to_ll_chr2str() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "str",
            LowLevelType::Char,
            STRPTR.clone(),
            char_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
        );

        let result = char_repr()
            .rtype_str(&hop)
            .unwrap_or_else(|err| panic!("CharRepr.rtype_str: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_chr2str"), "expected ll_chr2str in {dbg}");
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// rstr.py:564-565 — `AbstractUniCharRepr.ll_unicode(ch)` returns
    /// `unicode(ch)`, represented here by the UniChar-specialised
    /// one-character UNICODE allocator helper.
    #[test]
    fn unichar_repr_rtype_unicode_emits_direct_call_to_ll_unichr2unicode() {
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = build_string_unary_hop(
            rtyper.clone(),
            llops.clone(),
            "unicode",
            LowLevelType::UniChar,
            UNICODEPTR.clone(),
            unichar_repr() as Arc<dyn Repr>,
            crate::annotator::model::SomeValue::UnicodeCodePoint(
                crate::annotator::model::SomeUnicodeCodePoint::new(false),
            ),
        );

        let result = unichar_repr()
            .rtype_unicode(&hop)
            .unwrap_or_else(|err| panic!("UniCharRepr.rtype_unicode: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_unichr2unicode"),
            "expected ll_unichr2unicode in {dbg}"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// rstr.py — `pairtype(AbstractCharRepr, IntegerRepr).rtype_getitem`
    /// constant-0 path returns the char itself via
    /// `hop.inputarg(hop.r_result, arg=0)`. No SpaceOperation is
    /// emitted; the result is identity-coerced from arg[0].
    #[test]
    fn pair_char_int_rtype_getitem_constant_zero_returns_arg0_identity() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_ch = Variable::new();
        v_ch.set_concretetype(Some(LowLevelType::Char));
        let v_idx = Hlvalue::Constant(Constant::new(ConstValue::Int(0)));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_ch), v_idx],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
            {
                let mut s_idx = crate::annotator::model::SomeInteger::new(true, false);
                s_idx.base.const_box = Some(Constant::new(ConstValue::Int(0)));
                crate::annotator::model::SomeValue::Integer(s_idx)
            },
        ]);
        hop.args_r.borrow_mut().extend([
            Some(char_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);
        *hop.r_result.borrow_mut() = Some(char_repr() as Arc<dyn Repr>);

        let result = pair_char_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("pair (Char, Int) getitem [0]: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        // Constant-0 path emits no SpaceOperation — only the identity
        // inputarg coercion runs (which is a no-op for matched reprs).
        assert_eq!(ops.ops.len(), 0, "constant-0 path should emit zero ops");
        // rstr.py — `hop.exception_cannot_occur()` precedes the
        // inputarg.
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "pair_char_int_rtype_getitem must call hop.exception_cannot_occur()"
        );
    }

    /// rstr.py — UniCharRepr+Int constant-0 mirror.
    #[test]
    fn pair_unichar_int_rtype_getitem_constant_zero_returns_arg0_identity() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_uch = Variable::new();
        v_uch.set_concretetype(Some(LowLevelType::UniChar));
        let v_idx = Hlvalue::Constant(Constant::new(ConstValue::Int(0)));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::UniChar));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_uch), v_idx],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::UnicodeCodePoint(
                crate::annotator::model::SomeUnicodeCodePoint::new(false),
            ),
            {
                let mut s_idx = crate::annotator::model::SomeInteger::new(true, false);
                s_idx.base.const_box = Some(Constant::new(ConstValue::Int(0)));
                crate::annotator::model::SomeValue::Integer(s_idx)
            },
        ]);
        hop.args_r.borrow_mut().extend([
            Some(unichar_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);
        *hop.r_result.borrow_mut() = Some(unichar_repr() as Arc<dyn Repr>);

        let result = pair_unichar_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("pair (UniChar, Int) getitem [0]: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 0, "constant-0 path should emit zero ops");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "pair_unichar_int_rtype_getitem must call hop.exception_cannot_occur()"
        );
    }

    /// rstr.py:728-730 — non-zero index falls through to the
    /// AbstractStringRepr+IntegerRepr branch via `ll_chr2str`; the
    /// converted one-character STR then reuses `ll_stritem_nonneg`.
    #[test]
    fn pair_char_int_rtype_getitem_non_zero_index_falls_through_via_ll_chr2str() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rtyper::LowLevelOpList;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_ch = Variable::new();
        v_ch.set_concretetype(Some(LowLevelType::Char));
        let v_idx = Hlvalue::Constant(Constant::new(ConstValue::Int(1)));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Char));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_ch), v_idx],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            crate::annotator::model::SomeValue::Char(crate::annotator::model::SomeChar::new(false)),
            {
                let mut s_idx = crate::annotator::model::SomeInteger::new(true, false);
                s_idx.base.const_box = Some(Constant::new(ConstValue::Int(1)));
                crate::annotator::model::SomeValue::Integer(s_idx)
            },
        ]);
        hop.args_r.borrow_mut().extend([
            Some(char_repr() as Arc<dyn Repr>),
            Some(crate::translator::rtyper::rint::signed_repr() as Arc<dyn Repr>),
        ]);
        *hop.r_result.borrow_mut() = Some(char_repr() as Arc<dyn Repr>);

        let result = pair_char_int_rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("non-zero index fallback via ll_chr2str: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));

        let ops = llops.borrow();
        let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(opnames, vec!["direct_call", "direct_call"]);
        let Hlvalue::Constant(c_cast) = &ops.ops[0].args[0] else {
            panic!("expected ll_chr2str funcptr");
        };
        let cast_dbg = format!("{:?}", c_cast.value);
        assert!(
            cast_dbg.contains("ll_chr2str"),
            "expected first direct_call to ll_chr2str in {cast_dbg}"
        );
        let Hlvalue::Constant(c_item) = &ops.ops[1].args[0] else {
            panic!("expected ll_stritem_nonneg funcptr");
        };
        let item_dbg = format!("{:?}", c_item.value);
        assert!(
            item_dbg.contains("ll_stritem_nonneg"),
            "expected second direct_call to ll_stritem_nonneg in {item_dbg}"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }
}
