//! RPython `rpython/rlib/runicode.py` — the UTF-8 codec functions that
//! `''.decode('utf-8')` / `u''.encode('utf-8')` reach, as translator
//! helper-graph builders.
//!
//! `AbstractUnicodeRepr.ll_encode_utf8` (`rtyper/rstr.py`) calls
//! `unicode_encode_utf_8_elidable`, and `rstr.py` `str_decode_utf8` calls
//! the `_invalid_*` predicates and reads `_utf8_code_length`.

use std::collections::HashMap;

use crate::flowspace::model::{BlockRef, FunctionGraph, Hlvalue, Variable};
use crate::flowspace::pygraph::PyGraph;
use crate::rlib::rstring::{
    StringKind, blk, bool_const, branch, cached_helper_funcptr, emit_bin, emit_direct_call,
    emit_getitem, emit_ord, emit_un, finish_graph, goto, hl, ret, signed_const, v,
};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::llmemory::sizeof_wchar_t;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::lltypesystem::rbuilder::{STRINGBUILDERPTR, StringBuilderRepr};
use crate::translator::rtyper::lltypesystem::rstr::{
    STRPTR, UNICODEPTR, sub_helper_funcptr_constant,
};
use crate::translator::rtyper::rtyper::{LowLevelFunction, RPythonTyper, exception_args};

/// `runicode.py` `_utf8_code_length`, indexed by `ordch1 - 0x80`.
pub(crate) const UTF8_CODE_LENGTH: [u8; 128] = {
    let mut table = [0u8; 128];
    let mut byte = 0xC2;
    while byte <= 0xF4 {
        table[byte - 0x80] = if byte < 0xE0 {
            2
        } else if byte < 0xF0 {
            3
        } else {
            4
        };
        byte += 1;
    }
    table
};

/// `op(lhs, n)` with a Signed result.
pub(crate) fn emit_int(block: &BlockRef, opname: &str, lhs: Hlvalue, n: i64) -> Variable {
    emit_bin(
        block,
        opname,
        lhs,
        signed_const(n),
        "n",
        LowLevelType::Signed,
    )
}

/// `op(lhs, n)` with a Bool result.
pub(crate) fn emit_cmp(block: &BlockRef, opname: &str, lhs: &Variable, n: i64) -> Variable {
    emit_bin(
        block,
        opname,
        hl(lhs),
        signed_const(n),
        "c",
        LowLevelType::Bool,
    )
}

pub(crate) fn hls(vars: &[Variable]) -> Vec<Hlvalue> {
    vars.iter().map(hl).collect()
}

/// `vars` followed by the extra link arguments.
pub(crate) fn with_args(vars: &[Variable], extra: &[&Variable]) -> Vec<Hlvalue> {
    vars.iter().chain(extra.iter().copied()).map(hl).collect()
}

/// [`finish_graph`] for a graph whose blocks were written with shared names:
/// gives every block its own copy of the variables it defines, as
/// `checkgraph` requires.
pub(crate) fn finish_named_graph(
    graph: FunctionGraph,
    name: &str,
    argnames: &[&str],
    elidable: bool,
) -> PyGraph {
    for block in graph.iterblocks() {
        #[expect(
            clippy::mutable_key_type,
            reason = "Variable hashes by identity, as `Block.renamevariables` keys it"
        )]
        let mapping: HashMap<Variable, Hlvalue> = {
            let block = block.borrow();
            let results = block.operations.iter().map(|op| &op.result);
            block
                .inputargs
                .iter()
                .chain(results)
                .filter_map(|value| match value {
                    Hlvalue::Variable(var) => Some((var.clone(), hl(&var.copy()))),
                    Hlvalue::Constant(_) => None,
                })
                .collect()
        };
        block.borrow_mut().renamevariables(&mapping);
    }
    let argnames = argnames.iter().map(|arg| (*arg).to_string()).collect();
    finish_graph(graph, name, argnames, elidable)
}

pub(crate) fn new_graph(
    name: &str,
    args: Vec<Variable>,
    result: LowLevelType,
) -> (FunctionGraph, BlockRef) {
    let startblock = blk(args);
    let graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        hl(&v("result", result)),
    );
    (graph, startblock)
}

/// `ordch >> 6 != 0x2`, the shared first test of the `_invalid_*`
/// predicates.
fn emit_not_cont_byte(block: &BlockRef, ordch: &Variable) -> Variable {
    let top = emit_int(block, "int_rshift", hl(ordch), 6);
    emit_cmp(block, "int_ne", &top, 0x2)
}

/// `runicode.py` `_invalid_cont_byte`, which `_invalid_byte_2_of_2`,
/// `_invalid_byte_3_of_3`, `_invalid_byte_3_of_4` and
/// `_invalid_byte_4_of_4` alias.
fn build_invalid_cont_byte_helper_graph(name: &str) -> PyGraph {
    let ordch = v("ordch", LowLevelType::Signed);
    let (graph, start) = new_graph(name, vec![ordch.clone()], LowLevelType::Bool);
    let invalid = emit_not_cont_byte(&start, &ordch);
    ret(&start, hl(&invalid), graph.returnblock.clone());
    finish_named_graph(graph, name, &["ordch"], false)
}

/// Chain `(ordch1 == lead and ordch2 <op> bound)` onto `block`: a match
/// returns True, or `on_match` when the condition has a further conjunct;
/// anything else continues in the returned block.
fn emit_lead_bound(
    block: &BlockRef,
    ins: &[Variable],
    lead: i64,
    op: &str,
    bound: i64,
    on_match: (Vec<Hlvalue>, BlockRef),
) -> BlockRef {
    let check = blk(ins.to_vec());
    let next = blk(ins.to_vec());
    let is_lead = emit_cmp(block, "int_eq", &ins[0], lead);
    branch(
        block,
        is_lead,
        hls(ins),
        check.clone(),
        hls(ins),
        next.clone(),
    );
    let out_of_bound = emit_cmp(&check, op, &ins[1], bound);
    branch(
        &check,
        out_of_bound,
        on_match.0,
        on_match.1,
        hls(ins),
        next.clone(),
    );
    next
}

/// `runicode.py` `_invalid_byte_2_of_3`.
fn build_invalid_byte_2_of_3_helper_graph(name: &str) -> PyGraph {
    let ins = vec![
        v("ordch1", LowLevelType::Signed),
        v("ordch2", LowLevelType::Signed),
        v("allow_surrogates", LowLevelType::Bool),
    ];
    let (graph, start) = new_graph(name, ins.clone(), LowLevelType::Bool);
    let returnblock = graph.returnblock.clone();
    let yes = || (vec![bool_const(true)], returnblock.clone());

    // ordch2 >> 6 != 0x2
    let e0 = blk(ins.clone());
    let not_cont = emit_not_cont_byte(&start, &ins[1]);
    branch(&start, not_cont, yes().0, yes().1, hls(&ins), e0.clone());
    // or (ordch1 == 0xe0 and ordch2 < 0xa0)
    let ed = emit_lead_bound(&e0, &ins, 0xE0, "int_lt", 0xA0, yes());
    // or (ordch1 == 0xed and ordch2 > 0x9f and not allow_surrogates)
    let surrogate = blk(ins.clone());
    let no = emit_lead_bound(
        &ed,
        &ins,
        0xED,
        "int_gt",
        0x9F,
        (hls(&ins), surrogate.clone()),
    );
    let forbidden = emit_un(
        &surrogate,
        "bool_not",
        hl(&ins[2]),
        "forbidden",
        LowLevelType::Bool,
    );
    ret(&surrogate, hl(&forbidden), returnblock.clone());
    ret(&no, bool_const(false), returnblock.clone());
    finish_named_graph(
        graph,
        name,
        &["ordch1", "ordch2", "allow_surrogates"],
        false,
    )
}

/// `runicode.py` `_invalid_byte_2_of_4`.
fn build_invalid_byte_2_of_4_helper_graph(name: &str) -> PyGraph {
    let ins = vec![
        v("ordch1", LowLevelType::Signed),
        v("ordch2", LowLevelType::Signed),
    ];
    let (graph, start) = new_graph(name, ins.clone(), LowLevelType::Bool);
    let returnblock = graph.returnblock.clone();
    let yes = || (vec![bool_const(true)], returnblock.clone());

    // ordch2 >> 6 != 0x2
    let f0 = blk(ins.clone());
    let not_cont = emit_not_cont_byte(&start, &ins[1]);
    branch(&start, not_cont, yes().0, yes().1, hls(&ins), f0.clone());
    // or (ordch1 == 0xf0 and ordch2 < 0x90)
    let f4 = emit_lead_bound(&f0, &ins, 0xF0, "int_lt", 0x90, yes());
    // or (ordch1 == 0xf4 and ordch2 > 0x8f)
    let no = emit_lead_bound(&f4, &ins, 0xF4, "int_gt", 0x8F, yes());
    ret(&no, bool_const(false), returnblock.clone());
    finish_named_graph(graph, name, &["ordch1", "ordch2"], false)
}

/// Funcptr constant of `_invalid_cont_byte`.
pub(crate) fn funcptr_invalid_cont_byte(rtyper: &RPythonTyper) -> Result<Hlvalue, TyperError> {
    let name = "_invalid_cont_byte";
    cached_helper_funcptr(
        rtyper,
        name,
        vec![LowLevelType::Signed],
        LowLevelType::Bool,
        move |_rtyper| Ok(build_invalid_cont_byte_helper_graph(name)),
    )
}

/// Funcptr constant of `_invalid_byte_2_of_3`.
pub(crate) fn funcptr_invalid_byte_2_of_3(rtyper: &RPythonTyper) -> Result<Hlvalue, TyperError> {
    let name = "_invalid_byte_2_of_3";
    cached_helper_funcptr(
        rtyper,
        name,
        vec![
            LowLevelType::Signed,
            LowLevelType::Signed,
            LowLevelType::Bool,
        ],
        LowLevelType::Bool,
        move |_rtyper| Ok(build_invalid_byte_2_of_3_helper_graph(name)),
    )
}

/// Funcptr constant of `_invalid_byte_2_of_4`.
pub(crate) fn funcptr_invalid_byte_2_of_4(rtyper: &RPythonTyper) -> Result<Hlvalue, TyperError> {
    let name = "_invalid_byte_2_of_4";
    cached_helper_funcptr(
        rtyper,
        name,
        vec![LowLevelType::Signed, LowLevelType::Signed],
        LowLevelType::Bool,
        move |_rtyper| Ok(build_invalid_byte_2_of_4_helper_graph(name)),
    )
}

/// `result.append(chr(lead | ((ch >> shift) & mask)))` for each entry.
fn emit_append_bytes(
    block: &BlockRef,
    append: &Hlvalue,
    result: &Variable,
    ch: &Variable,
    bytes: &[(i64, i64, i64)],
) {
    for &(lead, shift, mask) in bytes {
        let mut code = hl(ch);
        if shift != 0 {
            code = hl(&emit_int(block, "int_rshift", code, shift));
        }
        // The lead byte is `lead | (ch >> shift)`, with no mask.
        if mask != 0 {
            code = hl(&emit_int(block, "int_and", code, mask));
        }
        let code = emit_int(block, "int_or", code, lead);
        emit_append_chr(block, append, result, hl(&code));
    }
}

/// `result.append(chr(code))`.
fn emit_append_chr(block: &BlockRef, append: &Hlvalue, result: &Variable, code: Hlvalue) {
    let c = emit_un(block, "cast_int_to_char", code, "c", LowLevelType::Char);
    emit_direct_call(
        block,
        append.clone(),
        vec![hl(result), hl(&c)],
        "v",
        LowLevelType::Void,
    );
}

fn stringbuilder_append(rtyper: &RPythonTyper) -> Result<Hlvalue, TyperError> {
    let ll_append_char = StringBuilderRepr::ll_append_char(rtyper)?;
    Ok(Hlvalue::Constant(sub_helper_funcptr_constant(
        rtyper,
        &ll_append_char,
    )?))
}

/// `runicode.py` `_encodeUCS4`.
fn build_encode_ucs4_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
) -> Result<PyGraph, TyperError> {
    let append = stringbuilder_append(rtyper)?;
    let result = v("result", STRINGBUILDERPTR.clone());
    let ch = v("ch", LowLevelType::Signed);
    let (graph, start) = new_graph(name, vec![result.clone(), ch.clone()], LowLevelType::Void);
    emit_append_bytes(
        &start,
        &append,
        &result,
        &ch,
        &[
            (0xF0, 18, 0),
            (0x80, 12, 0x3F),
            (0x80, 6, 0x3F),
            (0x80, 0, 0x3F),
        ],
    );
    let none = crate::translator::rtyper::rtyper::constant_with_lltype(
        crate::flowspace::model::ConstValue::None,
        LowLevelType::Void,
    );
    ret(&start, none, graph.returnblock.clone());
    Ok(finish_named_graph(graph, name, &["result", "ch"], false))
}

/// `runicode.py` `unicode_encode_utf_8_elidable`
/// (`jit.elidable(unicode_encode_utf_8_impl)`).
///
/// Specialised on the one call `AbstractUnicodeRepr.ll_encode_utf8` makes,
/// the way annotating that call specialises it: `errors` is the constant
/// `'strict'` and `errorhandler` the constant
/// `default_unicode_error_encode` (Void, so not a low-level argument), whose
/// `'replace'` and `'ignore'` arms are then dead and which always raises.
/// `enforceargs(allow_surrogates=bool)` keeps that argument a variable.
fn build_unicode_encode_utf_8_elidable_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
) -> Result<PyGraph, TyperError> {
    let kind = StringKind::from_ptr(UNICODEPTR.clone())?;
    let ll_new = Hlvalue::Constant(sub_helper_funcptr_constant(
        rtyper,
        &StringBuilderRepr::ll_new(rtyper)?,
    )?);
    let ll_build = Hlvalue::Constant(sub_helper_funcptr_constant(
        rtyper,
        &StringBuilderRepr::ll_build(rtyper)?,
    )?);
    let append = stringbuilder_append(rtyper)?;
    let encode_ucs4 = cached_helper_funcptr(
        rtyper,
        "_encodeUCS4",
        vec![STRINGBUILDERPTR.clone(), LowLevelType::Signed],
        LowLevelType::Void,
        |rtyper| build_encode_ucs4_helper_graph(rtyper, "_encodeUCS4"),
    )?;

    let signed = |name: &str| v(name, LowLevelType::Signed);
    let s = v("s", UNICODEPTR.clone());
    let size = signed("size");
    let errors = v("errors", STRPTR.clone());
    let allow = v("allow_surrogates", LowLevelType::Bool);
    let (graph, start) = new_graph(
        name,
        vec![s.clone(), size.clone(), errors, allow.clone()],
        STRPTR.clone(),
    );
    let returnblock = graph.returnblock.clone();
    let exceptblock = graph.exceptblock.clone();

    let result = v("result", STRINGBUILDERPTR.clone());
    // Live across the loop.
    let c = vec![s.clone(), size.clone(), allow.clone(), result.clone()];
    let (pos, ch, ch2) = (signed("pos"), signed("ch"), signed("ch2"));
    let c_pos = [&c[..], &[pos.clone()]].concat();
    let c_ch = [&c_pos[..], &[ch.clone()]].concat();
    let c_ch2 = [&c_ch[..], &[ch2.clone()]].concat();

    // assert(size >= 0); result = StringBuilder(size)
    let new = blk(vec![s.clone(), size.clone(), allow.clone()]);
    let loop_ = blk(c_pos.clone());
    let size_ok = emit_cmp(&start, "int_ge", &size, 0);
    branch(
        &start,
        size_ok,
        hls(&[s.clone(), size.clone(), allow.clone()]),
        new.clone(),
        exception_args("AssertionError")?,
        exceptblock.clone(),
    );
    let builder = emit_direct_call(
        &new,
        ll_new,
        vec![hl(&size)],
        "result",
        STRINGBUILDERPTR.clone(),
    );
    goto(
        &new,
        vec![hl(&s), hl(&size), hl(&allow), hl(&builder), signed_const(0)],
        loop_.clone(),
    );

    // while pos < size:
    let body = blk(c_pos.clone());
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
        hls(&c_pos),
        body.clone(),
        vec![hl(&result)],
        done.clone(),
    );
    // return result.build()
    let built = emit_direct_call(&done, ll_build, vec![hl(&result)], "res", STRPTR.clone());
    ret(&done, hl(&built), returnblock);

    // ch = ord(s[pos]); pos += 1; if ch < 0x80:
    let ascii = blk(c_ch.clone());
    let not_ascii = blk(c_ch.clone());
    let item = emit_getitem(&kind, &body, &s, hl(&pos));
    let code = emit_ord(&kind, &body, item);
    let next = emit_int(&body, "int_add", hl(&pos), 1);
    let is_ascii = emit_cmp(&body, "int_lt", &code, 0x80);
    let args = with_args(&c, &[&next, &code]);
    branch(
        &body,
        is_ascii,
        args.clone(),
        ascii.clone(),
        args,
        not_ascii.clone(),
    );
    emit_append_chr(&ascii, &append, &result, hl(&ch));
    goto(&ascii, hls(&c_pos), loop_.clone());

    // elif ch < 0x0800:
    let two = blk(c_ch.clone());
    let wide = blk(c_ch.clone());
    let is_two = emit_cmp(&not_ascii, "int_lt", &ch, 0x0800);
    branch(
        &not_ascii,
        is_two,
        hls(&c_ch),
        two.clone(),
        hls(&c_ch),
        wide.clone(),
    );
    emit_append_bytes(
        &two,
        &append,
        &result,
        &ch,
        &[(0xC0, 6, 0), (0x80, 0, 0x3F)],
    );
    goto(&two, hls(&c_pos), loop_.clone());

    // else: if ch < 0x10000: ... else: _encodeUCS4(result, ch)
    let ucs2 = blk(c_ch.clone());
    let ucs4 = blk(c_ch.clone());
    let is_ucs2 = emit_cmp(&wide, "int_lt", &ch, 0x10000);
    branch(
        &wide,
        is_ucs2,
        hls(&c_ch),
        ucs2.clone(),
        hls(&c_ch),
        ucs4.clone(),
    );
    emit_direct_call(
        &ucs4,
        encode_ucs4.clone(),
        vec![hl(&result), hl(&ch)],
        "v",
        LowLevelType::Void,
    );
    goto(&ucs4, hls(&c_pos), loop_.clone());

    // if 0xD800 <= ch <= 0xDFFF:
    let below_dfff = blk(c_ch.clone());
    let surrogate = blk(c_ch.clone());
    let three = blk(c_ch.clone());
    let from_d800 = emit_cmp(&ucs2, "int_ge", &ch, 0xD800);
    branch(
        &ucs2,
        from_d800,
        hls(&c_ch),
        below_dfff.clone(),
        hls(&c_ch),
        three.clone(),
    );
    let to_dfff = emit_cmp(&below_dfff, "int_le", &ch, 0xDFFF);
    branch(
        &below_dfff,
        to_dfff,
        hls(&c_ch),
        surrogate.clone(),
        hls(&c_ch),
        three.clone(),
    );

    // if pos != size: ch2 = ord(s[pos])
    let has_next = blk(c_ch.clone());
    let isolated = blk(c_ch.clone());
    let not_last = emit_bin(
        &surrogate,
        "int_ne",
        hl(&pos),
        hl(&size),
        "not_last",
        LowLevelType::Bool,
    );
    branch(
        &surrogate,
        not_last,
        hls(&c_ch),
        has_next.clone(),
        hls(&c_ch),
        isolated.clone(),
    );
    let item = emit_getitem(&kind, &has_next, &s, hl(&pos));
    let code2 = emit_ord(&kind, &has_next, item);

    // if ((allow_surrogates or MAXUNICODE < 65536 or is_narrow_host()) and
    //     ch <= 0xDBFF and 0xDC00 <= ch2 <= 0xDFFF):
    let high = blk(c_ch2.clone());
    let low_min = blk(c_ch2.clone());
    let low_max = blk(c_ch2.clone());
    let combine = blk(c_ch2.clone());
    let args = with_args(&c_ch, &[&code2]);
    if sizeof_wchar_t() == 2 {
        goto(&has_next, args, high.clone());
    } else {
        branch(
            &has_next,
            allow.clone(),
            args,
            high.clone(),
            hls(&c_ch),
            isolated.clone(),
        );
    }
    let is_high = emit_cmp(&high, "int_le", &ch, 0xDBFF);
    branch(
        &high,
        is_high,
        hls(&c_ch2),
        low_min.clone(),
        hls(&c_ch),
        isolated.clone(),
    );
    let from_dc00 = emit_cmp(&low_min, "int_ge", &ch2, 0xDC00);
    branch(
        &low_min,
        from_dc00,
        hls(&c_ch2),
        low_max.clone(),
        hls(&c_ch),
        isolated.clone(),
    );
    let to_dfff = emit_cmp(&low_max, "int_le", &ch2, 0xDFFF);
    branch(
        &low_max,
        to_dfff,
        hls(&c_ch2),
        combine.clone(),
        hls(&c_ch),
        isolated.clone(),
    );

    // ch3 = ((ch - 0xD800) << 10 | (ch2 - 0xDC00)) + 0x10000
    // assert ch3 >= 0
    let ch3 = signed("ch3");
    let c_ch3 = [&c_pos[..], &[ch3.clone()]].concat();
    let pair = blk(c_ch3);
    let high_bits = emit_int(&combine, "int_sub", hl(&ch), 0xD800);
    let high_bits = emit_int(&combine, "int_lshift", hl(&high_bits), 10);
    let low_bits = emit_int(&combine, "int_sub", hl(&ch2), 0xDC00);
    let bits = emit_bin(
        &combine,
        "int_or",
        hl(&high_bits),
        hl(&low_bits),
        "bits",
        LowLevelType::Signed,
    );
    let code3 = emit_int(&combine, "int_add", hl(&bits), 0x10000);
    let nonneg = emit_cmp(&combine, "int_ge", &code3, 0);
    branch(
        &combine,
        nonneg,
        with_args(&c_pos, &[&code3]),
        pair.clone(),
        exception_args("AssertionError")?,
        exceptblock.clone(),
    );
    // pos += 1; _encodeUCS4(result, ch3); continue
    let after_pair = emit_int(&pair, "int_add", hl(&pos), 1);
    emit_direct_call(
        &pair,
        encode_ucs4,
        vec![hl(&result), hl(&ch3)],
        "v",
        LowLevelType::Void,
    );
    goto(&pair, with_args(&c, &[&after_pair]), loop_.clone());

    // if not allow_surrogates or nonconst.NonConstant(False): errorhandler()
    branch(
        &isolated,
        allow,
        hls(&c_ch),
        three.clone(),
        exception_args("UnicodeEncodeError")?,
        exceptblock,
    );
    emit_append_bytes(
        &three,
        &append,
        &result,
        &ch,
        &[(0xE0, 12, 0), (0x80, 6, 0x3F), (0x80, 0, 0x3F)],
    );
    goto(&three, hls(&c_pos), loop_);

    Ok(finish_named_graph(
        graph,
        name,
        &["s", "size", "errors", "allow_surrogates"],
        true,
    ))
}

/// `runicode.py` `unicode_encode_utf_8_elidable`.
pub(crate) fn unicode_encode_utf_8_elidable(
    rtyper: &RPythonTyper,
) -> Result<LowLevelFunction, TyperError> {
    let name = "unicode_encode_utf_8_elidable";
    rtyper.lowlevel_helper_function_with_builder(
        name.to_string(),
        vec![
            UNICODEPTR.clone(),
            LowLevelType::Signed,
            STRPTR.clone(),
            LowLevelType::Bool,
        ],
        STRPTR.clone(),
        move |rtyper, _args, _result| {
            build_unicode_encode_utf_8_elidable_helper_graph(rtyper, name)
        },
    )
}
