//! RPython `rpython/rlib/runicode.py` — the UTF-8 codec functions that
//! `''.decode('utf-8')` / `u''.encode('utf-8')` reach.
//!
//! `SOURCE` holds their RPython source. The module object built from it is
//! what `annotator/unaryop.rs` and the helpers of `rtyper/rstr.rs` call.

use std::sync::LazyLock;

use crate::flowspace::model::{ConstValue, HOST_ENV, HostObject};
use crate::tool::sourcetools::SourceModule;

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

/// The UTF-8 codec functions. `b''` spells a byte string and `u''` a unicode
/// string; `sys.maxunicode` is the global `SYS_MAXUNICODE`. [`MODULE`] binds
/// the other globals and applies the decorators.
///
/// The text lives in this file rather than a `.py` beside it because the
/// prepass cache key covers the `.rs` files of this crate.
const SOURCE: &str = r#"
def is_narrow_host():
    return not we_are_translated() and SYS_MAXUNICODE == 0xFFFF

def default_unicode_error_decode(errors, encoding, msg, s,
                                 startingpos, endingpos):
    assert endingpos >= 0
    if errors == b'replace':
        return u'\ufffd', endingpos
    if errors == b'ignore':
        return u'', endingpos
    raise UnicodeDecodeError(encoding, s, startingpos, endingpos, msg)

def default_unicode_error_encode(errors, encoding, msg, u,
                                 startingpos, endingpos):
    assert endingpos >= 0
    if errors == b'replace':
        return u'?', None, endingpos
    if errors == b'ignore':
        return u'', None, endingpos
    raise UnicodeEncodeError(encoding, u, startingpos, endingpos, msg)

def _invalid_cont_byte(ordch):
    return ordch>>6 != 0x2    # 0b10

def _invalid_byte_2_of_3(ordch1, ordch2, allow_surrogates):
    return (ordch2>>6 != 0x2 or    # 0b10
            (ordch1 == 0xe0 and ordch2 < 0xa0)
            # surrogates shouldn't be valid UTF-8!
            or (ordch1 == 0xed and ordch2 > 0x9f and not allow_surrogates))

def _invalid_byte_2_of_4(ordch1, ordch2):
    return (ordch2>>6 != 0x2 or    # 0b10
            (ordch1 == 0xf0 and ordch2 < 0x90) or
            (ordch1 == 0xf4 and ordch2 > 0x8f))

# NOTE: this is a slightly fixed algorithm when compared with
# CPython2's.  It is closer to CPython3's.  See comments in
# test_invalid_cb_for_3bytes_seq().
def str_decode_utf_8_impl(s, size, errors, final, errorhandler,
                          allow_surrogates):
    if size == 0:
        return u'', 0

    result = UnicodeBuilder(size)
    pos = 0
    while pos < size:
        ordch1 = ord(s[pos])
        # fast path for ASCII
        # XXX maybe use a while loop here
        if ordch1 < 0x80:
            result.append(unichr(ordch1))
            pos += 1
            continue

        n = ord(_utf8_code_length[ordch1 - 0x80])
        if pos + n > size:
            if not final:
                break
            # argh, this obscure block of code is mostly a copy of
            # what follows :-(
            charsleft = size - pos - 1 # either 0, 1, 2
            # note: when we get the 'unexpected end of data' we need
            # to care about the pos returned; it can be lower than size,
            # in case we need to continue running this loop
            if not charsleft:
                # there's only the start byte and nothing else
                r, pos = errorhandler(errors, b'utf8',
                                      b'unexpected end of data',
                                      s, pos, pos+1)
                result.append(r)
                continue
            ordch2 = ord(s[pos+1])
            if n == 3:
                # 3-bytes seq with only a continuation byte
                if _invalid_byte_2_of_3(ordch1, ordch2, allow_surrogates):
                    # second byte invalid, take the first and continue
                    r, pos = errorhandler(errors, b'utf8',
                                          b'invalid continuation byte',
                                          s, pos, pos+1)
                    result.append(r)
                    continue
                else:
                    # second byte valid, but third byte missing
                    r, pos = errorhandler(errors, b'utf8',
                                      b'unexpected end of data',
                                      s, pos, pos+2)
                    result.append(r)
                    continue
            elif n == 4:
                # 4-bytes seq with 1 or 2 continuation bytes
                if _invalid_byte_2_of_4(ordch1, ordch2):
                    # second byte invalid, take the first and continue
                    r, pos = errorhandler(errors, b'utf8',
                                          b'invalid continuation byte',
                                          s, pos, pos+1)
                    result.append(r)
                    continue
                elif charsleft == 2 and _invalid_byte_3_of_4(ord(s[pos+2])):
                    # third byte invalid, take the first two and continue
                    r, pos = errorhandler(errors, b'utf8',
                                          b'invalid continuation byte',
                                          s, pos, pos+2)
                    result.append(r)
                    continue
                else:
                    # there's only 1 or 2 valid cb, but the others are missing
                    r, pos = errorhandler(errors, b'utf8',
                                      b'unexpected end of data',
                                      s, pos, pos+charsleft+1)
                    result.append(r)
                    continue
            raise AssertionError("unreachable")

        if n == 0:
            r, pos = errorhandler(errors, b'utf8',
                                  b'invalid start byte',
                                  s, pos, pos+1)
            result.append(r)

        elif n == 1:
            assert 0, "ascii should have gone through the fast path"

        elif n == 2:
            ordch2 = ord(s[pos+1])
            if _invalid_byte_2_of_2(ordch2):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+1)
                result.append(r)
                continue
            # 110yyyyy 10zzzzzz -> 00000000 00000yyy yyzzzzzz
            result.append(unichr(((ordch1 & 0x1F) << 6) +    # 0b00011111
                                 (ordch2 & 0x3F)))           # 0b00111111
            pos += 2

        elif n == 3:
            ordch2 = ord(s[pos+1])
            ordch3 = ord(s[pos+2])
            if _invalid_byte_2_of_3(ordch1, ordch2, allow_surrogates):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+1)
                result.append(r)
                continue
            elif _invalid_byte_3_of_3(ordch3):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+2)
                result.append(r)
                continue
            # 1110xxxx 10yyyyyy 10zzzzzz -> 00000000 xxxxyyyy yyzzzzzz
            result.append(unichr(((ordch1 & 0x0F) << 12) +     # 0b00001111
                                 ((ordch2 & 0x3F) << 6) +      # 0b00111111
                                 (ordch3 & 0x3F)))             # 0b00111111
            pos += 3

        elif n == 4:
            ordch2 = ord(s[pos+1])
            ordch3 = ord(s[pos+2])
            ordch4 = ord(s[pos+3])
            if _invalid_byte_2_of_4(ordch1, ordch2):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+1)
                result.append(r)
                continue
            elif _invalid_byte_3_of_4(ordch3):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+2)
                result.append(r)
                continue
            elif _invalid_byte_4_of_4(ordch4):
                r, pos = errorhandler(errors, b'utf8',
                                      b'invalid continuation byte',
                                      s, pos, pos+3)
                result.append(r)
                continue
            # 11110www 10xxxxxx 10yyyyyy 10zzzzzz -> 000wwwxx xxxxyyyy yyzzzzzz
            c = (((ordch1 & 0x07) << 18) +      # 0b00000111
                 ((ordch2 & 0x3F) << 12) +      # 0b00111111
                 ((ordch3 & 0x3F) << 6) +       # 0b00111111
                 (ordch4 & 0x3F))               # 0b00111111
            if c <= MAXUNICODE:
                result.append(UNICHR(c))
            else:
                # compute and append the two surrogates:
                # translate from 10000..10FFFF to 0..FFFF
                c -= 0x10000
                # high surrogate = top 10 bits added to D800
                result.append(unichr(0xD800 + (c >> 10)))
                # low surrogate = bottom 10 bits added to DC00
                result.append(unichr(0xDC00 + (c & 0x03FF)))
            pos += 4

    return result.build(), pos

def _encodeUCS4(result, ch):
    # Encode UCS4 Unicode ordinals
    result.append((chr((0xf0 | (ch >> 18)))))
    result.append((chr((0x80 | ((ch >> 12) & 0x3f)))))
    result.append((chr((0x80 | ((ch >> 6) & 0x3f)))))
    result.append((chr((0x80 | (ch & 0x3f)))))

def unicode_encode_utf_8_impl(s, size, errors, errorhandler,
                              allow_surrogates=False):
    assert(size >= 0)
    result = StringBuilder(size)
    pos = 0
    while pos < size:
        ch = ord(s[pos])
        pos += 1
        if ch < 0x80:
            # Encode ASCII
            result.append(chr(ch))
        elif ch < 0x0800:
            # Encode Latin-1
            result.append(chr((0xc0 | (ch >> 6))))
            result.append(chr((0x80 | (ch & 0x3f))))
        else:
            # Encode UCS2 Unicode ordinals
            if ch < 0x10000:
                # Special case: check for high surrogate
                if 0xD800 <= ch <= 0xDFFF:
                    if pos != size:
                        ch2 = ord(s[pos])
                        # Check for low surrogate and combine the two to
                        # form a UCS4 value
                        if ((allow_surrogates or MAXUNICODE < 65536
                             or is_narrow_host()) and
                            ch <= 0xDBFF and 0xDC00 <= ch2 <= 0xDFFF):
                            ch3 = ((ch - 0xD800) << 10 | (ch2 - 0xDC00)) + 0x10000
                            assert ch3 >= 0
                            pos += 1
                            _encodeUCS4(result, ch3)
                            continue
                    # note: if the program only ever calls this with
                    # allow_surrogates=True, then we'll never annotate
                    # the following block of code, and errorhandler()
                    # will never be called.  This causes RPython
                    # problems.  Avoid it with the nonconst hack.
                    if not allow_surrogates or nonconst.NonConstant(False):
                        ru, rs, pos = errorhandler(errors, b'utf8',
                                                   b'surrogates not allowed',
                                                   s, pos-1, pos)
                        if rs is not None:
                            # py3k only
                            result.append(rs)
                            continue
                        for ch in ru:
                            if ord(ch) < 0x80:
                                result.append(chr(ord(ch)))
                            else:
                                errorhandler(b'strict', b'utf8',
                                             b'surrogates not allowed',
                                             s, pos-1, pos)
                        continue
                    # else: Fall through and handles isolated high surrogates
                result.append((chr((0xe0 | (ch >> 12)))))
                result.append((chr((0x80 | ((ch >> 6) & 0x3f)))))
                result.append((chr((0x80 | (ch & 0x3f)))))
            else:
                _encodeUCS4(result, ch)
    return result.build()
"#;

/// `rpython/rlib/runicode.py`, holding the UTF-8 codec functions.
static MODULE: LazyLock<HostObject> = LazyLock::new(|| {
    let global = |module: &str, name: &str| {
        let value = HOST_ENV
            .import_module(module)
            .and_then(|module| module.module_get(name))
            .unwrap_or_else(|| panic!("{module}.{name}"));
        ConstValue::HostObject(value)
    };
    let builtin = |name: &str| {
        ConstValue::HostObject(
            HOST_ENV
                .lookup_builtin(name)
                .unwrap_or_else(|| panic!("builtin {name}")),
        )
    };
    let maxunicode = ConstValue::Int(i64::from(u32::from(char::MAX)));
    let nonconst = HOST_ENV
        .import_module("rpython.rlib.nonconst")
        .expect("rpython.rlib.nonconst");

    let mut source = SourceModule::new("rpython.rlib.runicode", "rlib/runicode.py", SOURCE);
    source.bind("SYS_MAXUNICODE", maxunicode.clone());
    source.bind("nonconst", ConstValue::HostObject(nonconst));
    source.bind(
        "we_are_translated",
        global("rpython.rlib.objectmodel", "we_are_translated"),
    );
    for name in ["StringBuilder", "UnicodeBuilder"] {
        source.bind(name, global("rpython.rlib.rstring", name));
    }
    source.bind("MAXUNICODE", maxunicode);
    // `MAXUNICODE > sys.maxunicode` is false.
    source.bind("UNICHR", builtin("unichr"));
    source.bind("_utf8_code_length", ConstValue::byte_str(UTF8_CODE_LENGTH));

    let module = HostObject::new_module("rpython.rlib.runicode");
    module.module_set("UNICHR", HOST_ENV.lookup_builtin("unichr").expect("unichr"));
    source.def("is_narrow_host", |_| ());
    for name in [
        "default_unicode_error_decode",
        "default_unicode_error_encode",
    ] {
        module.module_set(name, source.def(name, |_| ()));
    }
    let invalid_cont_byte = source.def("_invalid_cont_byte", |_| ());
    for name in [
        "_invalid_byte_2_of_2",
        "_invalid_byte_3_of_3",
        "_invalid_byte_3_of_4",
        "_invalid_byte_4_of_4",
    ] {
        source.bind(name, ConstValue::HostObject(invalid_cont_byte.clone()));
        module.module_set(name, invalid_cont_byte.clone());
    }
    // @enforceargs(allow_surrogates=bool)
    let invalid_byte_2_of_3 = source.def("_invalid_byte_2_of_3", |func| {
        func._annenforceargs_ = Some(vec![ConstValue::None, ConstValue::None, builtin("bool")]);
    });
    module.module_set("_invalid_byte_2_of_3", invalid_byte_2_of_3);
    module.module_set(
        "_invalid_byte_2_of_4",
        source.def("_invalid_byte_2_of_4", |_| ()),
    );
    source.def("_encodeUCS4", |_| ());
    // jit.elidable(func_with_new_name(str_decode_utf_8_impl, ...))
    let decode = source.def("str_decode_utf_8_impl", |func| {
        func.name = "str_decode_utf_8_elidable".to_string();
        func._elidable_function_ = true;
    });
    module.module_set("str_decode_utf_8_elidable", decode);
    // jit.elidable(enforceargs(s=unicode, allow_surrogates=bool)(
    //     func_with_new_name(unicode_encode_utf_8_impl, ...)))
    let encode = source.def("unicode_encode_utf_8_impl", |func| {
        func.name = "unicode_encode_utf_8_elidable".to_string();
        func._elidable_function_ = true;
        func._annenforceargs_ = Some(vec![
            builtin("unicode"),
            ConstValue::None,
            ConstValue::None,
            ConstValue::None,
            builtin("bool"),
        ]);
    });
    module.module_set("unicode_encode_utf_8_elidable", encode);
    module
});

/// The `rpython.rlib.runicode` module object.
pub(crate) fn module() -> &'static HostObject {
    &MODULE
}

/// A function of `rpython.rlib.runicode`.
pub(crate) fn function(name: &str) -> HostObject {
    MODULE
        .module_get(name)
        .unwrap_or_else(|| panic!("no runicode.{name}"))
}
