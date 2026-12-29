# cpyext-fixture: cpyext_unicode
# cpyext-expect: cpyext-unicode-ok

# End-to-end check for the canonical `str` representation an extension reads
# and writes: the kind/data pair, the read and write macros, and the
# allocate-then-fill shape `PyUnicode_New` exists for.

import sys

import cpyext_unicode as u

assert (u.ONE_BYTE, u.TWO_BYTE, u.FOUR_BYTE) == (1, 2, 4)

# ── the width a string reports is the narrowest that holds it ──────────
# (kind, is_ascii, max_char_value, length)
assert u.shape('') == (1, 1, 0x7f, 0), u.shape('')
assert u.shape('abc') == (1, 1, 0x7f, 3), u.shape('abc')
assert u.shape('naïve') == (1, 0, 0xff, 5), u.shape('naïve')
assert u.shape('こんにちは') == (2, 0, 0xffff, 5), u.shape('こんにちは')
assert u.shape('\U0001f363') == (4, 0, 0x10ffff, 1), u.shape('\U0001f363')
# A surrogate pair is two code points in the source and one string of two.
assert u.shape('a\U0001f363') == (4, 0, 0x10ffff, 2), u.shape('a\U0001f363')

# ── the typed data casts agree with PyUnicode_READ_CHAR ────────────────
assert u.first_point('abc') == ord('a')
assert u.first_point('ïve') == ord('ï')
assert u.first_point('こ') == ord('こ')
assert u.first_point('\U0001f363') == 0x1f363

# ── allocate, fill, hand back: the result is an ordinary str ───────────
escaped = u.escape('a<b')
assert escaped == 'a&lt;b', escaped
assert type(escaped) is str
assert u.escape('<<') == '&lt;&lt;'
# The output keeps the width the input needed, whatever the escape adds.
assert u.escape('こ<ん') == 'こ&lt;ん', u.escape('こ<ん')
assert u.shape(u.escape('こ<ん')) == (2, 0, 0xffff, 6)
assert u.escape('\U0001f363<') == '\U0001f363&lt;'
assert u.shape(u.escape('\U0001f363<')) == (4, 0, 0x10ffff, 5)
# Nothing to escape: the argument itself comes back.
plain = 'no markup here'
assert u.escape(plain) is plain
# A long input takes the same path.
big = 'x' * 5000 + '<' + 'y' * 5000
assert u.escape(big) == 'x' * 5000 + '&lt;' + 'y' * 5000
# The written string is a str in every way, not just by value.
assert u.escape('a<b').upper() == 'A&LT;B'
assert len(u.escape('a<b')) == 6
assert {u.escape('a<b'): 1}['a&lt;b'] == 1

# ── the entry-point spellings of the same read and write ───────────────
assert u.reverse('abc') == 'cba'
assert u.reverse('こんにちは') == 'はちにんこ'
assert u.reverse('a\U0001f363b') == 'b\U0001f363a'
assert u.reverse('') == ''

# ── a new string handed to another entry point, not returned ───────────
# Its value is built where it first crosses back into the interpreter, so
# the pair below is an ordinary dict entry.
assert u.pairs() == {'kk': 'あああ'}, u.pairs()
assert u.join('ab') == 'ab\U0001f363\U0001f363', u.join('ab')
assert u.shape(u.join('ab')) == (4, 0, 0x10ffff, 4)

# ── an empty allocation, and the argument checks ───────────────────────
assert u.empty() == ''
assert u.out_of_range() is True
refused = ('TypeError', 'bad argument type for built-in operation')
assert u.rejects(b'abc') == (
    ('SystemError', 'Negative size passed to PyUnicode_New'),
    ('SystemError', 'invalid maximum character passed to PyUnicode_New'),
    refused,
), u.rejects(b'abc')

try:
    u.escape(b'bytes')
except TypeError:
    pass
else:
    raise AssertionError('escape() accepted a non-str')

# ── a write is measured against the width the string was made with ─────
assert u.new_and_write(3, 0x7f, 0x41) == 'Axx'
assert u.new_and_write(3, 0xff, 0xff) == '\u00ffxx'
assert u.new_and_write(3, 0xffff, 0xffff) == '\uffffxx'
assert u.new_and_write(3, 0x10ffff, 0x1f363) == '\U0001f363xx'
# A surrogate is a code point a str holds, so it is written like any other.
# The width asked for is the one that holds it: a string wider than its
# contents need is not the string the same text spells.
assert u.new_and_write(3, 0xffff, 0xd800) == '\ud800xx'
for maxchar, value in [
    (0x7f, 0xff), (0x7f, 0x1f363), (0xff, 0x100),
    (0xffff, 0x10000), (0x10ffff, 0x110000),
]:
    try:
        u.new_and_write(3, maxchar, value)
    except ValueError as error:
        assert str(error) == 'character out of range', (maxchar, value, error)
    else:
        raise AssertionError(f'wrote {value:#x} into a string of {maxchar:#x}')

# ── a unit that is no code point is not a string's ──────────────────────
assert u.new_and_store(3, 0x10ffff, 0x10ffff) == '\U0010ffffxx'
assert u.new_and_store(3, 0x10ffff, 0xd800) == '\ud800xx'
assert u.new_in_list(3, 0x10ffff, 0xd800) == ['\ud800xx']
assert u.new_in_tuple(3, 0x10ffff, 0xd800) == ('\ud800xx',)
# A list keeps the references C put in it, so an item is not a value before it
# is read as one, whatever reads it.
def reader(source):
    code = compile(source, source, 'exec')
    def read(*args):
        exec(code, {'l': u.new_in_list(*args)})
    read.__name__ = source
    return read
readers = [reader(source) for source in (
    'l[0]', 'l[-1]', 'l[:]', 'l.pop()', 'l.pop(0)', 'l.append(1)', 'l.insert(0, 1)',
    'l.extend([1])', 'l.extend([])', 'l += []', 'l *= 0', 'l *= 1', '[1].extend(l)', 'l.reverse()', 'l.sort()', 'l.sort(key=id)',
    'l.sort(reverse=True)', 'l.index(1)', 'l.count(1)', 'l.remove(1)', 'l.copy()',
    'del l[0]', 'del l[:]', 'del l[::2]', 'l[0:0] = [1]', 'x = [1, 2]; x[::2] = l',
    'l + [1]', '[1] + l', 'l * 2', "l == ['x']", "'x' in l", 'list(l)', 'tuple(l)',
    'repr(l)', "''.join(l)", "b''.join(l)", 'dict([l])', 'x, = l', 'x, *y = l',
    'print(*l)', 'for x in l: pass', 'next(reversed(l))', 'next(enumerate(l))',
    'match l:\n case [x]: pass', 'import gc; gc.get_referents(l)',
    'import marshal; marshal.dumps(l)', 'import marshal; marshal.dumps([l], allow_code=False)',
    'list[l]', "e = ValueError(); e.__notes__ = l; e.add_note('note')",
    'import ctypes; ctypes.CFUNCTYPE(None)(print).argtypes = l',
    "import ctypes; type('S', (ctypes.Structure,), {'_fields_': l})",
)]
# The fields of a structure stay the list the class was made with.
def changed_fields(*args):
    import ctypes
    fields = [('x', ctypes.c_int)]
    S = type('S', (ctypes.Structure,), {'_fields_': fields})
    u.store_in_list(fields, *args)
    memoryview(S())
readers.append(changed_fields)
# An iterator the item stopped has not reached the end of the list.
for make in (iter, reversed, enumerate):
    it = make(u.new_in_list(3, 0x10ffff, 0x110000))
    for _ in range(2):
        try:
            next(it)
        except (ValueError, UnicodeDecodeError):
            pass
        else:
            raise AssertionError(f'{make} read the item')
# What drops the items without reading them has nothing to raise.
for source in ('l.clear()', 'l.__init__()', 'l[0] = 1', 'len(l)', 'bool(l)',
               'import gc; gc.get_referrers(l)'):
    exec(source, {'l': u.new_in_list(3, 0x10ffff, 0x110000)})
# Neither argument of a call hides what the other raises, and only the length
# is asked for before the object is.
refused_length = u.list_calls('size', 0x110000)
assert refused_length == SystemError, refused_length
for call in ('append to', 'append', 'append to None', 'extend by', 'set a slice to'):
    raised = u.list_calls(call, 0x110000)
    assert issubclass(raised, ValueError), (call, raised)
assert u.list_calls('append to', ord('x')) == SystemError
for build, value in [
    (build, value)
    for build in (u.new_and_store, u.new_in_tuple, *readers)
    for value in (0x110000, 0xffffffff)
]:
    try:
        build(3, 0x10ffff, value)
    except UnicodeDecodeError as error:
        assert sys.platform == 'win32', error
        assert (error.encoding, error.start, error.end, error.reason) == (
            'utf32', 0, 12, 'codepoint not in range(0x110000)'), error
        assert len(error.object) == 12, error.object
    except ValueError as error:
        assert sys.platform != 'win32', error
        assert str(error) == (
            f'character U+{value:x} is not in range [U+0000; U+10ffff]'), error
    else:
        raise AssertionError(f'{build.__name__}: {value:#x} became a character')

# ── neither accessor takes anything but a string ───────────────────────
assert u.not_a_string(b'abc') == (refused, refused), u.not_a_string(b'abc')
# A string the interpreter holds is not written to behind its back.
for used in ('abc', 'h\xe9ld', '\u3053\u3093'):
    before = list(used)
    try:
        u.write_used(used)
    except SystemError as error:
        assert str(error) == 'Cannot modify a string currently used', error
    else:
        raise AssertionError('a string in use was written to')
    assert list(used) == before and u.view(used)[2] == [ord(c) for c in before]
assert u.not_a_string(3) == (refused, refused)
class Derived(str):
    pass
assert u.write_shared(Derived('abc')) == (
    ('SystemError', 'Cannot modify a string currently used'), refused)

# ── a count of nothing names no buffer, but the kind is still checked ───
rows, refused_kind = u.from_nothing()
assert rows == ['', '', '', ''], rows
assert refused_kind == ('SystemError', 'invalid kind'), refused_kind

# ── the fields a mirror carries ─────────────────────────────────────────
import gc

class Kind(str):
    pass

texts = ['', 'abc', 'a\0b', 'na\xefve', '\xff' * 40, '\u3053\u3093', '\uffff\0x',
         'a\U0001f363', 'x' * 5000, '\u3042' * 3000]
for text in texts:
    width = max(map(ord, text), default=0)
    kind = 1 if width < 0x100 else 2 if width < 0x10000 else 4
    expected = (kind, int(width < 0x80), [ord(c) for c in text], text.encode())
    for value in (text, Kind(text)):
        assert u.view(value) == expected, (type(value), text[:9])
        assert u.shape(value)[3] == len(text)
        assert u.view(value) == expected
for bad in ('\ud800', 'ab\udfff\U0001f363'):
    # A lone surrogate is a code point like any other and has no UTF-8 form.
    assert u.shape(bad)[3] == len(bad) and u.first_point(bad) == ord(bad[0])
    for _ in range(2):
        try:
            u.view(bad)
        except UnicodeEncodeError:
            pass
        else:
            raise AssertionError('a surrogate was encoded')

# Both addresses hold for as long as the object does, whatever the collector
# moves meanwhile.
held = ['held by the list', 'h\xe9ld', '\u3053\u3093', Kind('held too'), Kind('h\xe9ld')]
before = [u.addresses(value) for value in held]
assert [entry[2] for entry in before] == [1, 1, 0, 0, 0], before
for _ in range(3):
    junk = ['%d junk' % i for i in range(2000)]
    gc.collect()
    assert [u.addresses(value) for value in held] == before
del junk

# ── a string tp_alloc hands out ─────────────────────────────────────────
for init in (0, 1, 2):
    for tp in (str, Kind):
        for data in (b'', b'plain', b'caf\xe9'):
            made = u.alloc(tp, data, init)
            assert type(made) is tp, (tp, type(made))
            assert made == data.decode('latin-1'), (tp, made)
            assert hash(made) == hash(data.decode('latin-1'))
            assert u.view(made)[2] == list(data), made
made.note = 'kept'
assert made.note == 'kept'

# ── a string read by its own deallocator, and one never read ───────────
Dying = u.dying_type()
for text in ('payload', 'p\xe9y', '\u3053\u3093'):
    gone = Dying(text)
    assert u.view(gone)[3] == text.encode()
    del gone
    for _ in range(3):
        gc.collect()
    assert u.dying_seen() == (text.encode(), ord(text[0])), text
u.unread()
for nitems in (0, 1, 5, 4000):
    assert u.owning(nitems) == (nitems, 'ab', 1, 1), nitems

print('cpyext-unicode-ok')
