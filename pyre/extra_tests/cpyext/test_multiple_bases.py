# cpyext-fixture: cpyext_multiple_bases
# cpyext-expect: cpyext-multiple-bases-ok

# C types with more than one base, and Python classes that list a plain class
# before a C type with fields of its own. The base whose layout a class extends
# is the one that carries the C fields, wherever it stands in `__bases__`:
# taking the first one would allocate a block too small for the fields.

import cpyext_multiple_bases as m


def eq(name, got, want):
    assert got == want, '%s: got %r, want %r' % (name, got, want)


def raises(name, exc, message, f):
    try:
        f()
    except exc as e:
        eq(name, str(e), message)
    else:
        raise AssertionError('%s: %s not raised' % (name, exc.__name__))


def names(types):
    return [t.__name__ for t in types]


SIZED = m.describe(m.Sized)[2]
CONFLICT = 'multiple bases have instance lay-out conflict'

# A type readied without a `tp_base` derives from `object`, and says so.
eq('tp_base default', m.describe(m.Sized)[:2], (object, (object,)))


# ── Python classes over a C type ───────────────────────────────────────

class Mixin:
    pass


class MixinFirst(Mixin, m.Sized):
    pass


class MixinLast(m.Sized, Mixin):
    pass


class Deeper(MixinFirst):
    def __init__(self):
        self.extra = 33


for cls in MixinFirst, MixinLast:
    eq(cls.__name__ + ' __base__', cls.__base__, m.Sized)
    eq(cls.__name__ + ' tp_base', m.describe(cls)[0], m.Sized)
    assert m.describe(cls)[2] >= SIZED, cls
    kept = [cls() for _ in range(200)]
    for x in kept:
        eq(cls.__name__ + ' fields', (x.first, x.second), (11, 22))

eq('Deeper __base__', Deeper.__base__, MixinFirst)
d = Deeper()
eq('Deeper fields', (d.first, d.second, d.extra), (11, 22, 33))


class PlainFirst(m.Plain, m.Sized):
    pass


eq('PlainFirst __base__', PlainFirst.__base__, m.Sized)
eq('PlainFirst mro', names(PlainFirst.__mro__),
   ['PlainFirst', 'Plain', 'Sized', 'object'])
p = PlainFirst()
eq('PlainFirst', (p.first, p.second, p.greet(), repr(p)),
   (11, 22, 'plain', '<plain repr>'))

# Two unrelated types with fields cannot share one block.
raises('class conflict', TypeError, CONFLICT,
       lambda: type('X', (m.Sized, m.OtherSized), {}))

# Two types that add nothing to `Sized` do share its block.
left, right = m.from_argument(m.Sized), m.from_argument(m.Sized)
x = type('X', (left, right), {})()
eq('two empty subclasses', (x.first, x.second), (11, 22))

# A type without `Py_TPFLAGS_BASETYPE` is no base, wherever it stands.
FINAL = "type 'cpyext_multiple_bases.Final' is not an acceptable base type"
for bases in (m.Final,), (m.Final, m.Sized), (m.Sized, m.Final):
    raises('class over %s' % names(bases), TypeError, FINAL,
           lambda: type('X', bases, {}))
    raises('spec over %s' % names(bases), TypeError, FINAL,
           lambda: m.from_argument(bases))


# ── a static type that fills in `tp_bases` ─────────────────────────────

eq('Both', m.describe(m.Both), (m.Sized, (m.Sized, m.Plain), SIZED))
eq('Both __bases__', m.Both.__bases__, (m.Sized, m.Plain))
eq('Both mro', names(m.Both.__mro__), ['Both', 'Sized', 'Plain', 'object'])
b = m.Both()
eq('Both fields', (b.first, b.second), (11, 22))
eq('Both inherits a method of its second base', b.greet(), 'plain')
eq('Both inherits a slot of its second base', repr(b), '<plain repr>')
assert isinstance(b, m.Plain)
for base in m.Sized, m.Plain:
    assert m.Both in base.__subclasses__(), base

# A type that could not be made ready says why each time it is tried, also after
# it was tried as the base of another type.
for ready in m.ready_broken_child, m.ready_broken, m.ready_broken:
    raises(ready.__name__, TypeError, 'duplicate base class Sized', ready)


# ── the bases of a spec ────────────────────────────────────────────────

for make in m.from_argument, m.from_slot:
    name = make.__name__
    t = make((m.Plain, m.Sized))
    eq(name, m.describe(t), (m.Sized, (m.Plain, m.Sized), SIZED))
    eq(name + ' mro', names(t.__mro__), ['Derived', 'Plain', 'Sized', 'object'])
    x = t()
    eq(name + ' instance', (x.first, x.second, x.greet(), repr(x)),
       (11, 22, 'plain', '<plain repr>'))
    assert t in m.Plain.__subclasses__()

    raises(name + ' conflict', TypeError, CONFLICT,
           lambda: make((m.Sized, m.OtherSized)))
    raises(name + ' not a type', TypeError, "bases must be types; got 'int'",
           lambda: make((m.Sized, 3)))
    raises(name + ' duplicate', TypeError, 'duplicate base class Sized',
           lambda: make((m.Sized, m.Sized)))
    raises(name + ' no order', TypeError,
           'Cannot create a consistent method resolution order (MRO) for '
           'bases object, Sized',
           lambda: make((object, m.Sized)))
    raises(name + ' final base', TypeError,
           "type 'bool' is not an acceptable base type",
           lambda: make((bool,)))

# `Py_tp_base` takes a tuple as well, and refuses what is not a type.
eq('base slot', m.from_base_slot(m.Sized).__bases__, (m.Sized,))
eq('base slot with a tuple', m.from_base_slot((m.Plain, m.Sized)).__bases__,
   (m.Plain, m.Sized))
raises('base slot with None', TypeError, "bases must be types; got 'NoneType'",
       lambda: m.from_base_slot(None))
raises('base slot with a string', TypeError, "bases must be types; got 'str'",
       lambda: m.from_base_slot('a string'))

# One type stands for a tuple of one, and the argument wins over the slot.
eq('a single base', m.from_argument(m.Sized).__bases__, (m.Sized,))
eq('argument over slot',
   m.from_argument_and_slot((m.Sized,), (m.Plain,)).__bases__, (m.Sized,))

# A slot comes from the first class of the MRO that defines it. `Sized` has the
# `tp_repr` of `object`, which must not hide the one of `Plain`.
for bases in (m.Plain,), (m.Plain, m.Sized), (m.Sized, m.Plain):
    t = m.from_argument(bases)
    eq('slots of Plain through %s' % names(bases), m.plain_slots(t), (True, True))
    eq('index through %s' % names(bases), [10, 20, 30, 40, 50, 60, 70, 80][t()], 80)
# A static type has no number suite of its own to copy `nb_index` into.
eq('slots of Both', m.plain_slots(m.Both), (True, False))
eq('slots of Sized', m.plain_slots(m.Sized), (False, False))

# So do the slots that allocate, set up and free an instance. The attribute
# hooks are those of the first base, even when it has them from `object`. A
# spec without a `tp_dealloc` gets one from the runtime, so it is left out.
BUILD = ['tp_alloc', 'tp_free', 'tp_init']
ATTRIBUTES = ['tp_getattro', 'tp_setattro']
eq('hooks of Hooks', m.hooks_slots(m.Hooks), ['tp_dealloc'] + BUILD + ATTRIBUTES)
eq('hooks of SizedHooks', m.hooks_slots(m.SizedHooks), ['tp_dealloc'] + BUILD)
for bases, want in (
    ((m.Hooks,), BUILD + ATTRIBUTES),
    ((m.Hooks, m.Sized), BUILD + ATTRIBUTES),
    ((m.Sized, m.Hooks), BUILD),
    ((m.Plain, m.Hooks), BUILD),
):
    got = m.hooks_slots(m.from_argument(bases))
    eq('hooks through %s' % names(bases), [n for n in got if n != 'tp_dealloc'], want)
for _ in range(200):
    x = m.SizedHooks()
    eq('SizedHooks fields', (x.first, x.second), (11, 22))

# The slots of a spec are checked before its bases.
try:
    m.from_unknown_slot((bool,))
except SystemError:
    pass
else:
    raise AssertionError('an unknown slot was accepted')

print('cpyext-multiple-bases-ok')
