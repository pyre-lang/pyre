# cpyext-fixture: cpyext_type_suites
# cpyext-expect: cpyext-type-suites-ok

# A type made from a spec has suites of its own and copies the slots of its
# bases into them, so a slot written to one type does not show up in the other.
# `Py_TPFLAGS_SEQUENCE` and `Py_TPFLAGS_MAPPING`, and not the slots a type has,
# decide which patterns its instances match.

import cpyext_type_suites as m


def eq(name, got, want):
    assert got == want, '%s: got %r, want %r' % (name, got, want)


def kind(value):
    match value:
        case [_, _]:
            return 'sequence'
        case {}:
            return 'mapping'
        case _:
            return None


class Plain:
    pass


for base in m.Indexed, m.Sequence:
    for bases in (base,), (base, Plain):
        derived = m.derive(bases)
        eq('suite over %r' % (bases,), m.sequence_suite(derived), (False, True))
        eq('item over %r' % (bases,), derived()[1], 2)

for base, want in (
    (m.Indexed, None),
    (m.Sequence, 'sequence'),
    (m.Mapping, 'mapping'),
):
    flags = want == 'sequence', want == 'mapping'
    derived = m.derive((base,))
    second = m.derive((Plain, base))
    for cls in base, derived, second, type('Child', (base,), {}):
        eq('kind of %r' % cls, kind(cls()), want)
        eq('__flags__ of %r' % cls,
           (bool(cls.__flags__ & 1 << 5), bool(cls.__flags__ & 1 << 6)), flags)
        eq('tp_flags of %r' % cls, m.pattern_flags(cls), flags)

# `am_send` is the one entry a suite does not take from the base.
for cls, want in (
    (m.Awaited, (True, True)),
    (m.AwaitedOwn, (True, False)),
    (m.derive((m.Awaited,)), (True, False)),
    (type('Child', (m.Awaited,), {}), (True, False)),
):
    eq('async suite of %r' % cls, m.async_suite(cls), want)

print('cpyext-type-suites-ok')
