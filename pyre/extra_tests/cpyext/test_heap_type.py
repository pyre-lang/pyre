# cpyext-fixture: cpyext_heap_type
# cpyext-expect: cpyext-heap-type-ok

# A heap type's block is a PyHeapTypeObject: C reads ht_name, the suites
# and the members that sit behind the metaclass's own fields.

import gc

import cpyext_heap_type as m


def eq(name, got, want):
    assert got == want, '%s: got %r, want %r' % (name, got, want)


eq('heap_names of Plain', m.heap_names(m.Plain), ('Plain', 'Plain', m))
eq('Plain.__module__', m.Plain.__module__, 'cpyext_heap_type.inner')

for cls in m.Plain, m.One, m.Two:
    eq('suites_are_own of %s' % cls.__name__, m.suites_are_own(cls), True)
    eq('members_are_own of %s' % cls.__name__, m.members_are_own(cls), True)

eq('token_is_spec of Plain', m.token_is_spec(m.Plain), True)
eq('token_is_spec of One', m.token_is_spec(m.One), False)

plain = m.Plain()
plain.first = 3
plain.second = 4
eq('Plain.first', plain.first, 3)
eq('Plain.second', plain.second, 4)

one = m.One()
one.value = 1
eq('One.value', one.value, 1)
two = m.Two()
two.value = 2
eq('Two.value', two.value, 2)

eq('meta_tag of One', m.meta_tag(m.One), 11)
eq('meta_tag of Two', m.meta_tag(m.Two), 22)
gc.collect()
eq('meta_tag of One after collect', m.meta_tag(m.One), 11)
eq('meta_tag of Two after collect', m.meta_tag(m.Two), 22)
extra = [object() for _ in range(200)]
eq('meta_tag of One after 200', m.meta_tag(m.One), 11)
eq('meta_tag of Two after 200', m.meta_tag(m.Two), 22)
del extra

# A class made in Python has the metaclass's fields too.
made = [m.Meta('Made%d' % n, (), {}) for n in range(64)]
eq('meta_tag of a new class', [m.meta_tag(cls) for cls in made], [0] * 64)
for n, cls in enumerate(made):
    m.set_meta_tag(cls, n)
gc.collect()
eq('meta_tag of each class', [m.meta_tag(cls) for cls in made], list(range(64)))
eq('names of each class', [m.heap_names(cls)[0] for cls in made],
   ['Made%d' % n for n in range(64)])

temporary, name, doc = m.temporary()
eq('temporary tp_name', name, 'cpyext_heap_type.Temporary')
eq('temporary tp_doc', doc, 'gone after the call')
eq('temporary.__doc__', temporary.__doc__, 'gone after the call')


class Outer:
    class Inner:
        pass


eq('heap_names of Outer.Inner', m.heap_names(Outer.Inner),
   ('Inner', 'Outer.Inner', None))


class Sub(m.Plain):
    pass


eq('heap_names of Sub', m.heap_names(Sub), ('Sub', 'Sub', None))

for kind, msg in (
    (0, 'Member offset must not be negative'),
    (1, 'With Py_RELATIVE_OFFSET, basicsize must be extended'),
    (2, 'Member offset out of range (0..extra_basicsize)'),
    (3, 'Type spec does not define the name field.'),
    (4, 'type cpyext_heap_type.Bad has multiple Py_tp_members (72) slots'),
    (5, 'type cpyext_heap_type.Bad has multiple Py_tp_doc (56) slots'),
    (6, 'NULL not allowed for slot Py_tp_members'),
):
    try:
        m.bad_members(kind)
    except SystemError as exc:
        eq('bad_members %d' % kind, str(exc), msg)
    else:
        raise AssertionError('bad_members %d did not raise' % kind)

print('cpyext-heap-type-ok')
