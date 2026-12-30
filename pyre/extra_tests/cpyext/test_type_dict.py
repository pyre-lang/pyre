# cpyext-fixture: cpyext_type_dict
# cpyext-expect: cpyext-type-dict-ok

# The namespace an extension reaches through `tp_dict`: that the field is the
# type's own, that a write through it answers from Python, and that it
# survives the collection that moves the dict it names.
#
# The shape is `__Pyx_setup_reduce`'s, which every Cython module runs against
# every extension type it defines.

import gc
import inspect
import types

import cpyext_type_dict as m


def eq(name, got, want):
    assert got == want, '%s: got %r, want %r' % (name, got, want)


for kind in (m.Subject, m.Static):
    label = kind.__name__

    # ── the field is the namespace, not a copy of it ───────────────────

    # `type.__dict__` reports a proxy over the same mapping, so the two agree
    # key for key rather than by identity.
    eq('%s keys' % label, sorted(m.type_dict(kind)), sorted(kind.__dict__))
    eq('%s declared' % label, m.declares(kind, 'declared'), 1)
    eq('%s undeclared' % label, m.declares(kind, 'nowhere'), 0)

    # ── a write through it answers from Python ─────────────────────────

    m.set_on_type_dict(kind, 'label', 'written through tp_dict')
    eq('%s reads back' % label, kind.label, 'written through tp_dict')
    eq('%s instances read it' % label, kind().label, 'written through tp_dict')
    eq('%s __dict__ has it' % label, kind.__dict__['label'],
       'written through tp_dict')

    # And a delete takes it away again.
    m.del_from_type_dict(kind, 'label')
    eq('%s gone from the namespace' % label, 'label' in kind.__dict__, False)
    try:
        kind.label
    except AttributeError:
        pass
    else:
        raise AssertionError('%s: a deleted key still answered' % label)

    # ── the rename Cython performs ─────────────────────────────────────

    eq('%s starts with the cython name' % label,
       m.declares(kind, '__reduce_cython__'), 1)
    m.rename_on_type_dict(kind, '__reduce_cython__', '__reduce__')
    eq('%s renamed' % label, m.declares(kind, '__reduce__'), 1)
    eq('%s old name gone' % label, m.declares(kind, '__reduce_cython__'), 0)
    eq('%s renamed answers' % label, kind().__reduce__(),
       'declared on the type')

    # ── across a collection ────────────────────────────────────────────

    # The dict the field names moves; the block the field holds does not.
    gc.collect()
    eq('%s keys after a collection' % label,
       sorted(m.type_dict(kind)), sorted(kind.__dict__))
    m.set_on_type_dict(kind, 'late', 'after a collection')
    eq('%s written after a collection' % label, kind.late,
       'after a collection')
    gc.collect()
    eq('%s still written' % label, kind.late, 'after a collection')
    eq('%s still declares it' % label, m.declares(kind, 'late'), 1)

# A subclass reaches what was written on its base, and writes on the base
# after the subclass exists still reach it.
class Derived(m.Subject):
    pass


m.set_on_type_dict(m.Subject, 'shared', 'from the base')
eq('subclass reads the base', Derived.shared, 'from the base')
eq('subclass instance reads the base', Derived().shared, 'from the base')
m.del_from_type_dict(m.Subject, 'shared')
eq('subclass loses it too', hasattr(Derived, 'shared'), False)

# ── what fills the namespace, and which of two entries stays ───────────

def kind_of(kind, name):
    value = kind.__dict__.get(name)
    return value if isinstance(value, str) or value is None else type(value).__name__


for name, wants in (
    ('Slotted', {'__repr__': 'wrapper_descriptor', '__call__': 'wrapper_descriptor',
                 'both': 'method_descriptor', 'given': 'method_descriptor'}),
    # `METH_COEXIST` replaces the wrapper of the slot.
    ('Coexist', {'__repr__': 'method_descriptor', '__call__': 'method_descriptor',
                 'given': 'method_descriptor'}),
    # A slot of the base gives the type no wrapper of its own.
    ('Child', {'__repr__': 'method_descriptor', '__call__': 'method_descriptor',
               '__new__': None, '__setattr__': None, '__delattr__': None}),
    ('Bare', {'__repr__': None, '__call__': None, '__new__': None,
              '__setattr__': None, '__delattr__': None}),
    # An entry supplied in `tp_dict` stays, except against `METH_COEXIST`.
    ('Filled', {'given': 'supplied', 'both': 'supplied', 'extra': 'supplied',
                '__repr__': 'supplied', '__call__': 'method_descriptor'}),
    ('FilledCoexist', {'given': 'method_descriptor', '__repr__': 'method_descriptor',
                       'both': 'supplied', 'extra': 'supplied'}),
):
    kind = getattr(m, name)
    for key, want in wants.items():
        eq('%s.%s' % (name, key), kind_of(kind, key), want)
    eq('%s keys' % name, sorted(m.type_dict(kind)), sorted(kind.__dict__))

eq('slot of the type', (repr(m.Slotted()), m.Slotted()()), ('slot', 'slot'))
eq('slot of the base', (repr(m.Bare()), m.Bare()()), ('slot', 'slot'))
eq('declared over the base', (m.Child().__repr__(), m.Child().__call__()),
   ('method', 'method'))
eq('supplied value', m.Filled.extra, 'supplied')
m.set_on_type_dict(m.Filled, 'extra', 'replaced')
eq('supplied value replaced', m.Filled().extra, 'replaced')

# ── the entries the type adds for itself ───────────────────────────────

for kind, in_dict in (
    (m.Subject, True), (m.Slotted, False), (m.Child, False), (m.Bare, False),
):
    label = kind.__name__
    eq('%s has __module__' % label, '__module__' in kind.__dict__, in_dict)
    eq('%s.__module__' % label, kind.__module__, 'cpyext_type_dict')
eq('a static type names no module for an instance',
   hasattr(m.Slotted(), '__module__'), False)
eq('supplied __module__', (m.Filled.__dict__['__module__'], m.Filled.__module__),
   ('supplied', 'cpyext_type_dict'))

for kind, entry in (
    (m.Subject, 'documented'), (m.Slotted, 'documented'), (m.Filled, 'supplied'),
):
    label = kind.__name__
    eq('%s doc entry' % label, kind.__dict__['__doc__'], entry)
    eq('%s.__doc__' % label, kind.__doc__, 'documented')
    eq('%s.__text_signature__' % label, kind.__text_signature__, '(x, /)')

new = m.Slotted.__dict__['__new__']
eq('kind of __new__', type(new).__name__, 'builtin_function_or_method')
eq('__new__ is the entry', new is m.Slotted.__new__, True)
eq('__new__ belongs to the type', new.__self__ is m.Slotted, True)
eq('__new__ builds', type(new(m.Slotted)) is m.Slotted, True)
eq('__new__ builds a subtype', type(new(m.Bare)) is m.Bare, True)
for args, want in (
    ((), 'cpyext_type_dict.Slotted.__new__(): not enough arguments'),
    ((3,), 'cpyext_type_dict.Slotted.__new__(X): X is not a type object (int)'),
    ((int,), 'cpyext_type_dict.Slotted.__new__(int): '
             'int is not a subtype of cpyext_type_dict.Slotted'),
):
    try:
        new(*args)
    except TypeError as exc:
        eq('__new__%r' % (args,), str(exc), want)
    else:
        raise AssertionError('__new__%r did not raise' % (args,))

eq('parts of __new__', m.function_parts(new), (0x82, m.Slotted))
eq('called through C', type(m.call_function_of(new, m.Bare)) is m.Bare, True)
eq('__new__ with a keyword', type(new(m.Slotted, x=1)) is m.Slotted, True)
eq('__new__.__reduce__', new.__reduce__(), (getattr, (m.Slotted, '__new__')))
eq('__new__.__text_signature__', new.__text_signature__, '($type, *args, **kwargs)')
eq('__new__.__qualname__', new.__qualname__, 'Slotted.__new__')
eq('repr of __new__', repr(new).startswith('<built-in method __new__ of type object at '), True)
eq('signature', str(inspect.signature(m.Slotted)), '(x, /)')

# ── a C function is one of the builtin functions ───────────────────────

for function in new, m.type_dict:
    label = 'builtin %s' % function.__name__
    eq('%s isinstance' % label, isinstance(function, types.BuiltinFunctionType), True)
    eq('%s isbuiltin' % label, inspect.isbuiltin(function), True)
    module = types.BuiltinFunctionType.__dict__['__module__'].__get__(function)
    eq('%s module' % label, module, function.__module__)

one, other = m.Slotted(), m.Slotted()
eq('bound again', one.given == one.given, True)
eq('hash again', hash(one.given) == hash(one.given), True)
eq('bound to another', one.given == other.given, False)
eq('bound to another, !=', one.given != other.given, True)
eq('two names of one function', one.given == one.both, True)
eq('another function', m.type_dict == m.function_parts, False)
eq('another type', one.given == 3, False)

# ── a static method has no receiver ────────────────────────────────────

for kind, module in (m.Subject, None), (m.Static, 'cpyext_type_dict'):
    label = 'static of %s' % kind.__name__
    eq('%s entry' % label, type(kind.__dict__['receiver']).__name__, 'staticmethod')
    eq('%s called' % label, (kind.receiver(), kind().receiver()), ('NULL', 'NULL'))
    eq('%s __self__' % label, kind.receiver.__self__, None)
    eq('%s __module__' % label, kind.receiver.__module__, module)
    eq('%s __qualname__' % label, kind.receiver.__qualname__,
       '%s.receiver' % kind.__name__)

# ── the hash slot ──────────────────────────────────────────────────────

for kind, entry, slot in (
    (m.Hashed, 'wrapper_descriptor', 'seven'),
    (m.Refused, 'NoneType', 'refused'),
    (m.Compared, 'NoneType', 'refused'),
    (m.HashedCompared, 'wrapper_descriptor', 'seven'),
    (m.HashedChild, None, 'seven'),
    (m.RefusedChild, 'NoneType', 'refused'),
    (m.ComparedChild, 'NoneType', 'refused'),
):
    label = 'hash of %s' % kind.__name__
    found = kind.__dict__.get('__hash__', m)
    eq('%s entry' % label, None if found is m else type(found).__name__, entry)
    eq('%s slot' % label, m.hash_slot(kind), slot)
    try:
        answer = hash(kind())
    except TypeError as exc:
        answer = str(exc)
    if slot == 'seven':
        eq(label, answer, 7)
    else:
        eq(label, 'unhashable type' in str(answer), True)

# ── a supplied dict with an odd key, and no dict at all ────────────────

eq('supply a key', m.supply(3).__dict__[3], 3)
try:
    m.supply(None)
except SystemError as exc:
    eq('supply a list', 'bad argument to internal function' in str(exc), True)
else:
    raise AssertionError('a list was taken for a namespace')

print('cpyext-type-dict-ok')
