# cpyext-fixture: cpyext_types
# cpyext-expect: cpyext-lifetime-ok

# End-to-end check for C-defined types: `PyType_Ready`, the slot wrappers,
# `tp_methods`/`tp_members`/`tp_getset` descriptors, inheritance through
# `tp_base` and `PyErr_NewExceptionWithDoc`.

import gc
import weakref
import cpyext_types as m

# ── an instance nothing holds is deallocated ───────────────────────────
before = m.owner_deallocs()
for _ in range(16):
    m.Owner()
gc.collect()
after = m.owner_deallocs()
assert after > before, f'no Owner was deallocated: {before} -> {after}'

# ── a C reference roots its object ─────────────────────────────────────
class Node:
    pass

node = Node()
ref = weakref.ref(node)
owner = m.Owner(node)
del node
gc.collect()
gc.collect()
assert ref() is not None, 'a C reference did not keep its object alive'

# ── and releasing it lets the object go ────────────────────────────────
before = m.owner_deallocs()
del owner
gc.collect()
after = m.owner_deallocs()
assert after > before, f'the last Owner was not deallocated: {before} -> {after}'
gc.collect()
assert ref() is None, 'releasing the C reference did not let the object go'

# ── and gc.collect() runs the deallocators before it returns ───────────
# Read from C, so no bytecode runs between the collection and the count: a
# drain left to the async action would not have happened yet.  Automatic
# collection is off across the setup and the count is read again once it is
# built, so a collection nobody asked for cannot be what moves the number.
was_enabled = gc.isenabled()
gc.disable()
try:
    before = m.owner_deallocs()
    for _ in range(16):
        m.Owner()
    settled = m.owner_deallocs()
    assert settled == before, f'an Owner was deallocated before the explicit collect: {before} -> {settled}'
    during = m.collect_then_owner_deallocs()
finally:
    if was_enabled:
        gc.enable()
assert during > settled, f'gc.collect() returned before tp_dealloc ran: {settled} -> {during}'

# ── a class derived in Python runs its C base's deallocator ────────────
# And whichever of the two gives it up, an instance's reference to its type is
# released once.
class Derived(m.Owner):
    pass

class HeapDerived(m.HeapOwner):
    pass

class Again(HeapDerived):
    __slots__ = ()

for tp in (m.Owner, m.HeapOwner, Derived, HeapDerived, Again):
    node = Node()
    ref = weakref.ref(node)
    held = [tp(node) for _ in range(16)]
    assert all(m.references(one) for one in held)
    del held, node
    gc.collect()
    before, references = m.owner_deallocs(), m.references(tp)
    for _ in range(3):
        held = [tp(None) for _ in range(16)]
        del held
        gc.collect()
        gc.collect()
    assert m.owner_deallocs() == before + 48, (tp, m.owner_deallocs() - before)
    assert m.references(tp) == references, (tp, references, m.references(tp))
    assert ref() is None, tp

# ── a class whose name refers back to it is collected ──────────────────
# `ht_name` and `ht_qualname` are references the class's block owns, so the
# cycle through them is not one that C holds.
class Name(str):
    pass

for attr in ('__name__', '__qualname__'):
    def named():
        class Named:
            pass
        name = Name('named')
        name.owner = Named
        setattr(Named, attr, name)
        assert getattr(Named, attr) is name, attr
        assert m.references(Named) > 0, attr
        return weakref.ref(Named)
    ref = named()
    for _ in range(3):
        gc.collect()
    assert ref() is None, f'a class was kept by its own {attr}'

# ── a member declaring Py_AUDIT_READ reports every read ────────────────
# Last, because a hook can never be removed once it is installed.
import sys

seen = []
sys.addaudithook(
    lambda event, args: seen.append(args[1]) if event == 'object.__getattr__' else None
)
audited = m.Extra(1)
audited.set(5, 2.5)
assert audited.tag == 5, audited.tag
assert seen == [], seen
assert audited.weight == 2.5, audited.weight
assert seen == ['weight'], seen

print('cpyext-lifetime-ok')
