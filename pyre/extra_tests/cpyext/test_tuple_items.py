# cpyext-fixture: cpyext_tuple_items
# cpyext-env: MAJIT_GC_NURSERY_POISON=poison
# cpyext-expect: cpyext-tuple-items-ok

# The tuple item array `PyTuple_GET_ITEM` and `PyTuple_SET_ITEM` reach.
#
# Both are assignments over an array upstream rather than calls, and an
# extension takes the address of a slot and writes one that already holds a
# value.  cffi does all three.

import gc
import os
import subprocess
import sys
import weakref

import cpyext_tuple_items as m


def eq(name, got, want):
    assert got == want, '%s: got %r, want %r' % (name, got, want)


# A block C allocates counts towards the next collection like an object does.
# This runs in a child with the nursery pinned: the first major collection
# waits for eight nurseries, and the default nursery is sized from the
# last-level cache, so on a host with a large one 320 MB is not enough.
class Cycle:
    pass


if sys.argv[1:] == ['pressure']:
    cycle = Cycle()
    cycle.itself = cycle
    cycle = weakref.ref(cycle)
    for _ in range(400):
        m.drop_tuple(100000)
        if cycle() is None:
            break
    eq('a cycle, after 320 MB of tuples', cycle(), None)
    sys.exit()


a, b, c = object(), object(), object()

eq('a slot read through its address', m.first_through_address((a, b, c)), a)
eq('and through the address of an arity-2 tuple',
   m.first_through_address((7, 8)), 7)
eq('every slot', m.items((a, b, c)), [a, b, c])
eq('an empty tuple has none', m.items(()), [])

# The decorator shape: slot 1 holds `b`, `c` stands in it for one call, and
# `b` goes back.  Neither write owns what it stores.
outer = (a, b, 'tail')
seen, from_c = m.borrow_swap(outer, c, lambda t: t[1])
eq('the reader saw the substitute', seen, c)
eq('so did C', from_c, c)
eq('and the tuple reads its own value again', outer[1], b)
eq('the slots either side are untouched', (outer[0], outer[2]), (a, 'tail'))

# A slot written twice reads the second value: the setter overwrites rather
# than rejecting a filled slot.
eq('a slot written twice', m.set_twice(a, b), (b,))

# An address taken before the slot was filled reads what was put there.
eq('a slot filled after its address was taken', m.address_then_set(c), c)


# A tuple C is still filling has no interpreter object, so its slots are read
# and released as they are.
class Item:
    pass


eq('a slot not written yet', m.unwritten(), 3)
item = Item()
dead = weakref.ref(item)
eq('a tuple dropped before use', m.build_and_drop(item), None)
del item
for _ in range(3):
    gc.collect()
eq('its item is released', dead(), None)
eq('an item completed after the store', m.write_after_store(), (b'abc',))


def refuses(kind, message, call):
    try:
        call()
    except kind as error:
        assert str(error) == message, str(error)
    else:
        raise AssertionError('no %s' % kind.__name__)


# One that has been read as a value does not change any more.
refuses(SystemError, 'PyTuple_SetItem called on tuple after use of tuple',
        lambda: m.set_after_use(a))

# The arguments of a call are such a tuple too, and C may keep it.
kept = m.own_args(a, b, 3)
eq('the arguments kept', kept, (a, b, 3))
eq('and read by C again', m.items(kept), [a, b, 3])
eq('no arguments', m.own_args(), ())
assert type(kept) is tuple
assert hash(m.own_args(1, 2)) == hash((1, 2))

for source in ((), (a,), (a, b, c)):
    for size in range(5):
        eq('resize %d to %d' % (len(source), size), m.resize(source, size),
           (source + (None,) * 5)[:size])
for source, size in ((a,), -1), ([a], 1):
    refuses(SystemError, 'bad argument to internal function',
            lambda: m.resize(source, size))


eq('an empty tuple may be shared', m.resize_shared((), 0), ())


class Pair(tuple):
    pass


for source, size in ((1, 2, 3), 3), ((1, 2, 3), 0), (Pair((1,)), 2):
    refuses(SystemError, 'bad argument to internal function',
            lambda: m.resize_shared(source, size))

holes = m.empty_slots(2)
eq('its length', len(holes), 2)
eq('its slots', [m.slot_is_null(holes, i) for i in range(2)], [True, True])
refuses(SystemError, 'bad argument to internal function', lambda: m.empty_slots(-1))

made = m.alloc_subclass(Pair, b)
assert type(made) is Pair
eq('the items of a subclass', made, (b, b))
eq('its slots', m.items(made), [b, b])
made.name = 'pair'
eq('its dict', made.name, 'pair')
eq('bytes of a wide item in another block', m.wide_blocks(b), 0)
eq('wrong slices of an unread tuple', m.slice_unread(b), 0)
eq('bytes a collection changed in a buffer', m.call_beside_buffers(gc.collect), 0)

eq('the size of a tuple with a field of its own', [m.tagged_size(n) for n in (0, 1, 3)], [0, 1, 3])

subprocess.run([sys.executable, '-S', os.path.abspath(__file__), 'pressure'],
               env={**os.environ, 'PYPY_GC_NURSERY': '4M'}, check=True)

print('cpyext-tuple-items-ok')
