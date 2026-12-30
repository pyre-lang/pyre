# cpyext-fixture: cpyext_tuple_items
# cpyext-env: MAJIT_GC_NURSERY_POISON=poison
# cpyext-expect: cpyext-tuple-items-ok

# The tuple item array `PyTuple_GET_ITEM` and `PyTuple_SET_ITEM` reach, and the
# list's one that `PyList_GetItem` and `PySequence_Fast_ITEMS` do.
#
# Both are assignments over an array upstream rather than calls, and an
# extension takes the address of a slot and writes one that already holds a
# value.  cffi does all three.

import gc
import os
import subprocess
import sys
import threading
import weakref
from __pypy__ import strategy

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


if sys.argv[1:] == ['threads']:
    # One thread stores through C what others take the array away from.
    shared = [0] * 8

    def store():
        for i in range(20000):
            m.list_store(shared, i % 8, i)

    def resize():
        for i in range(20000):
            shared.append(i)
            shared.pop()
            shared.insert(0, i)
            del shared[:1]
            shared.reverse()
            shared[2:4] = (i, i)

    class ListSubclass(list):
        pass

    # `len` takes no lock, and a copy of the list is made while its array comes and
    # goes, also into a list whose class has another lock.
    seen = set()

    def measure():
        for i in range(20000):
            seen.add(len(shared))
            seen.add(len(shared.copy()))
            seen.add(len([*shared]))
            empty, short = [], ListSubclass([i])
            empty[:] = shared
            short[:] = shared
            seen.update((len(empty), len(short)))
            seen.add(len(','.join(map(str, shared)).split(',')))

    errors = []
    threading.excepthook = errors.append
    workers = [threading.Thread(target=target) for target in (store, resize, measure) * 2]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    eq('what the threads raised', errors, [])
    eq('a list several threads wrote', (len(shared), {type(item) for item in shared}), (8, {int}))
    eq('the lengths other threads saw', seen <= {8, 9, 10}, True)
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

# A list keeps the references C reads and writes until something else is done
# to it, and is an ordinary list through all of it.
for source in ([1, 2, 3, 4], [1.5, 2.5], ['a', 'bc'], [b'a', b'b'], [a, 1, 'x'],
               list(range(5)), [2 ** 80, 3]):
    kept = list(source)
    for i in range(len(kept)):
        eq('slot %d of %r' % (i, source), m.list_slot(kept, i), source[i])
    eq('the list after', kept, source)
    eq('its length', len(kept), len(source))
    eq('an index from the end', kept[-1], source[-1])
    refuses(IndexError, 'list index out of range', lambda: kept[15])
    refuses(IndexError, 'list index out of range', lambda: m.list_slot(kept, 15))
    refuses(IndexError, 'list index out of range', lambda: m.list_slot(kept, -1))
    refuses(IndexError, 'list assignment index out of range',
            lambda: m.list_store(kept, len(kept), a))
    kept[1] = a
    eq('an item python stored', m.list_slot(kept, 1), a)
    m.list_store(kept, 0, b)
    eq('an item C stored', (kept[0], len(kept)), (b, len(source)))
refuses(SystemError, 'bad argument to internal function', lambda: m.list_store((1,), 0, a))
refuses(IndexError, 'list index out of range', lambda: m.list_slot([], 0))


def pop_all(l):
    return [l.pop() for _ in range(len(l))]


def unpacked(l):
    first, second, third = l
    return first, second, third


def grown(l, *starts):
    for start in starts:
        start += l
    return starts


def changed(name, action, want):
    items = [3, 1, 2]
    m.list_slot(items, 0)
    answer = action(items)
    eq(name, (answer, items), want)


changed('append', lambda l: l.append(4), (None, [3, 1, 2, 4]))
changed('extend', lambda l: l.extend([4, 5]), (None, [3, 1, 2, 4, 5]))
changed('extend by itself', lambda l: l.extend(l), (None, [3, 1, 2, 3, 1, 2]))
changed('insert', lambda l: l.insert(0, 0), (None, [0, 3, 1, 2]))
changed('pop', lambda l: l.pop(), (2, [3, 1]))
changed('pop first', lambda l: l.pop(0), (3, [1, 2]))
changed('pop all', pop_all, ([2, 1, 3], []))
changed('remove', lambda l: l.remove(1), (None, [3, 2]))
changed('reverse', lambda l: l.reverse(), (None, [2, 1, 3]))
changed('sort', lambda l: l.sort(), (None, [1, 2, 3]))
changed('sort by key', lambda l: l.sort(key=lambda x: -x), (None, [3, 2, 1]))
changed('clear', lambda l: l.clear(), (None, []))
changed('init', lambda l: l.__init__((7, 8)), (None, [7, 8]))
changed('del', lambda l: l.__delitem__(1), (None, [3, 2]))
changed('del slice', lambda l: l.__delitem__(slice(0, 2)), (None, [2]))
changed('del step', lambda l: l.__delitem__(slice(0, 3, 2)), (None, [1]))
changed('set slice', lambda l: l.__setitem__(slice(0, 1), [8, 9]), (None, [8, 9, 1, 2]))
changed('set step', lambda l: l.__setitem__(slice(0, 3, 2), [8, 9]), (None, [8, 1, 9]))
changed('slice', lambda l: l[1:], ([1, 2], [3, 1, 2]))
changed('step', lambda l: l[::-1], ([2, 1, 3], [3, 1, 2]))
changed('copy', lambda l: l.copy(), ([3, 1, 2], [3, 1, 2]))
changed('add', lambda l: l + l, ([3, 1, 2, 3, 1, 2], [3, 1, 2]))
changed('mul', lambda l: l * 2, ([3, 1, 2, 3, 1, 2], [3, 1, 2]))
changed('mul by zero', lambda l: l * 0, ([], [3, 1, 2]))
changed('add to others', lambda l: ([] + l, [9] + l, [1.5] + l, ['a'] + l, l + [9]),
        (([3, 1, 2], [9, 3, 1, 2], [1.5, 3, 1, 2], ['a', 3, 1, 2], [3, 1, 2, 9]), [3, 1, 2]))
changed('extend others', lambda l: grown(l, [], [9], [1.5], ['a'], list(range(2))),
        (([3, 1, 2], [9, 3, 1, 2], [1.5, 3, 1, 2], ['a', 3, 1, 2], [0, 1, 3, 1, 2]), [3, 1, 2]))
changed('imul', lambda l: l.__imul__(2) is l, (True, [3, 1, 2, 3, 1, 2]))
changed('index', lambda l: l.index(2), (2, [3, 1, 2]))
changed('count', lambda l: l.count(1), (1, [3, 1, 2]))
changed('contains', lambda l: (1 in l, 9 in l), ((True, False), [3, 1, 2]))
changed('tuple', tuple, ((3, 1, 2), [3, 1, 2]))
changed('unpack', unpacked, ((3, 1, 2), [3, 1, 2]))
changed('unpack a rest', lambda l: [(x, y) for x, *y in [l]], ([(3, [1, 2])], [3, 1, 2]))
changed('iterate', lambda l: [x for x in l], ([3, 1, 2], [3, 1, 2]))
changed('sum', sum, (6, [3, 1, 2]))
changed('repr', repr, ('[3, 1, 2]', [3, 1, 2]))
target = []
source = [1, 2, 3, 4]
m.list_slot(source, 0)
target[:] = source
eq('a slice assigned from one', target, [1, 2, 3, 4])

# Reading a list leaves C the array it took: only a change takes it away.
for name, read in (
        ('assigned to a slice', lambda l: [9].__setitem__(slice(0, 1), l)),
        ('assigned to an empty list', lambda l: [].__setitem__(slice(0, 0), l)),
        ('assigned to a list C read', lambda l: (m.list_slot(target, 0), target.__setitem__(slice(1, 2), l))),
        ('copied', lambda l: l.copy()), ('repeated', lambda l: l * 3), ('added', lambda l: [9] + l),
        ('unpacked', unpacked), ('iterated', list), ('extended from', lambda l: [9].extend(l))):
    items = [a, b, c]
    eq('the array of a list %s' % name, m.array_kept(items, lambda: read(items)), True)

# A change that adds and removes nothing takes it away too.
for name, action in (('times one', lambda l: l.__imul__(1)), ('times zero', lambda l: l.__imul__(0)),
                     ('extended by nothing', lambda l: l.extend([])), ('plus nothing', lambda l: l.__iadd__([]))):
    items = [a, b, c]
    m.list_slot(items, 0)
    eq('the strategy C needs', strategy(items), 'CPyListStrategy')
    action(items)
    eq('a list %s is still C\'s' % name, strategy(items) == 'CPyListStrategy', False)

# What a dying item adds to the list it was in stays there.
for name, action, want in (('clear', lambda l: l.clear(), [None]),
                           ('init', lambda l: l.__init__((7, 8)), [None, 7, 8])):
    items = [1, 2]
    m.store_mourned(items, lambda: items.append(None))
    action(items)
    eq('a list a dying item appended to in %s' % name, items, want)

# When the item dies here is not fixed, so only the assignment itself is checked:
# it does not see the list shrink between two stores.
items = [1, 2, 3, 4]
m.store_mourned(items, lambda dying=items: dying.clear())
items[::2] = 7, 8
eq('a slice assignment over a dying item', items in ([7, 2, 8, 4], []), True)
gc.collect()

# One loop over both kinds of list, long enough to be compiled.
plain, read = list(range(100)), list(range(100))
total = 0
for i in range(6000):
    current = read if i % 3 else plain
    if i % 500 == 0:
        m.list_slot(read, 5)
    if i % 700 == 0:
        read.append(read.pop())
    total += current[i % 100]
    current[i % 100] = i % 100
eq('a loop over both', (total, plain, read), (297000, list(range(100)), list(range(100))))

plain, read = [1, 2, 3], [4, 5, 'x']
m.list_slot(read, 0)
total = 0
for i in range(6000):
    first, second, third = read if i % 3 else plain
    total += first + second
eq('a loop that unpacks both', (total, third), (42000, 'x'))


# Without the GIL only the locks of the lists keep the threads apart. The JIT
# is off there: compiled code appends to a list without taking its lock.
for env in {'PYRE_GIL': '1'}, {'PYRE_GIL': '0', 'PYRE_NO_JIT': '1'}:
    subprocess.run([sys.executable, '-S', os.path.abspath(__file__), 'threads'],
                   env={**os.environ, **env}, check=True)


def released(name, action):
    item = Item()
    dead = weakref.ref(item)
    action(item)
    del item
    for _ in range(3):
        gc.collect()
    eq(name, dead(), None)


def replaced(item):
    items = [item, 1]
    m.list_store(items, 0, None)
    held.append(items)


def read_and_dropped(item):
    m.list_slot([item], 0)


def removed(item):
    items = [item, 1]
    m.list_slot(items, 0)
    del items[0]
    held.append(items)


held = []
released('the item a store replaces', replaced)
released('an item of a list that died', read_and_dropped)
released('an item removed after C read it', removed)
released('an item of a list C dropped', lambda item: m.list_partly(item, 3) and None)

partly = m.list_partly(a, 3)
eq('the length of a list with empty slots', len(partly), 3)
eq('and how it shows', repr(partly), '[%r, <NULL>, <NULL>]' % a)
eq('and its copy', repr(partly.copy()), '[%r, <NULL>, <NULL>]' % a)
eq('and twice it', repr(partly * 2), '[%r, <NULL>, <NULL>, %r, <NULL>, <NULL>]' % (a, a))
for i in 1, 2:
    m.list_store(partly, i, i)
eq('and filled', partly, [a, 1, 2])
eq('a list of nothing', m.list_partly(a, 0), [])
refuses(SystemError, 'bad argument to internal function', lambda: m.list_partly(a, -1))


class Stack(list):
    pass


stack = Stack([a, b])
stack.name = 'stack'
eq('a slot of a subclass', m.list_slot(stack, 1), b)
m.list_store(stack, 0, c)
eq('the subclass after', (list(stack), stack.name), ([c, b], 'stack'))

print('cpyext-tuple-items-ok')
