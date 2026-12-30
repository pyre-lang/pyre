# cpyext-fixture: cpyext_foreign_block
# cpyext-expect: cpyext-foreign-block-ok

# A block the object allocator never handed out belongs to its extension.
#
# cffi allocates every `__CDataOwn` with plain `malloc` and frees it with
# `free`, so a block arrives holding whatever was there before and stops
# existing when its deallocator returns.  Both ends were read: `PyObject_Init`
# released the type it found in an uninitialised header, and the resurrection
# check read the count out of a block that had been freed.

import gc
import sys

import cpyext_foreign_block as m

# 0 is what `calloc` leaves behind, 0x7f what `malloc` may.
m.make(0)
m.make(0x7f)
for _ in range(3):
    gc.collect()

assert m.released_yet(), 'the deallocator has not run'
first = m.released_intact()
assert first == -1, 'byte %d of the released block was written' % first

# A block the object allocator did hand out, and whose `tp_dealloc` keeps it for
# the next instance.  It was released once the deallocator returned, so the
# allocator handed it to somebody else while the type still had it.

import weakref


def drain():
    for _ in range(3):
        gc.collect()


def churn(cls, count):
    for _ in range(count):
        assert cls().tag() == 4321


heap_refs = sys.getrefcount(m.KeptHeap)
for cls in (m.Kept, m.KeptHeap) * 3:
    churn(cls, 200)
    drain()
    kept, reused = m.kept_state()
    assert kept, 'no block was kept'
    assert m.kept_handed_out() == 0, 'a kept block was handed out again'
    live = [cls() for _ in range(50)]
    assert m.kept_state()[1] > reused, 'no kept block was used again'
    assert all(type(each) is cls and each.tag() == 4321 for each in live)
    assert len({id(each) for each in live}) == 50
    drain()
    assert all(type(each) is cls and each.tag() == 4321 for each in live)
    del live
    drain()
assert abs(sys.getrefcount(m.KeptHeap) - heap_refs) <= 2, (
    heap_refs, sys.getrefcount(m.KeptHeap))


# What an instance left behind does not follow its block into the next one.
class Derived(m.Kept):
    __slots__ = ('__weakref__',)


gone = []
seen = [Derived() for _ in range(20)]
refs = [weakref.ref(each, gone.append) for each in seen]
del seen
drain()
assert len(gone) == 20 and all(ref() is None for ref in refs)
fresh = [Derived() for _ in range(20)]
assert all(weakref.getweakrefcount(each) == 0 for each in fresh)

print('cpyext-foreign-block-ok')
