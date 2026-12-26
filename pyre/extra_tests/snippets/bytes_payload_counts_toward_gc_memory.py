# pyre-check: gate=1
"""A live `bytes` payload is memory the collector knows it is holding.

`bytesobject.py W_BytesObject._value` is an RPython string -- a varsize GC
object whose characters live inside it -- so the characters are part of the
heap `get_total_memory_used()` measures, and they move the major-collection
threshold like anything else.  Holding the payload in a malloc'd buffer behind
a pointer instead makes the collector's accounting say a few dozen bytes per
object, and a program whose live set is mostly `bytes` then never reaches a
threshold that would collect it.

`gc.get_stats().total_gc_memory` is that accounting, so the difference across a
block of live `bytes` is the whole assertion.  It reads as a formatted size
rather than a count of bytes, which is what PyPy spells too, so the arm parses
it.  The reference build reports its GC statistics as a list and has no such
field; there the arm does not apply.

The second arm reads the same field for the opposite case.  A `bytearray` that
is dropped at once dies in the nursery: `malloc_fixedsize` runs a minor
collection when the nursery is full, so a loop of them holds nothing.  A body,
a buffer or an argument scope born old instead stays until the next major, and
the heap grows with the iteration count.  It runs in a child with
`PYPY_GC_NURSERY` pinned: the default nursery is sized from the last-level
cache, and on a host with a large one the loop ends before the nursery fills.
"""
import gc
import os
import subprocess
import sys

MB = 1024 * 1024
COUNT = 64
DROPPED = 50000
NURSERY = '4M'

UNITS = {'kB': 1024, 'MB': 1024 ** 2, 'GB': 1024 ** 3}


def total_gc_memory():
    """`total_gc_memory` in bytes, or None where the field does not exist."""
    text = getattr(gc.get_stats(), 'total_gc_memory', None)
    if text is None:
        return None
    for suffix, scale in UNITS.items():
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * scale)
    return int(float(text))


def a_live_bytes_payload_is_counted():
    before = total_gc_memory()
    if before is None:  # the reference build's `get_stats()` is a list
        return
    hold = [bytes(MB) for _ in range(COUNT)]
    after = total_gc_memory()
    # Keep the payload live across the read, and touch it so nothing can argue
    # the allocation was elided.
    assert len(hold) == COUNT and hold[-1][MB - 1] == 0
    grew = after - before
    # Allow for what the run already held and for allocator rounding; the
    # question is whether the payload is counted at all, and the failing shape
    # answers with a few dozen bytes per object rather than a megabyte.
    assert grew >= COUNT * MB * 3 // 4, (grew, COUNT * MB)
    del hold
    gc.collect()


def a_dropped_bytearray_dies_in_the_nursery():
    gc.collect()
    before = total_gc_memory()
    if before is None:
        return
    # A major reclaims the old-born shape as well, so the peak is what
    # separates the two.
    peak = before
    for _ in range(4):
        for _ in range(DROPPED):
            bytearray()
        peak = max(peak, total_gc_memory())
    assert peak - before < 8 * MB, (before, peak)


if sys.argv[1:] == ['dropped']:
    a_dropped_bytearray_dies_in_the_nursery()
else:
    subprocess.run(
        [sys.executable, os.path.abspath(__file__), 'dropped'],
        env={**os.environ, 'PYPY_GC_NURSERY': NURSERY},
        check=True,
    )
    a_live_bytes_payload_is_counted()
    print('OK')
