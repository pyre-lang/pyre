# pyre-check: gate=1
# CPython-suite gap: test_mmap resizes no MAP_PRIVATE file mapping with
# unsaved bytes and never checks that a shared anonymous mapping is still
# shared after a resize.
#
# `rmmap.py MMap.resize` moves the mapping with `mremap`, so its bytes and its
# flags stay.
import mmap
import os
import sys
import tempfile

PAGE = mmap.PAGESIZE

if sys.platform == "linux":
    with tempfile.TemporaryFile() as f:
        f.write(b"file" + b"\0" * (PAGE - 4))
        f.flush()
        with mmap.mmap(f.fileno(), PAGE, flags=mmap.MAP_PRIVATE) as m:
            m[:4] = b"mine"
            m.resize(2 * PAGE)
            assert len(m) == 2 * PAGE
            assert m[:4] == b"mine", m[:4]
            assert m[PAGE:PAGE + 4] == b"\0\0\0\0"
            m.resize(PAGE)
            assert m[:4] == b"mine", m[:4]
        f.seek(0)
        assert f.read(4) == b"file"

    with mmap.mmap(-1, 2 * PAGE) as m:
        m[:4] = b"both"
        m.resize(PAGE)
        assert len(m) == PAGE
        assert m[:4] == b"both", m[:4]
        pid = os.fork()
        if pid == 0:
            m[:4] = b"kid!"
            os._exit(0)
        assert os.waitpid(pid, 0)[1] == 0
        assert m[:4] == b"kid!", m[:4]

    with mmap.mmap(-1, PAGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as m:
        m[:4] = b"priv"
        m.resize(2 * PAGE)
        assert m[:4] == b"priv", m[:4]
        assert m[PAGE:PAGE + 4] == b"\0\0\0\0"

print("OK")
