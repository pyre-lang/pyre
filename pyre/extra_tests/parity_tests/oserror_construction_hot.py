# CPython-suite gap: no test builds enough OSError instances of each argument
# count, errno, and subclass to compile the constructor call and then checks
# errno, strerror, filename, filename2, args and str of every kind.
# parity-tests reason: OSError.__new__ and __init__ are traced; a user subclass,
# one whose Python __init__ calls super, one that does not, a replaced __new__,
# and keyword refusal take other branches.

import sys

N = 3000

ERRNOS = (2, 13, 17, 9999)
ERRNO_TYPE = {
    2: FileNotFoundError,
    13: PermissionError,
    17: FileExistsError,
    9999: OSError,
}


def drive(make, check):
    last = None
    for i in range(N):
        last = make(i)
        check(last, i)
    check(last, N - 1)


def check_os(e, cls, errno, strerror, filename, filename2, args, text):
    assert type(e) is cls, type(e)
    assert e.errno == errno, e.errno
    assert e.strerror == strerror, e.strerror
    assert e.filename == filename, e.filename
    assert e.filename2 == filename2, e.filename2
    assert e.args == args, e.args
    if text is not None:
        assert str(e) == text, str(e)


def winerror_none_str(errno, strerror, filename, filename2):
    # The fourth argument is winerror only on Windows. A stored None is
    # shown as [WinError None] except on PyPy, which treats None as
    # absent. Elsewhere the fourth argument is ignored and str() keeps
    # the Errno form.
    if sys.platform == "win32" and sys.implementation.name != "pypy":
        text = "[WinError None] %s: %r" % (strerror, filename)
    else:
        text = "[Errno %s] %s: %r" % (errno, strerror, filename)
    if filename2 is not None:
        text += " -> %r" % (filename2,)
    return text


class O(OSError):
    pass


class O2(OSError):
    def __init__(self, a, b):
        super().__init__(a, b)


class O4(OSError):
    def __init__(self, *a):
        pass


class ONew(OSError):
    def __new__(cls, *a):
        return super().__new__(cls, *a)


class OBoth(OSError):
    def __new__(cls, *a):
        return super().__new__(cls, *a)

    def __init__(self, *a):
        pass


class IntSub(int):
    pass


def exact_oserror():
    def empty(e, i):
        check_os(e, OSError, None, None, None, None, (), "")

    drive(lambda i: OSError(), empty)

    def one(errno):
        def check(e, i):
            check_os(e, OSError, None, None, None, None, (errno,), str(errno))

        drive(lambda i: OSError(errno), check)

    def two(errno):
        cls = ERRNO_TYPE[errno]
        text = "[Errno %s] x" % (errno,)

        def check(e, i):
            check_os(e, cls, errno, "x", None, None, (errno, "x"), text)

        drive(lambda i: OSError(errno, "x"), check)

    def three(errno):
        cls = ERRNO_TYPE[errno]
        text = "[Errno %s] x: 'f'" % (errno,)

        def check(e, i):
            check_os(e, cls, errno, "x", "f", None, (errno, "x"), text)

        drive(lambda i: OSError(errno, "x", "f"), check)

    def four(errno):
        cls = ERRNO_TYPE[errno]
        text = winerror_none_str(errno, "x", "f", None)

        def check(e, i):
            check_os(e, cls, errno, "x", "f", None, (errno, "x"), text)

        drive(lambda i: OSError(errno, "x", "f", None), check)

    def five(errno):
        cls = ERRNO_TYPE[errno]
        text = winerror_none_str(errno, "x", "f", "g")

        def check(e, i):
            check_os(e, cls, errno, "x", "f", "g", (errno, "x"), text)

        drive(lambda i: OSError(errno, "x", "f", None, "g"), check)

    for errno in ERRNOS:
        one(errno)
        two(errno)
        three(errno)
        four(errno)
        five(errno)


def file_not_found_direct():
    def check(e, i):
        check_os(
            e, FileNotFoundError, 2, "x", None, None, (2, "x"), "[Errno 2] x"
        )

    drive(lambda i: FileNotFoundError(2, "x"), check)

    def other(e, i):
        check_os(
            e, FileNotFoundError, 13, "x", None, None, (13, "x"), "[Errno 13] x"
        )

    drive(lambda i: FileNotFoundError(13, "x"), other)


def user_subclass():
    def two(e, i):
        check_os(e, O, 2, "x", None, None, (2, "x"), "[Errno 2] x")

    drive(lambda i: O(2, "x"), two)

    def only(e, i):
        check_os(e, O, None, None, None, None, ("only",), "only")

    drive(lambda i: O("only"), only)

    def with_file(e, i):
        check_os(e, O, 2, "x", "f", None, (2, "x"), "[Errno 2] x: 'f'")

    drive(lambda i: O(2, "x", "f"), with_file)


def python_init():
    def forwarded(e, i):
        check_os(e, O2, 2, "x", None, None, (2, "x"), "[Errno 2] x")

    drive(lambda i: O2(2, "x"), forwarded)

    def nosuper(e, i):
        check_os(e, O4, None, None, None, None, (), "")

    drive(lambda i: O4(2, "x"), nosuper)


def new_override():
    def replaced_new(e, i):
        check_os(e, ONew, 2, "x", None, None, (2, "x"), "[Errno 2] x")

    drive(lambda i: ONew(2, "x"), replaced_new)

    def replaced_both(e, i):
        check_os(e, OBoth, 2, "x", None, None, (2, "x"), "[Errno 2] x")

    drive(lambda i: OBoth(2, "x"), replaced_both)


def blocking_written():
    def check(e, i):
        check_os(e, BlockingIOError, 11, "x", None, None, (11, "x", 3), "[Errno 11] x")
        assert e.characters_written == 3, e.characters_written

    drive(lambda i: BlockingIOError(11, "x", 3), check)


def keyword_refusal():
    for _ in range(N):
        try:
            OSError(errno=2)
        except TypeError:
            pass
        else:
            raise AssertionError("OSError keyword")


def int_subclass_errno():
    n = IntSub(2)

    def check(e, i):
        check_os(e, FileNotFoundError, n, "x", None, None, (n, "x"), "[Errno 2] x")
        assert type(e.errno) is IntSub
        assert e.errno is n
        assert e.args[0] is n

    drive(lambda i: OSError(n, "x"), check)


def raise_and_catch():
    for i in range(N):
        try:
            raise O(2, "x")
        except OSError as e:
            check_os(e, O, 2, "x", None, None, (2, "x"), "[Errno 2] x")
        else:
            raise AssertionError("not raised")


def kept_alive():
    held = []
    for i in range(200):
        if i % 2 == 0:
            held.append(OSError(2, "x"))
        else:
            held.append(O(2, "x"))
    assert len(held) == 200
    for i, e in enumerate(held):
        if i % 2 == 0:
            check_os(e, FileNotFoundError, 2, "x", None, None, (2, "x"), "[Errno 2] x")
        else:
            check_os(e, O, 2, "x", None, None, (2, "x"), "[Errno 2] x")


exact_oserror()
file_not_found_direct()
user_subclass()
python_init()
new_override()
blocking_written()
keyword_refusal()
int_subclass_errno()
raise_and_catch()
kept_alive()
print("OK")
