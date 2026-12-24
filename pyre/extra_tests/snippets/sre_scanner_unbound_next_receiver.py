# pyre-check: gate=1
# Unbound scanner methods refuse surplus arguments with the text of their own
# signature. `bench/synth/sre_scanner_unbound_next_receiver.py` has the foreign
# receiver of `__next__`, interpreted and compiled.
import re
import sys

it = re.compile("a").scanner("a")
T = type(it)


def expect_typeerror(fn, message):
    try:
        fn()
    except TypeError as e:
        if str(e) != message:
            raise AssertionError("got %r want %r" % (str(e), message))
    else:
        raise AssertionError("expected TypeError: %s" % message)


expect_typeerror(lambda: T.match(it, 1), "prefixmatch() takes no arguments")
expect_typeerror(lambda: T.match(it, x=1), "prefixmatch() takes no arguments")
expect_typeerror(lambda: T.prefixmatch(it, 1), "prefixmatch() takes no arguments")
expect_typeerror(lambda: T.search(it, 1), "search() takes no arguments")
expect_typeerror(lambda: T.search(it, x=1), "search() takes no arguments")
# `W_SRE_Scanner` is an iterator, which the reference type is not. The two
# methods use the slot-wrapper zero-argument refusal.
if sys.implementation.name == "cpython":
    assert not hasattr(T, "__iter__") and not hasattr(T, "__next__")
else:
    expect_typeerror(lambda: T.__iter__(it, 1), "expected 0 arguments, got 1")
    expect_typeerror(lambda: T.__next__(it, 1), "expected 0 arguments, got 1")
