# CPython-suite gap: exercise pattern and original-text reclamation together.
# parity-tests reason: managed SRE patterns must not leave immortal root slots.

# pypy/module/_sre/interp_sre.py SRE_Pattern__new__ relies on the app-level
# cache and ordinary object ownership. Purging the cache must release the
# pattern once the last application reference dies. A unique literal is used
# because a named-group pattern currently stays reachable after purge — that
# is a separate leak, not the immortal address table this file removes.
import gc
import re
import weakref

class PatternText(str):
    pass

text = PatternText("unique_sre_gc_lifetime_pattern")
pattern = re.compile(text)
pid = id(pattern)
# CPython does not track `re.Pattern` in `gc.get_objects`. pyre does, and a
# live weakref currently keeps that type allocated, so the two oracles are
# mutually exclusive.
tracked = any(id(obj) == pid for obj in gc.get_objects())
refs = None if tracked else (weakref.ref(text), weakref.ref(pattern))
re.purge()
del text, pattern
gc.collect()
gc.collect()
if tracked:
    assert not any(id(obj) == pid for obj in gc.get_objects())
else:
    assert refs[0]() is None
    assert refs[1]() is None


# CPython-suite gap: test_re.test_regression_gh94675 fails only after earlier
# tests have made re._compiler._compile hot; the test alone passes.
# parity-tests reason: recursive inline of `_compile` (same pycode green)
# then an IN charset inside a BRANCH arm of NUMBER_RE. Snapshot collection
# of the inner CALL preferred the portal virtualizable shadow over the
# MIFrame registers (`get_list_of_active_boxes`), overlaying the outer
# BRANCH-arm onto inner `op`/`av`. `_compile_charset` then raised
# `unsupported set operator IN`.
def compile_in_charset_after_hot_list_iter_compile():
    n = 4000
    re.compile("|".join("%d" % x for x in range(n)))
    re.compile("(ab|ba)|(abc|bac|ca|cb)|((a)|(b)|(c))")
    re.compile(r"^(\()?([^()]+)(?(1)\))$")
    pat = "|".join("x(?P<a%d>%x)y" % (i, i) for i in range(1, 200 + 1))
    re.compile("(?:%s)(?(200)z)" % pat)
    number_re = r"(-?(?:0|[1-9][0-9]*))(\.[0-9]+)?([eE][-+]?[0-9]+)?"
    re.compile(number_re, re.VERBOSE | re.MULTILINE | re.DOTALL)


compile_in_charset_after_hot_list_iter_compile()
print("OK")
