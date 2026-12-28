# CPython-suite gap: importing difflib does not assert that a nested inline
# call made while a `with` body is on the stack leaves the saved `__exit__`
# in its slot.
# parity-tests reason: a call made while a `with` body is on the stack must
# leave the saved `__exit__` in its slot.

try:
    import pypyjit
except ImportError:
    pass
else:
    pypyjit.set_param("threshold=11,function_threshold=3,decay=0")
import difflib

matcher = difflib.SequenceMatcher(None, "abcd", "bcde")
print(matcher.ratio())
print("OK")
