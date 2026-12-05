# CPython-suite gap: test.test_statistics TestHarmonicMean.test_invalid_type_error
# only raises TypeError when the method runs isolated; the full module warms a
# numeric harmonic_mean trace first, then SIGSEGVs on the mixed-str payload.
# parity-tests reason: zip(_fail_neg) must re-raise TypeError from `x < 0`
# after that numeric trace, via OperationError.match against StopIteration.

"""Zip a fail-neg generator after numeric warmup; mixed str must TypeError."""


def fail_neg(values):
    for x in values:
        if x < 0:
            raise ValueError("neg")
        yield x


def consume(data):
    n = len(data)
    weights = [1] * n
    total = 0
    for w, x in zip(weights, fail_neg(data)):
        total += w / x if w else 0
    return total


def expect_typeerror(data):
    try:
        consume(data)
    except TypeError as exc:
        text = str(exc)
        assert "str" in text and "int" in text, text
        return
    raise AssertionError("expected TypeError", data)


expect_typeerror([1, "2", 3, "4", 5])

for _ in range(30):
    consume([2, 4, 4, 8, 16, 16])
    consume([1, 2, 3, 3, 3, 4, 5, 6] * 10)
    consume([1.0, 2.0, 4.0, 8.0])

expect_typeerror(["1", "2", "3"])
expect_typeerror([1, "2", 3, "4", 5])
expect_typeerror([2.3, 3.4, 4.5, "5.6"])

print("OK")
