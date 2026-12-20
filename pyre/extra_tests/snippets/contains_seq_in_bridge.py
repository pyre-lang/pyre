# pyre-check: gate=1
# Sequential `in` tests on one local string, crossing a compiled bridge.
# After a CONTAINS helper returns, blackhole resume writes the call
# destination at the live after the call.
try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass


def normalize_like(localename):
    code = localename.lower()
    if ':' in code:
        code = code.replace(':', '.')
    if '@' in code:
        code, modifier = code.split('@', 1)
    else:
        modifier = ''
    if '.' in code:
        langname, encoding = code.split('.')[:2]
        return langname, encoding, modifier
    return code, '', modifier


# Warm a no-dot trace, then introduce dots so a bridge is compiled.
warm = ["en_us", "c", "posix", "de_de", "fr_fr"]
hot = ["en_us.utf-8", "en_us@euro", "en_us.utf-8@euro", "fr_fr.iso8859-1"]
expected = [
    ("en_us", "utf-8", ""),
    ("en_us", "", "euro"),
    ("en_us", "utf-8", "euro"),
    ("fr_fr", "iso8859-1", ""),
]
ok = 0
for i in range(300):
    for n in warm:
        normalize_like(n)
    ok += 1
for i in range(200):
    for n in hot:
        a = normalize_like(n)
    ok += 1
assert ok == 500
assert a == expected[-1], a
got = [normalize_like(n) for n in hot]
assert got == expected, got
