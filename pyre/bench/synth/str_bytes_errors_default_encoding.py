# Hot loop of `str(bytes, errors="strict")` with the omitted-encoding
# default (utf-8). Hits `builtin_str`'s DEFAULT_ENCODING prebuilt.
# Output verified against CPython/PyPy.
try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 30000


def main():
    hits = 0
    for _ in range(N):
        if str(b"abc", errors="strict") == "abc":
            hits += 1
    print(hits)


main()
