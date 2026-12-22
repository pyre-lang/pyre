# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=loop:<unknown>
# Sort dict keys with a getitem key. A refused residual after a committed
# prefix must resume at the call so the blackhole does not read the
# unwritten result register.
N = 300
EXPECTED = ["gz", "bz2", "xz", "zst", "tar"]


def main():
    d = {
        "tar": "taropen",
        "gz": "gzopen",
        "bz2": "bz2open",
        "xz": "xzopen",
        "zst": "zstopen",
    }
    acc = 0
    i = 0
    while i < N:
        r = sorted(d, key=lambda c: d[c] == "taropen")
        if r != EXPECTED:
            raise AssertionError(r)
        acc += len(r)
        i += 1
    print("checksum", acc)
    print("PASS")


main()
