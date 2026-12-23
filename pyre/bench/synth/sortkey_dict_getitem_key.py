# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=loop:_compute_keys_for_sorting
# Sort dict keys with a getitem key.
#
# An exact str key probes the dict without running Python code, so the sort-key
# loop compiles. The first sort is long enough to reach the threshold on its
# own: with only five-entry sorts, the item the counter fires on depends on
# what startup already counted, and firing on the last item compiles a finish
# instead of a loop.
#
# A str subclass key can run a Python `__eq__`, so its getitem is a residual
# the walk refuses after a committed prefix. The blackhole must resume at that
# call; past it, the result register was never written.
N = 300
EXPECTED = ["gz", "bz2", "xz", "zst", "tar"]


class Key(str):
    pass


def sort_names(d):
    return sorted(d, key=lambda c: d[c] == "taropen")


def main():
    d = {
        "tar": "taropen",
        "gz": "gzopen",
        "bz2": "bz2open",
        "xz": "xzopen",
        "zst": "zstopen",
    }
    long = {"k%d" % i: "taropen" if i == 0 else "" for i in range(3000)}
    if sort_names(long)[-1] != "k0":
        raise AssertionError("long")
    acc = 0
    for names in (d, {Key(k): v for k, v in d.items()}):
        i = 0
        while i < N:
            r = sort_names(names)
            if r != EXPECTED:
                raise AssertionError(r)
            acc += len(r)
            i += 1
    print("checksum", acc)
    print("PASS")


main()
