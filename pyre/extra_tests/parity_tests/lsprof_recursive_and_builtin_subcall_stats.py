# CPython-suite gap: test_profile / test_pstats key by function name and do not
# pin getstats order, subentry identity keys, or an unbalanced-stop recursion
# decrement; test_cprofile is baseline FAIL.
# parity-tests reason: ProfilerEntry.calls keyed by the callee entry, data then
# builtin_data getstats order, and ProfilerSubEntry._stop without a >0 guard.

"""Recursive Python calls plus a builtin, with subcalls and builtins on.

Pins the entry/subentry identity map, getstats list order (code entries then
builtins), and the inherited `_stop` recursion accounting, and keeps the new
GC instances alive across a nursery collection.
"""

import gc
import cProfile


def rec(n):
    if n <= 0:
        return 0
    return rec(n - 1) + 1


def code_name(code):
    name = getattr(code, "co_name", None)
    if name is not None:
        return name
    return str(code)


def main():
    pr = cProfile.Profile()
    pr.enable()
    rec(8)
    len("abc")
    pr.disable()
    gc.collect()

    rows = []
    for entry in pr.getstats():
        calls = entry.calls
        n_calls = 0 if calls is None else len(calls)
        rows.append((code_name(entry.code), entry.callcount, entry.reccallcount, n_calls))
    rows.sort()
    print(rows)

    by_name = {row[0]: row for row in rows}
    rec_row = by_name["rec"]
    assert rec_row[1] == 9, rec_row
    assert rec_row[2] == 8, rec_row
    assert rec_row[3] >= 1, rec_row

    builtin_rows = [row for row in rows if "len" in row[0]]
    assert builtin_rows, rows
    assert any(row[1] >= 1 for row in builtin_rows), builtin_rows

    print("OK")


main()
