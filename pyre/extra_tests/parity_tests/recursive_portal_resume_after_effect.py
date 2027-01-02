# CPython-suite gap: warm up a coroutine with an untaken await branch, then
# resume the same code through that branch.
# parity-tests reason: Replaying the caller or entering
# a recursive callee twice increments a slot twice before GET_AWAITABLE.
hits = [0] * 6


async def recurse(n, take):
    hits[n] += 1
    if take and n:
        return 1 + await recurse(n - 1, take)
    return n


def drive(c):
    try:
        c.send(None)
    except StopIteration as e:
        return e.value
    raise AssertionError("unexpected suspension")


for i in range(2000):
    assert drive(recurse(5, False)) == 5
assert hits == [0] * 5 + [2000], hits
for i in range(2000):
    assert drive(recurse(5, True)) == 5
assert hits == [2000] * 5 + [4000], hits
print("OK")
