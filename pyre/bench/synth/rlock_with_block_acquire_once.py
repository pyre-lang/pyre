# Regression oracle: `with lock:` takes the lock once per iteration.  When the
# trace stops inside `acquire` after an effect, running the call again would
# leave the recursion count above zero after the block, and the lock would
# still be owned at the end.
import _thread


def held(lock):
    with lock:
        return 1


def main():
    lock = _thread.RLock()
    n = 0
    for _ in range(4000):
        n += held(lock)
    print(n)
    print(lock._is_owned())


main()
