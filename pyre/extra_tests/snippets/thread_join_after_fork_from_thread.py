# pyre-check: gate=1
# ThreadJoinOnShutdown.test_3_join_in_forked_from_thread: a worker forks,
# and the child joins the pre-fork main Thread.  That handle must already
# be done or join waits forever (ubuntu dynasm suite TIMEOUT 300s).
# The handle pair is the OS mutex/condvar `_PyThread_AfterFork` rewrites;
# a parking_lot waiter inherited from the parent never wakes.
import os
import sys
import threading
import traceback

if not hasattr(os, "fork"):
    print("thread_join_after_fork_from_thread OK")
    raise SystemExit(0)

main_thread = threading.current_thread()


failures = []


def joiningfunc(mainthread):
    try:
        mainthread.join()
        print("end of thread", flush=True)
    except BaseException as exc:
        failures.append(exc)


def child():
    t = threading.Thread(target=joiningfunc, args=(main_thread,))
    print("end of main", flush=True)
    if main_thread.is_alive():
        raise AssertionError("pre-fork main Thread still alive in the child")
    t.start()
    t.join()
    if failures:
        raise failures[0]


def worker():
    # `threading.excepthook` only prints, so the main thread raises what
    # either process collects here.
    try:
        childpid = os.fork()
        if childpid == 0:
            code = 1
            try:
                child()
                code = 0
            except BaseException:
                traceback.print_exc()
            finally:
                sys.stderr.flush()
                os._exit(code)
        _pid, status = os.waitpid(childpid, 0)
        assert status == 0, f"child status {status}"
    except BaseException as exc:
        failures.append(exc)


w = threading.Thread(target=worker)
w.start()
w.join()
if failures:
    raise failures[0]
print("thread_join_after_fork_from_thread OK")
