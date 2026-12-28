# pyre-check: gate=1
# An uncaught KeyboardInterrupt ends the process by SIGINT whether the program
# raised it or the default SIGINT handler did, and a class test on it answers
# before the exception has been normalized to an instance.
import signal
import subprocess
import sys

if sys.platform != "win32":
    RAISERS = [
        "raise KeyboardInterrupt",
        "import signal\nsignal.raise_signal(signal.SIGINT)\nfor _ in range(999): pass",
        "import os, signal, time\nos.kill(os.getpid(), signal.SIGINT)\n"
        "for _ in range(999): time.sleep(0.01)",
    ]
    for source in RAISERS:
        process = subprocess.run(
            [sys.executable, "-c", source], stderr=subprocess.PIPE
        )
        assert b"KeyboardInterrupt" in process.stderr, process.stderr
        assert process.returncode == -signal.SIGINT, (source, process.returncode)

    # `sys.addaudithook` swallows an Exception a hook raises and lets every
    # other BaseException out.
    HOOK = (
        "import signal, sys\n"
        "def hook(event, args):\n"
        "    if event == 'sys.addaudithook':\n"
        "        signal.raise_signal(signal.SIGINT)\n"
        "        for _ in range(999): pass\n"
        "sys.addaudithook(hook)\n"
        "try:\n"
        "    sys.addaudithook(print)\n"
        "except KeyboardInterrupt:\n"
        "    print('interrupted')\n"
    )
    process = subprocess.run([sys.executable, "-c", HOOK], stdout=subprocess.PIPE)
    assert process.stdout.strip() == b"interrupted", process.stdout

print("ok")
