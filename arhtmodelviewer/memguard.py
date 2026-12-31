"""No test may take the computer down by filling its memory: a test watches its own use and ends itself first, and the heavy ones take turns.

Tests start it by themselves (tests/__init__.py, and arhtmodelviewer/__init__.py for a script in tests/ or a process a test starts), and so does
the GPU's accuracy check (metal/check.py).  A run of the app has none: it plans its own memory.

    ARHT_MEMORY_GB=24     another limit for one process (GB; the default is a quarter of the computer's memory, 4 to 16)

Only the standard library, and nothing of the package: it is loaded before the package chooses a backend.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import tempfile
import threading
import time

ENDED = 86                  # the exit code of a process that ended itself here
LEAST_FREE = 0.12           # of the computer's memory: with less than this left, whoever uses it, a test of over SMALL ends
SMALL = 1.0                 # GB
EVERY = 0.25                # s
_ON = {}


def total_gb() -> float:
    if os.name == "nt":
        return _windows_memory()[1]
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def _windows_memory() -> tuple[float, float]:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "abcdefg"]
    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.b / 2 ** 30, s.a / 2 ** 30


def free_share() -> float:
    """The share of the computer's memory that is left."""
    if os.name == "nt":
        left, total = _windows_memory()
        return left / total
    if sys.platform == "darwin":
        v, n = ctypes.c_int(100), ctypes.c_size_t(4)
        ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_level", ctypes.byref(v), ctypes.byref(n), None, ctypes.c_size_t(0))
        return v.value / 100.0
    with open("/proc/meminfo") as f:
        q = dict(line.split(":", 1) for line in f)
    return int(q["MemAvailable"].split()[0]) / int(q["MemTotal"].split()[0])


def used_gb() -> float:
    """This process's memory, with what was compressed or swapped out, and on a Mac what it has on the GPU."""
    if sys.platform == "darwin":
        r = (ctypes.c_uint64 * 40)()                                    # (rusage_info_v2: a 16-byte uuid, then 64-bit numbers; the 8th is ri_phys_footprint)
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(r)):
            return 0.0
        return r[9] / 2 ** 30
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(f"n{i}", ctypes.c_size_t) for i in range(9)]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        get = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        get(ctypes.c_void_p(-1), ctypes.byref(c), c.cb)
        return c.n8 / 2 ** 30                                           # PrivateUsage
    with open("/proc/self/status") as f:
        q = dict(line.split(":", 1) for line in f)
    return sum(int(q[k].split()[0]) for k in ("VmRSS", "VmSwap") if k in q) / 2 ** 20


def limit_gb() -> float:
    try:
        return float(os.environ["ARHT_MEMORY_GB"])
    except (KeyError, ValueError):
        return min(max(total_gb() / 4.0, 4.0), 16.0)


def why_end(used: float, limit: float, free: float) -> str:
    if used > limit:
        return f"it uses {used:.1f} GB, and its limit is {limit:.1f} GB (ARHT_MEMORY_GB)"
    if free < LEAST_FREE and used > SMALL:
        return f"only {100 * free:.0f} % of this computer's memory is left, and it uses {used:.1f} GB"
    return ""


def start() -> None:
    """Watch this process from now on, and every process it starts that imports the app."""
    if _ON:
        return
    os.environ["ARHT_MEMORY_GUARD"] = "1"
    limit = limit_gb()
    _ON["limit"] = limit

    def watch():
        while True:
            try:
                why = why_end(used_gb(), limit, free_share())
            except Exception:                                           # noqa: BLE001 - never the reason a test fails
                return
            if why:
                os.write(2, f"\nSTOPPED to keep this computer running: {why}.\n".encode())
                os._exit(ENDED)
            time.sleep(EVERY)
    threading.Thread(target=watch, name="memguard", daemon=True).start()


def _script() -> str:
    """The name of the script in tests/ that this process runs, or nothing."""
    main = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    return os.path.basename(main) if os.path.basename(os.path.dirname(main)) == "tests" else ""


def begin() -> None:
    """For a test's process (a script in tests/, or one that a test started): the limit.  A script that is no unit test runs storms, servers
    or browsers, so it also waits for its turn, and has it until it ends."""
    script = _script()
    if script or os.environ.get("ARHT_MEMORY_GUARD") == "1":
        start()
    if script.endswith(".py") and not script.startswith("test_") and "turn" not in _ON:
        _ON["turn"] = turn(lambda x: print(x, file=sys.stderr, flush=True))
        _ON["turn"].__enter__()                                         # (the system gives the lock back when the process ends)


@contextlib.contextmanager
def turn(say=print):
    """One heavy test at a time on this computer: the next waits here until the one before it has ended, however it ended."""
    if os.environ.get("ARHT_HEAVY_TURN") == "1":                        # (started by the one whose turn it is)
        yield
        return
    f = open(os.path.join(tempfile.gettempdir(), "suswrf-heavy-test.lock"), "a+b")
    told = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not told:
                    say("Waiting for another heavy test on this computer to end ...")
                    told = True
                time.sleep(1.0)
        os.environ["ARHT_HEAVY_TURN"] = "1"
        yield
    finally:
        os.environ.pop("ARHT_HEAVY_TURN", None)
        f.close()
