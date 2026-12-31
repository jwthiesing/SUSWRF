"""The C side (runtime/metal_rt.mm) from Python: building it, the pool as NumPy's allocator, and the syncs."""
from __future__ import annotations

import collections
import ctypes
import hashlib
import os
import subprocess
import sys
import threading
import traceback
from ctypes import c_char_p, c_double, c_int, c_size_t, c_uint, c_ulonglong, c_void_p

import numpy as np

from . import CACHE, HERE

_SRC = HERE / "runtime" / "metal_rt.mm"
_LOCK = threading.Lock()
_LIB = None


class MetalError(RuntimeError):
    pass


def _build():
    src = _SRC.read_bytes()
    out = CACHE / f"metal_rt-{hashlib.sha256(src).hexdigest()[:16]}.dylib"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        r = subprocess.run(["/usr/bin/xcrun", "clang++", "-std=c++17", "-O2", "-fobjc-arc", "-shared", "-w", "-framework", "Metal",
                            "-framework", "Foundation", str(_SRC), "-o", str(tmp)], capture_output=True, text=True)
        if r.returncode:
            raise MetalError("the Metal runtime did not build: " + r.stderr[-2000:])
        os.replace(tmp, out)
    return out


@ctypes.PYFUNCTYPE(c_int, c_void_p)
def _told(_):
    print("metalrt: the CPU touched what the GPU has, unannounced, just before:", file=sys.stderr)
    traceback.print_stack(sys._getframe(1), limit=6)
    return 0


def lib():
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                L = ctypes.CDLL(str(_build()))
                for name, res, args in (
                        ("mr_error", c_char_p, []), ("mr_gpu_error", c_int, [c_char_p, c_int]), ("mr_init", c_int, []),
                        ("mr_device", None, [c_char_p, c_int, c_void_p]), ("mr_limits", None, [c_int, c_double]), ("mr_guard", None, [c_int]),
                        ("mr_alloc", c_void_p, [c_size_t]), ("mr_free", None, [c_void_p]), ("mr_handler", c_void_p, []), ("mr_trim", c_size_t, []),
                        ("mr_stats", None, [c_void_p]), ("mr_host", c_int, [c_void_p, c_int]), ("mr_busy", c_int, [c_void_p, c_int]), ("mr_gpu_first", None, [c_int]), ("mr_flush", None, []), ("mr_sync", None, []),
                        ("mr_pending", c_int, []), ("mr_owns", c_int, [c_void_p]), ("mr_extent", c_size_t, [c_void_p]), ("mr_gpu", c_ulonglong, [c_void_p]),
                        ("mr_compile", c_void_p, [c_char_p, c_char_p, c_int, c_void_p, c_void_p, c_void_p]),
                        ("mr_launch", c_int, [c_void_p, c_void_p, c_size_t, c_void_p, c_int, c_void_p, c_void_p, c_int, c_void_p, c_void_p, c_size_t])):
                    f = getattr(L, name)
                    f.restype, f.argtypes = res, args
                if L.mr_init():
                    raise MetalError(L.mr_error().decode())
                L.mr_on_touch.argtypes = [c_void_p]
                L.mr_on_touch(ctypes.cast(_told, c_void_p))
                g = os.environ.get("ARHTMODELVIEWER_METAL_GUARD", "1")
                if g != "0":
                    L.mr_guard(2 if g == "2" else 1)
                if os.environ.get("ARHTMODELVIEWER_METAL_SYNC", "0") != "0":       # (to tell a missed wait from a wrong kernel)
                    L.mr_limits(1, 0.0)
                    L.mr_wait_each(1)
                _LIB = L
    return _LIB


# ------------------------------------------------------------------ NumPy allocating from the pool
def _numpy_api(index, restype, *argtypes):
    cap = np._core._multiarray_umath._ARRAY_API
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = c_void_p, [ctypes.py_object, c_char_p]
    table = ctypes.cast(get(cap, None), ctypes.POINTER(c_void_p))
    return ctypes.PYFUNCTYPE(restype, *argtypes)(table[index])


_set_handler = _numpy_api(304, ctypes.py_object, ctypes.py_object)          # PyDataMem_SetHandler: returns the one before
_new_capsule = ctypes.pythonapi.PyCapsule_New
_new_capsule.restype, _new_capsule.argtypes = ctypes.py_object, [c_void_p, c_char_p, c_void_p]
_CAPSULE = None


class _Pool:
    """``with POOL:`` every NumPy array made on this thread has its memory in the pool.  Reentrant."""
    _tl = threading.local()

    def __enter__(self):
        global _CAPSULE
        d = self._tl.__dict__
        n = d.get("n", 0)
        d["n"] = n + 1
        if not n:
            if _CAPSULE is None:
                _CAPSULE = _new_capsule(lib().mr_handler(), b"mem_handler", None)
            d["old"] = _set_handler(_CAPSULE)

    def __exit__(self, *exc):
        d = self._tl.__dict__
        d["n"] -= 1
        if not d["n"]:
            _set_handler(d.pop("old"))


POOL = _Pool()


# ------------------------------------------------------------------ syncs
_base_interface = np.ndarray.__dict__["__array_interface__"].__get__


def _slow_address(a) -> int:
    return _base_interface(a)["data"][0]


_word = ctypes.c_size_t.from_address
_DATA = object.__basicsize__                              # PyArrayObject's first field after the object's own: its data


def address(a) -> int:
    return _word(id(a) + _DATA).value


if any(address(x) != _slow_address(x) for x in (np.zeros(3), np.zeros((4, 5), np.float32)[1:, ::2], np.zeros(9)[::-1], np.zeros(()))):
    address = _slow_address                               # noqa: F811 - another layout than CPython's and NumPy's usual one


#: the last such error, whichever thread it was raised on: the run ends on it too (sim.py)
GAVE_UP = None


def check():
    """Raise what went wrong on the GPU since the last look: its results cannot be trusted."""
    global GAVE_UP
    buf = ctypes.create_string_buffer(1000)
    if lib().mr_gpu_error(buf, 1000):
        GAVE_UP = "the GPU gave up on a batch of kernels: " + buf.value.decode(errors="replace")
        raise MetalError(GAVE_UP)


#: where the CPU waited, by the caller outside this package (ARHTMODELVIEWER_METAL_WAITS=1): each costs a round trip
WAITS = collections.Counter() if os.environ.get("ARHTMODELVIEWER_METAL_WAITS", "0") != "0" else None


def _callers(f, n=3):
    while f and n:
        yield f"{'/'.join(f.f_code.co_filename.split('/')[-2:])}:{f.f_lineno} {f.f_code.co_name}"
        f, n = f.f_back, n - 1


def _waited():
    f = sys._getframe(2)
    while f and (str(HERE) in f.f_code.co_filename or "numpy" in f.f_code.co_filename):
        f = f.f_back
    WAITS[" < ".join(_callers(f)) or "?"] += 1


def host(a, write=False):
    """The CPU is about to read (or write) array ``a``."""
    if a.size and lib().mr_host(address(a), 1 if write else 0):
        if WAITS is not None:
            _waited()
        check()


def sync():
    if WAITS is not None and lib().mr_pending():
        _waited()
    lib().mr_sync()
    check()


def flush():
    lib().mr_flush()


def stats() -> dict:
    v = (c_ulonglong * 9)()
    lib().mr_stats(v)
    return dict(zip(("launches", "commits", "waits", "faults", "buffers", "used_bytes", "idle_bytes", "waiting_bytes", "gpu_us"), v))


def guard(on=True, tell=False):
    """See metal_rt.mm.  ``tell`` (ARHTMODELVIEWER_METAL_GUARD=2) also writes the Python stack of every unannounced touch to stderr."""
    lib().mr_guard((2 if tell else 1) if on else 0)


def device() -> tuple[str, int]:
    buf, n = ctypes.create_string_buffer(200), c_ulonglong()
    lib().mr_device(buf, 200, ctypes.byref(n))
    return buf.value.decode(), n.value
