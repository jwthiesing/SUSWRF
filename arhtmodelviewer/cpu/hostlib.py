"""ArWen's CPU preparation library (``gpuwm_preprocess_cpu``) where it has no build: on a Mac.

ArWen tells a state in host memory from one on the card by ``isinstance(state.p, numpy.ndarray)``.  The stand-in's arrays
are NumPy arrays, so on this backend a running storm's pressure and some of its field arithmetic go through that library.
Windows has it (the ``gpuwm-native`` wheel) and nothing here is used there.  For a system without one,
``runtime/host_entries.cpp`` has the entries a storm calls, with the library's own arithmetic; an entry it does not have
stops the run with its name, as ArWen does for a library older than itself.

ArWen's NumPy files (the coefficients of RRTMG and others, ``gpuwm.io.npfiles``) are read through a second library of its
own, the NetCDF writer's.  Where that has no build either, NumPy reads them (:func:`read_npz`).
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os

log = logging.getLogger(__name__)
_LIB = None


def library():
    """The entries, compiled once and run on the kernels' threads."""
    global _LIB
    if _LIB is None:
        from . import RUNTIME, kernels
        src = (RUNTIME / "host_entries.cpp").read_text(encoding="utf-8")
        kernels.runtime()                    # the pool (and its address) first
        key = "host-" + hashlib.sha256((kernels._compiler_id() + src).encode()).hexdigest()[:24]
        lib = ctypes.CDLL(str(kernels._build_dll(src, key, "the host preparation entries", [])))
        lib.cc_host_init.argtypes = [ctypes.c_void_p]
        lib.cc_host_init.restype = None
        lib.cc_host_init(kernels._PARALLEL)
        lib.gpuwm_portable_unary_f64.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                 ctypes.c_size_t]
        lib.gpuwm_portable_unary_f64.restype = ctypes.c_int32
        _LIB = lib
    return _LIB


def whole_fields() -> None:
    """RRTMG's cloud fraction takes ``exp`` a cell at a time in Python where its arrays are NumPy's (10 s a call at 128 x 128 km,
    1 km).  Here the same glibc ``expf`` over the whole array: the same bits.  Called when a run takes a physics suite, since
    ``rrtmgp`` imports CuPy, which must wait until the backend is chosen."""
    from gpuwm.core import noahmp_libm, rrtmgp
    if hasattr(rrtmgp, "_host_expf"):
        rrtmgp._host_expf = noahmp_libm.expf_array


def read_npz() -> None:
    """``npfiles.load`` by NumPy when ArWen's reader has no library here.  Both check a member's CRC-32, and neither
    unpickles anything here."""
    try:
        from gpuwm.io import ncdata, npfiles
    except ImportError:
        return
    own = npfiles.load
    if getattr(own, "_stand_in", False):
        return

    def load(file, *args, **kwds):
        try:
            ncdata._library()
        except Exception as e:               # noqa: BLE001 - ArWen has its own class for "no library"
            log.debug("NumPy reads %s: %s", file, e)
            import io

            import numpy as np
            return np.load(io.BytesIO(file) if isinstance(file, (bytes, bytearray, memoryview)) else file, allow_pickle=False)
        return own(file, *args, **kwds)

    load._stand_in = True
    npfiles.load = load
    count_sha256(npfiles, ncdata)


class Sha256:
    """``npfiles.Sha256`` (ArWen 3.1.4 marks every new set of boundary tables with one) by Python's own hashlib."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256()

    def update(self, data) -> None:
        import numpy as np
        if isinstance(data, np.ndarray):                 # any type of number, in C order
            data = np.ascontiguousarray(data).reshape(-1).view(np.uint8) if data.size else b""
        self._hash.update(data)

    def update_file(self, stream, nbytes: int) -> int:
        done = 0
        while done < nbytes and (piece := stream.read(min(1 << 24, nbytes - done))):
            self._hash.update(piece)
            done += len(piece)
        return done

    def digest(self) -> bytes:
        return self._hash.digest()

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


def count_sha256(npfiles, ncdata) -> None:
    """ArWen's checksums, where the library that counts them is not there."""
    if not hasattr(npfiles, "Sha256"):                   # (before 3.1.4)
        return
    try:
        ncdata._library()
        return
    except Exception as e:                               # noqa: BLE001 - as above
        log.debug("Python counts ArWen's checksums: %s", e)

    def sha256(array) -> str:
        if not (array.flags.c_contiguous or array.flags.f_contiguous):
            raise ValueError("the memory must be contiguous")
        return hashlib.sha256(array.reshape(-1, order="A").view("u1") if array.size else b"").hexdigest()

    def sha256_file(path) -> str:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    npfiles.Sha256, npfiles.sha256, npfiles.sha256_file = Sha256, sha256, sha256_file


def install() -> bool:
    """ArWen's own library when there is one, else :func:`library`.  Nothing on Windows."""
    if os.name == "nt":
        return False
    try:
        from gpuwm.core import portable_math
    except ImportError:                      # ArWen not installed (yet)
        return False
    read_npz()
    own = portable_math._load
    if getattr(own, "_stand_in", False):
        return True

    def load():
        return own() or library()

    load._stand_in = True
    portable_math._load = load
    return True
