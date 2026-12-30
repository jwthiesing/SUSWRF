"""CuPy over Metal -- Atmos-WRF's stand-in, not the real CuPy.  A copy of the CPU backend's (arhtmodelviewer/cpu/shim) on arhtmodelviewer.metal.

On the import path only when the viewer runs with the Metal backend.  Arrays are NumPy arrays
(:class:`arhtmodelviewer.metal.arrays.ndarray`); every NumPy function is re-exported returning them;
CUDA kernels compile for the CPU (:mod:`arhtmodelviewer.metal.kernels`).
"""
from __future__ import annotations

import numpy as _np

from arhtmodelviewer.metal import arrays as _arrays
from arhtmodelviewer.metal.kernels import ElementwiseKernel, RawKernel, RawModule, ReductionKernel  # noqa: F401

__version__ = "14.2.0"
__cpu_backend__ = True             # (code that asks this wants to know whether raw CUDA-only paths work: docs/METAL.md)
__metal_backend__ = True

ndarray = _arrays.ndarray
ufunc = _np.ufunc

from numpy import (bool_, byte, complex64, complex128, csingle, cdouble, double, dtype, e, euler_gamma,  # noqa: E402,F401
                   finfo, float16, float32, float64, floating, generic, iinfo, inexact, inf, int8, int16,
                   int32, int64, integer, intc, intp, longlong, nan, newaxis, number, pi, signedinteger,
                   single, ubyte, uint8, uint16, uint32, uint64, uintc, uintp, ulonglong, unsignedinteger,
                   can_cast, result_type, promote_types, ndim, isscalar, issubdtype, shape, size)
from numpy import bool as bool  # noqa: E402,F401,A001

from . import cuda  # noqa: E402,F401
from . import _core  # noqa: E402,F401


def empty(shape, dtype=float, order="C"):
    return _arrays.placed(shape, dtype, order)


def zeros(shape, dtype=float, order="C"):
    return _arrays.placed(shape, dtype, order, zero=True)


def _like(a, dtype, order, shape, zero=False):
    if order in ("K", "A", "C", None) and (order == "C" or getattr(a, "flags", None) is None or a.flags.c_contiguous):
        return _arrays.placed((a.shape if hasattr(a, "shape") else _np.shape(a)) if shape is None else shape, (a if hasattr(a, "dtype") else _np.asarray(a)).dtype if dtype is None else dtype, zero=zero)
    with _arrays.POOL:
        return (_np.zeros_like if zero else _np.empty_like)(_arrays._plain(a), dtype=dtype, order=order or "K", shape=shape).view(ndarray)


def empty_like(prototype, dtype=None, order="K", subok=None, shape=None):
    return _like(prototype, dtype, order, shape)


def zeros_like(a, dtype=None, order="K", subok=None, shape=None):
    return _like(a, dtype, order, shape, zero=True)


def _new(func, a, **kw):
    """``func`` of host or device data as a new array in the pool."""
    _arrays._touch(a)
    with _arrays.POOL:
        return _arrays.own(func(_arrays._plain(a), **kw))


def asarray(a, dtype=None, order=None, *, blocking=False):
    """Device copy of host data; an array that already is one comes back as it is."""
    if isinstance(a, ndarray):
        if dtype is None or _np.dtype(dtype) == a.dtype:
            if order in (None, "K", "A") or (order == "C" and a.flags.c_contiguous) or (
                    order == "F" and a.flags.f_contiguous):
                return a
        return a.astype(dtype or a.dtype, order=order or "K", copy=False)
    return _new(_np.array, a, dtype=dtype, order=order or "K", copy=True)


def array(obj, dtype=None, copy=True, order="K", subok=False, ndmin=0, *, blocking=False):
    if isinstance(obj, ndarray) and ndmin <= obj.ndim:
        return obj.astype(obj.dtype if dtype is None else dtype, order=order, copy=True if copy is None else copy)
    return _new(_np.array, obj, dtype=dtype, copy=True if copy is None else copy, order=order, ndmin=ndmin)


def asanyarray(a, dtype=None, order=None):
    return asarray(a, dtype, order)


def ascontiguousarray(a, dtype=None):
    if isinstance(a, ndarray) and a.flags.c_contiguous and (dtype is None or _np.dtype(dtype) == a.dtype):
        return a
    if isinstance(a, ndarray) and a.ndim:
        return a.astype(a.dtype if dtype is None else dtype, order="C")
    return _new(_np.array, a, dtype=dtype, order="C", ndmin=1, copy=True)


def asfortranarray(a, dtype=None):
    return _new(_np.asfortranarray, a, dtype=dtype)


def asnumpy(a, stream=None, order="C", out=None, *, blocking=True):
    """Host copy (CuPy copies device -> host; NumPy input comes back as it is)."""
    if isinstance(a, ndarray):
        return a.get(order=order, out=out)
    if out is not None:
        out[...] = a
        return out
    return _np.asarray(a, order=order)


def get_array_module(*args):
    import sys
    for a in args:
        if isinstance(a, ndarray):
            return sys.modules[__name__]
    return _np


def fuse(*args, **kwargs):
    """cupy.fuse: a no-op on the CPU (NumPy runs the Python function as written)."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


def is_available():
    return True


def get_default_memory_pool():
    return cuda.memory._DEFAULT_POOL


def get_default_pinned_memory_pool():
    return cuda.memory._PINNED_POOL


def show_config(*, _full=False):
    from arhtmodelviewer.metal import rt
    print("CuPy stand-in on Metal (Atmos-WRF):", rt.device()[0])


def __getattr__(name):
    """Every other NumPy name, returning stand-in arrays."""
    if name.startswith("__"):
        raise AttributeError(name)
    if name in ("random", "fft", "linalg", "testing", "polynomial"):
        import importlib
        sub = getattr(_np, name)
        val = _arrays.proxy_module(f"cupy.{name}", sub if name != "testing" else importlib.import_module("numpy.testing"))
        if name == "random":
            val.RandomState = _arrays.RandomState         # CuPy's dtype keyword on the float samplers
    else:
        try:
            obj = getattr(_np, name)
        except AttributeError:
            raise AttributeError(f"module 'cupy' (the viewer's CPU stand-in) has no attribute {name!r}") from None
        if isinstance(obj, type) or not callable(obj):
            val = obj
        elif isinstance(obj, _np.ufunc):
            val = _arrays.ufunc(obj)
        else:
            val = _arrays.wrapped(obj)
    globals()[name] = val
    return val
