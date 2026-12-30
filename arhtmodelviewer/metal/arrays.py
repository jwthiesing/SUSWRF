"""The Metal backend's array: the CPU stand-in's, with its memory in the pool and a wait before the CPU touches what the GPU has.

Rule: anything that lets the CPU read or write elements goes through :func:`rt.host` first; anything that only makes another view
does not.  Methods are wrapped by table, and one the table does not know waits for everything, so a method NumPy adds later is
slow, not wrong.  What Python cannot see (``np.asarray(a)``, C code holding a plain view) is the guard's (rt.guard).
"""
from __future__ import annotations

import threading as _threading

import numpy as _np

from arhtmodelviewer.cpu import arrays as _cpu
from arhtmodelviewer.cpu.arrays import MemoryPointer  # noqa: F401

from . import ops, rt
from .rt import POOL, host

_ND = _np.ndarray

#: ndarray's own names that never touch an element (views, shapes) or that go through __array_ufunc__ / __getitem__
METADATA = frozenset("""view transpose swapaxes squeeze diagonal setflags getfield T mT shape strides ndim size itemsize nbytes dtype flags base _set_shape _set_dtype
real imag device __len__ __new__ __doc__ __hash__ __sizeof__ __array_priority__ __array_finalize__ __array_struct__ __array_namespace__ to_device
__dlpack_device__ __class_getitem__ __array_wrap__ __iter__ __getattribute__ __getstate__
__add__ __radd__ __iadd__ __sub__ __rsub__ __isub__ __mul__ __rmul__ __imul__ __truediv__ __rtruediv__ __itruediv__ __floordiv__ __rfloordiv__ __ifloordiv__
__mod__ __rmod__ __imod__ __divmod__ __rdivmod__ __pow__ __rpow__ __ipow__ __matmul__ __rmatmul__ __imatmul__ __and__ __rand__ __iand__ __or__ __ror__ __ior__
__xor__ __rxor__ __ixor__ __lshift__ __rlshift__ __ilshift__ __rshift__ __rrshift__ __irshift__ __neg__ __pos__ __abs__ __invert__
__lt__ __le__ __eq__ __ne__ __gt__ __ge__""".split())
#: defined by hand below
BY_HAND = frozenset("""fill copy astype clip __array_ufunc__ __array_function__ __getitem__ __setitem__ __array_interface__ data ctypes flat reshape ravel __buffer__ __release_buffer__""".split())
#: only read this array (their arguments are looked at too, ``out=`` as written)
READS = frozenset("""all any argmax argmin argpartition argsort choose compress conj conjugate cumprod cumsum dot dump dumps flatten item max mean min
nonzero prod repeat round searchsorted std sum take tobytes tofile tolist trace var __array__ __bool__ __complex__ __contains__ __copy__ __deepcopy__ __dlpack__ __float__
__format__ __index__ __int__ __reduce__ __reduce_ex__ __repr__ __str__""".split())
#: write it
WRITES = frozenset("byteswap partition put resize setfield sort __delitem__ __setstate__".split())
_SCALARS = frozenset("""all any argmax argmin max mean min prod std sum trace var dot take ptp""".split())       # 0-d arrays, as CuPy's


#: NumPy functions that only look at shapes and make views, or go through the methods above
VIEWS = frozenset("""shape ndim size result_type can_cast may_share_memory shares_memory broadcast_to broadcast_arrays broadcast_shapes moveaxis rollaxis transpose
matrix_transpose permute_dims swapaxes expand_dims squeeze zeros_like empty_like ones_like iscomplexobj isrealobj atleast_1d atleast_2d atleast_3d flip
fliplr flipud split array_split vsplit hsplit dsplit reshape ravel diagonal""".split())


#: where 64-bit arrays start whose own address was asked for: found in a table, such an address may be of another table
ADDRESSED: set = set()


def _touch(x, write=False, depth=0):
    """The CPU will read (or write) every array in ``x``."""
    if isinstance(x, _ND):
        host(x, write)
    elif type(x) in (tuple, list):
        if depth < 4:
            for y in x:
                if isinstance(y, (_ND, tuple, list)):
                    _touch(y, write, depth + 1)
    elif type(x) is dict:
        for y in x.values():
            _touch(y, write, depth + 1)


def _plain(x):
    return x.view(_ND) if isinstance(x, ndarray) else x


def _is_view_key(key) -> bool:
    return all(k is None or k is Ellipsis or isinstance(k, slice) for k in key) if type(key) is tuple else (
        key is None or key is Ellipsis or isinstance(key, slice))


class ndarray(_cpu.ndarray):
    """cupy.ndarray over a shared Metal buffer."""

    def __array_ufunc__(self, uf, method, *inputs, out=None, **kw):
        if method == "__call__":
            r = ops.ufunc(uf, inputs, out[0] if out is not None else None, kw) if out is None or type(out[0]) is ndarray else NotImplemented
            if r is not NotImplemented:
                return r
        _touch(inputs)
        if method == "at":
            host(inputs[0], True)
        if kw:
            _touch(kw)
            kw = {k: _plain(v) for k, v in kw.items()}                      # (where=)
        if out is not None:
            _touch(out, True)
            kw["out"] = tuple(_plain(o) for o in out)
        with POOL:
            r = getattr(uf, method)(*[_plain(x) for x in inputs], **kw)
            if out is None:
                return wrap(r)
        if type(r) is tuple:
            return tuple(o if o is not None else wrap(x) for o, x in zip(out, r))
        return out[0] if out[0] is not None else wrap(r)

    def __array_function__(self, func, types, args, kwargs):
        name = func.__name__
        if name == "where" and len(args) == 3 and not kwargs:
            r = ops.where(*args)
            if r is not NotImplemented:
                return r
        elif name == "copyto" and len(args) == 2 and not kwargs and type(args[0]) is ndarray and args[0].dtype == getattr(args[1], "dtype", args[0].dtype) and ops.assign(*args):
            return None
        elif name in ("concatenate", "stack", "roll") and set(kwargs) <= {"axis"}:
            r = getattr(ops, name)(*args, **kwargs)
            if r is not NotImplemented:
                return r
        elif name == "clip" and len(args) == 3 and set(kwargs) <= {"out"} and type(args[0]) is ndarray:
            return args[0].clip(args[1], args[2], **kwargs)
        if name not in VIEWS:
            _touch(args, True)
            _touch(kwargs, True)
            with POOL:
                return wrap(super().__array_function__(func, types, args, kwargs))
        # (NumPy's own code calls np.array on the way to a view: patch_numpy's wait is not for it)
        was, _INSIDE.on = getattr(_INSIDE, "on", False), True
        try:
            with POOL:
                return wrap(super().__array_function__(func, types, args, kwargs))
        finally:
            _INSIDE.on = was

    def __getitem__(self, key):
        if _is_view_key(key):
            return _ND.__getitem__(self, key)
        if type(key) is tuple:
            view = all(k is None or k is Ellipsis or isinstance(k, (int, slice, _np.integer)) and not isinstance(k, bool) for k in key) and (
                sum(isinstance(k, (int, _np.integer)) for k in key) < self.ndim or any(k is Ellipsis for k in key))
            if not view:
                _touch(key)
        else:
            view = self.ndim > 1 and isinstance(key, (int, _np.integer)) and not isinstance(key, bool)
            if not view:
                _touch(key)
        if view:
            return _ND.__getitem__(self, key)
        host(self)
        with POOL:
            r = _ND.__getitem__(self, _plain(key) if type(key) is not tuple else tuple(_plain(k) for k in key))
            return r if isinstance(r, ndarray) else _zero_d(r)

    def __setitem__(self, key, value):
        if type(key) is tuple:
            basic = all(k is None or k is Ellipsis or isinstance(k, (int, slice, _np.integer)) and not isinstance(k, bool) for k in key)
        else:
            basic = key is None or key is Ellipsis or isinstance(key, (int, slice, _np.integer)) and not isinstance(key, bool)
        if basic:
            dst = _ND.__getitem__(self, key if type(key) is tuple and Ellipsis in [k for k in key if k is Ellipsis] else (*key, Ellipsis) if type(key) is tuple else key if key is Ellipsis else (key, Ellipsis))
            if ops.assign(dst, value):
                return
        elif type(key) is ndarray and ops.assign_mask(self, key, value):
            return
        host(self, True)
        _touch(key)
        _touch(value)
        _ND.__setitem__(self, key, value)

    # ---- CuPy's host <-> device API
    def get(self, stream=None, order="C", out=None, blocking=True):
        host(self)
        if out is not None:
            out[...] = _plain(self)
            return out
        return _np.array(_plain(self), order=order, copy=True)

    def set(self, arr, stream=None):
        self[...] = arr

    def reshape(self, *shape, **kw):
        if not self.flags.c_contiguous and set(kw) <= {"order"} and kw.get("order", "C") == "C":    # (then it may copy)
            try:
                return _ND.reshape(self, *shape, copy=False)
            except ValueError:
                r = ops.copy(self)
                if r is not NotImplemented:
                    return _ND.reshape(r, *shape)
        if not self.flags.c_contiguous:
            host(self)
        with POOL:
            return _ND.reshape(self, *shape, **kw)

    def ravel(self, order="C"):
        if not (self.flags.c_contiguous and order in ("C", "K", "A")):
            r = ops.copy(self) if order == "C" else NotImplemented
            if r is not NotImplemented:
                return _ND.ravel(r)
            host(self)
        with POOL:
            return _ND.ravel(self, order)

    @property
    def flat(self):
        """NumPy's iterator, good until the next kernel that writes this array."""
        host(self, True)
        return _ND.__dict__["flat"].__get__(self)

    @flat.setter
    def flat(self, value):
        _touch(value)
        host(self, True)
        _ND.__dict__["flat"].__set__(self, value)

    # ---- GPU work where NumPy would wait
    def fill(self, value):
        if not ops.assign(self, value, "fill"):
            host(self, True)
            _touch(value)
            _ND.fill(self, value)

    def copy(self, order="C"):
        r = ops.copy(self, None, order)
        if r is NotImplemented:
            host(self)
            with POOL:
                r = _ND.copy(self, order)
        return r

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        if casting == "unsafe":
            if not copy and _np.dtype(dtype) == self.dtype and order in ("K", "A"):
                return self
            r = ops.copy(self, dtype, order)
            if r is not NotImplemented:
                return r
        host(self)
        with POOL:
            return wrap(_ND.astype(self, dtype, order, casting, True, copy))

    def clip(self, min=None, max=None, out=None, **kw):
        if min is not None and max is not None and not kw:
            return _np._core.umath.clip(self, min, max, out=out) if out is not None else _np._core.umath.clip(self, min, max)
        host(self)
        _touch((min, max))
        if out is not None:
            _touch(out, True)
        with POOL:
            return wrap(_ND.clip(self, min, max, out, **kw))

    # ---- the address
    @property
    def data(self):
        """For kernels: no wait.  A CPU user of the number calls rt.host / Stream.synchronize first, as CUDA's would."""
        p = rt.address(self)
        if self.dtype.kind in "ui" and self.dtype.itemsize == 8:
            ADDRESSED.add(p)
        return MemoryPointer(ptr=p, owner=self)

    @property
    def ctypes(self):
        host(self, True)
        return _ND.__dict__["ctypes"].__get__(self)

    @property
    def __array_interface__(self):
        host(self, True)
        return rt._base_interface(self)

    def __buffer__(self, flags):
        host(self, True)
        return _ND.__buffer__(self, flags)


def _method(name, mode):
    base = getattr(_ND, name)

    def method(self, *args, **kw):
        if name in ops._REDUCE and len(args) + len(kw) <= 1 and (not kw or "axis" in kw):
            r = ops.reduce(self, name, *args, **kw)
            if r is not NotImplemented:
                return r
        if mode == "all":
            rt.sync()
        else:
            host(self, mode == "write")
            if args:
                _touch(args)
            if kw:
                _touch(kw)
                if kw.get("out") is not None:
                    _touch(kw["out"], True)
        with POOL:
            r = base(self, *args, **kw)
        if r is None or r is self:
            return r
        return wrap(r) if name in _SCALARS or isinstance(r, _ND) or type(r) is tuple and name == "nonzero" else r
    method.__name__ = name
    method.__doc__ = base.__doc__
    return method


def _install(names):
    for name in names:
        if name in METADATA or name in BY_HAND:
            continue
        if not callable(_ND.__dict__.get(name)):
            continue
        setattr(ndarray, name, _method(name, "read" if name in READS else "write" if name in WRITES else "all"))


_install(_ND.__dict__)
del ndarray.__setstate__                                                    # (a new array's own: nothing has it yet)


def _reduce_ex(self, protocol):
    host(self)
    return _np.array(_plain(self)).__reduce_ex__(protocol)                  # (pickles as the host array it is)


ndarray.__reduce_ex__ = _reduce_ex
ndarray.ptp = lambda self, *a, **k: wrap(_np.ptp(self, *a, **k))


def _zero_d(r):
    with POOL:
        return own(_np.asarray(r))


def own(a):
    """``a`` as the backend's array, copied into the pool when its memory is elsewhere."""
    if a.size and not a.dtype.hasobject and not rt.lib().mr_owns(rt.address(a)):
        with POOL:
            a = _np.array(_plain(a), order="K", copy=True)
    return a if type(a) is ndarray else a.view(ndarray)


def wrap(r):
    t = type(r)
    if t is ndarray:
        return r
    if isinstance(r, _ND):
        return own(r)
    if isinstance(r, _np.generic):
        return _zero_d(r)
    if t is tuple:
        return tuple(wrap(x) for x in r)
    if t is list:
        return [wrap(x) for x in r]
    return r


def placed(shape, dtype=float, order="C", zero=False):
    """A new array in the pool (which spreads large ones over the cache's sets, as the CPU's placed does)."""
    if zero:
        n = _np.prod(shape, dtype=_np.int64) if isinstance(shape, (tuple, list)) else int(shape)
        if n >= ops.GPU_ALONE and ops.ON:
            a = gpu_placed(shape, dtype, order)
            if not ops.assign(a, 0, "zeros"):
                host(a, True)
                _ND.fill(a, 0)
            return a
    with POOL:
        return (_np.zeros if zero else _np.empty)(shape, dtype, order if order in ("C", "F") else "C").view(ndarray)


def gpu_placed(shape, dtype=float, order="C"):
    """An empty array the GPU writes first: it can have memory that a launch before still uses.  The CPU waits for that as for any other."""
    L = rt.lib()
    with POOL:
        L.mr_gpu_first(1)
        try:
            return _np.empty(shape, dtype, order if order in ("C", "F") else "C").view(ndarray)
        finally:
            L.mr_gpu_first(0)


def wrapped(func):
    """``func`` returning the backend's arrays; what it is given may be read and written."""
    dispatched = getattr(func, "__name__", "") in ("where", "copyto", "clip", "concatenate", "stack", "roll") and getattr(func, "__module__", "") == "numpy"
    views = getattr(func, "__name__", "") in VIEWS and getattr(func, "__module__", "") == "numpy"

    def call(*args, **kwargs):
        if dispatched and any(type(a) is ndarray or type(a) in (list, tuple) and a and type(a[0]) is ndarray for a in args):
            return wrap(func(*args, **kwargs))                              # (__array_function__ sees to it)
        if not views:
            _touch(args, True)
            _touch(kwargs, True)
        with POOL:
            return wrap(func(*args, **kwargs))
    call.__name__ = call.__qualname__ = getattr(func, "__name__", "function")
    call.__doc__ = getattr(func, "__doc__", None)
    call.__wrapped__ = func
    return call


class ufunc(_cpu.ufunc):
    def __call__(self, *args, **kwargs):
        if any(isinstance(a, ndarray) for a in args):
            return self._uf(*args, **kwargs)                               # (by __array_ufunc__)
        return wrapped(self._uf)(*args, **kwargs)

    def __getattr__(self, name):
        attr = getattr(self._uf, name)
        return wrapped(attr) if callable(attr) else attr

    def __repr__(self):
        return f"<ufunc '{self.__name__}' (Metal backend, on the CPU)>"


class RandomState(_cpu.RandomState):
    def __getattr__(self, name):
        attr = super().__getattr__(name)
        return wrapped(attr) if callable(attr) else attr


class proxy_module(_cpu.proxy_module):
    def __getattr__(self, name):
        attr = getattr(self._module, name)
        val = attr if isinstance(attr, type) or not callable(attr) else ufunc(attr) if isinstance(attr, _np.ufunc) else wrapped(attr)
        setattr(self, name, val)
        return val


_INSIDE = _threading.local()
_CONVERTERS = ("array", "asarray", "asanyarray", "ascontiguousarray", "asfortranarray", "require")


def patch_numpy() -> None:
    """``np.asarray(a)`` & co. ask no array's leave: NumPy hands out a plain view of the same memory.  ArWen's host library is given
    addresses that way (host_arrays.equation_of_state, every step).  They wait first."""
    for name in _CONVERTERS:
        base = getattr(_np, name)
        if hasattr(base, "__metal_host__"):
            continue

        def convert(*args, _base=base, **kw):
            if getattr(_INSIDE, "on", False):
                pass
            elif args and type(args[0]) is ndarray:
                host(args[0], True)
            elif args and type(args[0]) in (list, tuple):
                _touch(args[0])
            return _base(*args, **kw)
        convert.__name__, convert.__doc__, convert.__metal_host__ = name, base.__doc__, base
        setattr(_np, name, convert)
