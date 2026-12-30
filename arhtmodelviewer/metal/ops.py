"""NumPy's plain array operations as GPU work: fill, slice assignment, copy, casts, elementwise arithmetic, comparisons, where, clip.

Between two kernels they would make the CPU wait for the GPU; here they join its queue instead.  Each entry point does the operation
and says so, or returns NotImplemented and has done nothing: the caller then waits and lets NumPy do it.  Only what gives NumPy's
own bits is here (IEEE + - * / sqrt, comparisons, moves of bits), but for subnormals, which the GPU flushes to zero as the kernels do;
power, exp and log are within a few units in the last place, and so are matrix products and the means of small blocks (NumPy adds in another order);
long sums, the other functions and everything in binary64 stay NumPy's.  An operation goes to the GPU when the CPU would have to wait for its operands
or when it is large (GPU_ALONE); otherwise the CPU is faster.
"""
from __future__ import annotations

import collections
import os

import numpy as np

from . import rt
from .rt import address

_ND = np.ndarray
ON = os.environ.get("ARHTMODELVIEWER_METAL_OPS", "1") != "0"
GPU_ALONE = 1 << 17                                    # elements
DONE: collections.Counter = collections.Counter()      # by operation: launched
LEFT: collections.Counter = collections.Counter()      # why NumPy had to wait and do it
_T = {"f4": "float", "i4": "int", "u4": "uint", "b1": "bool", "i2": "short", "u2": "ushort", "i1": "char", "u1": "uchar"}
_BITS = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}
_MAX, _MIN = "((a >= b || metal::isnan(a)) ? a : b)", "((a <= b || metal::isnan(a)) ? a : b)"
#: ufunc -> (expression of a, b, c; kinds of loop it is right for)
UFUNCS = {
    "add": ("a + b", "fi"), "subtract": ("a - b", "fi"), "multiply": ("a * b", "fi"), "divide": ("a / b", "f"), "negative": ("-a", "fi"), "positive": ("a", "fi"),
    "absolute": ("metal::abs(a)", "fi"), "fabs": ("metal::abs(a)", "f"), "square": ("a * a", "fi"), "sqrt": ("metal::sqrt(a)", "f"),
    "maximum": (_MAX, "f"), "minimum": (_MIN, "f"), "greater": ("a > b", "fiu"), "greater_equal": ("a >= b", "fiu"), "less": ("a < b", "fiu"),
    "less_equal": ("a <= b", "fiu"), "equal": ("a == b", "fiub"), "not_equal": ("a != b", "fiub"), "isfinite": ("metal::isfinite(a)", "f"), "isnan": ("metal::isnan(a)", "f"),
    "logical_and": ("a && b", "b"), "logical_or": ("a || b", "b"), "logical_not": ("!a", "b"), "bitwise_and": ("a & b", "iub"), "bitwise_or": ("a | b", "iub"), "invert": ("!a", "b"),
    "clip": ("cc_clip(a, b, c)", "f"),
    # not NumPy's last bit (nor CUDA's): Metal's precise functions, a few units in the last place; kernels beside them use the same
    "power": ("cc_pow(a, b)", "f"), "exp": ("metal::exp(a)", "f"), "log": ("metal::log(a)", "f"),
}
#: whose last digits are not NumPy's: always on the GPU, or whether it happened to be done with the operands would show in the results
INEXACT = frozenset(("power", "exp", "log"))
_PRELUDE = """#include <metal_stdlib>
static inline float cc_clip(float x, float lo, float hi) { float m = metal::isnan(x) || x > lo ? x : lo; return metal::isnan(m) || m < hi ? m : hi; }
static inline float cc_pow(float x, float y) { if (!(x < 0)) return metal::pow(x, y); float w = metal::rint(y); if (w != y) return metal::isinf(y) || metal::isnan(y) ? metal::pow(-x, y) : as_type<float>(0x7fc00000u);
    float r = metal::pow(-x, y); return metal::fabs(metal::fmod(w, 2.0f)) == 1.0f ? -r : r; }
"""
_PIPES: dict = {}


def _busy(arrays, out) -> bool:
    L = rt.lib()
    return any(a.size and L.mr_busy(address(a), 0) for a in arrays) or bool(out.size and L.mr_busy(address(out), 1))


def _bounds(a):
    p = address(a)
    lo = p + sum(min(0, (n - 1) * s) for n, s in zip(a.shape, a.strides))
    return lo, p + sum(max(0, (n - 1) * s) for n, s in zip(a.shape, a.strides)) + a.itemsize


def _share(a, b) -> bool:
    """Whether two views have an element in common (their spans do): columns 0 and -1 of a field do not."""
    try:
        return np.shares_memory(a.view(_ND), b.view(_ND), max_work=2000)
    except np.exceptions.TooHardError:
        return True


def _run(name, expr, inputs, out, loop, bits=False) -> bool:
    """out[...] = expr(inputs), inputs arrays or 0-d host values already of a dtype to read; ``loop``: the C types the expression sees.
    ``bits``: moves of whole words."""
    arrays = [x for x in inputs if isinstance(x, _ND) and x.ndim + 1 and not (type(x) is _ND and x.ndim == 0)]
    if not ON or not out.size:
        return False
    if out.size < GPU_ALONE and name not in INEXACT and not _busy(arrays, out):
        return False                                   # (NumPy has nothing to wait for)

    def left(why):
        LEFT[f"{name}: {why}"] += 1
        return False
    L = rt.lib()
    shape = out.shape
    ob = _bounds(out)
    ops = []                                           # (address, byte strides over the shape, item size)
    for x in inputs:
        if not any(x is a for a in arrays):
            ops.append(None)
            continue
        if not L.mr_owns(address(x)):
            return left("an operand outside the pool")
        v = np.broadcast_to(x.view(_ND), shape) if x.shape != shape else x
        b = _bounds(v)
        if b[0] < ob[1] and ob[0] < b[1] and not (address(v) == address(out) and v.strides == out.strides and v.itemsize == out.itemsize) and _share(v, out):
            return left("overlapping operands")
        ops.append((address(v), v.strides, x.itemsize))
    if not L.mr_owns(address(out)):
        return left("the result is outside the pool")
    ops.append((address(out), out.strides, out.itemsize))
    if any(s % o[2] for o in ops if o for s in o[1]) or any(o[0] % o[2] for o in ops if o):
        return left("unaligned")
    # dimensions innermost first; neighbours that are contiguous in every operand become one
    dims, st = [], [[] for _ in ops]
    for d in reversed(range(len(shape))):
        if shape[d] == 1:
            continue
        here = [o[1][d] // o[2] if o else 0 for o in ops]
        if dims and all(h == s[-1] * dims[-1] for h, s in zip(here, st)):
            dims[-1] *= shape[d]
            continue
        dims.append(shape[d])
        for h, s in zip(here, st):
            s.append(h)
    if len(dims) > 3:
        return left("more than 3 dimensions")
    n = len(dims)
    dims += [1] * (3 - n)
    if any(d >= 1 << 32 for d in dims) or any(abs(v) >= 1 << 31 for s in st for v in s):
        return left("too large")
    ctype = lambda x: _BITS[x.itemsize] if bits else _T.get(x.dtype.str[1:])
    types = [ctype(x) for x in inputs] + [ctype(out)]
    if None in types:
        return left("dtype " + "/".join(str(x.dtype) for x in [*inputs, out]))
    key = (expr, tuple(types), tuple(loop), tuple(o is None for o in ops), n)
    pipe = _PIPES.get(key)
    if pipe is None:
        from .kernels import NotOnMetal, Pipeline
        fields, args, load = [], [], []
        idx = lambda k: "ulong(" + (" + ".join(f"long(g.{'xyz'[d]}) * A.s{k}_{d}" for d in range(n)) or "0") + ")"
        for k, (o, t) in enumerate(zip(ops, types)):
            last = k == len(ops) - 1
            if o is None:
                fields.append(f"{t} v{k};"); args.append(("val", t))
                src = f"A.v{k}"
            else:
                fields.append(f"device {'' if last else 'const '}{t}* p{k};"); args.append(("ptr", ("" if last else "const ") + t + "*"))
                for d in range(n):
                    fields.append(f"int s{k}_{d};"); args.append(("val", "int"))
                src = f"A.p{k}[{idx(k)}]"
            if not last:
                load.append(f"const {loop[k]} {'abc'[k]} = ({loop[k]}){src};")
        msl = _PRELUDE + (f"struct cc_args {{ metal::packed_uint3 grid, block; {' '.join(fields)} }};\nkernel void cc_op(constant cc_args& A [[buffer(0)]], "
                          f"metal::uint3 g [[thread_position_in_grid]]) {{ {' '.join(load)} A.p{len(ops) - 1}[{idx(len(ops) - 1)}] = ({types[-1]})({expr}); }}\n")
        try:
            pipe = Pipeline(msl, "cc_op", args, False)
        except NotOnMetal as e:
            raise rt.MetalError(f"{name}: {e}\n{msl}") from None
        pipe.args = [(p, t, w, False) for p, t, w, _ in pipe.args]        # (no tables of addresses here)
        pipe.quick = pipe._layout()
        _PIPES[key] = pipe
    a = []
    for x, o, s in zip([*inputs, None], ops, st):
        if o is None:
            a.append(np.asarray(x)[()])
        else:
            a.append(o[0])
            a += s
    pipe.launch(tuple(dims), (1, 1, 1), a)
    DONE[name] += 1
    return True


_LOOPS: dict = {}


def ufunc(uf, inputs, out, kw):
    """A ufunc call: the result, or NotImplemented."""
    if uf.__name__ == "matmul" and out is None and not kw:
        return matmul(*inputs)
    e = UFUNCS.get(uf.__name__)
    if e is None or not ON or any(k != "dtype" or v is not None for k, v in kw.items()) or uf.nout != 1:
        if ON:
            LEFT[f"{uf.__name__}: no GPU form"] += any(isinstance(x, _ND) and x.size and rt.lib().mr_busy(address(x), 0) for x in inputs)
        return NotImplemented
    dts = []
    for x in inputs:
        if isinstance(x, (_ND, np.generic)):
            dts.append(x.dtype)
        elif type(x) in (int, float):
            dts.append(type(x))
        elif type(x) is bool:
            dts.append(np.dtype(bool))
        else:
            return NotImplemented
    key = (uf.__name__, tuple(dts))
    loop = _LOOPS.get(key)
    if loop is None:
        try:
            loop = uf.resolve_dtypes((*dts, None))
        except TypeError:
            loop = ()
        # integers only in their own 32 bits; every operand is cast to the loop's type first, as NumPy does
        if not loop or any(d.str[1:] not in ("f4", "i4", "u4", "b1") for d in loop) or any(d.kind not in e[1] for d in loop[:-1]) or any(
                isinstance(d, np.dtype) and d.str[1:] not in _T for d in dts) or any(
                isinstance(d, np.dtype) and d.kind in "iu" and d.itemsize == 4 and x.kind == "f" for d, x in zip(dts, loop)):
            loop = ()
        _LOOPS[key] = loop
    if not loop:
        LEFT[f"{uf.__name__}: {'/'.join(getattr(d, 'name', getattr(d, '__name__', '?')) for d in dts)}"] += 1
        return NotImplemented
    try:
        ins = [x if isinstance(x, _ND) else np.asarray(x, dtype=d) for x, d in zip(inputs, loop)]
        shape = np.broadcast_shapes(*(x.shape for x in ins))
    except (ValueError, OverflowError):
        return NotImplemented
    if out is None:
        n = 1
        for s in shape:
            n *= s
        if n < GPU_ALONE and uf.__name__ not in INEXACT and not any(x.size and rt.lib().mr_busy(address(x), 0) for x in ins if type(x) is not _ND or x.ndim):
            return NotImplemented
        if not all(x.flags.c_contiguous or x.ndim < 2 for x in ins):
            pass                                       # (NumPy would give the result the operands' order: only the layout differs)
        from .arrays import gpu_placed
        out = gpu_placed(shape, loop[-1])
    elif out.dtype != loop[-1] or np.broadcast_shapes(shape, out.shape) != out.shape:
        LEFT[f"{uf.__name__}: out= of another type"] += 1
        return NotImplemented
    return out if _run(uf.__name__, e[0], ins, out, [_T[d.str[1:]] for d in loop[:-1]]) else NotImplemented


def assign(dst, src, name="assign") -> bool:
    """dst[...] = src (an array or a scalar), NumPy's unsafe cast included."""
    if not ON or not dst.size:
        return False
    if not isinstance(src, _ND):
        if not isinstance(src, (int, float, bool, np.generic)):
            return False
        try:
            src = np.asarray(src).astype(dst.dtype) if isinstance(src, np.generic) else np.asarray(src, dtype=dst.dtype)
        except (OverflowError, ValueError, TypeError):
            return False
    if dst.dtype.kind in "OSUV" or dst.itemsize not in _BITS:
        return False
    if src.ndim > dst.ndim:
        if any(s != 1 for s in src.shape[:src.ndim - dst.ndim]):
            return False
        src = src.reshape(src.shape[src.ndim - dst.ndim:]) if type(src) is not _ND or src.ndim else src
    try:
        if np.broadcast_shapes(src.shape, dst.shape) != dst.shape:
            return False
    except ValueError:
        return False
    if src.dtype == dst.dtype:
        return _run(name, "a", [src], dst, [_BITS[dst.itemsize]], bits=True)
    pair = src.dtype.str[1:] + dst.dtype.str[1:]
    if pair in ("i4f4", "b1f4", "b1i4", "u4f4", "u1f4", "i2f4", "u2f4", "i1f4", "u1i4", "i1i4", "i2i4", "u2i4", "f4b1", "i4b1", "u1b1"):    # (float to integer is NumPy's own out of range)
        return _run(name, "a != 0" if pair[2:] == "b1" else "a", [src], dst, [_T[src.dtype.str[1:]]])
    LEFT[f"{name}: {src.dtype} to {dst.dtype}"] += 1
    return False


def assign_mask(dst, mask, value) -> bool:
    """dst[mask] = scalar"""
    if not ON or mask.dtype != bool or mask.shape != dst.shape or dst.itemsize not in _BITS or dst.dtype.kind in "OSUV" or not isinstance(value, (int, float, np.generic)):
        return False
    try:
        v = np.asarray(value).astype(dst.dtype) if isinstance(value, np.generic) else np.asarray(value, dtype=dst.dtype)
    except (OverflowError, ValueError, TypeError):
        return False
    t = _BITS[dst.itemsize]
    return _run("assign mask", "a != 0 ? b : c", [mask, v, dst], dst, ["uchar", t, t], bits=True)


def where(c, x, y):
    if not ON or not isinstance(c, _ND) or c.dtype != bool:
        return NotImplemented
    if not all(isinstance(v, (_ND, np.generic, int, float)) for v in (x, y)):
        return NotImplemented
    dt = np.result_type(*(v.dtype if isinstance(v, (_ND, np.generic)) and v.ndim else v for v in (x, y)))
    dt = np.where(np.zeros(1, bool), *(np.zeros(1, v.dtype) if isinstance(v, _ND) else v for v in (x, y))).dtype
    if dt.itemsize not in _BITS or dt.kind in "OSUV" or any(isinstance(v, _ND) and v.dtype != dt for v in (x, y)):
        return NotImplemented
    ins = [c] + [v if isinstance(v, _ND) else np.asarray(v, dtype=dt) for v in (x, y)]
    try:
        shape = np.broadcast_shapes(*(v.shape for v in ins))
    except ValueError:
        return NotImplemented
    from .arrays import gpu_placed
    if not any(v.size and rt.lib().mr_busy(address(v), 0) for v in ins) and int(np.prod(shape)) < GPU_ALONE:
        return NotImplemented
    out = gpu_placed(shape, dt)
    t = _BITS[dt.itemsize]
    return out if _run("where", "a != 0 ? b : c", ins, out, ["uchar", t, t], bits=True) else NotImplemented


def copy(a, dtype=None, order="C"):
    """A new array with a's elements (cast to ``dtype``), or NotImplemented."""
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    if not ON or order not in ("C", "K", "A", None) or (order != "C" and not a.flags.c_contiguous) or not a.size:
        return NotImplemented
    if a.size < GPU_ALONE and not rt.lib().mr_busy(address(a), 0):
        return NotImplemented
    from .arrays import gpu_placed
    out = gpu_placed(a.shape, dtype)
    return out if assign(out, a, "copy") else NotImplemented


def _waiting(*arrays) -> bool:
    L = rt.lib()
    return any(a.size and L.mr_busy(address(a), 0) for a in arrays)


def _pipe(key, body, fields, grid, args) -> bool:
    """One launch of a kernel written here.  ``fields``: (C type, name) of its arguments, pointers with their star; ``body`` calls them A.name."""
    pipe = _PIPES.get(key)
    if pipe is None:
        from .kernels import NotOnMetal, Pipeline
        decl = " ".join(f"device {t} {n};" if t[-1] == "*" else f"{t} {n};" for t, n in fields)
        msl = _PRELUDE + (f"struct cc_args {{ metal::packed_uint3 grid, block; {decl} }};\nkernel void cc_op(constant cc_args& A [[buffer(0)]], "
                          f"metal::uint3 g [[thread_position_in_grid]]) {{ {body} }}\n")
        try:
            pipe = Pipeline(msl, "cc_op", [("ptr" if t[-1] == "*" else "val", t) for t, _ in fields], False)
        except NotOnMetal as e:
            raise rt.MetalError(f"{key}: {e}\n{msl}") from None
        pipe.args = [(p, t, w, False) for p, t, w, _ in pipe.args]        # (no tables of addresses here)
        pipe.quick = pipe._layout()
        _PIPES[key] = pipe
    pipe.launch(grid, (1, 1, 1), args)
    DONE[key[0]] += 1
    return True


def matmul(a, b):
    """a @ b of two float32 matrices (a nest's levels from its parent's), or NotImplemented."""
    if not ON or not all(isinstance(x, _ND) and x.ndim == 2 and x.dtype == np.float32 and x.flags.c_contiguous and x.size for x in (a, b)) or a.shape[1] != b.shape[0]:
        return NotImplemented
    L = rt.lib()
    if not (L.mr_owns(address(a)) and L.mr_owns(address(b))):
        return NotImplemented
    from .arrays import gpu_placed
    (m, n), k = a.shape, b.shape[1]
    out = gpu_placed((m, k), np.float32)
    _pipe(("matmul",), "float s = 0; device const float* w = A.a + ulong(g.y) * A.n; device const float* x = A.b + g.x; for (int i = 0; i < A.n; i++) s += w[i] * x[ulong(i) * A.k]; "
          "A.o[ulong(g.y) * A.k + g.x] = s;", [("const float*", "a"), ("const float*", "b"), ("float*", "o"), ("int", "n"), ("int", "k")],
          (k, m, 1), [address(a), address(b), address(out), np.int32(n), np.int32(k)])
    return out


#: method -> (step from s and the element x, the dtype it is for)
_REDUCE = {"max": ("((s >= x || metal::isnan(s)) ? s : x)", "f4"), "min": ("((s <= x || metal::isnan(s)) ? s : x)", "f4"), "all": ("s && x", "b1"), "any": ("s || x", "b1"), "mean": ("s + x", "f4")}
CHUNK = 512
MEAN_ALONE = 1 << 14                                   # elements; NumPy is slow at the means of many small blocks
SHORT = 64                                             # the longest mean done here: added one by one, longer ones lose digits


def reduce(a, name, axis=None):
    """a.max(), min, all, any over everything or over axes, and the mean of small blocks, or NotImplemented."""
    e = _REDUCE.get(name)
    if not ON or e is None or a.dtype.str[1:] != e[1] or not a.size or not a.ndim or not (_waiting(a) or name == "mean") or not rt.lib().mr_owns(address(a)):
        return NotImplemented
    from .arrays import gpu_placed
    t = _T[a.dtype.str[1:]]
    if axis is None and name != "mean":
        if not a.flags.c_contiguous or a.size >= 1 << 31:
            return NotImplemented
        x = a
        while True:                                    # chunks, then the chunks' results
            n = x.size
            last = n <= 4 * CHUNK
            size = n if last else CHUNK
            out = gpu_placed(() if last else (-(-n // CHUNK),), a.dtype)
            _pipe((name, t), f"const uint lo = g.x * uint(A.c), hi = metal::min(lo + uint(A.c), uint(A.n)); {t} s = A.a[lo]; for (uint i = lo + 1; i < hi; i++) {{ const {t} x = A.a[i]; s = {e[0]}; }} A.o[g.x] = s;",
                  [(f"const {t}*", "a"), (f"{t}*", "o"), ("int", "n"), ("int", "c")], (max(1, out.size), 1, 1), [address(x), address(out), np.int32(n), np.int32(size)])
            if last:
                return out
            x = out
    if axis is None:
        axis = tuple(range(a.ndim))
    try:
        axes = {int(k) + (a.ndim if k < 0 else 0) for k in (axis if isinstance(axis, tuple) else (axis,))}
    except TypeError:
        return NotImplemented
    if not axes or not all(0 <= k < a.ndim for k in axes) or any(s % a.itemsize for s in a.strides):
        return NotImplemented
    count = int(np.prod([a.shape[k] for k in axes]))
    if count > (SHORT if name == "mean" else 1 << 14):
        return NotImplemented
    out = gpu_placed(tuple(n for k, n in enumerate(a.shape) if k not in axes), a.dtype)
    dims = [[], []]                                    # kept, reduced: (length, stride) innermost first, neighbours joined
    for k in reversed(range(a.ndim)):
        n, s, d = a.shape[k], a.strides[k] // a.itemsize, dims[k in axes]
        if n == 1:
            continue
        if d and s == d[-1][0] * d[-1][1]:
            d[-1][0] *= n
        else:
            d.append([n, s])
    kept, gone = dims
    if len(kept) > 3 or len(gone) > 2 or any(abs(s) >= 1 << 31 for _, s in kept + gone):
        return NotImplemented
    kept += [[1, 0]] * (3 - len(kept))
    gone += [[1, 0]] * (2 - len(gone))
    end = "s / float(A.n0 * A.n1)" if name == "mean" else "s"
    _pipe((name, t, "axes"), f"const long at = long(g.x) * A.k0 + long(g.y) * A.k1 + long(g.z) * A.k2; {t} s = {'0' if name == 'mean' else 'A.a[at]'}; "
          f"for (int j = 0; j < A.n1; j++) for (int i = 0; i < A.n0; i++) {{ const {t} x = A.a[at + long(i) * A.r0 + long(j) * A.r1]; s = {e[0]}; }} "
          f"A.o[(ulong(g.z) * A.grid.y + g.y) * A.grid.x + g.x] = {end};",
          [(f"const {t}*", "a"), (f"{t}*", "o")] + [("int", n) for n in ("k0", "k1", "k2", "n0", "n1", "r0", "r1")],
          tuple(n for n, _ in kept), [address(a), address(out)] + [np.int32(v) for v in (*(s for _, s in kept), gone[0][0], gone[1][0], gone[0][1], gone[1][1])])
    return out


def concatenate(arrays, axis=0):
    """np.concatenate of arrays of one type, or NotImplemented."""
    from .arrays import gpu_placed, ndarray
    if not ON or type(arrays) not in (list, tuple) or not arrays or not isinstance(axis, int) or not all(type(a) is ndarray and a.ndim for a in arrays):
        return NotImplemented
    a0 = arrays[0]
    if not -a0.ndim <= axis < a0.ndim or a0.dtype.kind in "OSUV" or a0.itemsize not in _BITS or not _waiting(*arrays):
        return NotImplemented
    axis %= a0.ndim
    rest = a0.shape[:axis] + a0.shape[axis + 1:]
    if any(a.dtype != a0.dtype or a.ndim != a0.ndim or a.shape[:axis] + a.shape[axis + 1:] != rest for a in arrays):
        return NotImplemented
    out = gpu_placed((*a0.shape[:axis], sum(a.shape[axis] for a in arrays), *a0.shape[axis + 1:]), a0.dtype)
    at = 0
    for a in arrays:
        to = at + a.shape[axis]
        out[(slice(None),) * axis + (slice(at, to),)] = a                   # (NumPy does a piece it has nothing to wait for)
        at = to
    return out


def stack(arrays, axis=0):
    from .arrays import ndarray
    if axis != 0 or type(arrays) not in (list, tuple) or not arrays or not all(type(a) is ndarray and a.shape == arrays[0].shape for a in arrays):
        return NotImplemented
    return concatenate([a[None] for a in arrays])


def roll(a, shift, axis=None):
    """np.roll along one axis, or NotImplemented."""
    from .arrays import gpu_placed, ndarray
    if not ON or type(a) is not ndarray or type(shift) is not int or type(axis) is not int or not -a.ndim <= axis < a.ndim or not a.size or a.itemsize not in _BITS or a.dtype.kind in "OSUV" or not _waiting(a):
        return NotImplemented
    axis %= a.ndim
    n = a.shape[axis]
    k, pre = shift % n, (slice(None),) * axis
    out = gpu_placed(a.shape, a.dtype)
    out[pre + (slice(k, None),)] = a[pre + (slice(0, n - k),)]
    if k:
        out[pre + (slice(0, k),)] = a[pre + (slice(n - k, None),)]
    return out
