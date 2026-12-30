"""The 3-D cloud's resampling as GPU kernels on a Mac (volume.py; imported on the Metal backend only).

CuPy's stand-in there has SciPy's map_coordinates, which runs on the processor and waits for the GPU before and after; that
was three quarters of a chase packet's time.  SciPy adds its eight products in binary64, which Metal does not have: here each
number is a pair of binary32 ones (the rounded value and what the rounding left out), so the binary32 result is SciPy's own.
"""
from __future__ import annotations

import threading

import cupy as cp
import numpy as np

_SRC = r"""
struct two { float h, l; };                                 // h + l, l under half a unit in the last place of h
__device__ inline two whole(float a, float b) { two r; r.h = a + b; r.l = b - (r.h - a); return r; }      // (|a| >= |b|)
__device__ inline two sum(float a, float b) { two r; r.h = a + b; float t = r.h - a; r.l = (a - (r.h - t)) + (b - t); return r; }
// a + x (b - a)
__device__ inline two blend(two a, two b, two x) {
    two d = sum(b.h, -a.h); d.l += b.l - a.l;
    float p = x.h * d.h, e = fmaf(x.h, d.h, -p) + (x.h * d.l + x.l * d.h);
    two s = sum(a.h, p);
    return whole(s.h, s.l + (a.l + e));
}
__device__ inline two one(float a) { two r; r.h = a; r.l = 0.0f; return r; }
// a coordinate held to the grid as mode "nearest" does.  (No helper here takes a pointer: on Metal such a one stays a
// call, and a kernel with calls has gone wrong while other programs use the GPU)
__device__ inline float held(float x, int n) { return x > 0.0f ? (x < (float)(n - 1) ? x : (float)(n - 1)) : 0.0f; }
// a (az, ay, ax) at the points (K, J, I) of nl levels by ny by nx, NaN where K is or where in is 0.
// kc: K is a point's own, with the rest of its rounding in Kl; else a level's
extern "C" __global__ void arht_cloud_at(const float* a, const float* K, const float* Kl, const float* J, const float* I, const unsigned char* in,
                                         float* v, int az, int ay, int ax, int nl, int ny, int nx, int kc) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nl * ny * nx) return;
    const int c = n % (nx * ny), l = n / (nx * ny);
    const float z = K[kc ? n : l];
    if (!in[c] || !(z == z)) { v[n] = nanf(""); return; }
    const float hz = held(z, az), hy = held(J[c], ay), hx = held(I[c], ax);
    int k = (int)hz;
    const int j = (int)hy, i = (int)hx;
    two fz = one(hz - (float)k);
    const two fy = one(hy - (float)j), fx = one(hx - (float)i);
    if (kc) {
        fz.l = Kl[n];
        if (fz.h + fz.l < 0.0f && k > 0) { k--; fz.h += 1.0f; }      // (a level's own height, rounded up to it)
    }
    const int up = k < az - 1 ? 1 : 0, no = j < ay - 1 ? ax : 0, ea = i < ax - 1 ? 1 : 0;
    const float* p = a + ((size_t)k * ay + j) * ax + i;
    const float* q = p + (size_t)up * ay * ax;
    v[n] = blend(blend(blend(one(p[0]), one(p[ea]), fx), blend(one(p[no]), one(p[no + ea]), fx), fy),
                 blend(blend(one(q[0]), one(q[ea]), fx), blend(one(q[no]), one(q[no + ea]), fx), fy), fz).h;
}
// over terrain: the level coordinate of heights zv over the ground hg, each column's levels zh squeezed over it, NaN under
// the ground and over the top (np.interp(h, zh, 0 1 2 .., left=0, right=nan) as K + Kl)
extern "C" __global__ void arht_cloud_levels(const float* hg, const float* zv, const float* zh, float* K, float* Kl, int nl, int area, int nh, float ztop) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nl * area) return;
    const float g = hg[n % area], h = (zv[n / area] - g) / (1.0f - g / ztop);
    Kl[n] = 0.0f;
    if (!(h >= 0.0f) || h > zh[nh - 1]) { K[n] = nanf(""); return; }
    if (h <= zh[0]) { K[n] = 0.0f; return; }
    if (h == zh[nh - 1]) { K[n] = (float)(nh - 1); return; }
    int lo = 0, hi = nh - 1;                                // zh[lo] <= h < zh[hi]
    while (hi - lo > 1) { int m = (lo + hi) / 2; if (zh[m] <= h) lo = m; else hi = m; }
    two a = sum(h, -zh[lo]), d = sum(zh[hi], -zh[lo]);
    float q = a.h / d.h, r = fmaf(-q, d.h, a.h) + (a.l - q * d.l);
    two f = whole(q, r / d.h), s = sum((float)lo, f.h);
    s = whole(s.h, s.l + f.l);
    K[n] = s.h; Kl[n] = s.l;
}
// v (nl, ny, nx) laid on b (nl, by, bx) from its row j0, column i0: where v is a number, all of it or what is larger
extern "C" __global__ void arht_cloud_lay(const float* v, float* b, int nl, int ny, int nx, int by, int bx, int j0, int i0, int larger) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nl * ny * nx) return;
    const float x = v[n];
    const size_t at = ((size_t)(n / (nx * ny)) * by + (n / nx) % ny + j0) * bx + n % nx + i0;
    if (x == x && !(larger && b[at] >= x)) b[at] = x;
}
// a byte a point, every step-th of o: 1 + the thresholds of T at or under it (0 under T[0]), or without them
// clip(rint(b scale + offset), 1, 255); none where b is NaN
extern "C" __global__ void arht_cloud_code(const float* b, unsigned char* o, const float* T, int logs, float scale, float offset, int none, int n, int step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = b[i];
    int c = none;
    if (x == x) {
        if (logs) {
            c = 0;
            if (x >= T[0]) {
                int lo = 0, hi = 255;                       // T[lo] <= x < T[hi]
                while (hi - lo > 1) { int m = (lo + hi) / 2; if (T[m] <= x) lo = m; else hi = m; }
                c = lo + 1;
            }
        } else {
            const float y = rintf(x * scale + offset);
            c = y > 1.0f ? (y < 255.0f ? (int)y : 255) : 1;
        }
    }
    o[(size_t)i * step] = (unsigned char)c;
}
// the ground, whole metres: clip(rint(g), 0, 65535), 0 where it is NaN
extern "C" __global__ void arht_cloud_ground(const float* g, unsigned short* o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float y = rintf(g[i]);
    o[i] = (unsigned short)(y > 0.0f ? (y < 65535.0f ? (int)y : 65535) : 0);
}
"""
_F4, _I = np.float32, np.int32
_LOCK = threading.Lock()
_KERNELS: dict = {}
_LOGS: dict = {}


def _run(name, n, *args):
    f = _KERNELS.get(name)
    if f is None:
        with _LOCK:                                    # (the page's threads and the run's may both be the first)
            if "module" not in _KERNELS:
                _KERNELS["module"] = cp.RawModule(code=_SRC)
            f = _KERNELS.get(name) or _KERNELS.setdefault(name, _KERNELS["module"].get_function(name))
    f(((n + 255) // 256,), (256,), args)


def _f4(a):
    return cp.ascontiguousarray(a, dtype=cp.float32)


def at(a, K, J, I, inside=None, rest=None):
    """map_coordinates(a, (K, J, I), order=1, mode="nearest"), NaN where K is NaN and outside ``inside``: J, I and inside
    (ny, nx), host or device; K a level's (nl), or a point's (nl, ny, nx) with ``rest`` (levels())."""
    a, K, J, I = _f4(a), _f4(K), _f4(J), _f4(I)
    ny, nx = J.shape
    ok = cp.asarray(np.ones((ny, nx), np.uint8) if inside is None else inside, dtype=cp.uint8)
    v = cp.empty((K.shape[0], ny, nx), cp.float32)
    _run("arht_cloud_at", v.size, a, K, K if rest is None else rest, J, I, ok, v, *map(_I, (*a.shape, *v.shape, rest is not None)))
    return v


def levels(hg, zv, zh, ztop):
    """Over terrain: the level coordinates (nl, ny, nx) of heights ``zv`` over the ground ``hg`` (m), and the rest of their rounding."""
    K = cp.empty((len(zv), *hg.shape), cp.float32)
    rest = cp.empty_like(K)
    _run("arht_cloud_levels", K.size, _f4(hg), _f4(zv), _f4(zh), K, rest, _I(len(zv)), _I(hg.size), _I(len(zh)), _F4(ztop))
    return K, rest


def lay(best, v, shape, region=None, larger=True):
    """``best`` (nl, ny, nx = ``shape``; None: nothing yet) with ``v`` laid on its rows and columns ``region``, in place."""
    if best is None:
        best = cp.full(shape, cp.nan, cp.float32)
    j0, i0 = (s.start for s in region) if region is not None else (0, 0)
    _run("arht_cloud_lay", v.size, _f4(v), best, *map(_I, (*v.shape, *shape[1:], j0, i0, larger)))
    return best


def _thresholds(scale):
    """For volume's log code clip(rint((log10(q) + 3) scale + 1), 1, 255): the least q of each code (0.001 for 1), found with
    NumPy's own log10, so that the codes are the processor's bit for bit."""
    T = _LOGS.get(scale)
    if T is None:
        code = lambda b: np.clip(np.rint((np.log10(np.maximum(b, _F4(1e-3))) + _F4(3.0)) * _F4(scale) + _F4(1.0)), 1, 255)
        want = np.arange(2, 256, dtype=_F4)
        lo, hi = (np.full(254, x, _F4).view(np.int32) for x in (1e-3, 1e9))      # (floats of one sign are in their bits' order)
        while (hi - lo > 1).any():
            m = lo + (hi - lo) // 2
            up = code(m.view(_F4)) >= want
            lo, hi = np.where(up, lo, m), np.where(up, m, hi)
        T = _LOGS[scale] = cp.asarray(np.concatenate([[_F4(1e-3)], hi.view(_F4), [_F4(np.inf)]]).astype(_F4))
    return T


def codes(channels, scale, offset=0.0, logs=False, none=0):
    """The channels (arrays of one shape, or None: nothing there) as bytes, a point's side by side."""
    n = len(channels)
    shape = next(b.shape for b in channels if b is not None)
    out = cp.empty((*shape, n) if n > 1 else shape, cp.uint8)
    T = _thresholds(scale) if logs else None
    for c, b in enumerate(channels):
        o = out[..., c] if n > 1 else out
        if b is None:
            o[...] = 0
            continue
        b = _f4(b)
        _run("arht_cloud_code", b.size, b, o, T if logs else b, _I(logs), _F4(scale), _F4(offset), _I(none), _I(b.size), _I(n))
    return out


def ground(g):
    """The ground (m) as uint16."""
    out = cp.empty(g.shape, cp.uint16)
    _run("arht_cloud_ground", g.size, _f4(g), out, _I(g.size))
    return out
