"""The CPU backend's own parts for a Mac: the host entries that stand in for ArWen's native library, the launches and where
arrays start (in its own process: the backend is chosen once)."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = r'''
import arhtmodelviewer, numpy as np, cupy as cp, math
from types import SimpleNamespace as NS
from gpuwm.core import diagnostics, portable_math as pm
from gpuwm.ingest import field_formula as ff, host_arrays as ha
from arhtmodelviewer.cpu import hostlib
from arhtmodelviewer.cpu.arrays import ndarray
pm._load = hostlib.library                                # these entries, also where ArWen's own library is there
bits = lambda a: np.asarray(a).tobytes()
rng = np.random.RandomState(3)

# pressure: the bits of ArWen's own kernel for a preparation ("the same pinned libm words as the host path")
nz, ny, nx = 40, 37, 53
eta = np.linspace(1, 0, nz + 1); dnw = np.diff(eta)
f32 = lambda a: np.array(a, np.float32).view(ndarray)
for option in (1, 2):
    for moist in (False, True):
        ph = np.cumsum(np.concatenate([np.zeros((1, ny, nx)), 2000 + 3000 * rng.rand(nz, ny, nx)]), 0)
        s = NS(thb=f32(300 + 60 * rng.rand(nz, ny, nx)), thp=f32(rng.randn(nz, ny, nx)), qv=f32(.02 * rng.rand(nz, ny, nx)) if moist else None,
               phb=f32(ph), php=f32(50 * rng.randn(nz + 1, ny, nx)), dphb_resid=f32(1e-3 * rng.randn(nz, ny, nx)), alb=f32(.8 + 5 * rng.rand(nz, ny, nx)),
               mub2d=f32(8e4 + 1e3 * rng.rand(ny, nx)), mup=f32(100 * rng.randn(ny, nx)), rdnw=f32(1 / dnw), c1h=f32(np.ones(nz)), c2h=f32(np.zeros(nz)),
               c3h=f32((eta[1:] + eta[:-1]) / 2), c4h=f32(np.zeros(nz)), c3f=f32(eta), c4f=f32(np.zeros(nz + 1)), dc3f=f32(-dnw), dc4f=f32(np.zeros(nz)),
               p_top=5000.0, use_theta_m=0, **{k: cp.zeros((nz, ny, nx), np.float32) for k in ('p', 'al', 'alt')})
        ha.equation_of_state(s, option, (slice(None), slice(None)))
        want = [cp.zeros((nz, ny, nx), np.float32) for _ in range(3)]
        diagnostics._preparation_module().get_function('calc_p_alpha')(((nx * ny + 255) // 256,), (256,), (
            s.thp, s.php, s.mup, s.thb, s.phb, s.dphb_resid, s.alb, s.rdnw, s.c1h, s.c2h, s.c3h, s.c4h, s.c3f, s.c4f, s.dc3f, s.dc4f, s.mub2d,
            s.qv if moist else s.thp, np.float32(s.p_top), *(np.int32(v) for v in (option, moist, 1, nz, ny, nx, 0, 0, ny, nx)), *want))
        assert np.isfinite(want[0]).all() and [bits(getattr(s, k)) for k in ('p', 'al', 'alt')] == [bits(v) for v in want], (option, moist)

# formulas: NumPy's bits, on whole, broadcast and strided fields
a, b = rng.randn(50, 60, 70).astype('f4'), rng.randn(60, 70).astype('f4')
a[3, 4, 5] = np.nan; a[0, 0, 0] = -0.0
d, n, m = rng.randn(50, 60, 70), rng.randint(-9, 9, (50, 60, 70)), rng.rand(50, 60, 70) > .5
with np.errstate(all='ignore'):
    for text, want in (
            ('a + b', a + b), ('a * b - 2.5', a * b - np.float32(2.5)), ('d / a', d / a), ('where(m, a, 0.0)', np.where(m, a, np.float32(0))),
            ('maximum(a, b)', np.maximum(a, b)), ('minimum(a, 0)', np.minimum(a, np.float32(0))), ('clip(d, -1.0, 1.0)', np.clip(d, -1, 1)),
            ('sqrt(abs(d))', np.sqrt(np.abs(d))), ('d % 0.7', d % 0.7), ('n * 3 + 1', n * 3 + 1), ('(a > b) & ~m', (a > b) & ~m), ('isnan(a)', np.isnan(a)),
            ('floor(d)', np.floor(d)), ('float32(d)', d.astype('f4')), ('take(t, n + 9)', np.arange(20.)[n + 9])):
        got = ff.compute(text, **{k: v for k, v in dict(a=a, b=b, d=d, n=n, m=m, t=np.arange(20.)).items() if k in __import__('re').findall(r'\b\w+\b', text)})
        assert got.dtype == want.dtype and np.array_equal(got, want, equal_nan=got.dtype.kind == 'f'), text
assert bits(ff.compute('a + b', a=a[::2, :, ::3], b=b[:, ::3])) == bits(a[::2, :, ::3] + b[:, ::3])
assert ff.greatest('d', d=d) == d.max() and ff.smallest('d', d=d) == d.min() and math.isnan(ff.greatest('a', a=a))
assert ff.count('m', m=m) == m.sum() and ff.first_smallest('d', d=d) == (d.min(), np.unravel_index(d.argmin(), d.shape))
assert ff.total('d', d=d) == d.sum() and ff.total('b', b=b) == b.sum(dtype='f8') and ff.mean(b) == float(b.mean())

# a mask, its cells and its fingerprint
import hashlib
one, two = rng.randint(0, 4, (31, 17)).astype('u1'), (rng.randn(31, 17) * (rng.rand(31, 17) < .5)).astype('f4')
for test, cells in dict(nonzero=one != 0, equal=one == 2, other=(one != 0) & (one != 2), both=(one != 0) & (two != 0), without=(one != 0) & (two == 0), either=(one != 0) | (two != 0)).items():
    want = np.flatnonzero(cells).tolist()
    assert ha.mask_digest(test, one, two, code=2, limit=5) == (hashlib.sha256(np.packbits(cells.ravel(), bitorder='little').tobytes()).hexdigest(), len(want), want[:5]), test

# RUC's soil at a cold start: the bits of ArWen's own form of it, a column at a time
from gpuwm.core import ruc
row = lambda *v: NS(values=v)
table = NS(soil=NS(rows=[row(2.8 + k, .01 + .01 * k, 0, .34 + .01 * k, .25 + .01 * k, 0. if k == 13 else .07 + .02 * k) for k in range(19)]))
plants, n = NS(rows=[NS(z0=.05 * k + .01) for k in range(20)]), 600
t0, w0 = (255 + 35 * rng.rand(9, n)).astype('f4'), (.45 * rng.rand(9, n)).astype('f4')
t0[:, 5] = np.float32(273.15)
kinds, uses, icy = rng.randint(1, 20, n).astype('i4'), rng.randint(1, 21, n).astype('i4'), np.where(rng.rand(n) < .1, 1, 0).astype('f4')
got, want = (f(t0, w0, kinds, uses, icy, bundle=table, vegetation=plants) for f in (ruc._cold_start_columns, ruc._cold_start_columns_reference))
assert (want[1] > 0).any() and [bits(a) for a in got] == [bits(a) for a in want]

# the cells of a mask: their different values, and they themselves side by side
kinds = np.where(rng.rand(31, 17) < .05, np.nan, rng.randint(-3, 9, (31, 17)).astype('f8'))
for limit in (3, 50):
    assert ha.flagged_distinct(kinds, one > 1, limit) == np.unique(kinds[(one > 1) & np.isfinite(kinds)])[:limit].tolist()
for whole in (np.stack([kinds, 2 * kinds]).astype('f4'), kinds):
    side = ha.take_flagged(whole, one > 1); assert bits(side) == bits(whole[..., one > 1])
    want = whole.copy(); want[..., one > 1] = side[..., ::-1]
    assert bits(ha.put_flagged(whole.copy(), one > 1, side[..., ::-1])) == bits(want)

# sums of fields, and of a field and a number
for kind in ('f4', 'f8'):
    one_, two = (rng.randn(3, 40, 50).astype(kind) for _ in 'ab')
    for by, other in ((two, two), (300.0, np.dtype(kind).type(300)), (0.1, np.dtype(kind).type(.1))):
        assert bits(ha.plus(one_, by)) == bits(one_ + other) and bits(ha.less(one_, by)) == bits(one_ - other)

# any cell, how many cells
x = cp.asarray(np.array([[1, np.nan, 3], [0, 5, 6]], 'f4'))
wrong = cp.ReductionKernel("T x", "int32 y", "isfinite(x) ? 0 : 1", "a | b", "y = a", "0", "wrong")
assert int(wrong(x)) == 1 and int(wrong(x[1])) == 0 and wrong(x, axis=1).get().tolist() == [1, 0]
assert int(cp.ReductionKernel("float32 a, float32 b", "uint64 n", "a == b ? 1 : 0", "a + b", "n = a", "0", "same")(x, np.float32(3))) == 1

# kernels made for a number of fields
kernel = cp.RawModule(code='template <int N>\n__global__ void sum(const float* x, float* y) { float s = 0; for (int k = 0; k < N; ++k) { s += x[k]; } y[0] = s * N; }',
                      name_expressions=['sum<1>', 'sum<3>'])
y = cp.zeros(2, 'f4'); x = cp.arange(1, 5, dtype='f4')
kernel.get_function('sum<1>')(1, 1, (x, y)); kernel.get_function('sum<3>')(1, 1, (x, y[1:])); assert y.get().tolist() == [1, 18]

# a module's tables, which its owner fills
kernel = cp.RawModule(code='__constant__ double t[3];\n__constant__ float one;\nextern "C" __global__ void f(double* y) { y[threadIdx.x] = t[threadIdx.x] * one; }')
for name, v in dict(t=np.array([1.5, -2, 1e300]), one=np.array([2], 'f4')).items():
    cp.ndarray(v.shape, dtype=v.dtype, memptr=kernel.get_global(name))[...] = cp.asarray(v)
y = cp.zeros(3); kernel.get_function('f')(1, 3, (y,)); assert y.get().tolist() == [3.0, -4.0, 2e300]

# a start state over terrain: its base state has three dimensions
c = d.astype('f4')
for x in (d, c):
    y = np.empty_like(c); assert ha.copy_float32(y, x) and bits(y) == bits(x.astype('f4'))
y = np.empty_like(c); assert ha.difference_float32(y, d, d[::-1].copy()) and bits(y) == bits((d - d[::-1]).astype('f4'))
assert bits(ha.sum_fields((c, d, c))) == bits(c.astype('f8') + d + c)
for axis in (1, 2):
    e = np.pad(d, [(0, 0)] + [(int(q == axis),) * 2 for q in (1, 2)], 'edge')
    lo, hi = (e[:, :-1], e[:, 1:]) if axis == 1 else (e[:, :, :-1], e[:, :, 1:])
    assert bits(ha.stagger_pressure(d, axis)) == bits(np.where(lo == hi, lo, 0.5 * (lo + hi)))
z = 9.81 * np.cumsum(np.concatenate([1500 * rng.rand(1, 30, 40), 100 + 300 * rng.rand(50, 30, 40)]), 0)
stored, lost, whole, least = ha.geopotential_parts(z, 9.81)
half = 0.5 * (z[:-1] + z[1:]) / 9.81
assert bits(stored) == bits(z.astype('f4')) and bits(whole) == bits(z) and least == np.diff(half, axis=0).min()
assert bits(lost) == bits((np.diff(z, axis=0) - np.diff(stored, axis=0).astype('f8')).astype('f4'))
z[7, 3, 3] = z[9, 3, 3]
assert ha.geopotential_parts(z, 9.81)[3] == np.diff(0.5 * (z[:-1] + z[1:]) / 9.81, axis=0).min()
q, mass, column = .02 * rng.rand(50, 30, 40), 8e4 + 100 * rng.rand(30, 40), NS(c1f=np.linspace(1, 0, 51), c2f=np.linspace(0, 9, 51), rdn=-50.0 - rng.rand(50), rdnw=-50.0 - rng.rand(50))
base = NS(pb=np.linspace(9e4, 6e3, 50)[:, None, None] + rng.rand(50, 30, 40), mub=8e4 + rng.rand(30, 40))
want, up, pert = np.empty_like(q), q[-1], 0.0
for k in range(49, -1, -1):
    mean = q[k] if k == 49 else 0.5 * (q[k] + up)
    cq = 1.0 / (1.0 + mean); add = column.c1f[k + 1] * (mass - base.mub) + mean * cq * (column.c1f[k + 1] * base.mub + column.c2f[k + 1])
    pert = -0.5 * add / column.rdnw[49] / cq if k == 49 else pert - add / cq / column.rdn[k + 1]
    want[k] = base.pb[k] + pert; up = q[k]
got = np.empty_like(q)
assert hostlib.library().gpuwm_host_moist_pressure_f64(*(__import__('ctypes').c_void_p(v.ctypes.data) for v in (q, mass, base.mub, base.pb, column.c1f, column.c2f, column.rdn, column.rdnw, got)),
                                                       *(__import__('ctypes').c_size_t(v) for v in (50, 1200, 4))) == 0 and bits(got) == bits(want)

# whole fields, exp and log
for kind in ('f4', 'f8'):
    assert bits(ha.contiguous(d[:, ::2, ::3], kind)) == bits(d[:, ::2, ::3].astype(kind))
    x, y = d.astype(kind), d[::-1].astype(kind)
    assert bits(ha.boundary_tendency(x, y, 60.0)) == bits((y - x) / x.dtype.type(60))
assert ha.all_finite(d) and not ha.all_finite(a) and ha.outside(d, -1.0, 1.0) == ((d < -1) | (d > 1)).sum()
x = np.concatenate([rng.uniform(-700, 700, 20000), [0.0, 1.0, -1.0, 1e-300]])
assert (np.abs(pm.exp(x) - np.exp(x)) <= np.spacing(np.exp(x))).all() and pm.exp(0.0) == 1.0
x = np.concatenate([np.exp(x[:20000]), [1.0]])
assert (np.abs(pm.log(x) - np.log(x)) <= np.spacing(np.abs(np.log(x)))).all() and pm.log(1.0) == 0.0
try: pm.sin(1.0)
except RuntimeError as e: assert 'sin' in str(e)
else: raise AssertionError('an entry that is not there has to stop the run')
print('fine')
'''
LAUNCH = r'''
import arhtmodelviewer, numpy as np, cupy as cp
src = """
__device__ int me() { return blockIdx.x * blockDim.x + threadIdx.x; }
extern "C" __global__ void plain(const float* __restrict__ a, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = 2.0f * a[i] + threadIdx.y + 10 * threadIdx.z + (float)(gridDim.x == blockDim.y); }
extern "C" __global__ void helper(float* out, int n) { if (me() < n) out[me()] = me() + 0.5f; }
extern "C" __global__ void column(const float* __restrict__ a, float* __restrict__ out, int nz, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n) return;
    float s = 0; for (int k = 0; k < nz; ++k) { s = 0.5f * s + a[(size_t)k * n + c]; out[(size_t)k * n + c] = s; } }
extern "C" __global__ void waits(const float* a, float* out, int n) {
    __shared__ float held[64];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    held[threadIdx.x] = i < n ? a[i] : 0.0f; __syncthreads();
    if (i < n) out[i] = held[63 - threadIdx.x]; }
"""
m = cp.RawModule(code=src)
f = {k: m.get_function(k) for k in ('plain', 'helper', 'column', 'waits')}
assert f['waits'].fibers and not f['plain'].fibers and not f['helper'].fibers
rng = np.random.RandomState(1)
i4 = np.int32
for again in range(4):                                    # (a launch is cut by what the last one cost)
    for n in (1, 31, 33, 700, 4096, 6401, 300001):
        a = cp.asarray(rng.randn(n).astype('f4')); out = cp.zeros(n, 'f4')
        g = ((n + 255) // 256,)
        f['plain'](g, (256,), (a, out, i4(n))); assert (out == 2 * a + (g[0] == 1)).all(), n
        f['helper'](g, (256,), (out, i4(n))); assert (out == np.arange(n, dtype='f4') + .5).all(), n
        pad = -n % 64; w = np.concatenate([a.get(), np.zeros(pad, 'f4')]).reshape(-1, 64)[:, ::-1].reshape(-1)[:n]
        f['waits'](((n + 63) // 64,), (64,), (a, out, i4(n))); assert (out == w).all(), n
        if n < 9000:
            a = rng.randn(50, n).astype('f4'); out = cp.zeros((50, n), 'f4')
            f['column'](g, (256,), (cp.asarray(a), out, i4(50), i4(n)))
            s = np.zeros(n, 'f4')
            for k in range(50): s = np.float32(.5) * s + a[k]; assert (out[k] == s).all(), (n, k)
k = cp.ElementwiseKernel('T x, raw T y', 'T z', 'z = x + y[i]', 'add_raw')
for again in range(3):
    for n in (5, 5000, 400000):
        x = cp.arange(n, dtype=cp.float32); assert (k(x, x) == 2 * x).all()
big = [cp.zeros((50, 64, 64), cp.float32) for _ in range(40)] + [cp.empty_like(cp.zeros((50, 64, 64), cp.float32))]
assert all(b.flags.c_contiguous and b.flags.writeable and b.flags.aligned and type(b) is cp.ndarray for b in big) and not any(b.any() for b in big[:40])
assert cp.zeros(()).shape == () and cp.empty(3).shape == (3,) and cp.zeros((2, 3), order='F').flags.f_contiguous
assert cp.zeros_like(cp.ones((4, 5), cp.int32)).dtype == cp.int32 and cp.empty_like(big[0], dtype=cp.float64).dtype == cp.float64
import sys
if sys.platform == 'darwin': assert len({b.data.ptr % 16384 for b in big}) == 41
print('fine')
'''
RRTMG = r"""
import arhtmodelviewer
from gpuwm.core import rrtmg_legacy_device
rrtmg_legacy_device.gpu_preflight(force=True)             # its rp_max against the host's NumPy, of +0 and -0 too
print('fine')
"""


TERRAIN = r"""
import arhtmodelviewer, numpy as np, cupy as cp, tempfile
from pathlib import Path
from arhtmodelviewer import sim
for kind, lat, lon, motion, more in (("ridge", 39.7, -98.0, "none", {}), ("real", 39.7, -104.8, "rm", dict(boundaries=[dict(kind="cold", points=[[0, -9e4], [0, 9e4]])]))):
    s = sim.Simulation(dict(radars=[], grid="2km", grid_motion=motion, seed=3, map=dict(lat0=lat, lon0=lon), start_time="1999-05-03T21:30:00Z", sounding=dict(analytic=dict(cape=2500)),
                            domain=dict(mode="fixed", size_km=48, size_km_y=48, storm_patches=False), physics=dict(suite="", mp_physics=9), storms=[dict(x=0, y=0, t0_min=0)],
                            terrain=dict(on=True, kind=kind, height_m=1200, half_width_km=8), fire=dict(on=False), **more))
    s.run_dir = Path(tempfile.mkdtemp()); s.build()
    for _ in range(40): s.engine.step()
    st = s.engine.patches[0].state
    f = {n: np.asarray(cp.asnumpy(getattr(st, n))) for n in ("u", "v", "w", "thp", "qv", "ht")}
    assert all(np.isfinite(a).all() for a in f.values()) and np.ptp(f["ht"]) > 200 and 3 < f["w"].max() < 60, (kind, f["w"].max(), np.ptp(f["ht"]))
print("fine")
"""


@unittest.skipUnless(sys.platform == "darwin", "the Mac's own library and launches")
class CpuOnAMac(unittest.TestCase):
    def run_it(self, code, **env):
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, ARHTMODELVIEWER_BACKEND="cpu", **env))
        self.assertIn("fine", r.stdout, r.stderr[-3000:])

    def test_host_entries_give_arwens_numbers(self):
        self.run_it(HOST)

    def test_storms_start_over_terrain(self):
        self.run_it(TERRAIN)

    def test_legacy_rrtmg_starts(self):
        self.run_it(RRTMG)

    def test_launches_on_one_thread_and_on_several(self):
        for n in ("1", "4"):
            with self.subTest(threads=n):
                self.run_it(LAUNCH, ARHTMODELVIEWER_CPU_THREADS=n)


if __name__ == "__main__":
    unittest.main()
