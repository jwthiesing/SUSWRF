"""The Okubo-Weiss maps against fields whose answer is known, and against a separate NumPy version (float64, the
canonical Sn^2 + Ss^2 - zeta^2, written out here and sharing no code with okubo.py).  Runs on either backend."""
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
from arhtmodelviewer import okubo, products

SPACINGS = (1000.0, 500.0, 250.0, 200.0, 100.0, 50.0, 20.0, 10.0)
NY, NX = 40, 48


def reference(u, v, dx, dy):
    """Canonical Eq. 11 from staggered winds (nz, ny, nx + 1), (nz, ny + 1, nx), float64."""
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    uc, vc = (u[..., 1:] + u[..., :-1]) / 2, (v[..., 1:, :] + v[..., :-1, :]) / 2

    def d(a, axis, h):
        a = np.moveaxis(a, axis, -1)
        g = np.empty_like(a)
        g[..., 1:-1] = (a[..., 2:] - a[..., :-2]) / (2 * h)
        g[..., 0], g[..., -1] = (a[..., 1] - a[..., 0]) / h, (a[..., -1] - a[..., -2]) / h
        return np.moveaxis(g, -1, axis)
    ux, uy, vx, vy = d(uc, -1, dx), d(uc, -2, dy), d(vc, -1, dx), d(vc, -2, dy)
    return (ux - vy) ** 2 + (vx + uy) ** 2 - (vx - uy) ** 2


def patch_of(u, v, dx, dy=None, zh=None, x0=0.0, y0=0.0, pid=1):
    """A stand-in patch from staggered winds."""
    u, v = np.asarray(u, np.float32), np.asarray(v, np.float32)
    nz, ny, nx = u.shape[0], u.shape[1], v.shape[2]
    zh = np.arange(nz) * 500.0 + 50.0 if zh is None else np.asarray(zh, float)
    st = types.SimpleNamespace(u=cp.asarray(u), v=cp.asarray(v), w=cp.zeros((nz + 1, ny, nx), cp.float32))
    env = types.SimpleNamespace(grid=types.SimpleNamespace(dx=dx, dy=dy or dx), z_h=zh, motion=(0.0, 0.0))
    return types.SimpleNamespace(id=pid, env=env, state=st, world_x0=lambda: x0, world_y0=lambda: y0,
                                 rect=types.SimpleNamespace(nx=nx, ny=ny))


def field(fu, fv, dx, dy=None, nz=14, ny=NY, nx=NX, **kw):
    """The patch of winds fu(x, y), fv(x, y) sampled on the C-grid, the origin at the middle."""
    dy = dy or dx
    xf, yf = (np.arange(nx + 1) - nx / 2) * dx, (np.arange(ny + 1) - ny / 2) * dy
    xc, yc = (xf[1:] + xf[:-1]) / 2, (yf[1:] + yf[:-1]) / 2
    u = np.broadcast_to(fu(*np.meshgrid(xf, yc)), (nz, ny, nx + 1))
    v = np.broadcast_to(fv(*np.meshgrid(xc, yf)), (nz, ny + 1, nx))
    return patch_of(u, v, dx, dy, **kw)


def maps(p):
    return dict(zip(okubo.PRODUCTS, cp.asnumpy(okubo.patch_fields(p))))


W, A = 0.05, 0.02
LINEAR = {      # name: (u, v, OW)
    "uniform": (lambda x, y: 0 * x + 23.0, lambda x, y: 0 * x - 11.0, 0.0),
    "solid-body rotation": (lambda x, y: -W * y, lambda x, y: W * x, -0.01),
    "anticyclonic rotation": (lambda x, y: W * y, lambda x, y: -W * x, -0.01),
    "normal deformation": (lambda x, y: A * x, lambda x, y: -A * y, 4 * A * A),
    "shearing deformation": (lambda x, y: A * y, lambda x, y: A * x, 4 * A * A),
    "linear shear": (lambda x, y: A * y, lambda x, y: 0 * x, 0.0),
    "linear shear, other way": (lambda x, y: 0 * x, lambda x, y: A * x, 0.0),
    "convergence": (lambda x, y: -A * x, lambda x, y: -A * y, 0.0),
    "rotation + convergence": (lambda x, y: -A * x - W * y, lambda x, y: -A * y + W * x, -4 * W * W),
    "a < W": (lambda x, y: A * x - W * y, lambda x, y: W * x - A * y, 4 * (A * A - W * W)),
    "a = W": (lambda x, y: W * x - W * y, lambda x, y: W * x - W * y, 0.0),
    "a > W": (lambda x, y: W * x - A * y, lambda x, y: A * x - W * y, 4 * (W * W - A * A)),
}


class Analytical(unittest.TestCase):
    def test_linear_flows_at_every_spacing(self):
        """Exact for a linear flow, so what is left is float32 rounding: of a wind of |V| over 2 dx."""
        for dx in SPACINGS:
            for dy in (dx, 0.5 * dx, 2 * dx):
                for name, (fu, fv, want) in LINEAR.items():
                    # the gradients scaled so that the winds stay under ~60 m/s on the coarse grids
                    s = min(1.0, 50.0 / (W * NX * max(dx, dy)))
                    p = field(lambda x, y: fu(x * s, y * s), lambda x, y: fv(x * s, y * s), dx, dy)
                    err_grad = 4 * 100.0 * 2 ** -23 / min(dx, dy)            # a gradient's rounding error
                    tol = 8 * 2 * W * s * err_grad + err_grad ** 2
                    for k, got in maps(p).items():
                        with self.subTest(flow=name, dx=dx, dy=dy, product=k):
                            self.assertLessEqual(np.abs(got - want * s * s).max(), tol)
                    if want == 0.0:
                        self.assertLess(tol, 0.01 * 4 * (W * s) ** 2)          # (a tolerance that means something)

    def test_a_translating_vortex_is_the_same(self):
        g = lambda x, y: np.exp(-(x * x + y * y) / 200.0 ** 2)
        a = maps(field(lambda x, y: -0.2 * y * g(x, y), lambda x, y: 0.2 * x * g(x, y), 25.0))["ow"]
        b = maps(field(lambda x, y: -0.2 * y * g(x, y) + 18.0, lambda x, y: 0.2 * x * g(x, y) - 9.0, 25.0))["ow"]
        self.assertLess(np.abs(a - b).max(), 1e-4 * np.abs(a).max())
        self.assertLess(a.min(), -0.1)

    def test_rankine_vortex(self):
        """Core -4 W^2, outside +4 W^2 (R/r)^4, and closer to both the finer the grid, away from the core's edge."""
        R, om = 200.0, 0.3
        errs = []
        for dx in (50.0, 20.0, 10.0, 5.0):
            n = int(2 * 1000 / dx)
            f = lambda x, y: om * np.where(np.hypot(x, y) <= R, 1.0, (R / np.maximum(np.hypot(x, y), 1e-9)) ** 2)
            ow = maps(field(lambda x, y: -y * f(x, y), lambda x, y: x * f(x, y), dx, nz=2, ny=n, nx=n))["ow"]
            c = (np.arange(n) + 0.5 - n / 2) * dx
            r = np.hypot(*np.meshgrid(c, c))
            want = np.where(r <= R, -4 * om ** 2, 4 * om ** 2 * (R / r) ** 4)
            off = np.abs(r - R) > 100.0                         # clear of the kink on every one of these grids
            off &= r < 900
            self.assertTrue((ow[(r < R) & off] < 0).all())
            self.assertTrue((ow[(r > R) & off] > 0).all())
            self.assertGreaterEqual(ow.min(), -4 * om ** 2 * 1.001)            # no overshoot of the core's value
            errs.append(np.abs(ow - want)[off].max() / (4 * om ** 2))
        for coarse, fine in zip(errs, errs[1:]):
            self.assertLess(fine, coarse)
        self.assertLess(errs[-1], 0.002)
        self.assertGreater(errs[1] / errs[3], 10)               # second order: 16 times less at a quarter of the spacing


class AgainstReference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.zh = np.array([20, 80, 200, 420, 760, 1000, 1400, 1900, 2500, 3100, 3900, 4800, 5600, 7000.0])
        self.u = rng.normal(0, 12, (14, NY, NX + 1)).astype(np.float32)
        self.v = rng.normal(0, 12, (14, NY + 1, NX)).astype(np.float32)

    def test_every_map(self):
        for dx, dy in ((1000.0, 1000.0), (100.0, 100.0), (10.0, 25.0)):
            got = maps(patch_of(self.u, self.v, dx, dy, zh=self.zh))
            ref = reference(self.u, self.v, dx, dy)
            want = {"ow": ref[0], "ow01": ref[:6].min(axis=0), "ow03": ref[:9].min(axis=0)}
            for name, z in (("ow1km", 1000.0), ("ow3km", 3000.0), ("ow5km", 5000.0)):
                k = int(np.searchsorted(self.zh, z)) - 1
                t = (z - self.zh[k]) / (self.zh[k + 1] - self.zh[k])
                mix = lambda a: a[k].astype(float) * (1 - t) + a[k + 1].astype(float) * t
                want[name] = reference(mix(self.u), mix(self.v), dx, dy)
            for name in okubo.PRODUCTS:
                with self.subTest(product=name, dx=dx):
                    np.testing.assert_allclose(got[name], want[name], rtol=0, atol=2e-6 * np.abs(want[name]).max())

    def test_library_function_and_kernel_agree(self):
        p = patch_of(self.u, self.v, 50.0, 80.0, zh=self.zh)
        _, u0, v0 = products.low_wind(p)
        a = cp.asnumpy(okubo.okubo_weiss(u0, v0, 50.0, 80.0))
        np.testing.assert_allclose(maps(p)["ow"], a, rtol=0, atol=2e-6 * np.abs(a).max())

    def test_it_is_the_vort_products_vorticity(self):
        """Pure rotation: -OW is the square of the vorticity "vort" is made of."""
        p = field(lambda x, y: -W * y, lambda x, y: W * x, 100.0)
        _, u0, v0 = products.low_wind(p)
        z = cp.asnumpy(cp.gradient(v0, 100.0, axis=1) - cp.gradient(u0, 100.0, axis=0))
        np.testing.assert_allclose(-maps(p)["ow"], z ** 2, rtol=1e-4)

    def test_no_data(self):
        self.u[3, 10, 10] = np.nan
        codes = okubo.patch_codes(patch_of(self.u, self.v, 100.0, zh=self.zh))
        self.assertTrue((codes["ow"] > 0).all())                       # (another level's)
        self.assertEqual(codes["ow01"][10, 10], 0)
        self.assertEqual(codes["ow03"][10, 10], 0)
        self.assertGreater(codes["ow01"][20, 20], 0)
        low = okubo.patch_codes(patch_of(self.u[:4], self.v[:4], 100.0, zh=self.zh[:4]))
        self.assertFalse(low["ow3km"].any())                           # a model top under 3 km


CPU = "import tests.test_okubo_weiss as t, numpy as np, sys\n" \
      "c = t.AgainstReference(); c.setUp()\n" \
      "m = t.maps(t.patch_of(c.u, c.v, 100.0, zh=c.zh))\n" \
      "np.save(sys.argv[1], np.stack(list(m.values())))\n" \
      "print(getattr(t.cp, '__cpu_backend__', False))"


@unittest.skipIf(getattr(cp, "__cpu_backend__", False), "compares the two backends, from the GPU's side")
class Backends(unittest.TestCase):
    def test_processor_mode_gives_the_same(self):
        import importlib.util
        import tempfile
        if not importlib.util.find_spec("ziglang") and sys.platform != "darwin":
            self.skipTest("the CPU backend's compiler (ziglang) is not installed")
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "cpu.npy")
            r = subprocess.run([sys.executable, "-c", CPU, f], cwd=Path(__file__).resolve().parents[1], timeout=300,
                               capture_output=True, text=True, env=dict(os.environ, ARHTMODELVIEWER_BACKEND="cpu"))
            self.assertIn("True", r.stdout, r.stderr[-2000:])
            cpu = np.load(f)
        c = AgainstReference()
        c.setUp()
        gpu = np.stack(list(maps(patch_of(c.u, c.v, 100.0, zh=c.zh)).values()))
        np.testing.assert_allclose(cpu, gpu, rtol=0, atol=2e-6 * np.abs(gpu).max())


if __name__ == "__main__":
    unittest.main()
