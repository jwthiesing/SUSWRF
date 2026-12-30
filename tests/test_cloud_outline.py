"""volume._outlines: the cloud's outline between the model's levels.  python -m unittest tests.test_cloud_outline
(needs a GPU: the resampler leaves the CPU backend's cloud alone)."""
import unittest
from types import SimpleNamespace as N

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
import numpy as np
from scipy import ndimage as nd

from arhtmodelviewer import backend
from arhtmodelviewer import volume as V
from arhtmodelviewer.environment import stretched_levels

DX, NXY, NZ, TOP = 111.0, 109, 112, 5000.0
W = stretched_levels(50, 20000.0, 50.0, 500.0)
ZH = 0.5 * (W[1:] + W[:-1])                       # a 1 km run's levels: 24 .. 637, 788, 963, 1165, 1400 m ..
ZV = (np.arange(NZ) + 0.5) * TOP / NZ
XS = (np.arange(NXY) + 0.5) * DX
GX, GY = np.meshgrid(XS, XS)
C = NXY * DX / 2


def column(shape):
    """(levels, y, x) g/kg: shape(z) -> 2-D g/kg on every model level."""
    return np.stack([shape(z) for z in ZH]).astype(np.float32)


def disc(x, r, q=1.0, hole=0.0):
    """A disc of cloud with an edge a cell wide (hole: the radius left empty inside it)."""
    d = np.hypot(GX - C - x, GY - C)
    a = np.clip(0.5 + (r - d) / DX, 0, 1)
    return q * (a * np.clip(0.5 + (d - hole) / DX, 0, 1) if hole else a)


def pack(A, plain=False, hgt=None, name="cloud"):
    f = N(patch_id=1, nx=NXY, ny=NXY, dx=DX, x0=0.0, y0=0.0, z_h=ZH, ztop=20000.0, hgt=hgt)
    p = N(state=True, detached={name: cp.asarray(A)}, world_x0=lambda: 0.0, world_y0=lambda: 0.0)
    keep = V._outlines
    if plain:
        V._outlines = lambda v, *a: v
    try:
        return cp.asnumpy(V._sample(f, name, GX, GY, ZV, p))
    finally:
        V._outlines = keep


def opaque(v):
    return np.nan_to_num(v) > 0.1                  # 2.5 per km: a 300 m funnel half hidden


def pieces(v):
    return nd.label(opaque(v), np.ones((3, 3, 3)))[1]


class Outline(unittest.TestCase):
    def check(self, A, hgt=None):
        a, b = pack(A, True, hgt), pack(A, False, hgt)
        self.assertTrue((np.isnan(a) == np.isnan(b)).all())
        a, b = np.nan_to_num(a), np.nan_to_num(b)
        self.assertTrue((b <= a + 1e-6).all())     # never more than the plain blend
        self.assertTrue((b >= -1e-6).all())
        self.assertEqual(pieces(a), pieces(b))     # never cut
        la, lb = (np.nonzero(opaque(v).any(axis=(1, 2)))[0] for v in (a, b))
        self.assertEqual(la.min(), lb.min())       # nor shortened
        self.assertEqual(len(la), len(lb))
        return a, b

    @unittest.skipIf(backend.is_cpu(), "the CPU backend's cloud has no outline step")
    def test_leaning_cone_has_no_steps(self):
        def true(z): return disc((z - 1200.0) * 1.2, 350.0 + 0.45 * z)
        a, b = self.check(column(true))
        t = np.stack([true(z) for z in ZV])
        s = (ZV > 500) & (ZV < 3000)
        ea, eb = (np.abs((1 - np.exp(-7.5 * v)) - (1 - np.exp(-7.5 * t)))[s].mean() for v in (a, b))
        self.assertLess(eb, 0.65 * ea)

    def test_ropes(self):
        # 1 .. 3 cells across, upright to leaning by several of its widths a level
        for r in (60, 90, 120, 170):
            for lean in (0.0, 0.5, 1.0, 1.7, 3.0):
                for low in (0.0, 300.0, 700.0):
                    with self.subTest(r=r, lean=lean, low=low):
                        self.check(column(lambda z: disc((z - 1000.0) * lean, r) if z >= low else 0.0 * GX))

    def test_rope_beside_a_wall_cloud(self):
        self.check(column(lambda z: np.maximum(disc((z - 900.0) * 1.7, 110.0), disc(900.0, 1500.0) if z > 850 else 0)))

    def test_hollow(self):
        for lean in (0.0, 0.6, 1.5):
            with self.subTest(lean=lean):
                self.check(column(lambda z: disc((z - 1000.0) * lean, 420.0, hole=250.0)))

    def test_flat_base_stays(self):
        A = column(lambda z: np.full_like(GX, 1.0 if z > 900 else 0.0))
        self.assertTrue(np.array_equal(pack(A, True), pack(A)))

    @unittest.skipIf(backend.is_cpu(), "the CPU backend's cloud has no outline step")
    def test_terrain(self):
        g = cp.asarray(300.0 + 250.0 * np.sin(GX / 1500.0), cp.float32)
        a, b = self.check(column(lambda z: disc((z - 1200.0) * 1.2, 350.0 + 0.45 * z)), g)
        self.assertGreater(np.abs(a - b).max(), 0.05)

    def test_other_channels_and_no_cloud(self):
        A = column(lambda z: disc((z - 1200.0) * 1.2, 700.0))
        for ch in ("precip", "wu", "wv", "ww"):
            self.assertTrue(np.array_equal(pack(A, True, name=ch), pack(A, name=ch), equal_nan=True))
        self.assertTrue(np.array_equal(pack(0 * A, True), pack(0 * A)))


if __name__ == "__main__":
    unittest.main()
