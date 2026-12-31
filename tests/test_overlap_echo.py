"""Grids of one level over the same ground (nests, or patches) are seen once, on the radar and on the map."""
import types
import unittest
from unittest import mock

import numpy as np

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
from arhtmodelviewer import geo, sim
from arhtmodelviewer import radar as rd

N = types.SimpleNamespace
NZ = 30
ZW = np.linspace(0.0, 15000.0, NZ + 1)
ZH = 0.5 * (ZW[1:] + ZW[:-1])


def field(patch, finish=False, refine=False):
    """An echo that is the same whichever grid it is read from: 50 dBZ or so, falling off slowly to the east."""
    x = patch.x0 + (np.arange(patch.nx) + 0.5) * patch.dx
    zh = np.broadcast_to(10.0 ** (5.0 - x / 50e3), (NZ, patch.ny, patch.nx)).astype(np.float32)
    a = lambda v: cp.asarray(np.broadcast_to(np.float32(v), zh.shape).copy())
    f = N(patch_id=patch.id, x0=patch.x0, y0=patch.y0, nx=patch.nx, ny=patch.ny, nz=NZ, dx=patch.dx, ztop=15000.0,
          hgt=None, clean_box=None, tornadoes=None, tornado_winds=None, z_h=cp.asarray(ZH, dtype=cp.float32), found=[],
          zh=a(zh), zv=a(0.8 * zh), rz=a(0.88 * zh), kdp=a(2e-5 * zh), vt=a(4.0), uc=a(8.0), vc=a(3.0), wc=a(0.0), tke=a(1.0))
    f.lzh, f.lzv, f.lrz = (cp.log(q) for q in (f.zh, f.zv, f.rz))
    f.finish = lambda env, tors: None
    return f


def grid(i, x0, y0, n, dx, level=0):
    return N(id=i, x0=x0, y0=y0, nx=n, ny=n, dx=dx, nest_level=level)


def hole(g, ratio=2):
    side = g.nx * g.dx
    return (g.x0, g.y0, g.x0 + side, g.y0 + side, g.nest_level, g.id, 2.0 * g.dx, max(min(3.0 * g.dx * ratio, 0.2 * side), g.dx * ratio))


class Radar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from arhtmodelviewer.cpu.kernels import CompileError
        try:
            cls().sweep([grid(1, -60e3, -60e3, 120, 1000.0)])
        except CompileError as exc:
            raise unittest.SkipTest(f"no compiler for the CPU backend ({exc})")

    def sweep(self, patches, nests=()):
        with mock.patch.object(rd, "PatchRadarFields", field):
            fields = rd.build_fields(patches, N(), nests=nests, holes=[hole(n) for n in nests])
        proj = geo.Lambert(35.2, -97.6)
        r = rd.Radar(icao="KTLX", lat=35.2, lon=-97.6, kind="wsr88d")
        r.x, r.y = (float(v) for v in proj.fwd(r.lat, r.lon))
        got = rd.sample_cut(r, r.cuts[0], proj, list(fields.values()), wind=(ZH, 5.0 + 0 * ZH, 2.0 + 0 * ZH))
        return cp.asnumpy(got["REF"]), cp.asnumpy(got["PHI"])

    def same_echo(self, want, got):
        seen = want[0] > 20.0
        self.assertGreater(seen.sum(), 10000)
        off, turn = (got[0] - want[0])[seen], np.abs((got[1] - want[1] + 180.0) % 360.0 - 180.0)[seen]
        self.assertLess(off.max(), 0.3)                         # (two counted: 3 dB more, three 4.8, four 6)
        self.assertGreater(np.percentile(off, 1), -0.5)         # (a seam: log Z interpolated between the shares)
        self.assertGreater(off.min(), -1.7)
        self.assertLess(np.percentile(turn, 99.9), 3.0)

    def test_nests_over_the_same_ground(self):
        run = [grid(1, -60e3, -60e3, 120, 1000.0)]
        want = self.sweep(run)
        a, b, c = grid(2, -30e3, -20e3, 80, 500.0, 1), grid(3, -10e3, -15e3, 80, 500.0, 1), grid(4, -20e3, -30e3, 80, 500.0, 1)
        for nests in ([a], [a, b], [a, b, c], [a, grid(5, a.x0, a.y0, 80, 500.0, 1)],
                      [a, b, grid(6, -8e3, -8e3, 64, 250.0, 2)]):
            with self.subTest(nests=[n.id for n in nests]):
                self.same_echo(want, self.sweep(run, nests))

    def test_patches_over_the_same_ground(self):
        want = self.sweep([grid(1, -60e3, -60e3, 120, 1000.0)])
        four = [grid(k + 1, x, y, 70, 1000.0) for k, (x, y) in enumerate(((-60e3, -60e3), (-10e3, -60e3), (-60e3, -10e3), (-10e3, -10e3)))]
        self.same_echo(want, self.sweep(four))

    def test_grids_apart_are_as_they_were(self):
        g = [hole(grid(2, 0.0, 0.0, 40, 500.0, 1)), hole(grid(3, 20e3, 0.0, 40, 500.0, 1)), hole(grid(4, 5e3, 5e3, 40, 250.0, 2))]
        self.assertEqual(rd._beside(g[0], g), [])


class Map(unittest.TestCase):
    def shown(self, boxes):
        """How many of the nests [(x0, y0, side km, level)] on a 500 m grid (250 m inside) show each 250 m spot."""
        grids = []
        for x, y, side, level in boxes:
            dx = 0.5 / level
            n = int(side / dx)
            grids.append((dict(x0=x * 1e3, y0=y * 1e3, x1=(x + side) * 1e3, y1=(y + side) * 1e3, dx=dx * 1e3, nest=level),
                          np.ones((n, n), np.uint8), 2))
        sim.Simulation._nests_once(grids)
        got = np.zeros((2, 240, 240), int)
        for (x, y, side, level), (_, codes, _) in zip(boxes, grids):
            fine = np.kron(codes, np.ones((2 // level, 2 // level), int))
            j, i = int(y * 4), int(x * 4)
            for k, a in ((0, fine), (1, 1)):
                got[k, j:j + fine.shape[0], i:i + fine.shape[1]] += a
        return got

    def test_each_spot_is_in_one_nest(self):
        for boxes in ([(2, 2, 30, 1), (12, 7, 30, 1)], [(2, 2, 30, 1), (2, 2, 30, 1), (20, 20, 20, 1)],
                      [(2, 2, 30, 1), (12, 7, 30, 1), (16, 10, 10, 2)], [(2, 2, 10, 1), (30, 30, 10, 1)]):
            with self.subTest(boxes=boxes):
                once, there = self.shown(boxes)
                np.testing.assert_array_equal(once, there > 0)


if __name__ == "__main__":
    unittest.main()
