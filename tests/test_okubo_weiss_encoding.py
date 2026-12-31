"""The Okubo-Weiss products' 8-bit codes: what they lose, what they keep, and their way to the page."""
import json
import re
import shutil
import subprocess
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from arhtmodelviewer import okubo, products

ROOT = Path(__file__).resolve().parents[1]
NAMES = okubo.PRODUCTS + ("owtrack",)


def unpack(blob):
    n = int.from_bytes(blob[:4], "little")
    return json.loads(blob[4:4 + n]), np.frombuffer(blob[4 + n:], np.uint8)


class Codes(unittest.TestCase):
    def test_round_trip_error(self):
        """Within half a code step: under 7 % of the value, or 7 % of ASINH_S near zero."""
        v = np.geomspace(1e-9, okubo.OW_MAX, 20001)
        v = np.concatenate([-v[::-1], [0.0], v])
        back = okubo.decode(okubo.encode(v))
        self.assertLess((np.abs(back - v) / np.hypot(v, okubo.ASINH_S)).max(), 0.07)
        self.assertTrue((np.diff(okubo.encode(v).astype(int)) >= 0).all())                # monotonic
        big = np.abs(v) > 1e-6
        self.assertTrue((np.sign(back[big]) == np.sign(v[big])).all())

    def test_zero_ends_and_no_data(self):
        self.assertEqual(okubo.encode(0.0), 128)
        self.assertEqual(okubo.decode(128), 0.0)
        self.assertEqual(list(okubo.encode([-1e9, -okubo.OW_MAX, okubo.OW_MAX, 1e9])), [1, 1, 255, 255])
        self.assertEqual(list(okubo.encode([np.nan, np.inf, -np.inf])), [0, 0, 0])
        self.assertTrue(np.isnan(okubo.decode(0)))
        c = np.arange(1, 256)
        np.testing.assert_array_equal(okubo.encode(okubo.decode(c)), c)

    def test_device_codes_are_the_hosts(self):
        import cupy as cp
        v = np.concatenate([np.geomspace(1e-8, 50, 5000), [0, np.nan, np.inf]]).astype(np.float32)
        v = np.concatenate([v, -v])
        got = cp.asnumpy(okubo._kernel("codes")(cp.asarray(v), okubo.ASINH_S, okubo.CODE_SCALE, okubo.CODE_OFFSET))
        want = okubo.encode(v)
        self.assertLessEqual(np.abs(got.astype(int) - want.astype(int)).max(), 1)          # (a tie, float32)
        self.assertLess((got != want).mean(), 0.001)
        np.testing.assert_array_equal(got == 0, want == 0)


class OnThePage(unittest.TestCase):
    def test_every_product_is_known_everywhere(self):
        app = (ROOT / "web/js/app.js").read_text(encoding="utf-8")
        colors = (ROOT / "web/js/colors.js").read_text(encoding="utf-8")
        mini = (ROOT / "web/js/chase/minimap.js").read_text(encoding="utf-8")
        fam = re.search(r"const PRODUCT_PALETTE = \{(.*?)\};", colors, re.S)[1]
        for n in NAMES:
            self.assertIn(n, products.CODECS)
            self.assertEqual(products.ASINH[n], okubo.ASINH_S)
            self.assertIn(f"['{n}', '", app)
            self.assertIn(f"['{n}', '", mini)
            self.assertRegex(fam, rf"\b{n}: 'ow(min)?'")

    def test_other_products_headers_are_as_they_were(self):
        meta = {"x0": 0, "y0": 0, "x1": 1, "y1": 1, "nx": 2, "ny": 2}
        head, data = unpack(products.pack_frame_product(5.0, "vort", [(meta, np.arange(4, dtype=np.uint8))]))
        self.assertEqual(set(head), {"t", "product", "codec", "patches"})
        self.assertEqual(head["codec"], [500.0, 128.0, "1/s"])
        head, _ = unpack(products.pack_frame_product(5.0, "ow", [(meta, np.arange(4, dtype=np.uint8))]))
        self.assertEqual(head["asinh"], okubo.ASINH_S)

    def nested(self, parent_cells, ratio):
        """The frame's pieces from a 40 x 40 grid (codes 1) with a nest (codes 2) at its cell 10, 10."""
        from arhtmodelviewer import sim
        n, dx = parent_cells * ratio, 900.0 / ratio
        prect = types.SimpleNamespace(i0=10, j0=10, nx=parent_cells, ny=parent_cells)
        par = types.SimpleNamespace(id=1, rect=types.SimpleNamespace(i0=0, j0=0, contains=lambda r: True))
        patch = types.SimpleNamespace(id=2, env=types.SimpleNamespace(grid=types.SimpleNamespace(dx=dx)), nest_level=1, to_json=lambda: dict(
            x0=9000.0, y0=9000.0, x1=9000.0 + n * dx, y1=9000.0 + n * dx, nx=n, ny=n))
        nest = types.SimpleNamespace(id=2, ratio=ratio, patch=patch, parent_rect=lambda: prect)
        level = types.SimpleNamespace(items=[nest], inner=None, _parents=lambda: [par])
        names = ("vort", "ow", "ow01")
        made, per = {1: {k: np.ones((40, 40), np.uint8) for k in names}}, {}
        with mock.patch.object(sim.products, "patch_products", lambda *a: {k: np.full((n, n), 2, np.uint8) for k in names}):
            sim.Simulation._frame_nests(types.SimpleNamespace(engine=types.SimpleNamespace(nests=level)), {}, made, per)
        return made[1], per, dx

    def test_a_nests_boundary_zone_is_the_outer_grids(self):
        for ratio, hide in ((2, 3), (3, 2), (4, 2), (5, 2)):          # (whole outer cells covering okubo.EDGE nest cells)
            outer, per, dx = self.nested(16, ratio)
            self.assertGreaterEqual(hide * ratio, okubo.EDGE)
            for name, q in (("vort", 1), ("ow", hide), ("ow01", hide)):
                (meta, codes), = per[name]
                self.assertEqual(codes.shape, (meta["ny"], meta["nx"]))
                self.assertEqual(meta["nx"], (16 - 2 * q) * ratio)
                self.assertAlmostEqual(meta["x0"], 9000.0 + q * 900.0)
                self.assertAlmostEqual(meta["x1"] - meta["x0"], meta["nx"] * dx)
                gone = outer[name] == 0                                # no gap and no overlap between the two grids
                want = np.zeros((40, 40), bool)
                want[10 + q:26 - q, 10 + q:26 - q] = True
                np.testing.assert_array_equal(gone, want)

    def test_a_nest_hides_every_grid_under_it(self):
        """Overlapping patches: the ones that are not the nest's parent showed through it."""
        from arhtmodelviewer import sim
        from arhtmodelviewer.patch import Rect
        json_ = lambda: dict(x0=0.0, y0=0.0, x1=1.0, y1=1.0, nx=32, ny=32)
        patch = types.SimpleNamespace(id=9, env=types.SimpleNamespace(grid=types.SimpleNamespace(dx=250.0)), nest_level=1, to_json=json_)
        nest = types.SimpleNamespace(id=9, ratio=2, patch=patch, parent_rect=lambda: Rect(10, 10, 16, 16))
        grids = [types.SimpleNamespace(id=1, rect=Rect(0, 0, 40, 40)), types.SimpleNamespace(id=2, rect=Rect(15, 5, 40, 40)),
                 types.SimpleNamespace(id=3, rect=Rect(60, 60, 10, 10)), types.SimpleNamespace(id=4, rect=Rect(-30, -30, 20, 20))]
        level = types.SimpleNamespace(items=[nest], inner=None, _parents=lambda: grids)
        made = {g.id: {"vort": np.ones((g.rect.ny, g.rect.nx), np.uint8)} for g in grids}
        with mock.patch.object(sim.products, "patch_products", lambda *a: {"vort": np.full((32, 32), 2, np.uint8)}):
            sim.Simulation._frame_nests(types.SimpleNamespace(engine=types.SimpleNamespace(nests=level)), {}, made, {})
        for g in grids:
            jj, ii = np.mgrid[g.rect.j0:g.rect.j1, g.rect.i0:g.rect.i1]
            np.testing.assert_array_equal(made[g.id]["vort"] == 0, (ii >= 11) & (ii < 25) & (jj >= 11) & (jj < 25), str(g.id))

    def test_overlapping_patches_are_drawn_once(self):
        from arhtmodelviewer import sim
        from arhtmodelviewer.overlap import Overlaps
        from arhtmodelviewer.patch import Rect
        ps = [types.SimpleNamespace(id=k, rect=Rect(*r)) for k, r in ((1, (0, 0, 40, 40)), (2, (20, 10, 40, 40)), (3, (20, 10, 40, 40)))]
        ov = Overlaps()
        ov.refresh(ps)
        eng = types.SimpleNamespace(_ovl=ov, _overlaps_now=lambda: True)
        shown = np.zeros((60, 70), int)
        for p in ps:
            codes = {"cref": np.ones((p.rect.ny, p.rect.nx), np.uint8)}
            sim.Simulation._frame_owned(types.SimpleNamespace(engine=eng), p, codes)
            shown[p.rect.j0:p.rect.j1, p.rect.i0:p.rect.i1] += codes["cref"]
        want = np.zeros((60, 70), int)
        for p in ps:
            want[p.rect.j0:p.rect.j1, p.rect.i0:p.rect.i1] = 1
        np.testing.assert_array_equal(shown, want)

    def test_a_nest_that_is_all_boundary_zone_leaves_the_outer_grid(self):
        outer, per, _ = self.nested(4, 3)
        self.assertIn("vort", per)
        self.assertNotIn("ow", per)
        self.assertTrue((outer["ow"] == 1).all())

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_page_decodes_and_colours_them(self):
        r = subprocess.run(["node", str(ROOT / "tests/okubo_weiss.cjs"), repr(okubo.ASINH_S), repr(okubo.CODE_SCALE)],
                           capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        got = np.array(json.loads(r.stdout.splitlines()[0]))
        np.testing.assert_allclose(got, okubo.decode(np.arange(1, 256)), rtol=1e-9, atol=1e-20)


if __name__ == "__main__":
    unittest.main()
