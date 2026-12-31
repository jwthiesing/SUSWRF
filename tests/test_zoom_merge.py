"""Two tornado zooms almost totally on top of each other become one."""
import unittest
from types import SimpleNamespace as N

from arhtmodelviewer import engine as E

try:
    from arhtmodelviewer import nest
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


@unittest.skipIf(nest is None, "needs ArWen")
class ZoomMerge(unittest.TestCase):
    def setUp(self):
        e = self.e = E.Engine.__new__(E.Engine)
        e.t, e.zooms, e.log, e.auto = 0.0, [], [], {}
        e.auto_zooms = lambda: e.auto
        e.note = lambda kind, text: e.log.append(text)
        e.tornado_clear = lambda zid: e.zooms.remove(next(z for z in e.zooms if z.id == zid))

    def zoom(self, zid, x, y, km=6.0, dx=62.5, core=None):
        z = N(id=zid, core=core, x=x, y=y, chain=[N(env=N(grid=N(dx=dx)))])
        h = 500.0 * km
        z.finest = lambda: N(to_json=lambda: dict(x0=z.x - h, y0=z.y - h, x1=z.x + h, y1=z.y + h))
        self.e.zooms.append(z)
        return z

    def run_for(self, s):
        end = self.e.t + s
        while self.e.t < end:
            self.e.t += 5.0
            self.e._merge_zooms()
        return [z.id for z in self.e.zooms]

    def test_on_the_same_vortex(self):
        self.zoom(1, 0, 0), self.zoom(2, 300, 400)
        self.assertEqual(self.run_for(50), [1, 2])               # not at once
        self.assertEqual(self.run_for(30), [1])
        self.assertIn("merged into #1", self.e.log[-1])

    def test_following_the_very_same_rotation(self):
        a, b = self.zoom(1, 0, 0), self.zoom(2, 250, 125)
        a.found = b.found = (0, 0, 0.12, 100.0, 50.0)
        self.assertEqual(self.run_for(10), [1, 2])
        self.assertEqual(self.run_for(10), [1])                  # (it costs as much as the one it covers)

    def test_two_vortices_near_each_other(self):
        self.zoom(1, 0, 0), self.zoom(2, 0, 2500)
        self.assertEqual(self.run_for(600), [1, 2])

    def test_passing_over_each_other(self):
        self.zoom(1, 0, 0)
        b = self.zoom(2, 0, 200)
        self.run_for(40)
        b.y = 3000
        self.run_for(20)
        b.y = 200
        self.assertEqual(self.run_for(40), [1, 2])               # (the minute starts again)

    def test_a_small_fine_box_inside_a_large_one(self):
        self.zoom(1, 0, 0), self.zoom(2, 0, 0, km=1.5, dx=10.0)
        self.assertEqual(self.run_for(600), [1, 2])

    def test_which_stays(self):
        self.zoom(1, 0, 0, dx=110.0), self.zoom(2, 0, 0)
        self.assertEqual(self.run_for(90), [2])                  # the finer
        self.zoom(3, 0, 0, dx=110.0, core=N())
        self.assertEqual(self.run_for(90), [3])                  # the one with a vortex core
        self.e.zooms.clear()
        self.zoom(4, 0, 0), self.zoom(5, 0, 0)
        self.e.auto = {4: {"storm": 1}}
        self.assertEqual(self.run_for(90), [5])                  # yours, not the auto zoom's
        self.e.auto = {6: {"storm": 1}}
        self.zoom(6, 0, 0, dx=37.0)
        self.assertEqual(self.run_for(90), [6])
        self.assertEqual(self.e.auto, {})                        # (the finer, and yours from now on)


if __name__ == "__main__":
    unittest.main()
