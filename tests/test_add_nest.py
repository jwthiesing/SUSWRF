"""A nest added by hand: also in a run started without storm nests or beside a tornado zoom, and a refusal says why."""
import unittest
import unittest.mock
from types import SimpleNamespace as N

from arhtmodelviewer import engine as E

try:
    from arhtmodelviewer import nest
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


@unittest.skipIf(nest is None, "needs ArWen")
class AddNest(unittest.TestCase):
    def setUp(self):
        e = self.e = E.Engine.__new__(E.Engine)
        e.env = N(grid=N(dx=1000.0), offset=(0.0, 0.0), z_h=[0.0])
        e.opt, e.patches = E.EngineOptions(), [N(id=1, rect=E.Rect(0, 0, 60, 60))]
        e.nests = e.cyc_nests = e.refused = None
        e.t, e.log = 0.0, []
        e.note = lambda kind, text: e.log.append(text)
        self.storm = N(id=7)
        e.tracks = N(nearest=lambda *a, **k: self.storm)
        made = self.made = []

        def init(lvl, engine, ratio=3, size_km=40.0, max_nests=2, parent=None, vertical=None):
            lvl.engine, lvl.ratio, lvl.size_km, lvl.max_nests = engine, ratio, size_km, max_nests
            lvl.items, lvl.inner, lvl.owner, lvl.parent, lvl.base, lvl.mem_note = [], None, None, None, engine.env, None
            made.append(lvl)

        def place(lvl, pr, track, old=None, why="", pin=None):
            if lvl._fit(pr) is None or lvl.mem_note:
                return None
            n = N(id=len(lvl.items) + 2, track_id=track, hand=False, pin=None, hold_until=0.0)
            lvl.items.append(n)
            return n
        km = lambda lvl, x, y: E.Rect(int(x / 1000 - lvl.size_km / 2), int(y / 1000 - lvl.size_km / 2), int(lvl.size_km), int(lvl.size_km))
        for k, f in (("__init__", init), ("place", place), ("_parent_rect_at", km)):
            p = unittest.mock.patch.object(nest.Nests, k, f)
            p.start()
            self.addCleanup(p.stop)

    def test_a_run_started_without_nests(self):
        self.assertTrue(self.e.add_nest(30e3, 30e3))
        lvl = self.e.nests
        self.assertEqual((lvl.ratio, lvl.size_km, lvl.max_nests), (2, 30.0, 0))      # (none placed on its own)
        self.assertEqual([(n.track_id, n.hand) for n in lvl.items], [(7, True)])
        self.assertIsNone(self.e.refused)
        self.storm = N(id=8)
        self.assertTrue(self.e.add_nest(30e3, 30e3))
        self.assertEqual(len(self.made), 1)

    def test_beside_a_tornado_zoom(self):
        zoom = nest.Nests(self.e, 3, 10.0, 0)
        zoom.owner = N(id=1)
        self.e.nests = zoom
        self.assertTrue(self.e.add_nest(30e3, 30e3))
        self.assertIsInstance(self.e.nests, nest.Siblings)
        self.assertEqual((len(zoom.items), len(self.e._storm_nests().items)), (0, 1))

    def test_refusals_say_why(self):
        e = self.e
        self.assertTrue(e.add_nest(30e3, 30e3))
        for want, change in (("storm 7", lambda: None),
                             ("fit inside a patch", lambda: setattr(self, "storm", None) or setattr(e, "patches", [])),
                             ("GPU memory", lambda: setattr(e, "patches", [N(id=1, rect=E.Rect(0, 0, 60, 60))]) or
                              setattr(e.nests, "mem_note", "full")),
                             ("added by hand already", lambda: e.nests.items.extend([N(hand=True)] * 2))):
            change()
            before = (e.refused or {"n": 0})["n"]
            self.assertFalse(e.add_nest(30e3, 30e3))
            self.assertEqual(e.refused["n"], before + 1)
            self.assertIn(want, e.refused["text"])
            self.assertEqual(e.log[-1], e.refused["text"])

    def test_too_fine_a_grid(self):
        self.e.env.grid.dx = 150.0
        self.assertFalse(self.e.add_nest(3e3, 3e3))
        self.assertIn("100 m", self.e.refused["text"])
        self.assertIsNone(self.e.nests)


if __name__ == "__main__":
    unittest.main()
