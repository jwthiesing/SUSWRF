"""A tornado zoom put on a storm that has nests takes them over instead of running a second pair on the same storm."""
import unittest
import unittest.mock
from types import SimpleNamespace as N

from arhtmodelviewer import engine as E

try:
    from arhtmodelviewer import nest
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


class Patch:
    ids = 1

    def __init__(self, rect, dx):
        self.rect, self.dx, self.freed = rect, dx, False
        Patch.ids += 1
        self.id = Patch.ids

    def to_json(self):
        r, d = self.rect, self.dx
        return dict(x0=r.i0 * d, y0=r.j0 * d, x1=r.i1 * d, y1=r.j1 * d)

    def free(self):
        self.freed = True


@unittest.skipIf(nest is None, "needs ArWen")
class ZoomTakesNest(unittest.TestCase):
    """Two levels as in a run at 1 km: 250 m nests 32 km a side, 125 m ones 12 km a side inside them."""

    def setUp(self):
        self.log = []
        self.storms = {}
        self.eng = N(t=1000.0, env=N(offset=(0.0, 0.0), storm_motion=(0.0, 0.0)),
                     patches=[N(id=1, rect=E.Rect(0, 0, 200, 200))],
                     note=lambda kind, text: self.log.append(text),
                     tracks=N(nearest=self.nearest, resolve=lambda i: self.storms.get(i), live=[]))
        self.outer = self.level(None, 4, 32.0, 1000.0)
        self.inner = self.outer.inner = self.level(self.outer, 2, 12.0, 250.0)
        p = unittest.mock.patch.object(nest.Nests, "place", self.place)
        p.start()
        self.addCleanup(p.stop)
        p = unittest.mock.patch.object(nest, "release_freed", lambda: None)
        p.start()
        self.addCleanup(p.stop)

    def nearest(self, x, y, t, within):
        return next((s for s in self.storms.values() if abs(s.x - x) < within and abs(s.y - y) < within), None)

    def level(self, parent, ratio, km, dx):
        lv = nest.Nests.__new__(nest.Nests)
        lv.engine, lv.parent, lv.ratio, lv.size_km, lv.max_nests = self.eng, parent, ratio, km, 1
        lv.base = N(grid=N(dx=dx))
        lv.pin_next, lv.shares, lv._split = {}, {}, None
        lv.level, lv.items, lv.inner, lv.pins, lv.owner = 1 if parent is None else parent.level + 1, [], None, {}, None
        lv.replace_pin, lv._next_place, lv.before_step = nest.REPLACE_PIN, 0.0, None
        return lv

    @staticmethod
    def place(lv, pr, track, old=None, why="", pin=None):
        fit = lv._fit(pr)
        if fit is None:
            return None
        pr, r = fit[0], lv.ratio
        p = Patch(E.Rect(pr.i0 * r, pr.j0 * r, pr.nx * r, pr.ny * r), lv.base.grid.dx / r)
        if old is not None:
            p.id, old.patch = old.patch.id, p
            return old
        n = nest.Nest(p, r, track)
        n.pin = pin
        lv.items.append(n)
        return n

    def storm(self, sid, x, y):
        """A storm with its nest and inner nest."""
        self.storms[sid] = N(id=sid, x=x, y=y)
        a = self.outer.place(self.outer._parent_rect_at(x, y), sid)
        b = self.inner.place(self.inner._parent_rect_at(x, y), a.id)
        return a, b

    def zoom(self, x, y):
        for lv in (self.outer, self.inner):
            lv.pins["tornado"] = (x, y)
        self.outer.manage_pins()

    def unzoom(self):
        for lv in (self.outer, self.inner):
            lv.pins.pop("tornado")
        self.outer.manage_pins()

    def ids(self):
        return [n.id for n in self.outer.all_items()]

    def test_taken_over_and_handed_back(self):
        a, b = self.storm(7, 60e3, 60e3)
        self.zoom(63e3, 58e3)
        self.assertEqual(self.ids(), [a.id, b.id])                    # one pair, the storm's own
        self.assertEqual((a.pin, b.pin), ("tornado", "tornado"))
        self.assertEqual((self.outer._auto(), self.outer._auto_count()), ([], 1))
        self.zoom(70e3, 60e3)                                         # it follows the zoom
        d = a.patch.to_json()
        self.assertAlmostEqual(0.5 * (d["x0"] + d["x1"]), 70e3, delta=1000.0)
        self.storms[7].x = 70e3
        self.unzoom()
        self.assertEqual(self.ids(), [a.id, b.id])
        self.assertEqual((a.pin, a.track_id, b.pin, b.track_id), (None, 7, None, a.id))

    def test_a_nest_elsewhere_stays(self):
        a, b = self.storm(7, 60e3, 60e3)
        self.zoom(60e3, 85e3)                                         # under half of it covered
        self.assertEqual(len(self.ids()), 4)
        self.assertEqual((a.pin, b.pin), (None, None))
        self.unzoom()
        self.assertEqual(self.ids(), [a.id, b.id])

    def test_a_storm_nest_the_zoom_moved_onto(self):
        self.zoom(60e3, 90e3)
        mine = self.ids()
        a, b = self.storm(7, 60e3, 60e3)
        self.outer.manage_pins()
        self.assertEqual(len(self.ids()), 4)
        for y in range(88, 60, -2):                                   # step by step: its own nests stay, the storm's go
            self.zoom(60e3, y * 1e3)
        self.assertEqual(self.ids(), mine)
        self.assertTrue(a.patch.freed and b.patch.freed)
        self.assertTrue(self.outer.items[0].adopted)

    def test_a_jump_to_another_storms_nest(self):
        self.outer.max_nests = self.inner.max_nests = 2
        a, b = self.storm(7, 50e3, 50e3)
        c, d = self.storm(8, 130e3, 130e3)
        self.zoom(50e3, 50e3)
        self.zoom(130e3, 130e3)
        self.assertEqual({a.id, b.id, c.id, d.id}, set(self.ids()))   # each storm keeps its own
        self.assertEqual((a.pin, c.pin, d.pin), (None, "tornado", "tornado"))
        self.assertEqual((a.track_id, b.pin), (7, None))

    def two(self, ax, ay, bx, by):
        """Two zooms of 6 km at 62.5 m, each with its own finest level."""
        if not hasattr(self, "fine"):
            self.fine = {k: self.level(self.inner, 2, 6.0, 125.0) for k in ("tornado", "tornado#2")}
            self.inner.inner = nest.Siblings(list(self.fine.values()))
        for k, x, y in (("tornado", ax, ay), ("tornado#2", bx, by)):
            for lv, nxt in ((self.outer, self.inner), (self.inner, self.fine[k]), (self.fine[k], None)):
                lv.pins[k], lv.pin_next[k] = (x, y), nxt
        self.outer.manage_pins()
        self.outer.manage_pins()                  # (as the zooms' next look does: a nest is shared once its inner one fits)
        return len(self.outer.items), len(self.inner.items), [len(v.items) for v in self.fine.values()]

    def test_two_zooms_share_the_outer_nest(self):
        self.assertEqual(self.two(60e3, 60e3, 62e3, 64e3), (1, 2, [1, 1]))      # (too far apart for one 125 m nest)
        first, fine2 = self.outer.items[0].id, self.fine["tornado#2"].items[0].id
        self.assertEqual(self.outer.shares, {"tornado#2": first})
        self.assertEqual(self.two(60e3, 60e3, 60.5e3, 60.5e3), (1, 1, [1, 1]))  # nearly on each other: that too
        self.assertEqual(self.two(60e3, 60e3, 75e3, 75e3), (2, 2, [1, 1]))      # apart: each its own again
        self.assertEqual(self.outer.shares, {})
        self.assertEqual(self.fine["tornado#2"].items[0].id, fine2)             # (its finest nest carried on throughout)
        self.assertEqual(self.two(60e3, 60e3, 62e3, 64e3), (1, 2, [1, 1]))

    def test_the_first_of_two_zooms_removed(self):
        self.two(60e3, 60e3, 62e3, 64e3)
        first, fine2 = self.outer.items[0], self.fine["tornado#2"].items[0].id
        for lv in (self.outer, self.inner, self.fine["tornado"]):
            lv.pins.pop("tornado")
        self.outer.manage_pins()
        self.assertEqual([(n.id, n.pin) for n in self.outer.items], [(first.id, "tornado#2")])
        self.assertEqual([n.id for n in self.fine["tornado#2"].items], [fine2])
        self.assertEqual(len(self.fine["tornado"].items), 0)

    def test_two_zooms_on_a_storm_with_nests(self):
        a, b = self.storm(7, 60e3, 60e3)
        self.assertEqual(self.two(60e3, 60e3, 62e3, 64e3), (1, 2, [1, 1]))
        self.assertEqual((a.pin, b.pin), ("tornado", "tornado"))

    def test_added_by_hand_is_not_dropped_later(self):
        self.zoom(60e3, 60e3)
        a, b = self.storm(7, 62e3, 60e3)
        a.hand = b.hand = True
        self.outer.manage_pins()
        self.assertIn(a, self.outer.items)

    def test_a_cyclones_box_takes_none(self):
        a, b = self.storm(7, 60e3, 60e3)
        self.outer.pins["cyclone1"] = (60e3, 60e3)
        self.outer.manage_pins()
        self.assertIsNone(a.pin)
        self.assertEqual(len(self.outer.items), 2)


if __name__ == "__main__":
    unittest.main()
