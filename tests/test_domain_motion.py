"""A fixed-size domain rides the motion asked for: at that speed, with storm-sized patches too (Engine._window_ride)."""
import unittest
from types import SimpleNamespace as N

from arhtmodelviewer import engine as E


class DomainMotion(unittest.TestCase):
    def engine(self, window, motion=(10.0, -5.0)):
        e = E.Engine.__new__(E.Engine)
        e.env = N(grid=N(nz=50, dx=1000.0), offset=(0.0, 0.0), motion=(0.0, 0.0))
        e.opt = E.EngineOptions(fixed_km=112.0, storm_patches=window)
        e.t, e.starts, e.note = 0.0, [], lambda *a: None
        e.nests = None
        e._size_from_grid()
        self.assertEqual(e.window_mode, window)
        e.domain_motion = motion
        box = E.Rect(48, 48, 16, 16)
        e.patches = [N(id=1, rect=E.Rect(0, 0, 112, 112), moved_at=0.0, storm_velocity=(0.0, 0.0))]
        e.window = E.Rect(0, 0, 112, 112) if window else None
        self.storm = None
        vx, vy = motion or (0.0, 0.0)                                 # (a storm that moves as the domain is asked to)
        e._activity_box = lambda p: self.storm or E.Rect(box.i0 + int(vx * e.t / 1000), box.j0 + int(vy * e.t / 1000), 16, 16)
        e._updraft_core = lambda p, *a: (30.0, e._activity_box(p))
        e._hold_rect = lambda: None
        e._shaped = lambda r: r

        def commit(rect, members, reason):
            if window:
                rect = e.window                                      # (its patch grows back over the window)
            e.patches = [N(id=e.patches[0].id + 1, rect=rect, moved_at=e.t, storm_velocity=(0.0, 0.0))]
            return e.patches[0]
        e._commit = commit
        return e

    def run_for(self, e, minutes):
        for _ in range(minutes):
            e.t += 60.0
            if e.window_mode:
                e._window_follow()
            else:
                e._follow_fixed(e.patches[0], e._activity_box(e.patches[0]))
        return e.window if e.window_mode else e.patches[0].rect

    def test_it_travels_at_the_motion_asked_for(self):
        for window in (True, False):
            r = self.run_for(self.engine(window), 160)              # 96 km east, 48 km south
            with self.subTest(window=window):
                self.assertLessEqual(abs(r.i0 - 96), 8)
                self.assertLessEqual(abs(r.j0 + 48), 8)

    def test_it_sets_off_early(self):
        self.assertGreater(self.run_for(self.engine(True), 20).i0, 0)

    def test_no_motion_asked_for(self):
        for motion in (None, (0.0, 0.0)):
            self.assertEqual(self.run_for(self.engine(True, motion), 60), E.Rect(0, 0, 112, 112))

    def test_it_does_not_leave_its_strongest_storm(self):
        e = self.engine(True)
        self.storm = E.Rect(48, 48, 16, 16)                          # one that stands still
        r = self.run_for(e, 240)
        self.assertTrue(r.contains(self.storm.expanded(e.trigger)))

    def nest(self, i, j):
        return N(id=2, pin=None, hand=False, rank=1.0, parent_rect=lambda: E.Rect(i, j, 28, 28))

    def test_it_goes_to_its_nests_when_its_storms_are_spread_wide(self):
        """112 km, storms all over it, a 28 km nest 4 km from its top edge: it stood still."""
        for motion in (None, (10.0, -5.0)):
            e = self.engine(True, motion)
            e._activity_box = lambda p: E.Rect(2, 2, 108, 108)
            e._updraft_core = lambda p, *a: (50.0, E.Rect(50, 50, 12, 12))          # (the strongest one is mid-domain)
            e.nests = N(items=[self.nest(52, 80)])
            r = self.run_for(e, 5)
            with self.subTest(motion=motion):
                self.assertGreaterEqual(r.j1 - 108, 9)
                self.assertTrue(r.contains(e.nests.items[0].parent_rect().expanded(e.trigger // 2)))
                self.assertEqual(self.run_for(e, 5), r)                                 # and settles there

    def test_riding_does_not_leave_a_nest_behind(self):
        for window in (True, False):
            e = self.engine(window)
            e._updraft_core = lambda p, *a: None
            e._storms_core = lambda *a: None
            self.storm = None if window else E.Rect(48, 48, 16, 16)
            e.nests = N(items=[self.nest(40, 40)])
            r = self.run_for(e, 240)
            with self.subTest(window=window):
                self.assertTrue(r.contains(E.Rect(40, 40, 28, 28)))


if __name__ == "__main__":
    unittest.main()
