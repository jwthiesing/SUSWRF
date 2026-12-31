"""The auto tornado zoom leaves a very weak spin for its storm's own rotation -- and only then: anything that could be or
become a tornado keeps it."""
import math
import unittest
import unittest.mock
from types import SimpleNamespace as N

from arhtmodelviewer import sim as S
from arhtmodelviewer import tornado as tz


class Zoom:
    def __init__(self):
        self.id, self.x, self.y = 1, 0.0, 0.0
        self.track, self.found, self.lost_since, self.twin, self.moved = [], None, None, None, []

    def patches(self):
        return []

    def recentre(self, x, y, reach=0.0):
        self.moved.append((x, y))
        self.x, self.y, self.found = x, y, None


class WeakSpin(unittest.TestCase):
    def setUp(self):
        self.z, self.notes = Zoom(), []
        s = self.s = S.Simulation.__new__(S.Simulation)
        s.engine = N(zooms=[self.z], tracks=N(live=[]), note=lambda k, x: self.notes.append(x),
                     tornado_clear=lambda i: self.fail("the zoom was taken off"))
        s.warnings = N(last_t=None, last_storms=[])
        s.settings = {"auto_zoom": {"on": True, "max": 1}}
        s.tornadoes = N(items=[])
        s._az_seen, s._az_hist, s._az_skip, s._az_next = None, {}, {}, -math.inf
        s._az_zooms = {1: {"storm": 7, "born": 0.0, "alive": 0.0}}
        for name in ("_az_twins", "_az_tornado_first"):
            p = unittest.mock.patch.object(S.Simulation, name, lambda *a: False)
            p.start()
            self.addCleanup(p.stop)
        self.better = 3.0
        p = unittest.mock.patch.object(tz, "compare_spin", lambda *a: (0.01 * self.better, 0.01))
        p.start()
        self.addCleanup(p.stop)

    def run_for(self, minutes, wind=16.0, dp=-0.3, zeta=0.04, at=9000.0, vrot=15.0, each=None):
        """Looks a minute apart, the zoom's own every 12 s; when (min) it first moved, or None."""
        f = lambda v, t: v(t / 60.0) if callable(v) else v
        for k in range(1, int(minutes * 5) + 1):
            t = 12.0 * k
            self.z.track.append([t, 0, 0, f(dp, t), f(zeta, t), f(wind, t)])
            self.z.found = (0.0, 0.0, f(zeta, t))
            if k % 5:
                continue
            if each:
                each(t)
            self.s.warnings.last_t = t
            self.s.warnings.last_storms = [dict(storm=7, x=at, y=0.0, vrot=vrot, tornado=False)]
            self.s._auto_zoom_step()
            if self.z.moved:
                return t / 60.0
        return None

    def test_leaves_a_very_weak_spin(self):
        self.assertEqual(self.run_for(14), 6.0)              # (first seen at 1 min, then 5 min of it)
        self.assertEqual(self.z.moved, [(9000.0, 0.0)])
        self.assertIn("very weak spin", self.notes[-1])

    def test_stays_when_any_of_it_is_not_weak(self):
        for name, kw in {"wind": dict(wind=21.0), "pressure": dict(dp=-1.2), "near its storm": dict(at=2500.0),
                         "storm not rotating": dict(vrot=5.0)}.items():
            with self.subTest(name):
                self.setUp()
                self.assertIsNone(self.run_for(14, **kw))
        self.better = 1.2
        self.assertIsNone(self.run_for(14))

    def test_one_stronger_look_starts_the_time_again(self):
        self.assertGreaterEqual(self.run_for(14, wind=lambda m: 21.0 if abs(m - 4.0) < 0.05 else 16.0), 9.0)

    def test_stays_on_a_spin_becoming_a_tornado(self):
        """Weak for minutes, then slowly tightening to EF0: never left on the way."""
        for start in (0.0, 2.0, 4.0):
            with self.subTest(start=start):
                self.setUp()
                up = lambda m: max(0.0, m - start)
                self.assertIsNone(self.run_for(14, wind=lambda m: 14.0 + 1.6 * up(m), dp=lambda m: -0.1 - 0.35 * up(m),
                                               zeta=lambda m: 0.03 + 0.008 * up(m)))

    def test_stays_by_a_tornado(self):
        self.assertIsNone(self.run_for(14, each=lambda t: self.s.tornadoes.items.__setitem__(
            slice(None), [N(found=True, x=2000.0, y=0.0)])))
        self.setUp()                                         # (one that ended: five minutes from then)
        self.assertGreaterEqual(self.run_for(14, each=lambda t: setattr(self.z, "_tor_t", min(t, 180.0))), 13.0 - 4.0)


if __name__ == "__main__":
    unittest.main()
