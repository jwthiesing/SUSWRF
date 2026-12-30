"""Tornado warnings of storms close together (warnings_auto.WarningCenter.step)."""
import unittest
from types import SimpleNamespace as N

import arhtmodelviewer.warnings_auto as W


def storm(i, x, y):
    return dict(storm=i, x=x, y=y, vx=15.0, vy=0.0, w=35.0, age=3000.0, wind=20.0, dbz=50.0, hail=0.0, vrot=16.0,
                tornado=False, twind=0.0, cx=x, cy=y, tx=x, ty=y, rx=x, ry=y)


class TornadoWarnings(unittest.TestCase):
    def run_storms(self, sep, minutes=20):
        """Two rotating storms ``sep`` m apart moving east at 15 m/s; the warnings active after each minute."""
        sim = N(settings={"seed": 1}, env=N(towns=None), engine=N(note=lambda k, m: None, t=0.0),
                storm_scale=lambda x, y: 1.0, south=False)
        self.center = c = W.WarningCenter(sim)
        c.rm, c._rng = (15.0, 0.0), N(random=lambda: 1.0)         # (never extended: only new ones are counted)
        active = []
        for k in range(minutes):
            t = 60.0 * k
            c._assess = lambda f, t: [storm(1, 15.0 * t, 0.0), storm(2, 15.0 * t, float(sep))]
            c.step({}, t)
            active.append({w["id"] for w in c.items if w["active"]})
        return active

    def test_neighbours_do_not_cancel_each_other(self):
        for sep in (0, 4000, 7000, 8000, 9500):
            active = self.run_storms(sep)
            self.assertTrue(all(active), sep)                      # one is always out
            self.assertTrue(all(active[0] <= a for a in active[:12]), sep)         # the first until they left its polygon
            self.assertLessEqual(len(self.center.items), 4, sep)   # (two polygons a storm in 20 min; it was 40)

    def test_storms_far_apart_have_their_own(self):
        self.assertEqual({len(a) for a in self.run_storms(11000)}, {2})

    def test_a_storm_that_leaves_its_polygon_gets_a_new_one(self):
        self.run_storms(8000, 1)
        c = self.center
        c._assess = lambda f, t: [storm(1, 0.0, -8000.0)]           # turned right: out of it, within TOR_SAME
        c.step({}, 60.0)
        self.assertEqual([(w["id"], w["storm"]) for w in c.items if w["active"]], [(c.items[-1]["id"], 1)])
        self.assertEqual(len(c.items), 2)


if __name__ == "__main__":
    unittest.main()
