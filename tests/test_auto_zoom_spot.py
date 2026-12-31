"""Where the auto tornado zoom puts one more zoom: on the rotation it is for, never on one a zoom is on already."""
import unittest
from types import SimpleNamespace as N

from arhtmodelviewer import sim as S


class Spot(unittest.TestCase):
    def setUp(self):
        s = self.s = S.Simulation.__new__(S.Simulation)
        self.aim, self.put = {"x": 0.0, "y": 0.0, "kind": None}, []
        # as in the run it happened in (2,508 s): the lead zoom, and its companion on the second vortex
        zooms = [N(id=1, x=17600.0, y=27400.0, size_km=6.5, found=(0, 0, 0.15, 17600.0, 27400.0)),
                 N(id=2, x=28000.0, y=23300.0, size_km=6.5, found=(0, 0, 0.12, 28000.0, 23300.0))]

        def box(x, y, size, put, **k):
            self.put.append((x, y, k.get("snap_km")))
            return N(id=3)
        s.engine = N(zooms=zooms, tornado_aim=lambda x, y, km: self.aim, tornado_box=box, note=lambda *a: None)
        s.gov, s._az_zooms, s._az_declined = None, {}, []
        s._az_affordable = lambda d, z=None: d
        s._az_builds = lambda az, d=None: None

    def companion(self, x, y, kind="meso"):
        self.s._az_companion(1, {"storm": 1}, (x, y, kind, 20.0), {}, 2508.75, {"detail": "ultra"}, "second")
        return self.put

    def test_not_onto_the_companion_beside_it(self):
        self.aim = {"x": 28100.0, "y": 23400.0, "kind": "vortex"}
        self.assertEqual(self.companion(30500.0, 21500.0), [])
        self.assertEqual(self.s._az_zooms, {})

    def test_a_vortex_of_its_own(self):
        self.aim = {"x": 32000.0, "y": 21000.0, "kind": "vortex"}
        self.assertEqual(self.companion(31500.0, 21500.0), [(32000.0, 21000.0, 0.0)])

    def test_a_tornado_beside_a_stronger_one(self):
        self.aim = {"x": 28100.0, "y": 23400.0, "kind": "vortex"}
        self.assertEqual(self.companion(30500.0, 21500.0, "tornado"), [(30500.0, 21500.0, 0.0)])

    def test_the_same_tornado_seen_a_little_off(self):
        self.aim = {"x": 29900.0, "y": 23300.0, "kind": "vortex"}
        self.assertEqual(self.companion(30500.0, 23300.0, "tornado"), [])

    def test_one_companion_a_storm_but_for_a_tornado(self):
        self.s._az_zooms = {1: {"storm": 1}, 2: {"storm": 1, "companion": 1}}
        self.aim = {"x": 32000.0, "y": 21000.0, "kind": "vortex"}
        self.assertEqual(self.companion(31500.0, 21500.0), [])
        self.assertEqual(self.companion(32000.0, 21000.0, "tornado"), [(32000.0, 21000.0, 0.0)])

    def test_one_removed_by_hand_stays_off(self):
        self.aim = {"x": 32000.0, "y": 21000.0, "kind": "vortex"}
        self.s._az_declined = [(31000.0, 21000.0, 3000.0, 1)]
        self.assertEqual(self.companion(31500.0, 21500.0), [])
        self.s._az_declined = [(31000.0, 21000.0, 2000.0, 1)]    # (long ago)
        self.assertEqual(len(self.companion(31500.0, 21500.0)), 1)

    def test_the_first_zoom_goes_on_as_before(self):
        self.s.engine.zooms = []
        self.assertEqual(self.s._az_spot(1.0, 2.0, False), (1.0, 2.0, None))


if __name__ == "__main__":
    unittest.main()
