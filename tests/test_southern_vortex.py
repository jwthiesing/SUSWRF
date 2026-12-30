"""The seed hurricane south of the equator is the northern one, mirrored (hurricane.vortex_tables)."""
import unittest
from types import SimpleNamespace as N

import numpy as np

from arhtmodelviewer import hurricane


class SouthernVortex(unittest.TestCase):
    def test_same_storm_in_both_hemispheres(self):
        zh = np.linspace(50.0, 19000.0, 40)
        env = lambda f: N(f=f, z_h=zh, base=N(thb=300.0 + 0.004 * zh), qv_f=lambda z: 0.016 * np.exp(-z / 2500.0))
        north = hurricane.vortex_tables(env(5e-5), 40.0, 40e3, 300e3)
        south = hurricane.vortex_tables(env(-5e-5), 40.0, 40e3, 300e3)
        for a, b in zip(north, south):
            np.testing.assert_array_equal(a, b)
        r, V, th = south
        self.assertAlmostEqual(float(V[0].max()), 40.0, delta=1.0)
        self.assertLess(float(np.abs(V[:, -1]).max()), 0.1)                   # gone far out (it was 16 m/s there)
        self.assertGreater(float(th.max()), 2.0)                              # a warm core


if __name__ == "__main__":
    unittest.main()
