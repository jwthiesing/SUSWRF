"""The sounding's lowest layer lies on real ground (Environment.follow), against a real sounding and the real data."""
import unittest
from types import SimpleNamespace as N

import numpy as np

import arhtmodelviewer  # noqa: F401 - chooses the backend
from arhtmodelviewer.environment import GRID_PRESETS, Environment
from arhtmodelviewer.sim import DEFAULT_SETTINGS, load_sounding
from arhtmodelviewer.sounding import KAPPA, P0, qv_sat
from arhtmodelviewer.terrain import Terrain

HEIGHTS = np.array([[0.0, 60.0, 300.0, 750.0, 1500.0, 2600.0]])


def plateau(env, follow=True):
    """Every column on a wide plateau of its own height (the X given)."""
    env.terrain = N(height=lambda X, Y: np.asarray(X, float), broad=lambda X, Y: np.asarray(X, float) * follow,
                    follow=follow)
    return env


class TerrainFollow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sounding = load_sounding(DEFAULT_SETTINGS["sounding"])

    def env(self, follow=True):
        return plateau(Environment(self.sounding, GRID_PRESETS["1km"]), follow)

    def column(self, env, X=HEIGHTS):
        base, thp, qv, mup, php = env.terrain_columns(X, X, 0.0)
        T = (base.thb + thp) * (base.pb / P0) ** KAPPA
        wind = np.hypot(env.terrain_wind(X, X, 0.0, "u"), env.terrain_wind(X, X, 0.0, "v"))
        return base, thp, qv, mup, php, T, wind

    def test_high_ground_has_the_soundings_surface_air(self):
        base, _, qv, _, _, T, wind = self.column(self.env())
        off = np.abs(T[0, 0] - T[0, 0, 0])
        self.assertLess(off[HEIGHTS[0] <= 1500.0].max(), 1.5)            # was up to 6 K colder
        # (higher up it is held to the dry adiabat under the sounding's own air: was 12 K colder)
        self.assertLess(off.max(), 2.5)
        self.assertLess(np.abs(wind[0] - wind[0, 0, 0]).max(), 0.5)      # was up to 15 m/s more
        old = self.column(self.env(False))
        self.assertGreater(old[5][0, 0, 0] - old[5][0, 0, 3], 2.0)
        self.assertGreater(old[6][0, 0, 3] - old[6][0, 0, 0], 8.0)
        np.testing.assert_allclose(qv[0], old[2][0], rtol=0.01)          # the moist layer keeps its height

    def test_the_sounding_is_as_it_was_on_its_own_ground_and_high_up(self):
        a, b = self.column(self.env()), self.column(self.env(False))
        for i in range(1, 7):
            np.testing.assert_array_equal(a[i][..., 0], b[i][..., 0])
        np.testing.assert_array_equal(a[0].thb[..., 0], b[0].thb[..., 0])
        z = 0.5 * (b[0].phb[1:] + b[0].phb[:-1]) / 9.81
        for k in range(1, HEIGHTS.shape[1]):
            H = HEIGHTS[0, k]
            up = z[:, 0, k] > H + max(1500.0, 2.5 * H) + 100.0
            self.assertLess(np.abs(a[5] - b[5])[up, 0, k].max(), 0.1)
            self.assertLess(np.abs(a[6] - b[6])[up, 0, k].max(), 0.5)

    def test_the_air_on_high_ground_is_stable_and_not_cloudy(self):
        base, thp, qv, _, _, T, _ = self.column(self.env())
        th = base.thb + thp
        flat = np.diff(th[:, 0, 0]).min()
        self.assertGreater(np.diff(th, axis=0).min(), min(flat, 0.0) - 0.05)
        rh = qv / qv_sat(base.pb, T)
        self.assertLess(rh.max(), max(rh[:, 0, 0].max(), 0.95) + 0.02)

    def test_the_environment_is_no_anomaly(self):
        """No theta' of its own (it would read as cold pools or warm air), and next to none in the dry mass."""
        a, b = self.column(self.env()), self.column(self.env(False))
        self.assertEqual(float(np.abs(a[1]).max()), 0.0)
        self.assertLess(float(np.abs(a[3] - b[3]).max()), 20.0)          # Pa
        self.assertTrue(np.all(np.diff(a[0].phb, axis=0) > 0.0))

    def test_only_broad_real_ground_is_followed(self):
        t = Terrain({"kind": "real"}, lambda X, Y: (Y, X), 357.0, 20000.0)
        # Norman, Amarillo, Lubbock; Pikes Peak and Colorado Springs
        lat = np.array([[35.24, 35.22, 33.66, 38.84, 38.81]])
        lon = np.array([[-97.47, -101.71, -101.82, -105.04, -104.71]])
        h, b = t.height(lon, lat), t.broad(lon, lat)
        self.assertTrue(np.all(b <= h))
        self.assertLess(np.abs(h - b)[0, :3].max(), 60.0)
        self.assertGreater((h - b)[0, 3], 800.0)
        hill = Terrain({"kind": "hill"}, None, 357.0, 20000.0)
        self.assertEqual(float(np.abs(hill.broad(lon, lat)).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
