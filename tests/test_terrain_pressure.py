"""The surface pressure perturbation over hills (products.pressure_perturbation), against a real terrain base state."""
import unittest
from types import SimpleNamespace as N

import numpy as np

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
from arhtmodelviewer import products
from arhtmodelviewer.environment import GRID_PRESETS, Environment
from arhtmodelviewer.sim import DEFAULT_SETTINGS, load_sounding


class TerrainPressure(unittest.TestCase):
    def test_a_hill_in_undisturbed_air_is_flat(self):
        env = Environment(load_sounding(DEFAULT_SETTINGS["sounding"]), GRID_PRESETS["1km"])
        env.terrain = N(height=lambda X, Y: 300.0 * np.exp(-(X ** 2 + Y ** 2) / 5000.0 ** 2))
        x = (np.arange(64) - 32) * 1000.0
        pb = np.asarray(env.patch_base(*np.meshgrid(x, x)).pb, dtype=np.float64)
        self.assertGreater(pb[0].max() - pb[0].min(), 2500.0)              # (what the hill itself does to it)
        low = np.zeros_like(pb)
        low[0, 32, 32] = -1200.0                                           # a 12 hPa tornado on its top
        st = N(p=cp.asarray(pb + low, dtype=cp.float32), pb=cp.asarray(pb, dtype=cp.float32))
        pp = cp.asnumpy(products.pressure_perturbation(N(env=env, state=st)))
        self.assertAlmostEqual(float(pp[32, 32]), -12.0, places=1)
        pp[32, 32] = 0.0
        self.assertLess(float(np.abs(pp).max()), 0.05)


if __name__ == "__main__":
    unittest.main()
