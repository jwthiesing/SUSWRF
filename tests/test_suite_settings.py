"""What a physics suite is given beyond its own list: settings and land values ArWen asks for (arhtmodelviewer/environment.py)."""
import datetime
import unittest

from arhtmodelviewer import sim
from arhtmodelviewer.environment import GRID_PRESETS, Environment, PhysicsOptions
from arhtmodelviewer.sim import DEFAULT_SETTINGS, load_sounding


def env(suite, grid="1km", **kw):
    e = Environment(load_sounding(sim.DEFAULT_SETTINGS["sounding"]), GRID_PRESETS[grid], PhysicsOptions(suite=suite, mp_physics=8))
    for k, v in kw.items():
        setattr(e, k, v)
    return e


class SuiteSettings(unittest.TestCase):
    def test_no_cumulus_settings_without_a_cumulus_scheme(self):
        """Grell-Devenyi's were left in on fine grids, and ArWen refused the run"""
        cfg = env(next(s for s in SUITES if "devenyi" in s)).run_config(32, 32)
        self.assertEqual(cfg.cu_physics, 0)

    def test_slab_soil_has_its_thermal_inertia(self):
        e = env(next(s for s in SUITES if "-slab-" in s))
        day = lambda month: datetime.datetime(2026, month, 1)
        got = {}
        for month in (1, 7):
            e.start_time = day(month)
            got[month] = e._thermal_inertia(40.0), e._thermal_inertia(-40.0)
        self.assertEqual(got[1], got[7][::-1])               # (the seasons change places in the south)
        for v in got[1]:
            self.assertTrue(0.005 < v < 0.2, v)


from gpuwm.physics_compat import SINGLE_DOMAIN_PHYSICS_PROFILES as SUITES  # noqa: E402

if __name__ == "__main__":
    unittest.main()
