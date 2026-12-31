"""The Physics tab's Rain evaporation (microtweaks.py): the scale each run asks for, and the kernels let go of when it changes.

python -m unittest tests.test_rain_evap      (needs no graphics card; whole storms were compared by hand: a run after one with another scale gives the bits of a fresh process)"""
import functools
import os
import sys
import types
import unittest
from unittest import mock

import arhtmodelviewer  # noqa: F401  (before cupy)
from arhtmodelviewer import microtweaks as mt
from arhtmodelviewer.sim import DEFAULT_SETTINGS

LINE = "prv_rev = fmin((double)rate_max, prv_rev*(double)orho);"


class RainEvaporation(unittest.TestCase):
    def setUp(self):
        self.was = dict(mt._DONE)
        env = {k: v for k, v in os.environ.items() if k != "ARHT_RAIN_EVAP"}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(lambda: mt.set_scale(self.was["scale"]))

    def test_what_a_run_asks_for(self):
        for asked, want in ((None, 0.6), (1.0, 1.0), ("0.8", 0.8), (0, 0.0), (9, mt.MOST), (-1, 0.0), ("x", 0.6), (float("nan"), 0.6)):
            self.assertEqual(mt.scale(asked), want, asked)
        self.assertEqual(DEFAULT_SETTINGS["physics"]["rain_evap"], 0.6)
        os.environ["ARHT_RAIN_EVAP"] = "0.9"
        self.assertEqual(mt.scale(0.7), 0.9)

    def test_the_source_and_the_note(self):
        mt.set_scale(1.0)
        self.assertEqual(mt._edit("thompson_aerosol_sat", LINE), LINE)
        self.assertEqual(mt.describe(28), "")
        mt.set_scale(0.75)
        self.assertIn("* (double)0.750000;", mt._edit("thompson_aerosol_sat", LINE))
        self.assertIn("x0.75", mt.describe(8))
        self.assertEqual(mt.describe(10), "")             # (Morrison: nothing is scaled)

    def test_a_change_lets_go_of_the_kernels(self):
        made = []
        fake = types.ModuleType("gpuwm.core.thompson_test")
        exec("def _hail_module(n):\n    made.append(n)\n    return n\ndef tables(n):\n    made.append(n)\n    return n", dict(made=made, __name__=fake.__name__), vars(fake))
        fake._hail_module, fake.tables = functools.lru_cache(None)(fake._hail_module), functools.lru_cache(None)(fake.tables)
        fake._MODULES = {"a": 1}
        with mock.patch.dict(sys.modules, {fake.__name__: fake}):
            mt.set_scale(0.6)
            for scale, want in ((0.6, ["m", "t"]), (0.9, ["m", "t", "m"]), (0.9, ["m", "t", "m"])):
                mt.set_scale(scale)
                fake._hail_module("m"), fake.tables("t")
                self.assertEqual(made, want)              # (the lookup tables stay)
            self.assertEqual(fake._MODULES, {})

    def test_the_hail_schemes_own_loader_is_known(self):
        from gpuwm.core import thompson_aerosol_launch as tl
        with mock.patch.object(tl._hail_module, "cache_clear") as clear:
            mt._forget()
        clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
