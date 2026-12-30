"""A nest and its parent exchange all a microphysics scheme keeps about its particles, not the masses alone."""
import unittest
from unittest import mock

try:
    import arhtmodelviewer  # noqa: F401 - first: it chooses the backend cupy is
    from arhtmodelviewer import nest
    from gpuwm.core import moist
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


@unittest.skipIf(nest is None, "needs ArWen")
class Species(unittest.TestCase):
    def test_the_scheme_says_what_it_has(self):
        nssl = ("qi", "qs", "qg", "qh", "qndrop", "qnr", "qni", "qns", "qng", "qnh", "qnn", "qvolg", "qvolh")
        with mock.patch.object(moist, "_extra_water_species", lambda st: nssl):
            for names in (nest.FEEDBACK, nest.HYDRO):
                got = nest._species(object(), names)
                self.assertEqual(got[:len(names)], names)
                self.assertLessEqual(set(nssl), set(got))
                self.assertEqual(len(got), len(set(got)))

    def test_aerosols_go_along(self):
        """Without its parent's a nest loses its own through its edges."""
        with mock.patch.object(moist, "_extra_water_species", lambda st: ("qi", "qs", "qg", "nr", "ni", "nc", "nwfa", "nifa")):
            for names in (nest.FEEDBACK, nest.HYDRO):
                self.assertEqual(nest._species(object(), names), names + ("nwfa", "nifa"))


if __name__ == "__main__":
    unittest.main()
