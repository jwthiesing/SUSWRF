"""The aerosols a run starts from (WRF's monthly climatology) and what its edges let in (aerosols.py)."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    import arhtmodelviewer  # noqa: F401 - first: it chooses the backend cupy is
    import cupy as cp
    from arhtmodelviewer import aerosols, forcing
    HERE = aerosols.climatology_path() is not None
except Exception:           # noqa: BLE001 - no CuPy
    aerosols, HERE = None, False

P = np.array([98000, 70000, 30000, 2000.0], np.float32)


def state(nz=4, ny=9, nx=12):
    zero = lambda *s: cp.zeros(s, cp.float32)  # noqa: E731
    return SimpleNamespace(nwfa=zero(nz, ny, nx), nifa=zero(nz, ny, nx), nwfa2d=zero(ny, nx), nifa2d=zero(ny, nx),
                           pb=cp.asarray(P), phb=cp.asarray(np.arange(nz + 1, dtype=np.float32) * 981.0))


@unittest.skipIf(aerosols is None, "needs ArWen")
class Edges(unittest.TestCase):
    def test_edges_keep_what_they_started_with(self):
        st = state()
        st.nwfa[...] = cp.arange(st.nwfa.size, dtype=cp.float32).reshape(st.nwfa.shape)
        was = cp.asnumpy(st.nwfa).copy()
        aerosols.keep_edges(st)
        st.nwfa[...] = 0
        aerosols.hold_edges(st)
        now = cp.asnumpy(st.nwfa)
        r = aerosols.RING
        self.assertTrue((now[:, r:-r, r:-r] == 0).all())
        now[:, r:-r, r:-r] = was[:, r:-r, r:-r]
        np.testing.assert_array_equal(now, was)

    def test_a_scheme_without_aerosols(self):
        st = SimpleNamespace()
        aerosols.keep_edges(st)
        aerosols.hold_edges(st)
        self.assertFalse(aerosols.start(st, None, None, "2011-04-27", 2000.0))

    def test_no_file_leaves_them_to_wrf(self):
        st = state()
        with mock.patch.object(aerosols, "climatology_path", return_value=None):
            self.assertFalse(aerosols.start(st, None, None, "2011-04-27", 2000.0))
        self.assertEqual(float(st.nwfa.max()), 0.0)

    def test_the_edge_rim_leaves_nuclei_alone(self):
        from gpuwm.core import moist
        with mock.patch.object(moist, "_extra_water_species", lambda st: ("qg", "qnn", "nwfa", "nifa")):
            st = SimpleNamespace(**dict.fromkeys(("qc", "qr", "qg", "qnn", "nwfa", "nifa"), 1))
            self.assertEqual(forcing.hydrometeor_fields(st), ("qc", "qr", "qg"))

    def test_spread_is_bilinear(self):
        jj, ii = np.array([0, 5, 10]), np.array([0, 4, 9])
        f = lambda j, i: 2.0 * j + 3.0 * i + 1.0  # noqa: E731
        got = cp.asnumpy(aerosols._spread(f(jj[:, None], ii[None, :])[None], jj, ii, 11, 10))
        np.testing.assert_allclose(got[0], f(np.arange(11)[:, None], np.arange(10)[None, :]), rtol=1e-6)


@unittest.skipUnless(HERE, "needs WRF's aerosol file")
class Climatology(unittest.TestCase):
    def test_place_and_month(self):
        def near_ground(date, lat, lon):
            return float(aerosols.columns(aerosols.climatology_path(), date, np.array([[lat]]), np.array([[lon]]), P[:, None, None])[0][0, 0, 0])
        south, north = near_ground("2011-04-27", 33.2, -87.5), near_ground("2020-01-15", 47.0, -100.0)
        self.assertAlmostEqual(south / 1e6, 5084, delta=60)
        self.assertAlmostEqual(north / 1e6, 527, delta=20)

    def test_start_fills_a_state(self):
        st = state()
        lat, lon = np.meshgrid(np.linspace(33, 34, 9), np.linspace(-88, -87, 12), indexing="ij")
        self.assertTrue(aerosols.start(st, lat, lon, "2011-04-27", 10e3))
        self.assertGreater(float(st.nwfa.min()), 1e7)
        self.assertGreater(float(st.nwfa2d.min()), 0.0)
        self.assertGreater(float(st.nwfa[0].mean()), float(st.nwfa[2].mean()))


if __name__ == "__main__":
    unittest.main()
