"""A nest on its own levels (a tornado zoom's finest) gets its parent's pressure, in the air it is filled with and along
its edges, not one up to 10 hPa off from layer to layer (nest._fit_phi)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import arhtmodelviewer  # noqa: F401 - first: it chooses the backend cupy is
    import cupy as cp
    from arhtmodelviewer import nest, sim
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


@unittest.skipIf(nest is None, "needs ArWen")
class NestPressure(unittest.TestCase):
    def zoom(self, **more):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        r = sim.Simulation(dict(dict(
            radars=[], grid="1km", seed=7, sounding=dict(analytic=dict(cape=2500)), storms=[dict(x=0, y=0, t0_min=0)],
            domain=dict(mode="fixed", size_km=36, size_km_y=36, storm_patches=False), physics=dict(suite="", mp_physics=28),
            auto_storms=dict(on=False), auto_zoom=dict(on=False), refine=dict(ratio=1)), **more))
        r.run_dir = Path(tmp.name)
        r.build()
        self.addCleanup(lambda: setattr(r, "engine", None))
        for _ in range(4):
            r.engine.step()
        z = r.engine.tornado_box(1000.0, 0.0, 5, "high", snap_km=0)
        z.follow = lambda: None
        lvl = z.chain[-1]
        self.assertIsNotNone(lvl.vmaps)
        return r.engine, lvl, lvl.items[0]

    def wrong(self, lvl, n):
        """How far the nest's pressure over its dry air's weight is off the parent's, on its levels, Pa."""
        par, r = lvl._parent_of(n.parent_rect()), n.patch.rect
        want = lvl._over_from_parent(n.patch, par, n.parent_rect())
        return np.abs(cp.asnumpy(nest._over_dry(n.patch.state, 0, r.ny, 0, r.nx)) - cp.asnumpy(want)).max()

    def check(self, **more):
        eng, lvl, n = self.zoom(**more)
        self.assertLess(self.wrong(lvl, n), 12.0)                    # (it was 1000)
        st, r = n.patch.state, n.patch.rect
        old = lvl._parent_of(n.parent_rect())
        # its edges the same: the strips' geopotential is the filled nest's own
        sides = lvl._sides_levels_full(n, old)
        strips = lvl._sides_levels(n, old)
        sides, strips = (q.to_host() if hasattr(q, "to_host") else q for q in (sides, strips))     # (they stay on a GPU)
        c1f, c2f = lvl._cols()[2:]
        phi = cp.asnumpy((c1f * st.total_mu()[None] + c2f) * st.php)
        for side, own in (("west", phi[:, :, :nest.WIDTH]), ("south", phi[:, :nest.WIDTH])):
            a, b = (np.asarray(cp.asnumpy(q[side]["phi"])) for q in (sides, strips))
            scale = float(np.abs(phi).max())
            np.testing.assert_allclose(a, own, atol=4e-5 * scale)
            np.testing.assert_allclose(b, a, atol=2e-6 * scale)
        for _ in range(2):
            eng.step()
        self.assertTrue(bool(cp.isfinite(n.patch.state.p).all()))

    def test_flat(self):
        self.check()

    def test_over_a_hill(self):
        self.check(terrain=dict(on=True, kind="hill", height_m=600, half_width_km=6))


if __name__ == "__main__":
    unittest.main()
