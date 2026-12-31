"""What the air masses do to a patch (a kept front's cold air) reaches the nests in it, every level (nest.pass_on)."""
import unittest
from types import SimpleNamespace as N

import numpy as np

try:
    import arhtmodelviewer  # noqa: F401 - first: it chooses the backend cupy is
    import cupy as cp
    from arhtmodelviewer import nest
    from arhtmodelviewer.patch import Rect
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


def state(rect, nz=3):
    z = lambda dy=0, dx=0: cp.zeros((nz, rect.ny + dy, rect.nx + dx), dtype=cp.float32)
    return N(thp=z(), qv=z(), u=z(0, 1), v=z(1, 0))


@unittest.skipIf(nest is None, "needs ArWen")
class PassOn(unittest.TestCase):
    def level(self, parents, ratio, pr, inner=None, nid=2):
        lvl = nest.Nests.__new__(nest.Nests)
        rect = Rect(pr.i0 * ratio, pr.j0 * ratio, pr.nx * ratio, pr.ny * ratio)
        patch = N(id=nid, rect=rect, state=state(rect))
        lvl.ratio, lvl.vmaps, lvl.inner = ratio, None, None
        lvl._parents = lambda: parents
        lvl.items = [N(id=nid, patch=patch, rect=rect, parent_rect=lambda: pr)]
        return lvl, patch

    def setUp(self):
        self.p = N(id=1, rect=Rect(5, -3, 60, 50))
        self.p.state = state(self.p.rect)
        self.lvl, self.n1 = self.level([self.p], 2, Rect(20, 10, 20, 16))
        self.inner, self.n2 = self.level([self.n1], 3, Rect(48, 26, 14, 12), nid=3)
        self.lvl.inner = self.inner

    def ramp(self, rect, dx, name):
        """A straight slope of the ground position, at the places of the field's points."""
        i = (rect.i0 + np.arange(rect.nx + (name == "u")) + (0 if name == "u" else 0.5)) * dx
        j = (rect.j0 + np.arange(rect.ny + (name == "v")) + (0 if name == "v" else 0.5)) * dx
        return (-0.02 * i[None, :] + 0.03 * j[:, None] + {"thp": -4, "qv": 1, "u": 2, "v": 3}[name]).astype(np.float32)

    def test_the_same_push_reaches_every_level(self):
        for k in nest.AIRMASS_FIELDS:                         # (what is there already stays: only the change is passed on)
            getattr(self.p.state, k)[...] = 7.0
            getattr(self.n1.state, k)[...] = 5.0
        held = nest.held_under(self.lvl, self.p)
        for k in nest.AIRMASS_FIELDS:
            f = getattr(self.p.state, k)
            f += cp.asarray(self.ramp(self.p.rect, 1.0, k))[None]
        nest.pass_on(held, self.p)
        for k in nest.AIRMASS_FIELDS:
            for q, dx, was in ((self.n1, 0.5, 5.0), (self.n2, 1 / 6, 0.0)):
                got = cp.asnumpy(getattr(q.state, k))
                np.testing.assert_allclose(got[1], was + self.ramp(q.rect, dx, k), atol=2e-4, err_msg=f"{k} nest {q.id}")

    def test_no_nests_no_work(self):
        nest.pass_on(nest.held_under(None, self.p), self.p)
        other = N(id=9, rect=Rect(200, 200, 40, 40))
        self.assertEqual(nest.held_under(self.lvl, other), [])

    def test_side_by_side_levels(self):
        both = nest.Siblings([self.lvl, self.level([self.p], 2, Rect(42, 30, 10, 10), nid=4)[0]])
        self.assertEqual([n.id for _, n, _, _ in nest.held_under(both, self.p)], [2, 4])


if __name__ == "__main__":
    unittest.main()
