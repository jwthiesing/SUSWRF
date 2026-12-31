"""Nests of one spacing that overlap share their air: no seam where the map goes from one to the other."""
import unittest
import unittest.mock
from types import SimpleNamespace as N

import numpy as np

from arhtmodelviewer import engine as E

try:
    import cupy as cp
    from arhtmodelviewer import nest
except Exception:           # noqa: BLE001 - no CuPy
    nest = None


class Patch:
    def __init__(self, pid, rect, value, nz=3):
        self.id, self.rect = pid, rect
        self.state = N(w=cp.full((nz, rect.ny, rect.nx), value, cp.float32),
                       u=cp.full((nz, rect.ny, rect.nx + 1), value, cp.float32))


def carried(state):
    return [("attr", k, v) for k, v in vars(state).items()]


@unittest.skipIf(nest is None, "needs ArWen")
class NestOverlap(unittest.TestCase):
    def setUp(self):
        p = unittest.mock.patch("arhtmodelviewer.patch._carried_arrays", carried)
        p.start()
        self.addCleanup(p.stop)
        self.log = []
        self.big = Patch(1, E.Rect(0, 0, 200, 200), 0.0)
        self.eng = N(patches=[self.big], nests=None, note=lambda kind, text: self.log.append(text))

    def level(self, patches, dx=62.5, nz=3, ratio=2):
        lv = nest.Nests.__new__(nest.Nests)
        lv.engine, lv.parent, lv.ratio, lv.inner = self.eng, None, ratio, None
        lv.env = N(grid=N(dx=dx), z_h=[0.0] * nz)
        lv.items = [nest.Nest(p, ratio, None) for p in patches]
        return lv

    def test_two_zooms_chains_share_their_air(self):
        a, b = Patch(2, E.Rect(100, 100, 40, 40), 1.0), Patch(3, E.Rect(110, 124, 40, 40), 2.0)
        self.eng.nests = nest.Siblings([self.level([a]), self.level([b])])      # (each zoom's own chain)
        nest.sync_overlaps(self.eng)
        for k, extra in (("w", 0), ("u", 1)):
            sa = cp.asnumpy(getattr(a.state, k))[:, 24:, 10:]
            sb = cp.asnumpy(getattr(b.state, k))[:, :16, :30 + extra]
            np.testing.assert_array_equal(sa, sb)
            self.assertEqual({1.0, 2.0}, set(np.unique(sa)))                    # half of it each's
            self.assertEqual((sa[0, 0, 15], sa[0, -1, 15]), (1.0, 2.0))         # each's edge is inside the other
        self.assertEqual(float(a.state.w[0, 5, 5]), 1.0)
        self.assertEqual(len(self.log), 1)
        a.state.w[:] = 5.0
        nest.sync_overlaps(self.eng)                                            # every step, said once
        self.assertEqual(float(b.state.w[0, 0, 15]), 5.0)
        self.assertEqual(len(self.log), 1)

    def test_a_nest_built_again_on_the_same_cells(self):
        a, b = Patch(2, E.Rect(100, 100, 40, 40), 1.0), Patch(3, E.Rect(110, 124, 40, 40), 2.0)
        lv = self.eng.nests = self.level([a, b])
        nest.sync_overlaps(self.eng)
        new = Patch(2, a.rect, 7.0)
        a.state, lv.items[0].patch = None, new
        nest.sync_overlaps(self.eng)
        self.assertEqual(float(b.state.w[0, 0, 15]), 7.0)

    def test_other_spacings_and_nests_apart_are_left_alone(self):
        a, b = Patch(2, E.Rect(100, 100, 40, 40), 1.0), Patch(3, E.Rect(110, 124, 40, 40), 2.0)
        self.eng.nests = nest.Siblings([self.level([a]), self.level([b], dx=37.0)])
        nest.sync_overlaps(self.eng)
        c, d = Patch(4, E.Rect(100, 100, 40, 40), 1.0), Patch(5, E.Rect(200, 200, 40, 40), 2.0)
        self.eng.nests = self.level([c, d])
        nest.sync_overlaps(self.eng)
        for p, v in ((a, 1.0), (b, 2.0), (c, 1.0), (d, 2.0)):
            self.assertEqual(set(np.unique(cp.asnumpy(p.state.w))), {v})
        self.eng.nests = self.level([c])
        nest.sync_overlaps(self.eng)
        self.assertEqual(self.eng._nest_ovl, {})                                # (no freed patch held)


if __name__ == "__main__":
    unittest.main()
