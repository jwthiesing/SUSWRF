"""A regrid the GPU's memory cannot take (engine.regrid): the run keeps its grid, its nests and its tornado zooms."""
import dataclasses
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

from arhtmodelviewer import engine as E, nest
from arhtmodelviewer import patch as P

GB = 2**30


@dataclasses.dataclass
class Grid:
    dx: float = 1000.0
    dt: float = 6.0
    sound: int = 4
    diff6: float = 0.0
    nz: int = 50


class FakeNests:
    def __init__(self, eng, *a, parent=None):
        self.eng, self.parent, self.inner, self.items = eng, parent, None, []

    def clear(self, why):
        self.items = []

    def all_items(self):
        return self.items

    def _parent_rect_at(self, x, y):
        return (x, y)

    def place(self, rect, track):
        n = N(pin=None, hand=False, track_id=track, patch=N(to_json=lambda: {"x0": rect[0], "x1": rect[0], "y0": rect[1], "y1": rect[1]},
                                                rect=E.Rect(0, 0, 96, 96), env=N(z_h=[0] * 50)))
        self.items.append(n)
        return n


class FailedRegrid(unittest.TestCase):
    def setUp(self):
        self.free = 8.0 * GB
        self.half_built = []

        def out_of_memory(env, rect, dt):
            if self.half_built:
                raise MemoryError("Out of memory allocating")
            self.half_built.append(N(rect=rect, state=object()))
            return self.half_built[0]

        def fail(*a):
            raise MemoryError("Out of memory allocating")
        for where, name, new in ((P, "Patch", out_of_memory), (P, "release_freed", lambda: None), (E, "_regrid_state", fail),
                                 (E, "_gpu_free_bytes", lambda: self.free), (nest, "Nests", FakeNests),
                                 (nest, "snapshot_patch", lambda p: {"dx": 333.0})):
            p = patch.object(where, name, new)
            p.start()
            self.addCleanup(p.stop)
        e = self.e = E.Engine.__new__(E.Engine)
        self.patch = N(id=1, rect=E.Rect(0, 0, 96, 96), state="the run")
        e.__dict__.update(env=N(grid=Grid()), opt=E.EngineOptions(refine_ratio=3), t=600.0, dt=6.0, patches=[self.patch],
                          events=[], zooms=[], cyc_nests=None, _cell_bytes=1000.0, _nest_mem=1.0, _checkpoint=("kept",))
        e.nests = FakeNests(e)
        e.nests.place((5e3, 6e3), 3).hand = True
        e._snapshot_zoom_nests = lambda: [{"dx": 55.0}]
        self.seeds = []

        def zoom(x, y, size, detail, core=False, add=False, snap_km=None, seeds=None):
            self.seeds = seeds
            z = N(id=len(e.zooms) + 40, x=x, y=y, detail=detail, core=core or None, size_km=size, out=2.0, clear=lambda: None)
            e.zooms.append(z)
            return z
        e.tornado_box = zoom
        zoom(1e3, 2e3, 6.0, "ultra")
        zoom(9e3, 2e3, 6.0, "ultra")
        e.zooms[0].id, e.zooms[1].id = 1, 2

    def check_kept(self):
        e = self.e
        self.assertEqual([(z.id, z.x, z.y) for z in e.zooms], [(1, 1e3, 2e3), (2, 9e3, 2e3)])
        self.assertEqual([(n.track_id, n.hand) for n in e.nests.items], [(3, True)])
        self.assertEqual((e.env.grid.dx, e.dt, e.patches, self.patch.state), (1000.0, 6.0, [self.patch], "the run"))
        self.assertEqual(e._checkpoint, ("kept",))

    def test_out_of_memory_part_way(self):
        with self.assertRaises(MemoryError):
            self.e.regrid(-2)
        self.assertIsNone(self.half_built[0].state)              # (given back before the nests take their room)
        self.assertEqual(self.seeds, [{"dx": 55.0}])
        self.check_kept()

    def test_refused_before_anything_is_taken_off(self):
        nests, zooms = self.e.nests, list(self.e.zooms)
        self.free = 0.5 * GB
        with self.assertRaisesRegex(ValueError, "no GPU memory for a 500 m grid"):
            self.e.regrid(-2)
        self.assertEqual(self.half_built, [])
        self.assertIs(self.e.nests, nests)
        self.assertEqual(self.e.zooms, zooms)
        self.check_kept()

    def test_a_card_that_does_not_say_is_tried(self):
        self.free = 0
        with self.assertRaises(MemoryError):
            self.e.regrid(-2)


if __name__ == "__main__":
    unittest.main()
