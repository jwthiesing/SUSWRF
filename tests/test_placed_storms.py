"""Storms placed by hand in a running run whose GPU budget is full (engine._fits_hand, _retry_waiting)."""
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

from arhtmodelviewer import engine as E
from arhtmodelviewer.forcing import StormStart

GB = 2**30


class PlacedStorms(unittest.TestCase):
    """A 12 GB card, 1000 bytes a cell: balanced holds 8.3 M cells, maximum 10.1 M; the run already holds 8.4 M."""

    def setUp(self):
        self.free = 4.0 * GB
        for p in [patch.object(E, "_vram_total", lambda: 12 * GB), patch.object(E, "_gpu_free_bytes", lambda: self.free)]:
            p.start()
            self.addCleanup(p.stop)
        E.set_gpu_mode("balanced")                   # the chase page is open
        e = self.e = E.Engine.__new__(E.Engine)
        e.env = N(grid=N(nz=50, dx=1000.0))
        e.opt = N(max_cells=E._vram_cells(1000.0))
        e.patches = [N(id=1, rect=E.Rect(0, 0, 400, 420))]
        e.t, e.starts, e.events = 600.0, [], []
        e._cell_bytes, e._pool_base, e._auto_budget, e._mem_full_until = 1000.0, 0, True, -1.0
        e._next_start_id, e.hand_max, e._placing_hand, e._retrying = 1, True, False, False
        e.note = lambda kind, text: e.events.append(text)
        want = E.Rect(500, 0, 80, 80)

        def cover(s):                                # Engine._cover's end: a new patch, or it waits
            if e._fits_budget(want, []):
                e.patches.append(N(id=2, rect=want))
            else:
                e._wait_for_memory(s)
            return True
        e._cover = cover

    def place(self, **kw):
        return self.e.add_start(StormStart(x=0.0, y=0.0, t0=self.e.t, **kw))

    def test_placed_storm_starts_with_the_chase_page_open(self):
        self.assertGreater(self.e.total_cells(), self.e.opt.max_cells)
        self.assertFalse(self.place(hand=True).waiting)
        self.assertEqual(len(self.e.patches), 2)

    def test_automatic_storms_keep_to_the_budget(self):
        self.assertTrue(self.place().waiting)

    def test_balanced_setting_and_full_card_are_kept_to(self):
        self.e.hand_max = False
        self.assertTrue(self.place(hand=True).waiting)
        self.e.hand_max, self.free = True, 0.2 * GB
        self.assertTrue(self.place(hand=True).waiting)

    def test_patches_still_move_when_over_budget(self):
        p = self.e.patches[0]
        self.assertTrue(self.e._fits_budget(E.Rect(16, 0, 400, 420), [p]))
        self.assertFalse(self.e._fits_budget(E.Rect(0, 0, 416, 420), [p]))

    def test_waiting_storm_keeps_its_whole_push(self):
        self.free = 0
        s = self.place(hand=True)
        for _ in range(30):                          # twice its 15 min push
            self.e.t += 60.0
            self.e._retry_waiting()
        self.assertTrue(s.waiting and s in self.e.starts)
        self.free = 4.0 * GB
        self.e.t += 60.0
        self.e._retry_waiting()
        self.assertFalse(s.waiting)
        self.assertEqual((s.t0, s.t1), (self.e.t, self.e.t + 900.0))

    def test_waiting_storm_is_given_up_in_the_end(self):
        self.free = 0
        self.place(hand=True)
        while self.e.t < 600.0 + E.HAND_WAIT + 120.0:
            self.e.t += 60.0
            self.e._retry_waiting()
        self.assertEqual(self.e.starts, [])
        self.assertIn("never got GPU memory in time", self.e.events[-1])


class Extras(unittest.TestCase):
    """Satellite towers and merger cells (sim._start_storm): only while the auto outbreak is on."""

    def extras(self, outbreak=False, **auto):
        import random
        from arhtmodelviewer import sim
        towers, mergers = [], []
        s = N(engine=N(t=0.0, add_start=towers.append), env=N(grid=N(dx=1000.0)), _rng=random.Random(3),
              _motion=lambda kind: (10.0, 8.0), _auto=lambda: auto, _boosted=lambda x, y, wt, rh, dur: (wt, rh, dur),
              _thermal_cluster=lambda *a, **k: N(id=1, t0=0.0), _plan_mergers=mergers.append, _shape=lambda **k: {"aspect": 0.0})
        for _ in range(20):
            sim.Simulation._start_storm(s, 0.0, 0.0, "front", axis=0.5, outbreak=outbreak)
        return len(towers) > 0, len(mergers) > 0

    def test_only_with_the_outbreak(self):
        self.assertEqual(self.extras(on=False, towers=True, mergers=True), (False, False))      # a front's storms
        self.assertEqual(self.extras(), (False, False))
        self.assertEqual(self.extras(on=True, towers=True, mergers=True), (True, True))
        self.assertEqual(self.extras(on=True, towers=False, mergers=True), (False, True))
        self.assertEqual(self.extras(on=True, outbreak=True), (False, False))                   # synoptic storms'


if __name__ == "__main__":
    unittest.main()
