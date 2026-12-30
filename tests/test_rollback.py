"""What a watchdog rollback puts back besides the fields (engine._restore_checkpoint): the storms placed since the
checkpoint, and the clocks of what the engine does every so often."""
import math
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

from arhtmodelviewer import engine as E, nest, tornado
from arhtmodelviewer.forcing import StormStart


class FakePatch:
    n = 0

    def __init__(self, env, rect, dt):
        FakePatch.n += 1
        self.id, self.env, self.rect, self.state = FakePatch.n, env, rect, N()
        self.quiet_seconds = self.moved_at = self.created_at = self.oversize_seconds = 0.0
        self.storm_velocity, self.storm_center = (0.0, 0.0), None

    def free(self):
        self.state = None


class Rollback(unittest.TestCase):
    def setUp(self):
        copy = lambda p: N(rect=p.rect, put=lambda *a, **k: None)
        for name, new in (("Patch", FakePatch), ("HostCopy", copy), ("release_freed", lambda: None)):
            p = patch.object(E, name, new)
            p.start()
            self.addCleanup(p.stop)
        env = N(grid=N(dx=1000.0, nz=50, dt=6.0), offset=[0.0, 0.0], truncate_motion=lambda t: None,
                offset_at=lambda t: (0.0, 0.0))
        e = self.e = E.Engine.__new__(E.Engine)
        e.__dict__.update(env=env, opt=E.EngineOptions(), t=600.0, nstep=100, dt=6.0, starts=[], nests=None, ls=None,
                          _ref=None, _checkpoint=None, _ledger=None, tracks=N(live=[]), events=[], zooms=[],
                          patches=[FakePatch(env, E.Rect(0, 0, 96, 96), 6.0)], trigger=20, _set_offset=lambda t: None,
                          _next_manage=600.0, _next_follow=600.0, _next_start_id=1)

        def cover(s):                                # Engine._cover: its patch, or refused outside the domain
            core = e._start_rect(s)
            if core.i0 > 900:
                return False
            if not any(p.rect.contains(core) for p in e.patches):
                e.patches.append(FakePatch(env, core.expanded(20), 6.0))
            return True
        e._cover = cover

    def place(self, x=250e3, **kw):
        return self.e.add_start(StormStart(x=x, y=x, t0=self.e.t, radius=10e3, **kw))

    def covered(self, s):
        return any(p.rect.contains(self.e._start_rect(s)) for p in self.e.patches)

    def test_storms_placed_since_the_checkpoint_come_back(self):
        e = self.e
        e._save_checkpoint()
        e.t = 700.0
        bubble, push = self.place(kind="bubble"), self.place(x=450e3, kind="nudge")
        bubble.applied = True
        e.t = 1000.0
        self.assertTrue(e._restore_checkpoint())
        self.assertEqual((e.t, e.starts), (600.0, [bubble, push]))
        self.assertFalse(bubble.applied)
        self.assertTrue(self.covered(bubble) and self.covered(push))

    def test_a_storm_that_waited_for_memory_at_the_checkpoint_gets_its_patch_again(self):
        e = self.e
        s = StormStart(x=250e3, y=250e3, t0=500.0, kind="bubble", radius=10e3, waiting=True)
        s.id, e.starts = 9, [s]
        e._save_checkpoint()
        s.waiting = False                             # memory came free after it
        self.assertTrue(e._ensure_covered(s))
        s.applied = True
        e._restore_checkpoint()
        self.assertTrue(self.covered(s) and not s.applied)

    def test_a_storm_the_checkpoint_holds_is_not_started_again(self):
        e = self.e
        s = self.place(x=40e3, kind="bubble")
        s.applied = True
        e._save_checkpoint()
        e.t = 1000.0
        e._restore_checkpoint()
        self.assertTrue(s.applied)
        self.assertEqual(len(e.patches), 1)

    def test_a_storm_that_cannot_be_put_back_is_said(self):
        e = self.e
        e._save_checkpoint()
        s = self.place()
        s.x = s.y = 2000e3
        e._restore_checkpoint()
        self.assertEqual(e.starts, [])
        self.assertIn("could not be put back", e.events[-1]["text"])

    def test_nests_and_zooms_are_due_at_once(self):
        e = self.e
        outer, inner = nest.Nests.__new__(nest.Nests), nest.Nests.__new__(nest.Nests)
        for lvl, inside in ((outer, inner), (inner, None)):
            lvl.items, lvl.inner, lvl.pins, lvl._next_place = [], inside, {}, 1020.0
        e.nests = outer
        z = tornado.TornadoZoom.__new__(tornado.TornadoZoom)
        z.eng, z.chain, z.pin, z.x, z.y = e, [outer, inner], "tornado", 12e3, 0.0
        z.track = [[588.0, 4000, 100, -9.0, 0.1, 40.0], [996.0, 12000, 0, -9.0, 0.1, 40.0]]
        z.core, z.core_xy, z.core_last, z.core_v, z.core_lost = N(pins={"core": (12e3, 0.0)}), (12e3, 0.0), (999.0, 0, 0), (9, 9), None
        z.core_next, z.next_follow, z.next_seed, z.lost_since, z.found = 1002.0, 1008.0, 1020.0, None, (12e3, 0.0)
        e.zooms = [z]
        e._save_checkpoint()
        e.t, e._next_manage, e._next_follow = 1000.0, 1020.0, 1200.0
        e._restore_checkpoint()
        self.assertLessEqual(max(e._next_manage, e._next_follow, outer._next_place, inner._next_place,
                                 z.next_follow, z.core_next), 600.0)
        self.assertEqual([q[0] for q in z.track], [588.0])
        self.assertEqual((z.x, z.y), (4000.0, 100.0))        # where its vortex was then, not 8 km ahead
        self.assertEqual(outer.pins["tornado"], (4000.0, 100.0))
        self.assertEqual((z.core_xy, z.core.pins), (None, {}))
        self.assertTrue(math.isinf(z.core_next))


if __name__ == "__main__":
    unittest.main()
