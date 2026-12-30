"""The chase page's damage maps go over to a new run at once (chase.damage, _damage_loop)."""
import threading
import time
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

from arhtmodelviewer import chase

BOX = [-4, -4, 4, 4]


def run(name):
    return N(run_id=name, lock=threading.Lock(), tape=None, ra_on=lambda: False, engine=N(t=10.0))


def scan(sim):                                       # chase._damage_scan's bookkeeping, one 50 m/s gust a run
    if chase._DMG["run"] != sim.run_id:
        chase._DMG.update(run=sim.run_id, fine={}, coarse={}, ver=chase._DMG["ver"] + 1)
    return [(True, 0.0, 0.0, chase.DMG_FINE, *(chase.np.array([v]) for v in (0, 0, 50.0)))]


class DamageRuns(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(chase, "_damage_scan", scan),
                  patch.dict(chase._DMG, run=None, t=-1.0, fine={}, coarse={}, ver=0, thread=None, asked=0.0)):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        chase._DMG["thread"] = None                  # its thread ends at its next look

    def seen(self, sim):
        end = time.time() + 3.0
        while time.time() < end:
            got = chase.damage(sim, BOX)
            if got["fine"]:
                return got["fine"]
            time.sleep(0.02)
        return []

    def test_a_second_run_gets_its_damage(self):
        first, second = run("one"), run("two")
        self.assertTrue(self.seen(first))
        first.engine = None                          # Simulation.stop
        self.assertTrue(self.seen(second))
        self.assertEqual(chase._DMG["run"], "two")

    def test_the_same_run_keeps_its_thread(self):
        sim = run("one")
        self.seen(sim)
        th = chase._DMG["thread"]
        chase.damage(sim, BOX)
        self.assertIs(chase._DMG["thread"], th)


if __name__ == "__main__":
    unittest.main()
