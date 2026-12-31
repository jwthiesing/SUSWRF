"""Which of a run's volumes GR2Analyst's feed lists, and when (polling.volumes)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from arhtmodelviewer import polling

T0 = 1_800_000_000
# s after the first: a real run's volumes, 3 s apart, then 10 s once its nests had started
REAL = (0, 3, 6, 9, 11, 14, 17, 20, 23, 26, 29, 33, 38, 47, 57, 67, 78, 87, 97, 107, 116, 126)


class Pace(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.run_dir = Path(d.name)
        (self.run_dir / "KTLX").mkdir()

    def listed(self, made, now):
        """[(volume number, s after the first it is listed at)] at ``now``, of the volumes written by then."""
        for k, s in enumerate(made):
            f = self.run_dir / "KTLX" / f"KTLX20140616_19{k // 60:02d}{k % 60:02d}_V06"
            if s <= now and not f.exists():
                f.write_bytes(b"")
                os.utime(f, (T0 + s, T0 + s))
        with mock.patch.object(polling.time, "time", lambda: T0 + now):
            return [(int(p.name[15:17]) * 60 + int(p.name[17:19]), t - T0)
                    for p, t in polling.volumes(self.run_dir, "KTLX") if t <= T0 + now]

    def test_a_fast_run_never_waits_long(self):
        before = []
        for now in range(0, 200):
            got = self.listed(REAL, now)
            self.assertEqual(got[:len(before)], before)                 # (each keeps its place and time)
            before = got
            newest = max(k for k, s in enumerate(REAL) if s <= now)
            k, t = got[-1]
            self.assertLessEqual(now - t, polling.SPACING + 1 if newest > k else 1000)
            self.assertLessEqual(REAL[k], t)
        self.assertEqual(before[-1][0], len(REAL) - 1)                  # (the last one, once the run has ended)
        steps = [b[1] - a[1] for a, b in zip(before, before[1:])]
        self.assertGreaterEqual(min(steps), polling.SPACING)
        for k, t in before:
            newer = [s for s in REAL[k + 1:] if s <= t]
            self.assertEqual(newer, [], f"volume {k} listed at {t} s with a newer one there")

    def test_a_slow_run_lists_every_volume_at_once(self):
        made = [0, 25, 60, 150, 172]
        self.assertEqual(self.listed(made, 172), [(k, s) for k, s in enumerate(made)])

    def test_a_volume_made_just_after_another_takes_the_next_turn(self):
        self.assertEqual(self.listed([0, 5], 10), [(0, 0)])
        self.assertEqual(self.listed([0, 5], 21), [(0, 0), (1, 20)])


if __name__ == "__main__":
    unittest.main()
