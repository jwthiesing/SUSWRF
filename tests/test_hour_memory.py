"""Forecast hours held in memory stay at KEEP_HOURS, the ones round the hour just read (hrrr, chaseday, era5 _hour)."""
import threading
import unittest
from unittest.mock import patch

from arhtmodelviewer import chaseday, hrrr


class HourMemory(unittest.TestCase):
    def world(self, cls):
        w = cls.__new__(cls)
        w._hours, w._hsurf, w._hlock = {}, {}, threading.RLock()
        w.start_fh, w.fh_last, w.cycle, w.progress = 0, 48, None, None
        w.make_hour = lambda fh: {"fh": fh}
        return w

    def test_a_long_run_keeps_only_the_hours_near_it(self):
        with patch.object(hrrr, "fetch_hour", lambda cycle, fh, progress: {"fh": fh}):
            for cls in (hrrr.HrrrWorld, chaseday.ChaseDayWorld):
                w = self.world(cls)
                for fh in range(49):
                    self.assertEqual(w._hour(fh)["fh"], fh)
                    w._hsurf[fh] = "maps"
                want = set(range(49 - cls.KEEP_HOURS, 49))
                self.assertEqual((set(w._hours), set(w._hsurf)), (want, want), cls.__name__)
                self.assertEqual(w._hour(3)["fh"], 3)           # (read again when asked for)
                self.assertIn(3, w._hours)
                self.assertEqual(len(w._hours), cls.KEEP_HOURS)


if __name__ == "__main__":
    unittest.main()
