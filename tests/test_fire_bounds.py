"""The fire's kernels read only what is theirs.  A small fire, no model: python -m unittest tests.test_fire_bounds"""
import unittest
from unittest.mock import patch

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
import numpy as np

from arhtmodelviewer import fire
from arhtmodelviewer import firefuel as ff


class CanopyTable(unittest.TestCase):
    def test_without_crowns_nothing_past_its_end_is_read(self):
        """``stage`` then gets the fuel (0..13) as its canopy, and the table has 3 rows.  Rows below 0 after them show a
        read: the front passes that threshold and a share of burnt crowns is written, into ``got``."""
        table, run, seen = ff.canopy_table(), fire._run, []

        def look(name, n, *args):
            run(name, n, *args)
            if name == "stage":
                seen.append(int(cp.count_nonzero(f.got)))       # (``burn`` writes over it later in the step)

        for fuel in (1, 3, 4, 10, 13):
            with self.subTest(fuel=fuel):
                f = fire.Fire(0.0, 0.0, lambda X, Y: np.full(X.shape, fuel), air=(8.0, 0.0, 33.0, 12.0))
                f.Q = cp.asarray(np.concatenate([table, np.full((ff.N - len(table), 4), -1.0, np.float32)]))
                f.ignite(0.0, 0.0, 0.0)
                f.step(0.0)
                seen.clear()
                with patch.object(fire, "_run", look):
                    f.step(4.0)
                self.assertGreater(float(f.ros.max()), 0.0)     # (it does burn)
                self.assertEqual(seen, [0] * 6)


if __name__ == "__main__":
    unittest.main()
