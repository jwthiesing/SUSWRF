"""P3's lookup tables on a Mac without ArWen's library (arhtmodelviewer/p3_mac.py), and each P3 scheme for a few steps of a
storm.  Whole storms: tests/suite_storm.py --suite "" --mp 50 (51, 52, 53)."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arhtmodelviewer  # noqa: E402,F401
import numpy as np  # noqa: E402
from arhtmodelviewer import p3_mac  # noqa: E402

MAC = sys.platform == "darwin"


def rain_binary64():
    """WRF's p3_init rain loop (module_mp_p3.F:599-670, mu_r = 0) in binary64."""
    j = np.arange(1, 301)
    mean = np.where(j <= 20, j * 10.0 - 5.0, (j - 20) * 30.0 + 195.0) * 1e-6
    d = (np.arange(1, 10001) * 2.0 - 1.0) * 1e-6
    mass = np.pi / 6 * 997.0 * d ** 3 * 1000.0
    um = d * 1e6
    v = np.select([um <= 134.43, um < 1511.64, um < 3477.84],
                  [4.5795e3 * mass ** (2 / 3), 49.62 * mass ** (1 / 3), 17.32 * mass ** (1 / 6)], 9.17)
    n = np.exp(-d[:, None] / mean) * 2e-6
    vn = (v[:, None] * n).sum(0) / n.sum(0)
    vm = ((v * d ** 3)[:, None] * n).sum(0) / ((d ** 3)[:, None] * n).sum(0)
    return vn, vm, ((np.sqrt(v * d) * d)[:, None] * n).sum(0) / mean


@unittest.skipUnless(MAC, "a Mac's stand-in")
class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpuwm.core import p3_rust, p3_tables
        cls.rust, cls.T, cls.root = p3_rust, p3_tables, p3_tables.p3_table_root()

    def sha(self, *arrays):
        return hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()

    def test_tables_are_wrfs(self):
        T = self.T
        two, three = self.rust.init_two_moment(self.root), self.rust.init_three_moment(self.root)
        self.assertEqual([self.sha(two[0]), self.sha(two[1])], [T.FORTRAN_ITAB_SHA256, T.FORTRAN_ITABCOLL_SHA256])
        self.assertEqual([self.sha(three[0]), self.sha(three[1])], [T.FORTRAN_ITAB3_SHA256, T.FORTRAN_ITABCOLL3_SHA256])
        cat = self.rust.init_table2(self.root)
        self.assertEqual(self.sha(*cat), T.FORTRAN_ITABCOLLI_SHA256)
        self.assertEqual([a.shape for a in two], [(5, 4, 50, 14), (5, 4, 50, 30, 2)] + [(300, 10)] * 3)
        self.assertEqual([a.shape for a in three], [(11, 5, 4, 50, 15), (11, 5, 4, 50, 30, 2)] + [(300, 10)] * 3)
        self.assertEqual([a.shape for a in cat], [(5, 4, 25, 5, 4, 25)] * 2)
        for a in (*two, *three, *cat):
            self.assertTrue(a.dtype == np.float32 and a.flags.c_contiguous)

    def test_rain_tables_against_binary64(self):
        for name, got, want in zip(("vn", "vm", "revap"), self.rust.init_two_moment(self.root)[2:], rain_binary64()):
            self.assertTrue((got == got[:, :1]).all())
            # (10,000 additions in binary32, one after another)
            self.assertLess(np.abs(got[:, 0] / want - 1).max(), 1e-4, name)

    def test_a_wrong_file_is_refused(self):
        T = self.T
        with tempfile.TemporaryDirectory() as d:
            for init in (self.rust.init_two_moment, self.rust.init_three_moment, self.rust.init_table2):
                with self.assertRaises(FileNotFoundError):
                    init(d)
            text = (Path(self.root) / T.TABLE_2_FILENAME).read_bytes()
            (Path(d) / T.TABLE_2_FILENAME).write_bytes(text[:-9] + b"1" + text[-8:])
            with self.assertRaises(ValueError):
                self.rust.init_table2(d)
            (Path(d) / T.TABLE_2_FILENAME).write_bytes(text.replace(b"5.3", b"5.2", 1))
            with self.assertRaises(T.P3TableVersionError):
                self.rust.init_table2(d)

    def test_wrongly_read_values_are_refused(self):
        with self.assertRaises(ValueError):
            p3_mac._held((np.zeros(3, np.float32),), self.T.FORTRAN_ITAB_SHA256)

    def test_a_library_named_by_hand_comes_first(self):
        with mock.patch.dict(os.environ, {self.rust.P3_BRIDGE_ENV: "/nowhere/librw_p3.dylib"}):
            with self.assertRaises(FileNotFoundError):
                self.rust.init_two_moment(self.root)

    def test_strict_numerics_says_why_not(self):
        with self.assertRaisesRegex(RuntimeError, "no Mac build"):
            self.rust.pinned_native_rain()


class Elsewhere(unittest.TestCase):
    def test_nothing_is_put_in_on_windows_and_linux(self):
        for system in ("win32", "linux"):
            with mock.patch.object(sys, "platform", system):
                self.assertFalse(p3_mac.install())


@unittest.skipUnless(MAC, "a Mac's stand-in")
class Storm(unittest.TestCase):
    def test_each_scheme_steps_on_the_processor(self):
        env = dict(os.environ, ARHTMODELVIEWER_NO_UPDATE="1", ARHTMODELVIEWER_CPU_THREADS="2")
        env.pop("ARHTMODELVIEWER_BACKEND", None)
        for mp in (50, 51, 52, 53):
            with self.subTest(mp=mp), tempfile.TemporaryDirectory() as d:
                r = subprocess.run([sys.executable, str(ROOT / "tests" / "suite_storm.py"), "--backend", "cpu", "--suite", "",
                                    "--mp", str(mp), "--grid", "2km", "--size", "24", "--steps", "3", "--out", d],
                                   env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
                run = json.loads((Path(d) / "run" / "settings.json").read_text())
                self.assertEqual(run["physics"]["mp_physics"], mp)
                self.assertNotIn("is not available", r.stdout)       # (not Milbrandt-Yau in its place)


if __name__ == "__main__":
    unittest.main()
