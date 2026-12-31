"""CAM3 radiation's tables on a Mac without ArWen's library (arhtmodelviewer/cam3_mac.py), and its suite for a few steps of a
storm.  Whole storms: tests/suite_storm.py --suite thompson-mp8-ysu-mm5-noah-cam3-v1."""
import hashlib
import json
import os
import shutil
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
from arhtmodelviewer import cam3_mac  # noqa: E402

MAC = sys.platform == "darwin"
SUITE = "thompson-mp8-ysu-mm5-noah-cam3-v1"
TABLES = Path(os.environ.get("GPUWM_CAM_TABLE_ROOT") or Path.home() / ".gpuwm/tables/cam3")
#: WRF 4.6.1's camradinit, compiled with gfortran on a Mac, left these words (Dec 30: all 21,962,220 bytes the same as
#: initialized_state's), here as the binary32 values ArWen's kernels take
WRF = "c75d37125f8fdfd83d97b8bf19169c229a627b023214e757b40ca1fc78d1c46f"
#: and read_CAMgases these (the last date: past the file, where WRF falls back on constants)
GASES = {(1765, 10.0): (0.00027789390627472755, 2.7436351544384264e-07, 7.386271875497248e-07, 0.0, 0.0),
         (1999, 122.9): (0.0003676244587631683, 3.1461648174120305e-07, 1.7772867948826986e-06, 2.6270032328021394e-10, 5.398574018063575e-10),
         (2024, 165.5): (0.00042606496927912574, 3.3518490789135704e-07, 1.9514479036779053e-06, 2.0721178363610138e-10, 4.763393691718512e-10),
         (2024, 166.5): (0.0004260730674890001, 3.3518708794671967e-07, 1.951473590644976e-06, 2.0720419835318327e-10, 4.763266283979944e-10),
         (2900, 0.0): (0.0003549999964889139, 3.11000007968687e-07, 1.7139999499704572e-06, 2.7999999541172826e-10, 5.029999750050251e-10)}


def physical():
    """As gpuwm.core.cam3 passes them."""
    r = np.float32
    eps, rv = float(r(287.0) / r(461.6)), float(r(461.6))
    return np.array([9.81, 1004.5, eps, 5.67051e-8, 287.0, 461.6, eps, 2.501e6, 3.336e5, rv, 1004.5, float(r(273.16))])


@unittest.skipUnless(MAC and TABLES.is_dir(), "a Mac's stand-in, and CAM's tables (python -m arhtmodelviewer.cam3_mac)")
class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = cam3_mac.Tables(TABLES)

    def test_the_module_state_is_wrfs(self):
        fast = self.t.initialized_state(physical(), 5, fast=True)
        self.assertEqual(hashlib.sha256(fast).hexdigest(), WRF)
        full = self.t.initialized_state(physical(), 5)
        for name, row in cam3_mac._layout().items():
            at, n = row["offset"], row["bytes"]
            if row["dtype"] == "double precision":
                a = full[at:at + n].view(np.float64).astype(np.float32)
                np.testing.assert_array_equal(a, fast[at:at + n // 2].view(np.float32), name)
            else:
                np.testing.assert_array_equal(full[at:at + n], fast[at:at + n], name)

    def test_the_inputs_are_checked(self):
        for bad, layers in ((physical() * np.nan, 5), (-physical(), 5), (physical(), 0), (physical()[:11], 5)):
            with self.assertRaises(ValueError):
                self.t.initialized_state(bad, layers)

    def test_ozone_is_the_climatology_arwen_carries(self):
        from gpuwm.ingest.wrf_ozone import interp_ozone_to_latitudes, load_ozone_climatology
        c = load_ozone_climatology()
        for a, b in ((self.t.pin, c.plev), (self.t.latitude, c.lat), (self.t.ozone, c.ozmix)):
            np.testing.assert_array_equal(a, b)
        y = np.linspace(-90, 90, 77, dtype=np.float32)
        got = self.t.ozone_columns(y)
        np.testing.assert_array_equal(got, interp_ozone_to_latitudes(y, c))
        self.assertEqual((got.shape, got.dtype, got.flags.c_contiguous), ((77, 59, 12), np.float32, True))

    def test_gases_are_wrfs(self):
        for (year, day), want in GASES.items():
            self.assertEqual(tuple(self.t.gases(year, day)), want, (year, day))
        with self.assertRaises(ValueError):
            self.t.gases(2000, float("nan"))

    def test_a_wrong_or_missing_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for f in TABLES.iterdir():
                shutil.copy(f, d)
            part = Path(d) / "ozone_lat.formatted"
            part.write_bytes(part.read_bytes()[:-2] + b"1\n")
            with self.assertRaisesRegex(RuntimeError, "ozone_lat.formatted: SHA-256"):
                cam3_mac.Tables(d)
            part.unlink()
            with self.assertRaises(FileNotFoundError):
                cam3_mac.Tables(d)

    def test_a_record_that_is_not_whole_is_refused(self):
        blob = (TABLES / "CAM_AEROPT_DATA").read_bytes()
        for bad in (blob[:-3], b"\1" + blob[1:]):
            with self.assertRaises(RuntimeError):
                cam3_mac._records("CAM_AEROPT_DATA", bad)

    def test_fetch_brings_what_is_missing(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as d:
            for f in TABLES.iterdir():
                shutil.copy(f, d)
                shutil.copy(f, Path(source) / {"CAMtr_volume_mixing_ratio": "CAMtr_volume_mixing_ratio.SSP245"}.get(f.name, f.name))
            with mock.patch.object(cam3_mac, "SOURCE", Path(source).as_uri() + "/"):
                self.assertTrue(cam3_mac.missing(Path(d) / "none"))
                self.assertFalse(cam3_mac.fetch(Path(d)))
                self.assertFalse(cam3_mac.missing(Path(d)))
                (Path(d) / "CAMtr_volume_mixing_ratio").unlink()
                (Path(d) / "ozone.formatted").write_bytes(b"half")
                self.assertTrue(cam3_mac.fetch(Path(d)))
                cam3_mac.Tables(d)
                (Path(source) / "ozone.formatted").write_bytes(b"something else")
                (Path(d) / "ozone.formatted").unlink()
                with self.assertRaises(OSError):
                    cam3_mac.fetch(Path(d))
            self.assertEqual({f.name for f in Path(d).iterdir()}, {f.name for f in TABLES.iterdir()} - {"ozone.formatted"})

    def test_arwen_gets_these_and_a_library_named_by_hand_comes_first(self):
        from gpuwm.core import cam3_tables
        self.assertTrue(cam3_mac.install())
        try:
            cam3_tables.resolve()
        except FileNotFoundError:
            self.assertIsInstance(cam3_tables.Cam3Tables(TABLES), cam3_mac.Tables)
        with mock.patch.dict(os.environ, {cam3_tables.CAM_TABLES_ENV: "/nowhere/librw_cam_tables.dylib"}):
            with self.assertRaises(FileNotFoundError):
                cam3_tables.Cam3Tables(TABLES)


@unittest.skipUnless(MAC, "a Mac's stand-in")
class Memory(unittest.TestCase):
    def test_an_array_over_another_ones_memory(self):
        import cupy as cp
        cam3_mac.install()
        block = cp.zeros(64, cp.uint8)
        a = cp.ndarray((2, 3), dtype=cp.float32, memptr=block.data + 8)
        a[...] = 1.5
        want = np.zeros(16, np.float32)
        want[2:8] = 1.5
        np.testing.assert_array_equal(cp.asnumpy(block).view(np.float32), want)
        self.assertEqual((type(a), a.shape, cp.ndarray((3,), cp.int32).shape), (cp.ndarray, (2, 3), (3,)))
        with self.assertRaises(TypeError):
            cp.ndarray((2,), dtype=cp.float32, memptr=cp.cuda.MemoryPointer(ptr=4096))


class Elsewhere(unittest.TestCase):
    def test_nothing_is_put_in_on_windows_and_linux(self):
        for system in ("win32", "linux"):
            with mock.patch.object(sys, "platform", system):
                self.assertFalse(cam3_mac.install())


@unittest.skipUnless(MAC and TABLES.is_dir(), "a Mac's stand-in, and CAM's tables")
class Storm(unittest.TestCase):
    def test_the_suite_steps_on_the_processor(self):
        env = dict(os.environ, ARHTMODELVIEWER_NO_UPDATE="1", ARHTMODELVIEWER_CPU_THREADS="2")
        env.pop("ARHTMODELVIEWER_BACKEND", None)
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "tests" / "suite_storm.py"), "--backend", "cpu", "--suite", SUITE,
                                "--grid", "2km", "--size", "24", "--steps", "3", "--out", d], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertEqual(json.loads((Path(d) / "run" / "settings.json").read_text())["physics"]["suite"], SUITE)
            with np.load(Path(d) / f"cpu-{SUITE}.npz") as a:              # (afternoon, a clear sky)
                self.assertTrue(600 < a["swdownmax"][-1] < 750 and 340 < a["glwmin"][-1] < 400)


if __name__ == "__main__":
    unittest.main()
