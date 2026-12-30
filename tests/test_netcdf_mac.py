"""RTE-RRTMGP's tables on a Mac without ArWen's NetCDF program (arhtmodelviewer/netcdf_mac.py), and one suite with that radiation
for a few steps.  Whole storms: tests/suite_storm.py --suite thompson-mp8-ysu-mm5-noah-rte-rrtmgp-v1."""
import hashlib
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
from arhtmodelviewer import netcdf_mac  # noqa: E402

MAC = sys.platform == "darwin"
# Every variable's name, type, shape and bytes, as another reader found them: h5py 3.16 with HDF5 2.0 (netCDF4 here has HDF5 2.2)
READ_BY_H5PY = {
    "rrtmgp-gas-lw-g256.nc": "903f86db1bc24361b302d86bfef89d4e7a60fe75be98baf94bf8f7b1ee0b8c2e",
    "rrtmgp-gas-sw-g224.nc": "2bfc1baa09497fb38f9504199562f0f7abbd7465673fac36be5de7447679d81f",
    "rrtmgp-clouds-lw-bnd.nc": "20e810681c4df58c5fbb0a4321391fe39e06bbfa81d2db3da7ca1409e746911a",
    "rrtmgp-clouds-sw-bnd.nc": "0d6b7f6059937679c3618f553f2985c0d3763bba45f1aef88ab5b955d4c58df8",
}


@unittest.skipUnless(MAC, "a Mac's stand-in")
class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from arhtmodelviewer import backend
        backend.activate("cpu")
        from gpuwm import netcdf_bridge
        from gpuwm.core import rrtmgp
        cls.B, cls.R = netcdf_bridge, rrtmgp

    def setUp(self):
        if self.B.find_netcdf_bin() is not None:
            self.skipTest("ArWen's own program is here")

    def test_values_are_another_readers(self):
        self.assertEqual(set(netcdf_mac.pins()), set(READ_BY_H5PY))
        for name, pin in READ_BY_H5PY.items():
            with self.R._open_table(self.R._table(name)) as table:
                h = hashlib.sha256()
                for k in sorted(table.variables):
                    v = table.variables[k]
                    a = np.asarray(v[...])
                    self.assertIs(type(v), self.B.Variable)
                    self.assertEqual((a.dtype.str, a.shape), ("|S1" if v.is_character else "<f8", v.shape), k)
                    self.assertEqual(v.shape, tuple(len(table.dimensions[d]) for d in v.dimensions), k)
                    self.assertTrue(a.dtype.kind == "S" or np.isfinite(a).all(), k)
                    h.update(f"{k} {a.dtype.str} {a.shape}".encode())
                    h.update(a.tobytes())
                self.assertEqual(h.hexdigest(), pin, name)

    def test_what_arwen_knows_of_them(self):
        from gpuwm.core import preflight
        from gpuwm.ingest.preflight import _RRTMGP_DIMS
        facts = self.R.packaged_table_facts()
        self.assertEqual(preflight._decoded_k_distribution_bytes(), facts["bytes"])
        for kind in ("lw", "sw"):
            t = self.R.load_gas_tables(kind)
            self.assertEqual(list(t.gas_names), facts["gas_names"][kind])
            self.assertEqual((t.ngpt, t.nband), (facts["meta"]["ngpt_" + kind], facts["meta"]["nband_" + kind]))
        for name, dims in _RRTMGP_DIMS.items():
            with self.B.open_dataset(self.R._table(name)) as table:
                self.assertEqual({k: len(table.dimensions[k]) for k in dims}, dict(dims))

    def test_a_table_can_be_read_again_after_it_was_closed(self):
        with self.B.open_dataset(self.R._table("rrtmgp-gas-sw-g224.nc")) as table:
            first = table.variables["temp_ref"][:]
        self.assertEqual(table.variables["temp_ref"][:].tobytes(), first.tobytes())
        self.assertEqual(table.variables["tsi_default"][:].shape, ())

    def test_other_files_are_refused(self):
        own = self.R._table("rrtmgp-clouds-lw-bnd.nc")
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "other.nc"
            shutil.copy(own, other)
            with self.assertRaises(self.B.NetcdfBridgeMissing):          # (no NetCDF reader for everything: ArWen's words)
                self.B.open_dataset(other)
            changed = Path(d) / own.name
            changed.write_bytes(own.read_bytes()[:-1] + b"?")
            with self.assertRaisesRegex(self.B.NetcdfFileError, "SHA-256"):
                self.B.open_dataset(changed)
            with self.assertRaises(FileNotFoundError):
                with mock.patch.object(self.B, "resolve_netcdf_bin", return_value=Path("/nowhere")):
                    self.B.open_dataset(Path(d) / "rrtmgp-gas-lw-g256.nc")

    def test_arwens_program_comes_first(self):
        own = self.R._table("rrtmgp-clouds-lw-bnd.nc")
        with mock.patch.dict(os.environ, {self.B.NETCDF_ENV: "/nowhere/rw_netcdf"}), self.assertRaises(FileNotFoundError):
            self.B.open_dataset(own)
        with mock.patch.object(self.B, "find_netcdf_bin", return_value=Path("/usr/bin/false")):
            with self.assertRaises(self.B.NetcdfDecodeError):             # (it was run)
                self.B.open_dataset(own)

    def test_put_in_once(self):
        now = self.B.open_dataset
        self.assertTrue(netcdf_mac.install())
        self.assertIs(self.B.open_dataset, now)
        self.assertIs(self.R._open_netcdf, now)


class Elsewhere(unittest.TestCase):
    def test_nothing_is_put_in_on_windows_and_linux(self):
        for system in ("win32", "linux"):
            with mock.patch.object(sys, "platform", system):
                self.assertFalse(netcdf_mac.install())


@unittest.skipUnless(MAC, "a Mac's stand-in")
class Storm(unittest.TestCase):
    def test_a_suite_with_this_radiation_steps_on_the_processor(self):
        env = dict(os.environ, ARHTMODELVIEWER_NO_UPDATE="1", ARHTMODELVIEWER_CPU_THREADS="2")
        env.pop("ARHTMODELVIEWER_BACKEND", None)
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "tests" / "suite_storm.py"), "--backend", "cpu", "--suite",
                                "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1", "--grid", "2km", "--size", "24", "--steps", "3", "--out", d],
                               env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            last = np.load(next(Path(d).glob("*.npz")))
            self.assertGreater(last["swdownmin"][-1], 100)                # (18 UTC: the sun is up, and the sky's own radiation is there)
            self.assertGreater(last["glwmin"][-1], 200)


if __name__ == "__main__":
    unittest.main()
