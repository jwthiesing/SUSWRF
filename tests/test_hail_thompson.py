"""Thompson with 2-moment graupel and hail (mp_physics 38) on a machine that makes its own tables: the kernels that share a
name with a helper, which kept it from compiling for the processor, its lookup tables, and a few steps of a storm."""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
# as ArWen's thompson_aa_hail_graupel_entry: CUDA tells the two apart by their parameters; the helper reads the thread's index
SHARED = r'''
import arhtmodelviewer, numpy as np, cupy as cp
m = cp.RawModule(code="""
__device__ __forceinline__ void put(float& x, float add) { x = threadIdx.x + 1000.0f * blockIdx.x + add; }
extern "C" __global__ void put(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) put(out[i], 0.5f); }
extern "C" __global__ void other(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) put(out[i], 0.25f); }
""")
i = np.arange(5000)
for name, add in (('put', .5), ('other', .25)):
    out = cp.zeros(5000, 'f4'); m.get_function(name)((157,), (32,), (out, np.int32(5000)))
    assert (out == (i % 32 + 1000 * (i // 32) + add).astype('f4')).all(), name
print('fine')
'''


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=900,
                          env={**os.environ, "ARHTMODELVIEWER_BACKEND": "cpu", "ARHTMODELVIEWER_CPU_THREADS": "2"})


class SharedNames(unittest.TestCase):
    TEXT = ("__device__ void f(float& x) { x = 1; }\n"
            'extern "C" __global__ void f(float* a) { if (a) { f(a[0]); } }\n'
            'extern "C" __global__ void g(float* a) { f(a[1]); }\n')

    def test_only_the_kernel_gets_another_name(self):
        import arhtmodelviewer  # noqa: F401
        from arhtmodelviewer.cpu import kernels as K
        self.assertEqual(K._shared_names(self.TEXT, ["f", "g"]), ["f"])
        out = K._renamed(self.TEXT, ["f"])
        self.assertEqual(out.replace(K._own_name("f"), "f"), self.TEXT)
        self.assertEqual(re.findall(r"__global__ void (\w+)", out), [K._own_name("f"), "g"])
        self.assertEqual(out.count(K._own_name("f")), 1)

    def test_other_modules_stay_as_they_were(self):
        import arhtmodelviewer  # noqa: F401
        from arhtmodelviewer.cpu import kernels as K
        self.assertEqual(K._shared_names(self.TEXT.replace("void f(float& x)", "void h(float& x)"), ["f", "g"]), [])
        self.assertEqual(K._shared_names(self.TEXT, []), [])

    @unittest.skipUnless(sys.platform == "darwin", "a Mac's own launches")
    def test_both_kernels_run(self):
        r = run("-c", SHARED)
        self.assertIn("fine", r.stdout, r.stderr[-3000:])


class HailTables(unittest.TestCase):
    """maketables.ensure_hail with small files in place of ArWen's generator."""

    def setUp(self):
        import arhtmodelviewer  # noqa: F401
        from arhtmodelviewer import maketables
        from gpuwm import table_kernels
        from gpuwm.core import thompson_contract as tc
        import hashlib
        self.m = maketables
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.classic, self.hail = Path(tmp.name) / "thompson", Path(tmp.name) / "hail"
        self.classic.mkdir()
        self.bytes = {a.filename: a.filename.encode() * 9 for a in tc.HAIL_TABLE_ASSETS}
        pins = tuple(tc.TableAsset(n, len(b), hashlib.sha256(b).hexdigest()) for n, b in self.bytes.items())
        self.made = []

        def build(name, folder):
            self.made.append(name)
            for n, b in self.bytes.items():
                (Path(folder) / n).write_bytes(b)
        for p in (mock.patch.object(tc, "HAIL_TABLE_ASSETS", pins), mock.patch.object(table_kernels, "build", build),
                  mock.patch.dict(os.environ, GPUWM_THOMPSON_TABLE_ROOT=str(self.classic), GPUWM_THOMPSON_HAIL_TABLE_ROOT=str(self.hail))):
            p.start()
            self.addCleanup(p.stop)

    def test_made_once_and_shared_with_the_classic_set(self):
        (self.classic / "freezeH2O.dat").write_bytes(self.bytes["freezeH2O.dat"])
        (self.classic / "qr_acr_qsV2.dat").write_bytes(b"another build's")
        self.assertTrue(self.m.ensure_hail())
        self.assertFalse(self.m.ensure_hail())
        self.assertEqual(self.made, ["wrf_461_hail"])
        self.assertEqual({p.name: p.read_bytes() for p in self.hail.iterdir()}, self.bytes)
        same = {n: (self.hail / n).stat().st_ino == (self.classic / n).stat().st_ino for n in ("freezeH2O.dat", "qr_acr_qsV2.dat")}
        self.assertEqual(same, {"freezeH2O.dat": True, "qr_acr_qsV2.dat": False})
        self.assertEqual((self.classic / "qr_acr_qsV2.dat").read_bytes(), b"another build's")

    def test_other_bytes_are_never_installed(self):
        self.bytes["qr_acr_qg_mp38V1.dat"] = b"x" * len(self.bytes["qr_acr_qg_mp38V1.dat"])
        with self.assertRaises(RuntimeError):
            self.m.ensure_hail()
        self.assertFalse(self.hail.exists())


class Aerosols(unittest.TestCase):
    def test_its_aerosols_are_set_at_the_start(self):
        """ArWen's physics driver fills them; without it 38 ran with none, and with a fifth of 28's cloud drops."""
        import arhtmodelviewer  # noqa: F401
        from types import SimpleNamespace
        from arhtmodelviewer.environment import Environment
        with mock.patch("gpuwm.core.physics_inventory.physics_enabled", lambda cfg: False):
            need = {mp: Environment.needs_driver(None, SimpleNamespace(mp_physics=mp)) for mp in (8, 9, 28, 38)}
        self.assertEqual(need, {8: False, 9: False, 28: True, 38: True})


@unittest.skipUnless(sys.platform == "darwin", "a Mac's own run")
class Storm(unittest.TestCase):
    def test_the_scheme_steps(self):
        import arhtmodelviewer  # noqa: F401
        from arhtmodelviewer import maketables
        if maketables.hail_fault(maketables.hail_root()) or maketables.fault(maketables.root()):
            self.skipTest("the tables are not made: python -m arhtmodelviewer.maketables, and with --hail")
        with tempfile.TemporaryDirectory() as out:
            r = run("tests/suite_storm.py", "--suite", "", "--mp", "38", "--grid", "2km", "--size", "24", "--steps", "2", "--out", out)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        self.assertIn("fine", r.stdout)


if __name__ == "__main__":
    unittest.main()
