"""The CPU backend's CuPy stand-in with what ArWen 3.1 asks of it (in its own process: the backend is chosen once)."""
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import arhtmodelviewer, numpy as np, cupy as cp
from gpuwm.core import device_cache
from gpuwm.core.kernels import get_kernel
device_cache._install_prebuilt_images()                 # NVIDIA's ready-made kernels: nothing to do here
# a table of addresses passed by value as an array of one struct (gpuwm.core.dycore._prepare_bookkeeping)
a, b = cp.arange(1000, dtype=cp.float32), cp.zeros(1000, dtype=cp.float32)
rows = np.zeros((64, 3), dtype=np.uint64)
rows[0] = a.data.ptr, b.data.ptr, a.size
get_kernel("rk_bookkeeping", "rk_copy_words")((2, 1), (128,), (rows.reshape(-1).view(np.dtype(("V", rows.nbytes))),))
assert (a == b).all()
# single letters are placeholders, V too
k = cp.ElementwiseKernel("T x, V y", "T z", "z = x + y", "add_v")
assert float(k(a, b)[3]) == 6.0
rt = cp.cuda.runtime
rt.memcpyAsync(b.data.ptr, a[1:].data.ptr, 40, rt.memcpyHostToDevice, 0)
assert float(b[0]) == 1.0
print("fine")
"""


@unittest.skipUnless(importlib.util.find_spec("ziglang") or sys.platform == "darwin", "the CPU backend's compiler is not installed")
class CpuBackend(unittest.TestCase):
    def test_what_arwen_asks_of_the_stand_in(self):
        r = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, ARHTMODELVIEWER_BACKEND="cpu"))
        self.assertIn("fine", r.stdout, r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
