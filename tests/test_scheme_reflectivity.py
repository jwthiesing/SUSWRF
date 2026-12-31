"""The radar reads each microphysics scheme's own reflectivity on the Mac's backends, not the fallback estimate."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import sys, tempfile
from pathlib import Path
import arhtmodelviewer
import cupy as cp
from arhtmodelviewer import radar, sim
mp = int(sys.argv[1])
s = sim.Simulation(dict(radars=[], grid="1km", storms=[dict(x=0, y=0, t0_min=0)], fire=dict(on=False),
                        domain=dict(mode="fixed", size_km=30, size_km_y=30, storm_patches=False),
                        physics=dict(suite="", mp_physics=mp)))
s.run_dir = Path(tempfile.mkdtemp())
s.build()
while not s.engine.patches:
    s.engine.step()
p = s.engine.patches[0]
z = radar._wrf_refl(p.state, p.cfg)
assert z is not None, f"mp {mp}: the fallback estimate"
assert z.shape == p.state.p.shape and bool(cp.isfinite(z).all())
print("own reflectivity")
"""


class SchemeReflectivity(unittest.TestCase):
    def own(self, mp, backend):
        env = dict(os.environ, ARHTMODELVIEWER_BACKEND=backend, ARHTMODELVIEWER_NO_UPDATE="1")
        r = subprocess.run([sys.executable, "-c", CODE, str(mp)], cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=300)
        self.assertIn("own reflectivity", r.stdout, r.stderr[-1500:])

    def test_processor(self):
        for mp in (28, 18):
            with self.subTest(mp=mp):
                self.own(mp, "cpu")

    @unittest.skipUnless(sys.platform == "darwin", "needs a Mac")
    def test_metal(self):
        for mp in (28, 18, 8, 38, 9, 16):
            with self.subTest(mp=mp):
                self.own(mp, "metal")


if __name__ == "__main__":
    unittest.main()
