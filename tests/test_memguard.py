"""No test can fill the computer's memory (arhtmodelviewer/memguard.py): it ends itself first, and the heavy ones take turns."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = sys.modules["arhtmodelviewer_memguard"]
# 64 MB at a time, touched, far past the limit of 0.5 GB but never past 3
FILL = "\nimport time\nkept = []\nfor i in range(48):\n    kept.append(bytearray(b'x') * (1 << 26)); time.sleep(0.03)\nprint('NOT STOPPED')\n"


def python(code, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("ARHT_MEMORY_GUARD", "ARHT_HEAVY_TURN")}
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=dict(e, ARHTMODELVIEWER_NO_UPDATE="1", **env),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class MemoryLimit(unittest.TestCase):
    def stopped(self, code, **env):
        p = python(code, ARHT_MEMORY_GB="0.5", **env)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, G.ENDED, out + err)
        self.assertIn("STOPPED to keep this computer running", err)
        self.assertNotIn("NOT STOPPED", out)

    def test_this_one_is_watched(self):
        self.assertIn("limit", G._ON)
        self.assertGreater(G.used_gb(), 0.0)
        self.assertTrue(0.0 < G.free_share() <= 1.0)

    def test_a_test_that_grows_ends_itself(self):
        self.stopped("import tests" + FILL)

    def test_so_does_a_process_a_test_starts(self):
        self.stopped("import arhtmodelviewer" + FILL, ARHT_MEMORY_GUARD="1")

    def test_the_app_itself_has_no_limit(self):
        p = python("import arhtmodelviewer, sys; print('limit' in arhtmodelviewer.memguard._ON)", ARHT_MEMORY_GB="0.001")
        self.assertEqual(p.communicate(timeout=60)[0].strip(), "False")

    def test_when_the_computer_runs_short(self):
        self.assertEqual(G.why_end(2.0, 16.0, 0.5), "")
        self.assertIn("16.0 GB", G.why_end(16.1, 16.0, 0.9))
        self.assertIn("left", G.why_end(2.0, 16.0, 0.05))            # (whoever fills it)
        self.assertEqual(G.why_end(0.2, 16.0, 0.05), "")             # (too small to be the one)

    def test_heavy_ones_take_turns(self):
        code = "import tests, sys, time\nwith sys.modules['arhtmodelviewer_memguard'].turn(lambda x: None):\n    a = time.time(); time.sleep(0.5); print(a, time.time())"
        got = sorted([float(v) for v in p.communicate(timeout=120)[0].split()] for p in [python(code, TMPDIR=str(self.tmp), TEMP=str(self.tmp)) for _ in range(3)])
        for one, two in zip(got, got[1:]):
            self.assertLessEqual(one[1], two[0])

    def test_a_heavy_script_waits_by_itself(self):
        folder = Path(self.tmp) / "tests"
        folder.mkdir()
        (folder / "storm.py").write_text(f"import sys, time\nsys.path.insert(0, {str(ROOT)!r})\nimport arhtmodelviewer\n"
                                         "a = time.time(); time.sleep(0.5); print('limit' in arhtmodelviewer.memguard._ON, a, time.time())")
        env = {k: v for k, v in os.environ.items() if k not in ("ARHT_MEMORY_GUARD", "ARHT_HEAVY_TURN")}
        env.update(TMPDIR=self.tmp, TEMP=self.tmp, ARHTMODELVIEWER_NO_UPDATE="1")
        ps = [subprocess.Popen([sys.executable, str(folder / "storm.py")], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) for _ in range(2)]
        a, b = sorted((p.communicate(timeout=120)[0].split() for p in ps), key=lambda r: float(r[1]))
        self.assertEqual((a[0], b[0]), ("True", "True"))
        self.assertLessEqual(float(a[2]), float(b[1]))

    def setUp(self):
        import tempfile
        d = tempfile.TemporaryDirectory()                            # (its own lock: a heavy test may be running)
        self.addCleanup(d.cleanup)
        self.tmp = d.name


if __name__ == "__main__":
    unittest.main()
