"""A physics suite on a machine without ArWen's native libraries (a Mac): the switch that lets it through, the tables made here,
and the entries of ArWen's libraries it needs."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SUITE = "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1"
ENTRIES = r'''
import arhtmodelviewer, numpy as np, io
from gpuwm.core import noahmp_libm as L, portable_math as pm
from gpuwm.ingest import host_arrays as ha
from arhtmodelviewer.cpu import hostlib
pm._load = hostlib.library
rng = np.random.RandomState(1)
x = np.concatenate([rng.randint(0, 2 ** 32, 3000, np.uint64).astype('u4').view('f4'), rng.uniform(-110, 95, 3000).astype('f4'),
                    np.array([0, -0., 1, np.inf, -np.inf, np.nan, 88, 89, -103.97, -104, -150, 1e-45, 1e-40], 'f4')])
y = rng.uniform(-8, 8, x.size).astype('f4'); y[:50] = rng.randint(-5, 6, 50)
def same(got, want):                                      # ArWen's own transcription of glibc, a value at a time
    want = np.array(want, 'f4'); nan = np.isnan(want)
    assert got.dtype == np.float32 and (np.isnan(got) == nan).all() and (got.view('u4') == want.view('u4'))[~nan].all()
with np.errstate(all='ignore'):
    same(L.logf_array(x), [L.logf(v) for v in x]); same(L.expf_array(x), [L.expf(v) for v in x])
    same(L.powf_array(x, y), [L.powf(a, b) for a, b in zip(x, y)]); same(L.powf_array(x, .286), [L.powf(a, np.float32(.286)) for a in x])
from gpuwm.core import rrtmgp
one = rrtmgp._host_expf; hostlib.whole_fields(); q = x[3000:6000].reshape(50, 60)
assert rrtmgp._host_expf is not one and rrtmgp._host_expf(q).tobytes() == one(q).tobytes()
a = np.asfortranarray(rng.randn(70, 80, 90)); b = a.copy(order='F'); assert ha.same_bytes(a, b)
b[-1, -1, -1] += 1; assert not ha.same_bytes(a, b) and ha.same_bytes(ha.duplicate(b), b)
from gpuwm.io import npfiles
f = io.BytesIO(); np.savez(f, p=a, q=np.arange(5))
with npfiles.load(io.BytesIO(f.getvalue()), allow_pickle=False) as z: assert (z['p'] == a).all() and (z['q'] == np.arange(5)).all() and 'p' in z
f = io.BytesIO(); np.savez(f, o=np.array([{}], dtype=object))
try: npfiles.load(io.BytesIO(f.getvalue()))['o']
except Exception: pass
else: raise AssertionError('a pickle was read')
print('fine')
'''
INDEX = r'''
import arhtmodelviewer, numpy as np, cupy as cp
m = cp.RawModule(code="""
template <class T = void> struct None {};
template <class T> __device__ void body(float* out, int n, const T t = None<>{}) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = i + 1; }
extern "C" __global__ void fill(float* out, int n) { body<None<>>(out, n); }
""")
out = cp.zeros(5000, 'f4'); m.get_function('fill')((157,), (32,), (out, np.int32(5000)))
assert (out == np.arange(5000) + 1).all()
print('fine')
'''


def run(code, **env):
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "ARHTMODELVIEWER_BACKEND": "cpu", "ARHTMODELVIEWER_CPU_THREADS": "2", **env})


class RecordTables(unittest.TestCase):
    """wrf_tables_mac: Fortran's records without ArWen's library."""

    def test_read(self):
        import hashlib
        import numpy as np
        from arhtmodelviewer import wrf_tables_mac as W
        x = np.random.default_rng(1).normal(size=(40, 6)).astype("f4")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.bin"
            for order in "<>":
                r = np.empty((40, 8), order + "u4"); r[:, 0] = r[:, -1] = 24; r[:, 1:-1] = x.astype(order + "f4").view(order + "u4")
                p.write_bytes(r.tobytes()); sha = hashlib.sha256(p.read_bytes()).hexdigest()
                got = W.read_f32_records(p, sha256=sha, count=40, values=6)
                self.assertEqual((got.dtype, got.tobytes()), (np.dtype("f4"), x.tobytes()))
                for how in (dict(sha256="0" * 64, count=40, values=6), dict(sha256=sha, count=39, values=6), dict(sha256=sha, count=64, values=3)):
                    with self.assertRaises(ValueError):
                        W.read_f32_records(p, **how)


class Switch(unittest.TestCase):
    """Which suites a machine runs."""

    def ask(self, name, tables, env, platform="darwin", mp=28, suite=SUITE, cam=True):
        from arhtmodelviewer import backend, environment, sim
        from arhtmodelviewer.cpu import hostlib
        environment.physics_suites()                       # what it imports is imported under the machine's own platform
        s = sim.Simulation.__new__(sim.Simulation)
        s.notes = []
        # whole_fields changes gpuwm for the rest of the process: here only whether it is asked for (OnAMac.test_entries runs it)
        with mock.patch.object(hostlib, "whole_fields") as self.whole, mock.patch.object(backend, "NAME", name), mock.patch.object(sim.Simulation, "_thompson_tables", staticmethod(lambda: tables)), \
                mock.patch.object(sim.Simulation, "_cam_tables", staticmethod(lambda: cam)), \
                mock.patch.object(sys, "platform", platform), mock.patch.dict(os.environ, {"ARHTMODELVIEWER_TEST_SUITES": env}):
            return s._suite({"suite": suite}), s._microphysics({"mp_physics": mp}), " ".join(s.notes)

    def test_a_mac_runs_it(self):
        for name in ("cpu", "metal"):
            for env in ("", "0", "1"):
                self.assertEqual(self.ask(name, True, env), (SUITE, 28, ""))
                self.whole.assert_called_once_with()
                suite, mp, notes = self.ask(name, False, env)
                self.assertEqual((suite, mp), (None, 9))      # (Thompson where its tables are made)
                self.assertIn("maketables", notes)
                self.whole.assert_not_called()

    def test_not_without_its_files(self):
        """TEMPO's on no Mac; CAM radiation's where its tables are."""
        cam, tempo = "thompson-mp8-ysu-mm5-noah-cam3-v1", next(s["id"] for s in self.suites() if s["mp_physics"] == 900)
        for name in ("cpu", "metal"):
            self.assertEqual(self.ask(name, True, "", suite=cam)[0], cam)
            suite, _, notes = self.ask(name, True, "", suite=cam, cam=False)
            self.assertIsNone(suite)
            self.assertIn("cam3_mac", notes)
            suite, _, notes = self.ask(name, True, "", suite=tempo)
            self.assertIsNone(suite)
            self.assertIn("not available on a Mac", notes)

    @staticmethod
    def suites(menu=False):
        from arhtmodelviewer import environment
        return environment.physics_suites(menu)

    def test_menu(self):
        whole = {}
        for platform in ("darwin", "win32"):
            with mock.patch.object(sys, "platform", platform):
                whole[platform] = {s["id"]: s["mp_physics"] for s in self.suites(menu=True)}
        self.assertEqual({k for k, mp in whole["win32"].items() if mp != 900}, set(whole["darwin"]))
        self.assertIn(900, whole["win32"].values())

    def test_other_processors_keep_the_core(self):
        """Windows and Linux without a graphics card: not tested there."""
        for platform in ("win32", "linux"):
            suite, _, notes = self.ask("cpu", True, "", platform=platform)
            self.assertIsNone(suite)
            self.assertIn("not tested", notes)

    def test_microphysics_a_mac_cannot_start(self):
        """Tables or a library that are not made for a Mac: another scheme and a word about it, not a run that stops."""
        for name in ("cpu", "metal"):
            for mp in (900,):
                _, got, notes = self.ask(name, True, "", mp=mp)
                self.assertEqual(got, 9)
                self.assertIn("not available on a Mac", notes)
            for mp in (9, 10, 18, 50, 51, 52, 53):
                _, got, notes = self.ask(name, True, "", mp=mp)
                self.assertEqual(got, mp)
                self.assertNotIn("not available", notes)
        self.assertEqual(self.ask("cuda", True, "", "win32", mp=900)[1:], (900, ""))

    def test_hail_tables_are_made_once(self):
        from arhtmodelviewer import sim
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GPUWM_THOMPSON_HAIL_TABLE_ROOT": d}), mock.patch.object(subprocess, "run") as run:
            run.return_value.returncode = 1
            _, got, notes = self.ask("metal", True, "", mp=38)
            self.assertEqual(got, 9)
            self.assertIn("could not be made", notes)
            self.assertEqual(run.call_args.args[0][-2:], ["arhtmodelviewer.maketables", "--hail"])
            run.reset_mock()
            (Path(d) / "qr_acr_qg_mp38V1.dat").touch()
            _, got, notes = self.ask("metal", True, "", mp=38)
            self.assertEqual((got, "could not be made" in notes), (38, False))
            run.assert_not_called()

    def test_ishmael_needs_its_tables(self):
        from arhtmodelviewer.environment import microphysics_menu
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GPUWM_ISHMAEL_TABLE_ROOT": d}):
            for there in (False, True):
                _, got, notes = self.ask("metal", True, "", mp=55)
                self.assertEqual((got, "not available on a Mac" in notes), (55, False) if there else (9, True))
                self.assertEqual(55 in [m["id"] for m in microphysics_menu(True)[0]], there)
                for n in ("gamma-tab", "qi-qc", "qi-qr"):
                    (Path(d) / f"ishmael-{n}.bin").touch()

    def test_microphysics_apples_gpu_refuses(self):
        for mp in (2, 24, 50, 51, 52, 53):
            _, got, notes = self.ask("metal", True, "", mp=mp)
            self.assertEqual(got, mp)
            self.assertEqual("cannot run on a Mac's GPU" in notes, mp == 24)
            self.assertNotIn("cannot run", self.ask("cpu", True, "", mp=mp)[2])
            self.assertEqual(self.ask("cuda", True, "", "win32", mp=mp)[1:], (mp, ""))

    def test_the_menu_says_so(self):
        from arhtmodelviewer.environment import MICROPHYSICS, MICROPHYSICS_MENU, microphysics_menu, mp_not_on_this_mac
        menu, old = ({m["id"]: m["label"] for m in x} for x in microphysics_menu(True))
        self.assertEqual(set(menu) | set(old), set(MICROPHYSICS))
        self.assertEqual(set(menu), set(MICROPHYSICS_MENU) - set(mp_not_on_this_mac()))
        for k, label in old.items():                                        # (a setup made on another machine)
            self.assertEqual("not on a Mac" in label, k in mp_not_on_this_mac())
        for k, label in {**menu, **old}.items():
            self.assertEqual("cannot run on a Mac's GPU" in label, k == 24)
        elsewhere = microphysics_menu(False)[0]
        self.assertEqual([m["id"] for m in elsewhere], list(MICROPHYSICS_MENU))
        self.assertTrue(all(m["label"].startswith(MICROPHYSICS[m["id"]]) for m in elsewhere))

    def test_every_choice_has_a_speed(self):
        """The menus' speeds (tests/mac_speeds.py): one for each choice, and words for every kernel the processor runs."""
        import json
        from arhtmodelviewer import environment as E
        raw = json.loads((ROOT / "arhtmodelviewer" / "metal" / "speeds.json").read_text())
        self.assertEqual({int(k) for k in raw["core"]}, set(E.MICROPHYSICS) - set(E.MP_NOT_ON_MAC))
        with mock.patch.object(sys, "platform", "darwin"):
            suites = E.physics_suites(menu=True)
        self.assertEqual(set(raw["suites"]), {s["id"] for s in suites})
        self.assertEqual(set(raw["suites_3km"]), {s["id"] for s in suites if (s["components"].get("cumulus") or "off") != "off"})
        known = E.MAC_CPU_SMALL + tuple(start for start, _ in E.MAC_CPU_PARTS)
        self.assertEqual([k for g in ("core", "suites", "suites_3km") for v in raw[g].values() for k in v["cpu"] if not k.startswith(known)], [])
        said = E.mac_speeds()
        self.assertEqual([k for k, v in said["core"].items() if v["cpu"]], [str(k) for k in E.MP_NOT_ON_METAL])
        for k, v in said["suites"].items():
            self.assertEqual("the Noah soil model" in v["cpu"], "-noah-" in k, k)
        for k, v in said["suites_3km"].items():
            self.assertEqual(any("cumulus" in w for w in v["cpu"]), "ntiedtke" not in k, k)

    def test_elsewhere_as_before(self):
        self.assertEqual(self.ask("cuda", True, "", "win32"), (SUITE, 28, ""))
        self.whole.assert_not_called()
        self.assertEqual(self.ask("cpu", True, "", "win32")[:2], (None, 28))
        self.assertIn("Setup.cmd", self.ask("cuda", False, "", "win32")[2])


class Tables(unittest.TestCase):
    """maketables.ensure, with small files in place of the tables."""

    def setUp(self):
        from arhtmodelviewer import maketables
        self.m = maketables
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tables" / "thompson"
        p = mock.patch.object(maketables, "fault", lambda d: None if (d / "freezeH2O.dat").is_file() and
                              (d / "freezeH2O.dat").read_text() == "right" else "wrong")
        p.start()
        self.addCleanup(p.stop)

    def make(self, text="right"):
        return lambda work: (work / "freezeH2O.dat").write_text(text)

    def left(self):
        return sorted(p.name for p in self.root.parent.iterdir() if p.name != ".thompson.lock")

    def test_made_once(self):
        self.assertTrue(self.m.ensure(self.root, self.make()))
        self.assertFalse(self.m.ensure(self.root, lambda work: self.fail("made again")))
        self.assertEqual(self.left(), ["thompson"])

    def test_a_wrong_set_is_not_installed(self):
        with self.assertRaises(RuntimeError):
            self.m.ensure(self.root, self.make("wrong"))
        self.assertEqual(self.left(), [])

    def test_stopped_and_run_again(self):
        def stop(work):
            (work / "freezeH2O.dat").write_text("ri")
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.m.ensure(self.root, stop)
        self.assertEqual(self.left(), [])
        (self.root.parent / f".thompson{self.m.WORK}killed").mkdir()           # (a killed process cleans nothing up)
        self.assertTrue(self.m.ensure(self.root, self.make()))
        self.assertEqual(self.left(), ["thompson"])

    def test_damaged_is_made_again_and_other_files_stay(self):
        self.root.mkdir(parents=True)
        (self.root / "freezeH2O.dat").write_text("damaged")
        self.assertTrue(self.m.ensure(self.root, self.make()))
        (self.root / "freezeH2O.dat").write_text("damaged")
        (self.root / "mine.txt").write_text("x")
        with self.assertRaises(RuntimeError):
            self.m.ensure(self.root, self.make())
        self.assertEqual((self.root / "mine.txt").read_text(), "x")


@unittest.skipUnless(sys.platform == "darwin", "a Mac's own launches and entries")
class OnAMac(unittest.TestCase):
    def fine(self, r):
        self.assertIn("fine", r.stdout, r.stderr[-3000:])

    def test_entries(self):
        self.fine(run(ENTRIES))

    def test_index_in_a_helper_with_a_braced_default(self):
        self.fine(run(INDEX))

    def test_the_default_suite_steps(self):
        from arhtmodelviewer import maketables
        if maketables.fault(maketables.root()):
            self.skipTest("the Thompson tables are not made: python -m arhtmodelviewer.maketables")
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([sys.executable, "tests/suite_storm.py", "--size", "24", "--steps", "2", "--out", out], cwd=ROOT,
                               capture_output=True, text=True, timeout=900, env={**os.environ, "ARHTMODELVIEWER_CPU_THREADS": "2"})
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        self.fine(r)


if __name__ == "__main__":
    unittest.main()
