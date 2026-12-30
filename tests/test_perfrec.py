"""Chase mode's performance recorder (arhtmodelviewer/perfrec.py): what is written, who may write it, and the reader."""
import http.client
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from arhtmodelviewer import perfrec, server

ROOT = Path(__file__).resolve().parents[1]


def read(folder, name):
    return [json.loads(x) for x in (Path(folder) / f"{name}.jsonl").read_text().splitlines()]


def fake_sim(**kw):
    grid = NS(grid=NS(dx=1000.0))
    eng = NS(t=120.0, nstep=40, dt=3.0, step_seconds=0.5, env=grid, patches=[1], zooms=[NS(chain=[NS(env=NS(grid=NS(dx=37.0)))], size_km=4.0)],
             total_cells=lambda: 1000, nest_patches=lambda: [NS(env=NS(grid=NS(dx=111.0)))])
    return NS(**dict(dict(run_id="20260101-000000", status="running", engine=eng, settings={"speed_limit": 1}, rt_lag=0.4,
                          real_speed=lambda: 0.98, ra_on=lambda: True, display_t=lambda: 118.0, lock=NS(waiting=2)), **kw))


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rec = perfrec.Recorder(self.tmp, sim=fake_sim, every=0.05)

    def tearDown(self):
        self.rec.stop()
        shutil.rmtree(self.tmp)

    def batch(self, n, lines=(), **kw):
        return self.rec.add(dict({"id": self.rec.id, "pg": "abc", "n": n, "sent": 1000.0 * n, "lines": list(lines)}, **kw))

    def test_a_second_of_the_server(self):
        self.rec.start()
        self.rec.timed("/api/volume?far=1&x0=2", lambda: time.sleep(0.01))
        self.rec.lock_wait("volume", 0.2, 0.05)
        time.sleep(0.3)
        self.rec.stop()
        rows = read(self.rec.dir, "server")
        self.assertEqual((rows[0]["k"], rows[-1]["k"], rows[-1]["why"]), ("start", "end", "stopped"))
        v = [r for r in rows if r["k"] == "v"]
        self.assertGreaterEqual(len(v), 3)
        for k, want in dict(mt=120.0, n=40, step=500.0, x=0.98, lag=0.4, ahead=2.0, nests=[111.0], zooms=[[37.0, 4.0]], waiting=2).items():
            self.assertEqual(v[0][k], want, k)
        self.assertGreater(v[0]["mem"]["server"][0], 10)
        req = [r["req"]["volume far"] for r in v if "volume far" in r["req"]]
        self.assertEqual(len(req), 1)
        self.assertGreaterEqual(req[0][2], 10)
        self.assertEqual([r["lock"]["volume"][2] for r in v if "lock" in r], [200.0])

    def test_no_run_or_one_that_changes_is_no_error(self):
        self.assertEqual(perfrec.model_state(None), {})
        self.assertEqual(perfrec.model_state(fake_sim(engine=None)), {"run": "20260101-000000", "status": "running"})
        s = fake_sim(real_speed=lambda: 1 / 0)
        s.engine.zooms = [NS(chain=[])]
        d = perfrec.model_state(s)
        self.assertNotIn("x", d)
        self.assertEqual(d["n"], 40)

    def test_batches_once_each_and_only_plain_values(self):
        self.rec.start()
        self.batch(1, [{"k": "s", "t": 1, "f": [160, 170]}, {"k": "chat", "x": 1}, "no", {"k": "ev", "e": "<b>\"hi\"\n" + "x" * 500, "n": float("nan")}])
        self.batch(3)
        self.batch(2, [{"k": "s", "t": 2, "f": [1]}])       # (a later one overtook it)
        self.batch(1, [{"k": "s", "t": 1, "f": [160, 170]}])
        p = read(self.rec.dir, "page")
        self.assertEqual([d["k"] for d in p], ["b", "s", "ev", "b", "b", "s"])
        self.assertTrue(p[2]["e"].startswith("bhix"))
        self.assertLessEqual(len(p[2]["e"]), 90)
        self.assertIsNone(p[2]["n"])

    def test_size_cap(self):
        self.rec.max_mb = 0.02
        self.rec.start()
        line = {"k": "s", "t": 1, "f": [160] * 60}
        for n in range(1, 200):
            r = self.batch(n, [line] * 3)
            if not r["on"]:
                break
        self.assertFalse(r["on"])
        self.assertLess(sum(p.stat().st_size for p in self.rec.dir.iterdir()), 0.02 * 2 ** 20 + 1000)
        self.assertEqual(read(self.rec.dir, "server")[-1]["why"], "size cap")
        self.assertFalse(self.batch(300, [line])["on"])           # and it stays ended
        self.assertFalse(self.rec.on)

    def test_goes_on_after_the_server_was_started_again(self):
        self.rec.start()
        self.batch(1, [{"k": "s", "t": 1, "f": [160]}])
        # the process is gone in the middle of a line
        d, name = self.rec.dir, self.rec.id
        self.rec.on = False
        self.rec.wake.set()
        for f in self.rec.files.values():
            f.close()
        with open(d / "page.jsonl", "ab") as f:
            f.write(b'{"k":"s","t":2,"f":[16')
        new = perfrec.Recorder(self.tmp, sim=lambda: None, every=9)
        self.assertFalse(new.add({"id": "../evil", "pg": "abc", "n": 2})["on"])
        self.assertFalse(new.add({"id": "20200101-000000", "pg": "abc", "n": 2})["on"])
        self.assertTrue(new.add({"id": name, "pg": "abc", "n": 2, "sent": 5.0, "lines": [{"k": "s", "t": 3, "f": [170]}]})["on"])
        new.stop()
        got, bad = perfrec._lines(d / "page.jsonl")
        self.assertEqual(([x["k"] for x in got], bad), (["b", "s", "b", "s"], 1))
        self.assertFalse(new.add({"id": name, "pg": "abc", "n": 3})["on"])       # (stopped by hand: over)

    def test_ends_when_the_page_is_gone(self):
        self.addCleanup(setattr, perfrec, "PAGE_LEFT", perfrec.PAGE_LEFT)
        perfrec.PAGE_LEFT = 0.1
        self.rec.start()
        self.batch(1, bye=1)
        t0 = time.time()
        while self.rec.on and time.time() - t0 < 5:
            time.sleep(0.02)
        self.assertEqual(read(self.rec.dir, "server")[-1]["why"], "page gone")

    @unittest.skipUnless(os.sys.platform == "darwin", "macOS")
    def test_what_the_mac_tells(self):
        s = perfrec.System()
        d = s.pressure()
        self.assertIn(d["heat"], range(5))
        self.assertIn(d["press"], (1, 2, 4))
        self.assertGreaterEqual(d["swap"], 0)
        a = s.process(os.getpid())
        t0 = time.process_time()
        while time.process_time() - t0 < 0.1:
            pass
        self.assertAlmostEqual(s.process(os.getpid())[1] - a[1], 0.1, delta=0.05)
        self.assertIsNone(s.process(1 << 22))
        self.assertGreater(s.machine()["gb"], 1)


class Reader(unittest.TestCase):
    T = 1_800_000_000_000

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def write(self, minutes=10, end=True):
        """30 fps falling to 20, with a stutter for a known cause at 5:00, a model step of 3 s at 7:00 and heat from 8:00;
        the page's clock 7 s behind the server's."""
        server_, page = [{"k": "start", "t": self.T, "backend": "metal", "os": "darwin", "gb": 48}], [{"k": "b", "pg": "a", "n": 1, "t": self.T, "sent": self.T - 7000}, {"k": "start", "t": self.T - 7000, "gpu": "Apple M2"}]
        for i in range(60 * minutes):
            t = self.T + 1000 * i
            heat = {"heat": 2} if i >= 480 else {"heat": 0}
            server_.append({"k": "v", "t": t, "status": "running", "n": i, "mt": i, "x": 1.0, "step": 3000 if i == 420 else 400, "lag": 0,
                            "mem": {"server": [2000 + 5 * i, i]}, "req": {"volume": [1, 30.0, 900.0 if i == 420 else 40.0]}, "press": 1, "swap": 0, **heat})
            s = {"k": "s", "t": t - 7000, "f": [333] * 30 if i < 300 else [500] * 20, "cpu": [5, 9], "over": 60, "gpu": 20}
            if i == 300:
                s.update(f=[333] * 10 + [2500] + [333] * 12, slow=[[10, 6.0, {"volume": 20, "shader": 190.0}, ["resize"]]])
            page += [{"k": "b", "pg": "a", "n": i + 2, "t": t + 1000 + i % 7, "sent": t - 6000}, s]
        if end:
            server_.append({"k": "end", "t": self.T + 60000 * minutes, "why": "stopped"})
        for n, rows in (("server", server_), ("page", page)):
            (self.tmp / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_report(self):
        self.write()
        R = perfrec.load(self.tmp)
        s = [e for e in R["events"] if e["k"] == "s"]
        self.assertAlmostEqual(s[100]["t"], self.T + 100000, delta=1)          # onto the server's clock
        text = perfrec.report(self.tmp)
        worst = text.split("WORST MOMENTS")[1].split("LONGEST MODEL")[0]
        first = worst.splitlines()[1:4]
        self.assertIn("250 ms", first[0])
        self.assertIn("+5.0 min", first[0])
        self.assertIn("shaders were being compiled (190 ms)", first[1])
        self.assertIn("nothing unusual", first[2])
        step = text.split("LONGEST MODEL STEPS")[1].splitlines()[1]
        self.assertIn("+7.0 min", step)
        self.assertIn("request volume took 900 ms", step)
        warn = text.split("WARNINGS")[1]
        for w in ("frame rate fell from 30 to 20", "server memory grew", "throttling in 20 %"):
            self.assertIn(w, warn)
        self.assertNotIn("nan", text)
        self.assertNotIn("could not be read", warn)

    def test_cut_off_empty_and_missing(self):
        self.write(minutes=2, end=False)
        p = self.tmp / "page.jsonl"
        p.write_bytes(p.read_bytes()[:-25])
        text = perfrec.report(self.tmp)
        self.assertIn("1 lines could not be read", text)
        self.assertIn("no end was written", text)
        p.unlink()
        self.assertIn("FRAMES: none recorded", perfrec.report(self.tmp))
        (self.tmp / "server.jsonl").write_bytes(b"\x00\xff{")
        self.assertIn("nothing recorded", perfrec.report(self.tmp))

    def test_hidden_and_asleep_are_no_stutters(self):
        self.write(minutes=2)
        page = read(self.tmp, "page")
        page += [{"k": "b", "pg": "a", "n": 999, "t": self.T + 200000, "sent": self.T + 193000}, {"k": "hid", "t": self.T + 113000}, {"k": "vis", "t": self.T + 173000}]
        (self.tmp / "page.jsonl").write_text("".join(json.dumps(r) + "\n" for r in page))
        self.assertIn("tab hidden 1 times, 60 s", perfrec.report(self.tmp))

    def test_from_the_page_code_to_the_report(self):
        if not shutil.which("node"):
            self.skipTest("no Node")
        out = self.tmp / "batches.json"
        subprocess.run(["node", str(ROOT / "tests/perfrec.cjs"), str(out)], check=True, capture_output=True, timeout=60)
        rec = perfrec.Recorder(self.tmp / "perf", sim=fake_sim, every=9)
        rec.start()
        for b in json.loads(out.read_text()):
            rec.add(dict(b, id=rec.id))
        rec.stop()
        R = perfrec.load(rec.dir)
        f = perfrec._frames(R["events"])
        self.assertEqual(R["bad"], 0)
        self.assertGreater(len(f), 390)
        w = max(f, key=lambda x: x[1])
        self.assertEqual(w[1], 180)
        self.assertIn("shaders were being compiled (40 ms)", perfrec.report(rec.dir))


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root, server._perf.root = server._perf.root, cls.tmp
        cls.srv = server._Server(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        server._perf.stop()
        server._perf.root = cls.root
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp)

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request(method, path, None if body is None else json.dumps(body), headers)
            r = c.getresponse()
            data = r.read()
            return r.status, json.loads(data) if data[:1] == b"{" else data
        finally:
            c.close()

    def test_only_this_pcs_own_page(self):
        before = list(self.tmp.iterdir())
        for h in ({"Origin": "https://example.com"}, {"Origin": "null"}, {"X-Forwarded-For": "1.2.3.4"}, {"Host": "abc.trycloudflare.com"}):
            for what in ("start", "add", "stop"):
                self.assertEqual(self.ask("POST", f"/api/perf/{what}", {}, **h)[0], 403, h)
        self.assertFalse(server._perf.on)
        self.assertEqual(list(self.tmp.iterdir()), before)

    def test_a_recording_over_http(self):
        own = {"Origin": f"http://127.0.0.1:{self.port}"}
        self.assertEqual(self.ask("GET", "/api/state")[0], 200)
        self.assertEqual(server._perf.reqs, {})             # off: nothing noted
        code, d = self.ask("POST", "/api/perf/start", {}, **own)
        self.assertEqual((code, d["on"]), (200, True))
        self.assertEqual(self.ask("POST", "/api/perf/start", {}, **own)[1]["id"], d["id"])   # a reload: the same one
        self.assertEqual(self.ask("GET", "/api/state")[0], 200)
        self.assertEqual(self.ask("HEAD", "/chase")[0], 200)
        self.assertEqual(self.ask("POST", "/api/perf/add", {"id": d["id"], "pg": "x", "n": 1, "sent": 1.0, "lines": [{"k": "ev", "t": 1, "e": "x"}]}, **own)[1]["on"], True)
        self.assertEqual(self.ask("POST", "/api/perf/add", ["no"], **own)[0], 400)
        self.assertIn("state", server._perf.second()["req"])
        self.assertEqual(self.ask("POST", "/api/perf/stop", {"id": "other"}, **own)[1]["on"], True)
        self.assertEqual(self.ask("POST", "/api/perf/stop", {"id": d["id"]}, **own)[1]["on"], False)
        self.assertEqual([r["k"] for r in read(self.tmp / d["id"], "page")], ["b", "ev"])


if __name__ == "__main__":
    unittest.main()
