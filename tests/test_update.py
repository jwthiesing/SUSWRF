"""update.ps1 against a local stand-in for GitHub, on small made-up app folders (Windows only, no GPU, no internet)."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import io
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "update.ps1").read_text(encoding="ascii")

OLD = {"CHANGELOG.md": "# 3.4.9 | old\n", "Atmos-WRF.cmd": "old launcher", "update.ps1": SCRIPT,
       "Atmos-WRF-AMD.sh": "old launcher", "Atmos-WRF-Mac.command": "old launcher", "update.py": "old",
       "arhtmodelviewer/__init__.py": "old", "arhtmodelviewer/removed.py": "old", "web/js/app.js": "old",
       "data/cities.csv": "old", "data/terrain/t": "old", "era5-input/README.txt": "old"}
USER = {"output/runs/r1/a": "mine", "setups/s.json": "mine", "config/library.json": "mine", "runtime/x": "mine",
        "data/imported/soundings/m.txt": "mine", "era5-input/my.nc": "mine", "notes.txt": "mine"}
NEW = {"CHANGELOG.md": "# 3.4.10 | new\n", "Atmos-WRF.cmd": "new launcher", "update.ps1": SCRIPT + "# new\n",
       "Atmos-WRF-AMD.sh": "new launcher", "Atmos-WRF-Mac.command": "new launcher", "update.py": "new",
       "arhtmodelviewer/__init__.py": "new", "arhtmodelviewer/added.py": "new", "web/js/app.js": "new",
       "data/cities.csv": "new", "data/terrain/t": "new", "era5-input/README.txt": "new",
       "extra/e.txt": "new", "NOTICE": "new", "data/imported/soundings/m.txt": "shipped", "output/runs/r1/a": "shipped"}
UPDATED = {**{k: v for k, v in NEW.items() if not k.startswith(("data/imported", "output"))}, **USER}


def archive(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in files.items():
            z.writestr("SUSWRF-x/" + k, v)
    return b.getvalue()


class GitHub:
    def __init__(self, tag="v3.4.10", body=None, cut=0, hang=0):
        body = archive(NEW) if body is None else body
        self.seen = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.seen.append(self.path)
                if self.path.endswith("/releases/latest"):
                    time.sleep(hang)
                    self.send_response(302)
                    self.send_header("Location", outer.url + ("/releases/tag/" + tag if tag else "/releases"))
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path.endswith(f"/archive/refs/tags/{tag}.zip"):
                    self.send_response(200)
                    if cut >= 0:
                        self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body[:len(body) - abs(cut)])
                else:
                    self.send_error(404)

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_port}/o/r"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes().decode() for p in folder.rglob("*")
            if p.is_file() and ".update" not in p.relative_to(folder).parts}


@unittest.skipUnless(os.name == "nt", "update.ps1 is for Windows")
class UpdateTests(unittest.TestCase):
    def app(self, **changes):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        folder = Path(t.name) / "app [1] & (x)"             # characters PowerShell or cmd could trip on
        for k, v in {**OLD, **USER, **changes}.items():
            p = folder / k
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(v.encode())
        return folder

    def github(self, **kw):
        g = GitHub(**kw)
        self.addCleanup(g.close)
        return g

    def start(self, folder, url, port=None, script=None, env=None):
        e = {k: v for k, v in os.environ.items() if k != "ARHTMODELVIEWER_NO_UPDATE"}
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script or folder / "update.ps1"),
                            "-Project", str(folder) + "\\.", "-Url", url, "-Port", str(port or free_port())],
                           capture_output=True, text=True, timeout=60, env={**e, **(env or {})})
        return r.returncode, r.stdout + r.stderr

    def unchanged(self, github, says="", **kw):
        folder = self.app(**kw.pop("files", {}))
        before = tree(folder)
        code, out = self.start(folder, github.url, **kw)
        self.assertEqual((code, tree(folder)), (0, before), out)
        self.assertIn(says, out)
        return out

    def test_updates_and_keeps_the_users_files(self):
        g, folder = self.github(), self.app()
        code, out = self.start(folder, g.url)
        self.assertEqual((code, tree(folder)), (10, UPDATED), out)
        old = folder / ".update" / "previous"
        self.assertEqual((old / "arhtmodelviewer/removed.py").read_text(), "old")
        self.assertEqual(self.start(folder, g.url)[0], 0)   # and is up to date after it
        self.assertEqual(len([p for p in g.seen if p.endswith(".zip")]), 1)

    def test_nothing_newer(self):
        for tag in ("v3.4.9", "3.4.9.0", "v3.4.8", "v3.4", "v3.5-test", "nightly", None):
            with self.subTest(tag):
                self.assertEqual(self.unchanged(self.github(tag=tag)).strip(), "")

    def test_same_version_written_longer(self):
        self.unchanged(self.github(tag="v3.6.0"), files={"CHANGELOG.md": "# 3.6 | x\n"})

    def test_bad_downloads_leave_the_app_alone(self):
        no_app = {k: v for k, v in NEW.items() if not k.startswith("arhtmodelviewer")}
        for name, g in {"cut off": self.github(cut=300), "cut off, no length": self.github(cut=-300),
                        "not a zip": self.github(body=b"<html>"), "another version": self.github(tag="v3.6"),
                        "not the app": self.github(body=archive(no_app))}.items():
            with self.subTest(name):
                self.unchanged(g, says="No update this time")

    def test_offline(self):
        g = GitHub()
        g.close()
        self.unchanged(g, says="No update this time")

    def test_github_does_not_answer(self):
        g = self.github(hang=15)
        t = time.monotonic()
        self.unchanged(g, says="No update this time")
        self.assertLess(time.monotonic() - t, 10)

    def test_switched_off_running_or_a_checkout(self):
        g = self.github()
        self.unchanged(g, env={"ARHTMODELVIEWER_NO_UPDATE": "1"})
        self.unchanged(g, files={".git/HEAD": "x"})
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            self.unchanged(g, port=s.getsockname()[1])
        self.assertEqual(g.seen, [])

    def test_a_file_in_use(self):
        import ctypes
        g, folder = self.github(), self.app()
        before = tree(folder)
        k = ctypes.windll.kernel32
        k.CreateFileW.restype = ctypes.c_void_p
        h = k.CreateFileW(str(folder / "web/js/app.js"), 0x80000000, 0, None, 3, 0, None)    # shared with nobody
        try:
            code, out = self.start(folder, g.url)
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
        self.assertEqual((code, tree(folder)), (0, before), out)    # 0: a 10 would try again for ever
        self.assertEqual((self.start(folder, g.url)[0], tree(folder)), (10, UPDATED))

    def test_killed_at_every_step(self):
        """Ends the process before each rename of the swap, then before each one of the undo."""
        g = self.github()
        marks = ("[IO.Directory]::Move($from, $to)", "[IO.File]::Replace($from, $live, $old)",
                 "[IO.File]::Replace($old, $live, $from)")
        die = ("if ((Test-Path -LiteralPath $journal) -and $env:DIE -and ($script:moves++ -eq [int]$env:DIE)) "
               "{ [Diagnostics.Process]::GetCurrentProcess().Kill() }; ")
        text = SCRIPT
        for m in marks:
            self.assertEqual(text.count(m), 1, m)
            text = text.replace(m, die + m)

        def killed(swap, undo):
            folder = self.app()
            before = tree(folder)
            script = folder.parent / "killed.ps1"
            script.write_text(text, encoding="ascii")
            code, out = self.start(folder, g.url, script=script, env={"DIE": str(swap)})
            if (folder / ".update/journal.txt").exists():
                self.assertTrue((folder / "Atmos-WRF.cmd").exists() and (folder / "update.ps1").exists())
                if undo is not None:
                    self.start(folder, g.url, script=script, env={"DIE": str(undo)})
                    self.assertTrue((folder / "Atmos-WRF.cmd").exists())
                if (folder / ".update/journal.txt").exists():
                    code, out = self.start(folder, g.url, script=script)
                self.assertEqual((code, tree(folder)), (10, before), out)
                return True
            self.assertEqual((code, tree(folder)), (10, UPDATED), out)
            return False

        with ThreadPoolExecutor(6) as pool:
            steps = list(pool.map(lambda n: killed(n, None), range(20)))
            self.assertTrue(steps[0] and steps[10] and not steps[-1], steps)
            last = steps.index(False) - 1
            self.assertTrue(all(pool.map(lambda n: killed(last, n), range(0, last, 2))))


if __name__ == "__main__":
    unittest.main()
