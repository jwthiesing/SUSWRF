"""update.py (Linux, WSL2, Mac) through update.ps1's cases in test_update.py.  Not on Windows, no GPU, no internet:
python3 -m unittest tests.test_update_linux"""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import unittest

from tests import test_update as T

SCRIPT = (T.ROOT / "update.py").read_text(encoding="utf-8")
STEPS = ("    os.replace(a, b)\n", "    os.link(a, b)\n", "    os.unlink(a)\n")
NO_MAC = {k: v for k, v in T.NEW.items() if k != "Atmos-WRF-Mac.command"}
DIE = '''    if os.environ.get("DIE"):
        global MOVES
        MOVES += 1
        if MOVES > int(os.environ["DIE"]):
            os._exit(9)
'''


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "update.py runs on Linux and Macs")
class LinuxUpdateTests(T.UpdateTests):
    __unittest_skip__ = False                               # not the skip of update.ps1's own tests

    def start(self, folder, url, port=None, script=None, env=None):
        e = {k: v for k, v in os.environ.items() if k != "ARHTMODELVIEWER_NO_UPDATE"}
        r = subprocess.run([sys.executable, str(script or T.ROOT / "update.py"), "--project", str(folder), "--url", url,
                            "--port", str(port or T.free_port())], capture_output=True, text=True, timeout=60,
                           env={**e, **(env or {})})
        return r.returncode, r.stdout + r.stderr

    def test_a_file_in_use(self):
        """Linux renames open files.  What stops a swap there: a folder that is not the user's to change."""
        if os.geteuid() == 0:
            self.skipTest("root may change every folder")
        g, folder = self.github(), self.app()
        before = T.tree(folder)
        (folder / "era5-input").chmod(0o555)
        try:
            code, out = self.start(folder, g.url)
        finally:
            (folder / "era5-input").chmod(0o755)
        self.assertEqual((code, T.tree(folder)), (0, before), out)    # 0: a 10 would try again for ever
        self.assertIn("No update this time", out)
        self.assertEqual((self.start(folder, g.url)[0], T.tree(folder)), (10, T.UPDATED))

    def test_a_swap_that_always_fails_downloads_once_a_start(self):
        g, folder = self.github(), self.app()
        before = T.tree(folder)
        script = folder.parent / "fails.py"
        script.write_text(SCRIPT.replace(STEPS[0], '    if b.name == "web":\n        raise OSError("no")\n' + STEPS[0]),
                          encoding="utf-8")
        for n in (1, 2):
            code, out = self.start(folder, g.url, script=script)
            self.assertEqual((code, T.tree(folder)), (0, before), out)
            self.assertIn("No update this time: no", out)
            self.assertEqual(len([p for p in g.seen if p.endswith(".zip")]), n)

    def test_a_damaged_journal_says_what_to_do(self):
        g, folder = self.github(), self.app()
        (folder / ".update").mkdir()
        (folder / ".update/journal.txt").write_bytes(b"\xff\xfe")
        code, out = self.start(folder, g.url)
        self.assertEqual(code, 20, out)
        self.assertIn("unpack a fresh copy", out)

    def test_the_runtime_link_stays(self):
        g, folder = self.github(), self.app()
        shared = folder.parent / "shared"
        (folder / "runtime").rename(shared)
        (folder / "runtime").symlink_to(shared)
        self.assertEqual(self.start(folder, g.url)[0], 10)
        self.assertTrue((folder / "runtime").is_symlink())
        self.assertEqual((shared / "x").read_text(), "mine")

    def test_the_mac_launcher_can_be_double_clicked_after_an_update(self):
        g, folder = self.github(), self.app()
        self.assertEqual(self.start(folder, g.url)[0], 10)
        self.assertTrue(os.access(folder / "Atmos-WRF-Mac.command", os.X_OK))

    def as_on(self, folder, mac):
        """update.py as it runs on a Mac, or not on one."""
        rule = 'ON_MAC = sys.platform == "darwin"'
        self.assertEqual(SCRIPT.count(rule), 1)
        script = folder.parent / f"mac-{mac}.py"
        script.write_text(SCRIPT.replace(rule, f"ON_MAC = {mac}"), encoding="utf-8")
        return script

    def test_a_release_without_the_mac_launcher_is_downloaded_once(self):
        zips = lambda g: len([p for p in g.seen if p.endswith(".zip")])
        folder = self.app()
        before, script = T.tree(folder), self.as_on(folder, True)
        for version in ("3.4.10", "3.4.11"):                # each such release once, not only the first
            g = self.github(tag="v" + version, body=T.archive({**NO_MAC, "CHANGELOG.md": f"# {version} | new\n"}))
            for n, says in enumerate(("the release has no Atmos-WRF-Mac.command", "not for Macs yet", "not for Macs yet")):
                code, out = self.start(folder, g.url, script=script)
                self.assertEqual((code, T.tree(folder), zips(g)), (0, before, 1), out)
                self.assertIn(says, out)
            self.assertFalse((folder / ".update/new").exists())     # (nothing would clear it away)
        new = {**T.NEW, "CHANGELOG.md": "# 3.4.12 | new\n"}
        code, out = self.start(folder, self.github(tag="v3.4.12", body=T.archive(new)).url, script=script)
        self.assertEqual((code, T.tree(folder)), (10, {**T.UPDATED, "CHANGELOG.md": new["CHANGELOG.md"]}), out)

    def test_a_failed_download_is_tried_again_on_a_mac(self):
        body = T.archive(NO_MAC)
        for name, bad in {"cut off": dict(body=body, cut=300), "cut off, no length": dict(body=body, cut=-300),
                          "not a zip": dict(body=b"<html>"), "another version": dict(body=T.archive({**NO_MAC, "CHANGELOG.md": "# 3.6\n"})),
                          "not the app": dict(body=T.archive({"CHANGELOG.md": T.NEW["CHANGELOG.md"]}))}.items():
            with self.subTest(name):
                folder = self.app()
                script = self.as_on(folder, True)
                code, out = self.start(folder, self.github(**bad).url, script=script)
                self.assertEqual(code, 0, out)
                self.assertIn("No update this time", out)
                self.assertFalse((folder / ".update/no-mac.txt").exists())
                self.assertEqual((self.start(folder, self.github().url, script=script)[0], T.tree(folder)), (10, T.UPDATED))

    def test_linux_does_not_need_the_mac_launcher(self):
        g, folder = self.github(body=T.archive(NO_MAC)), self.app()
        (folder / ".update").mkdir()
        (folder / ".update/no-mac.txt").write_text("v3.4.10")       # a folder a Mac has used too
        code, out = self.start(folder, g.url, script=self.as_on(folder, False))
        self.assertEqual((code, (folder / "web/js/app.js").read_text()), (10, "new"), out)

    def test_two_at_once(self):
        import fcntl
        g, folder = self.github(), self.app()
        (folder / ".update").mkdir()
        with open(folder / ".update/lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertEqual(self.start(folder, g.url)[0], 20)

    def test_killed_at_every_step(self):
        """Ends the process before each change of the swap, then before each one of the undo."""
        g = self.github()
        text = SCRIPT.replace("\nclass Swap:", "\nMOVES = 0\n\n\nclass Swap:")
        for s in STEPS:
            self.assertEqual(text.count(s), 1, s)
            text = text.replace(s, DIE + s)

        def killed(swap, undo):
            folder = self.app()
            before = T.tree(folder)
            script = folder.parent / "killed.py"
            script.write_text(text, encoding="utf-8")
            code, out = self.start(folder, g.url, script=script, env={"DIE": str(swap)})
            if not (folder / ".update/journal.txt").exists():
                self.assertEqual((code, T.tree(folder)), (10, T.UPDATED), out)
                return False
            self.assertEqual(code, 9, out)
            self.assertTrue((folder / "Atmos-WRF-AMD.sh").exists() and (folder / "Atmos-WRF-Mac.command").exists())
            if undo is not None:
                code, out = self.start(folder, g.url, script=script, env={"DIE": str(undo)})
                self.assertTrue((folder / "Atmos-WRF-AMD.sh").exists())
            if (folder / ".update/journal.txt").exists():
                code, out = self.start(folder, g.url, script=script)
            self.assertEqual((code, T.tree(folder)), (10, before), out)
            self.assertEqual((self.start(folder, g.url)[0], T.tree(folder)), (10, T.UPDATED))   # and can update after it
            return True

        with ThreadPoolExecutor(6) as pool:
            steps = list(pool.map(lambda n: killed(n, None), range(40)))
            self.assertTrue(steps[0] and steps[15] and not steps[-1], steps)
            last = steps.index(False) - 1
            self.assertTrue(all(pool.map(lambda n: killed(last, n), range(0, last + 4))))
            self.assertTrue(all(pool.map(lambda n: killed(n, 1), range(0, last))))


if __name__ == "__main__":
    unittest.main()
