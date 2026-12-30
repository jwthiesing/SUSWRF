"""A path on another PC (\\\\host\\share) is refused before Windows is asked about it: asking signs in there."""
import http.client
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import server, setups
from arhtmodelviewer.library import LIBRARY, Library
from arhtmodelviewer.sim import Simulation

PATHS = [r"\\host.invalid\share\x.txt", "//host.invalid/share/x.txt", r"\\?\UNC\host.invalid\share\x.txt", r"\??\UNC\host.invalid\share\x.txt"]


class NetworkPaths(unittest.TestCase):
    def touched(self, ask):
        seen = []

        def watched(real):
            def call(self, *a, **k):
                if "host.invalid" in str(self):
                    seen.append(str(self))
                    raise OSError("blocked")
                return real(self, *a, **k)
            return call
        with patch.object(Path, "resolve", watched(Path.resolve)), patch.object(Path, "is_file", watched(Path.is_file)), \
                patch.object(Path, "stat", watched(Path.stat)):
            got = ask()
        return got, seen

    def test_refused_untouched(self):
        for p in PATHS:
            for ask in (LIBRARY.allowed, setups._readable_sounding):
                with self.subTest(path=p, ask=ask.__name__):
                    self.assertEqual(self.touched(lambda: ask(Path(p))), (False, []))

    @unittest.skipUnless(os.name == "nt", "network paths of this kind are Windows'")
    def test_a_library_folder_on_the_network_still_works(self):
        root = r"\\nas.invalid\soundings"
        with patch.object(Library, "roots", lambda self: [{"path": root, "recursive": True}]), \
                patch.object(Path, "resolve", lambda self, *a, **k: Path(os.path.abspath(self))):
            self.assertTrue(LIBRARY.allowed(Path(root + r"\day\x.txt")))
            self.assertFalse(LIBRARY.allowed(Path(r"\\nas.invalid\other\x.txt")))

    def test_no_address_reaches_another_pc(self):
        srv = server._Server(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        def get(path):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
            try:
                c.request("GET", path)
                return c.getresponse().status
            finally:
                c.close()
        for path in ("/static///host.invalid/s/x", "/static/\\\\host.invalid\\s\\x",
                     "/api/survey?run=//host.invalid/s/x", "/api/survey/download?run=%5C%5Chost.invalid%5Cs%5Cx",
                     "/api/sounding?path=//host.invalid/s/x.txt", "/api/palette?path=//host.invalid/s/x.pal",
                     "/poll/\\\\host.invalid\\s/dir.list"):
            if os.name != "nt" and ("\\" in path or "%5C" in path):
                continue                        # (a backslash is a letter like any other in a file's name there)
            with self.subTest(path=path):
                self.assertEqual(self.touched(lambda: get(path)), (404, []))
        self.assertEqual(get("/static/js/app.js"), 200)
        self.assertEqual(get("/static/../arhtmodelviewer/server.py"), 404)

    def test_a_radar_name_is_a_name(self):
        sim = Simulation.__new__(Simulation)
        for name in ("//host.invalid/share", "..\\..\\x", "<img src=x>", "", "TOOLONGNAME"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "radar name"):
                sim._add_radar({"icao": name, "lat": 35.0, "lon": -97.0})
