"""What a Mac does differently: the processor runs the model, and there is no HRRR decoder (no GPU, no internet)."""
import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import backend, hrrr


class AutomaticBackend(unittest.TestCase):
    def auto(self, **found):
        with patch("importlib.util.find_spec", return_value=object()):
            if not found:
                return backend.resolve("auto")
            with patch.multiple(backend, **{k: (lambda v=v: v) for k, v in found.items()}):
                return backend.resolve("auto")

    @unittest.skipUnless(sys.platform == "darwin", "for a Mac")
    def test_a_mac_takes_the_processor_even_with_cupy_installed(self):
        self.assertEqual(self.auto(), "cpu")

    def test_the_others_take_the_card_they_have(self):
        self.assertEqual(self.auto(_nvidia_driver=True, _rocm=False), "cuda")
        self.assertEqual(self.auto(_nvidia_driver=False, _rocm=True), "cuda")
        self.assertEqual(self.auto(_nvidia_driver=False, _rocm=False), "cpu")


class NoHrrr(unittest.TestCase):
    def says(self, platform):
        with tempfile.TemporaryDirectory() as t, patch.object(hrrr, "HCACHE", Path(t)), \
                patch.dict(sys.modules, {"eccodes": None}), patch.object(sys, "platform", platform), \
                patch.object(hrrr, "_get", side_effect=AssertionError("asked the internet")), \
                self.assertRaises(RuntimeError) as e:
            hrrr.fetch_hour(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), 0)
        return str(e.exception)

    def test_says_so(self):
        self.assertIn("run bash Atmos-WRF-Mac.command", self.says("darwin"))
        self.assertIn("run Setup.cmd", self.says("win32"))


@unittest.skipUnless(sys.platform == "darwin", "codesign is Apple's")
class InternetLink(unittest.TestCase):
    """The cloudflared a Mac downloads is used only with Cloudflare's signature on it."""

    def fetch(self, name, program):
        import io
        import tarfile
        from arhtmodelviewer import chase
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w:gz") as t:
            m = tarfile.TarInfo(name)
            m.size = len(program)
            t.addfile(m, io.BytesIO(program))
        b.seek(0)
        with tempfile.TemporaryDirectory() as d, patch.object(chase, "OSM_CACHE", Path(d) / "osm"), \
                patch.object(chase.urllib.request, "urlopen", return_value=b):
            try:
                chase._mac_cloudflared()
            except RuntimeError as e:
                return str(e), [p.name for p in (Path(d) / "tools").iterdir()]
        self.fail("it was used")

    def test_another_program_is_not_used(self):
        for program in (b"#!/bin/sh\n", Path("/bin/ls").read_bytes()):         # (unsigned; signed, by Apple)
            why, left = self.fetch("cloudflared", program)
            self.assertIn("not signed by Cloudflare", why)
            self.assertEqual(left, [])
        self.assertIn("did not have cloudflared", self.fetch("other", b"x")[0])


if __name__ == "__main__":
    unittest.main()
