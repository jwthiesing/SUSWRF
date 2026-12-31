"""The Radar tab's sharing switch (share.py) and the station plots' mesonets, sizes and times (metars.py)."""
import re
import math
import bz2
import struct
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import arhtmodelviewer  # noqa: F401
from arhtmodelviewer import level2, metars, polling, share


class Server:
    def __init__(self):
        self.closed = False

    def serve_forever(self):
        pass

    def shutdown(self):
        self.closed = True

    server_close = shutdown


class Switch(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.object(share, "CONFIG", Path(d.name) / "cache" / "share.json")
        p.start()
        self.addCleanup(p.stop)
        self.here, self.made, self.got = ["10.0.0.2"], {}, []

    def make(self):
        def listen(a):
            if a == "10.0.0.9":
                raise OSError(48, "Address already in use")
            self.made[a] = Server()
            return self.made[a]
        s = share.Sharing(lambda: self.here, listen, self.got.append)
        self.addCleanup(s.switch, False, False)
        return s

    def test_off_until_switched_on_then_kept(self):
        s = self.make()
        s.start()
        self.assertEqual((s.state()["on"], self.made), (False, {}))
        s.switch(True)
        self.assertEqual((list(self.made), self.got[-1]), (["10.0.0.2"], ["10.0.0.2"]))
        again = self.make()
        again.start()
        self.assertTrue(again.state()["on"])
        again.switch(False)
        last = self.make()
        last.start()
        self.assertFalse(last.state()["on"])

    def test_off_closes_it(self):
        s = self.make()
        s.switch(True)
        s.switch(False)
        time.sleep(0.1)
        self.assertTrue(self.made["10.0.0.2"].closed)
        self.assertEqual(self.got[-1], [])

    def test_addresses_come_and_go(self):
        s = self.make()
        s.switch(True)
        self.here = ["10.211.55.2"]
        s._look()
        self.assertEqual(self.got[-1], ["10.211.55.2"])

    def test_an_address_in_use_is_said(self):
        self.here = ["10.0.0.9"]
        s = self.make()
        s.switch(True)
        self.assertIn("in use", s.state()["error"])

    def test_a_damaged_file_is_off(self):
        share.CONFIG.parent.mkdir(parents=True)
        for text in ("[]", "{", '{"on": "yes"}'):
            share.CONFIG.write_text(text)
            self.assertFalse(share.Sharing._kept(), text)

    def test_lan_wins(self):
        s = self.make()
        s.start(forced=True)
        s.switch(False)
        self.assertEqual((s.state()["on"], s.state()["forced"], self.made), (True, True, {}))


class Velocities(unittest.TestCase):
    def test_no_radar_folds_unless_asked(self):
        from arhtmodelviewer import geo, sim
        run = types.SimpleNamespace(sounding=types.SimpleNamespace(zsfc=360.0), proj=geo.Lambert(35.3, -97.5), engine=None, radars=[],
                                    settings={}, display_radar=None, RADAR_KEYS=sim.Simulation.RADAR_KEYS)
        for icao, kind in (("KTLX", "wsr88d"), ("TOKC", "tdwr")):
            for asked, folds in (({}, False), ({"dealias": True}, False), ({"dealias": False}, True)):
                sim.Simulation._add_radar(run, dict(icao=icao, kind=kind, lat=35.3, lon=-97.5, **asked))
                self.assertEqual((run.radars[-1].kind, run.radars[-1].alias), (kind, folds))


class Plots(unittest.TestCase):
    def net(self, times=(600.0, 1200.0)):
        S = metars.stations()
        a, b = S["icao"].index("KOKC"), next(i for i, n in enumerate(S["network"]) if n == "Oklahoma Mesonet")
        obs = lambda i, t: metars.Plot(S["icao"][i], 180, 15, 25, 25.0, 20.0, 20.0, "", f"at {t:.0f}", "")
        n = metars.__dict__[next(k for k, v in vars(metars).items() if isinstance(v, type) and hasattr(v, "placefile"))]
        net = n.__new__(n)
        net.st = {S["icao"][i]: types.SimpleNamespace(i=i) for i in (a, b)}
        net.plots = [(t, [obs(a, t), obs(b, t)]) for t in times]
        net.within = [(0.0, frozenset(net.st))]
        return net

    def test_the_stations(self):
        S = metars.stations()
        self.assertEqual(len(set(S["icao"])), len(S["icao"]))
        for n, least in (("Oklahoma Mesonet", 110), ("West Texas Mesonet", 150), ("Kansas Mesonet", 80)):
            self.assertGreater(S["network"].count(n), least)

    def test_plots_follow_the_radar_frames(self):
        now = time.time()
        text = self.net().placefile("u", frames=[(now - 90, 500.0), (now - 60, 900.0), (now - 30, 1100.0), (now, 1300.0)])
        ranges = [l for l in text.splitlines() if l.startswith("TimeRange")]
        self.assertEqual(len(ranges), 2)                       # nothing before the first observation, frames 2-3, then the newest
        self.assertEqual(ranges[0].split()[2], ranges[1].split()[1])
        self.assertLess(text.index("at 600"), text.index("at 1200"))

    def test_only_stations_inside_the_domain_at_that_time(self):
        now, net = time.time(), self.net()
        a, b = net.st
        net.within = [(0.0, frozenset([a, b])), (1000.0, frozenset([b])), (1250.0, frozenset())]
        text = net.placefile("u", frames=[(now - 90, 700.0), (now - 60, 1100.0), (now - 30, 1240.0), (now, 1300.0)])
        parts = text.split("TimeRange")[1:]
        self.assertEqual([p.count("Object:") for p in parts], [2, 1, 1, 0])

    def test_every_radar_volume_has_its_own(self):
        """Volumes every 4.5 minutes, observations every 10: the plots change with the volumes, and only forward."""
        now, t = time.time(), [270.0 * k for k in range(1, 9)]
        net = self.net(times=[60.0 * k for k in range(1, 41)])
        parts = net.placefile("u", frames=[(now - 200 + 22 * k, q) for k, q in enumerate(t)] + [(now, math.inf)]).split("TimeRange")[1:]
        shown = [int(re.search(r"at (\d+)", p)[1]) for p in parts]
        self.assertEqual(shown, [240, 540, 780, 1080, 1320, 1620, 1860, 2160, 2400])        # (the last: ready for the next volume)

    def test_the_next_volume_has_a_plot_before_it_is_listed(self):
        """A volume timed ahead of the clock is not listed yet: the newest plot starts where that one will."""
        from arhtmodelviewer import server
        now = time.time()
        vols = [(Path(f"KTLX19990503_2130{k:02d}_V06"), int(now) + t) for k, t in enumerate((-40, -20, 20))]
        radar = types.SimpleNamespace(icao="KTLX", export=True, volume_seconds=270.0, lat=35.0, lon=-97.0)
        sim = types.SimpleNamespace(radars=[radar], run_dir=Path("x"), dow_since={}, start_ms=0)
        with mock.patch.object(polling, "volumes", return_value=vols):
            got = server._poll_frames(sim, None, None)
        self.assertEqual(len(got), 3)
        self.assertEqual(got[-1], (int(now) - 19, math.inf))

    def test_kept_every_minute_and_only_inside(self):
        n = metars.MetarNet
        net = self.net()
        a, b = net.st
        for q in net.st.values():
            q.now, q.samples = (300.0, 0.015, 95000.0, 20.0, 10.0, 0.0), [(0.0, 0.0, 5.0, 12.0, 180.0)]
            q.hist, q.best = [], (12.0, 225, 0.0)
        net.sim, net._north = types.SimpleNamespace(start_ms=0), lambda s: 0.0
        net.plots, net.within = [], [(0.0, frozenset([b]))]
        n._plot(net, 60.0)
        (t, (p,)), = net.plots
        self.assertEqual((t, p.icao, p.dir, p.kt), (60.0, b, 180, 10))
        self.assertIn("0001Z WIND 18010G23KT", p.text)

    def test_without_frames_the_newest(self):
        text = self.net().placefile("u")
        self.assertNotIn("TimeRange", text)
        self.assertNotIn("at 600", text)

    def test_a_dense_screen_gets_larger_plots(self):
        for dpi, size in ((96, 112), (192, 224), (72, 112), ("x", 112), (float("nan"), 112), (900, 336)):
            self.assertEqual(metars.icon_size(dpi), size, dpi)
        text = self.net().placefile("u", dpi=192)
        self.assertIn("IconFile: 1, 224, 224, 112, 112", text)
        self.assertIn("Font: 1, 22", text)
        self.assertEqual(int.from_bytes(metars.barb_sheet(224)[16:20], "big"), 8 * 224)

    def test_every_barb_adds_up_and_stays_clear_of_the_station(self):
        for kt in range(5, 5 * (metars.N_ICONS - 2) + 1, 5):
            staff, marks = metars._marks(kt)
            self.assertEqual(sum(v for _, v in marks), kt)
            self.assertLessEqual(staff, metars.LONGEST)
            self.assertEqual([v for _, v in marks], sorted((v for _, v in marks), reverse=True))      # pennants at the staff's end
            for up, v in marks:
                self.assertGreaterEqual(up - (6 if v == 50 else 0) + 1e-6, metars.FOOT - 2, kt)
                self.assertLessEqual(up, staff)
            icon = metars._barb(kt, False)
            self.assertFalse(icon[metars.ICON // 2 + 6:, :, 3].any(), kt)                             # nothing past the station
            self.assertFalse(icon[0, :, 3].any() or icon[:, -1, 3].any(), kt)                         # nothing cut off

    def test_a_mesonet_shows_from_closer(self):
        text = self.net().placefile("u")
        self.assertIn("Threshold: 250", text)
        self.assertIn(f"Threshold: {metars.MESONET_NM}", text)


class Times(unittest.TestCase):
    """GR2Analyst goes by each sweep's time: a run faster than real time must not have one volume's sweeps among the next one's."""

    @staticmethod
    def volume(start, seconds, n=10):
        mjd = lambda ms: (ms // 86400000 + 1, ms % 86400000)
        rec = b""
        for k in range(n):
            j, ms = mjd(int((start + seconds * k / (n - 1)) * 1000))
            head = bytes(12) + struct.pack(">HBBHHI", 40, 0, 31, k, j, ms) + bytes(4)
            rec += head + b"KTLX" + struct.pack(">IH", ms, j) + bytes(12 + 80 - 28 - 10)
        j, ms = mjd(int(start * 1000))
        c = bz2.compress(rec)
        return b"AR2V0006.001" + struct.pack(">iI", j, ms) + b"KTLX" + struct.pack(">i", -len(c)) + c

    @staticmethod
    def times(data):
        rec, (j, ms) = bz2.decompress(data[28:]), struct.unpack(">iI", data[12:20])
        at = lambda j, ms: (j - 1) * 86400 + ms / 1000
        return at(j, ms), [at(*struct.unpack_from(">IH", rec, p + 32)[::-1]) for p in range(0, len(rec), 92)]

    def test_a_fast_run_is_squeezed_into_its_slot(self):
        head, t = self.times(level2.retime(self.volume(925768800.0, 270.0), 1798686000_000, 1798685981_000))
        self.assertEqual((head, t[0], t[-1]), (1798685981.0, 1798685981.0, 1798686000.0))
        self.assertEqual(t, sorted(t))

    def test_a_real_time_run_keeps_its_length(self):
        for start in (None, 1798680000_000):
            head, t = self.times(level2.retime(self.volume(925768800.0, 270.0), 1798686000_000, start))
            self.assertEqual((head, t[0], t[-1]), (1798685730.0, 1798685730.0, 1798686000.0))

    def test_the_listed_volumes_do_not_overlap(self):
        vols = [(None, 1000), (None, 1020), (None, 1300)]
        self.assertEqual([polling.begins(vols, k, 270.0) for k in range(3)], [730.0, 1001.0, 1030.0])


if __name__ == "__main__":
    unittest.main()
