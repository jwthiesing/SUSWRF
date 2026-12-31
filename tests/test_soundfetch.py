"""Balloon and forecast soundings by station and time (soundfetch): what the two sources send, read without them."""
import datetime as dt
import json
import unittest
from unittest import mock

import numpy as np

from arhtmodelviewer import sounding as snd
from arhtmodelviewer import soundfetch as F

UTC = dt.timezone.utc
ROWS = [(1000, 0, None, None, None, None), (960, 360, 24.0, 19.0, 160, 18), (940, 545, None, None, 165, 30), (925, 690, 21.5, 18.0, 170, 35),
        (850, 1430, 17.0, 13.0, 195, 40), (800, 1960, 18.0, 2.0, None, None), (700, 3100, 9.0, -8.0, 230, 45), (600, 4400, -2.0, -20.0, 240, 50),
        (500, 5800, -14.0, -30.0, 245, 60), (400, 7450, -27.0, -45.0, 250, 75), (300, 9450, -43.0, None, 250, 90), (250, 10650, -51.0, None, 255, 95),
        (200, 12050, -59.0, None, 255, 85), (150, 13800, -62.0, None, 260, 60), (100, 16300, -66.0, None, 260, 30)]


def raob(rows=ROWS, valid="1999-05-04T00:00:00Z"):
    return json.dumps({"profiles": [{"station": "KOUN", "valid": valid, "profile": [
        dict(zip(("pres", "hght", "tmpc", "dwpc", "drct", "sknt"), r)) for r in rows]}]}).encode()


def bufkit(start, hours=(0, 1, 2), extra=True, sid="KOKC"):
    cols = ["PRES", "TMPC", "TMWC", "DWPC", "THTE", "DRCT", "SKNT", "OMEG"] + (["CFRL"] if extra else []) + ["HGHT"]
    out = ["SNPARM = " + ";".join(cols), "STNPRM = SHOW;LIFT", ""]
    for h in hours:
        out += [f"STID = {sid} STNM = 723530 TIME = {start + dt.timedelta(hours=h):%y%m%d/%H%M}", "SLAT = 35.40 SLON = -97.60 SELV = 393.00", f"STIM = {h}", "",
                "SHOW = 11.31 LIFT = -9999.00", "", " ".join(cols[:8]), " ".join(cols[8:])]
        for p, z, t, td, d, s in ROWS[1:]:
            if t is not None:
                v = dict(PRES=p, HGHT=z, TMPC=t + h, TMWC=t, DWPC=-9999 if td is None else td, THTE=300, DRCT=200 if d is None else d, SKNT=20 if s is None else s,
                         OMEG=0, CFRL=0)
                out += [" ".join(f"{v[c]:.2f}" for c in cols[:8]), " ".join(f"{v[c]:.2f}" for c in cols[8:])]
        out.append("")
    return "\r\n".join(out + ["STN YYMMDD/HHMM PMSL PRES", "723530 261231/0000 1016.40 970.10"]).encode()


class Balloons(unittest.TestCase):
    def get(self, answers, **ask):
        self.asked = []

        def fake(url):
            self.asked.append(url)
            a = answers(url) if callable(answers) else answers
            if a is None:
                return b'{"profiles": []}'
            return a
        with mock.patch.object(F, "_get", fake):
            return F.fetch(dict(dict(station="KOUN", time="1999-05-04T00:00"), **ask))

    def test_a_balloon(self):
        r = self.get(raob(), station="oun")
        self.assertIn("station=KOUN", self.asked[0]); self.assertIn("ts=199905040000", self.asked[0])
        s = snd.parse_any(r["text"])
        if hasattr(snd, "misread"):
            self.assertIsNone(snd.misread(r["text"]))
        self.assertAlmostEqual(s.psfc, 96000, delta=1)                  # not the 1000 hPa level under the ground
        self.assertAlmostEqual(s.zsfc, 360, delta=.1)
        self.assertAlmostEqual(s.T[0] - 273.15, 24, delta=.02)
        self.assertAlmostEqual(s.Td[0] - 273.15, 19, delta=.1)
        self.assertEqual(r["title"], "KOUN 1999-05-04 00Z balloon")
        k = int(np.argmin(abs(s.p - 80000)))                            # no wind there: between its neighbours'
        self.assertTrue(18 < np.hypot(s.u[k], s.v[k]) < 24, np.hypot(s.u[k], s.v[k]))
        self.assertEqual(r["notes"], ["it has a gap of 2.0 km between levels"] if 2000 < np.diff(s.z[s.z < 12360]).max() else [])

    def test_the_nearest_flown(self):
        r = self.get(lambda u: raob(valid="1999-05-03T23:00:00Z") if "1999050323" in u else None)
        self.assertEqual(len(self.asked), 2)
        self.assertIn("none was flown at 00 UTC", r["notes"][0])

    def test_none_flown(self):
        with self.assertRaisesRegex(LookupError, "no balloon from KOUN within 3 hours"):
            self.get(lambda u: None)

    def test_refused(self):
        with self.assertRaisesRegex(ValueError, "stops at 400 hPa"):
            self.get(raob([(1000 - 20 * i, 100 + 180 * i, 25 - i, 20 - i, 180, 20) for i in range(31)]))
        with self.assertRaisesRegex(ValueError, "only 4 levels"):
            self.get(raob(ROWS[1:6]))
        with self.assertRaisesRegex(ValueError, "winds at only"):
            self.get(raob([r[:4] + (None, None) for r in ROWS]))
        with self.assertRaisesRegex(ValueError, "future"):
            self.get(raob(), time="2999-05-04T00:00")
        for bad in ("", "../x", "KOUN&ts=1", "TOOLONG"):
            with self.assertRaisesRegex(ValueError, "station id"):
                self.get(raob(), station=bad)
        self.assertEqual(self.asked, [])

    def test_a_balloon_of_every_second(self):
        z = np.linspace(360, 17000, 6000)
        rows = [(960 * np.exp(-(a - 360) / 8000), a, 24 - .0065 * (a - 360) if a < 12000 else -52, 10 - .0065 * (a - 360) if a < 12000 else -80, 200, 30) for a in z]
        r = self.get(raob(rows))
        self.assertLessEqual(r["levels"], F.MAX_LEVELS)
        s = snd.parse_any(r["text"])
        self.assertAlmostEqual(s.zsfc, 360, delta=.1); self.assertAlmostEqual(s.z[-1], 17000, delta=1)


class Forecasts(unittest.TestCase):
    def setUp(self):
        F._files.clear()
        self.start = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=3)

    def get(self, have, **ask):
        self.asked = []

        def fake(url):
            self.asked.append(url)
            sid = (url.split("station=")[1].split("&")[0] if "station=" in url else url.rsplit("_", 1)[1].split(".")[0]).upper()
            if sid not in have:
                raise F.NotThere(url)
            return have[sid]
        with mock.patch.object(F, "_get", fake):
            return F.fetch(dict(dict(source="hrrr", station="KOKC", hour=0), **ask))

    def test_an_hour(self):
        for extra in (True, False):                                     # (the GFS has no cloud column)
            F._files.clear()
            r = self.get({"KOKC": bufkit(self.start, extra=extra)}, hour=2)
            s = snd.parse_any(r["text"])
            self.assertAlmostEqual(s.T[0] - 273.15, 26, delta=.02)
            self.assertAlmostEqual(s.psfc, 96000, delta=1); self.assertAlmostEqual(s.zsfc, 360, delta=.1)
            self.assertEqual((r["hour"], r["last"], r["valid"]), (2, 2, (self.start + dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:00Z")))

    def test_one_file_serves_every_hour(self):
        have = {"KOKC": bufkit(self.start)}
        self.get(have)
        self.get(have, hour=1)
        self.assertEqual(self.asked, [])

    def test_past_the_end(self):
        r = self.get({"KOKC": bufkit(self.start)}, hour=40)
        self.assertEqual(r["hour"], 2); self.assertIn("no hour 40", r["notes"][0])

    def test_the_nearest_airport(self):
        r = self.get({"OUN": bufkit(self.start, sid="OUN")})
        self.assertEqual(r["station"], "OUN"); self.assertIn("has none at KOKC", r["notes"][0])
        with self.assertRaisesRegex(LookupError, "airports around it"):
            F._files.clear(); self.get({})

    def test_a_site_without_its_k(self):
        r = self.get({"OUN": bufkit(self.start, sid="OUN")}, station="KOUN")            # (Penn State's id for Norman)
        self.assertEqual((r["station"], r["notes"], len(self.asked)), ("OUN", [], 1))
        F._files.clear()
        self.assertEqual(self.get({"OUN": bufkit(self.start, sid="OUN")}, station="OUN")["station"], "OUN")

    def test_a_site_id_that_is_not_the_airport(self):
        """Penn State's SPA is in New Jersey, KSPA in South Carolina."""
        have = {i: bufkit(self.start, sid=i) for i in [x["id"] for x in F.stations("hrrr", 34.9, -82.0, 8)] + ["SPA"]}
        r = self.get(have, station="KSPA")
        self.assertNotEqual(r["station"], "SPA"); self.assertIn("has none at KSPA", r["notes"][0])
        F._files.clear()
        r = self.get(have, station="SPA")
        self.assertEqual(r["station"], "SPA"); self.assertIn("km from the airport KSPA", r["notes"][0])

    def test_a_past_run(self):
        run = dt.datetime(2026, 10, 15, 6, tzinfo=UTC)
        r = self.get({"KOKC": bufkit(run)}, hour=1, run="2026-10-15T06:00:00Z", source="gfs")
        self.assertEqual((r["run"], r["valid"], r["last"]), ("2026-10-15T06:00:00Z", "2026-10-15T07:00:00Z", 2))
        self.assertTrue(self.asked[0].startswith(F.PAST_URL)); self.assertIn("runtime=2026-10-15T06%3A00", self.asked[0])
        with self.assertRaisesRegex(ValueError, "00, 06, 12 and 18"):
            self.get({}, source="gfs", run="2026-10-15T07:00:00Z")
        with self.assertRaisesRegex(ValueError, "future"):
            self.get({}, run="2099-01-01T00:00:00Z")
        F._files.clear()
        with self.assertRaisesRegex(LookupError, "no RAP run from 2013"):
            self.get({}, source="rap", run="2013-05-20T18:00:00Z")
        self.assertEqual(len(self.asked), 1)                       # (no run: the airports around it are not asked)

    def test_the_nam_ended(self):
        r = self.get({"KOKC": bufkit(F.ENDED["nam"])}, source="nam")
        self.assertEqual(r["run"], "2026-11-03T06:00:00Z"); self.assertIn("ended", r["notes"][0])
        with self.assertRaisesRegex(ValueError, "its last run"):
            self.get({}, source="nam", run="2026-12-01T12:00:00Z")

    def test_an_old_hrrr(self):
        """From NOAA's archive: the levels under the ground are left out, and the winds are turned from the grid's north to the true one."""
        from arhtmodelviewer import hrrr as H
        grid = dict(LaDInDegrees=38.5, LoVInDegrees=262.5, Latin1InDegrees=38.5, DxInMetres=3000.0, latitudeOfFirstGridPointInDegrees=21.138123,
                    longitudeOfFirstGridPointInDegrees=237.280472)
        lev, sfc = np.zeros((5, len(H.LEVELS), 353, 600), np.float32), np.zeros((len(H.SFC), 353, 600), np.float32)
        z = 44330 * (1 - (np.array(H.LEVELS) / 1013.25) ** .1903)
        for k, v in enumerate((z, 300 - .0065 * z, np.full(len(z), .004), np.zeros(len(z)), np.full(len(z), 20.0))):
            lev[k] = v[:, None, None]
        for k, v in zip(range(6), (90000.0, 1000.0, 295.0, 285.0, 0.0, 5.0)):
            sfc[k] = v
        with mock.patch.object(H, "fetch_hour", return_value=dict(levels=lev, sfc=sfc, grid=grid)) as f:
            r = self.get({}, station="KBOI", hour=3, run="2016-05-09T18:00:00Z")
        f.assert_called_once_with(dt.datetime(2016, 5, 9, 18, tzinfo=UTC), 3)
        s = snd.parse_any(r["text"])
        self.assertAlmostEqual(s.zsfc, 1000, delta=.1); self.assertAlmostEqual(s.psfc, 90000, delta=1)
        self.assertTrue((s.p[1:] < 89000).all()); self.assertEqual((r["valid"], r["last"]), ("2016-05-09T21:00:00Z", None))
        turn = np.degrees(np.arctan2(s.u[5], s.v[5]))              # along the grid's north, which west of 97.5 W points left of the true one
        self.assertAlmostEqual(turn, np.sin(np.radians(38.5)) * (97.5 - 116.2), delta=.3)

    def test_winds_along_the_grid(self):
        """The HRRR's and RAP's files: turned to true north by what balloons showed (December 2026)."""
        for model, lat, lon, off in (("hrrr", 47.9, -124.6, -16), ("hrrr", 46.9, -68.0, 19), ("hrrr", 35.2, -97.4, 0), ("rap", 47.9, -124.6, -14),
                                     ("rap", 35.2, -97.4, 6.5), ("rap", 46.9, -68.0, 30), ("gfs", 46.9, -68.0, 0), ("nam", 46.9, -68.0, 0)):
            self.assertAlmostEqual(F._grid_turn(model, lat, lon), off, delta=1.5)
    def test_a_feed_that_stopped(self):
        with self.assertRaisesRegex(ValueError, "seems to have stopped"):
            self.get({"KOKC": bufkit(self.start - dt.timedelta(days=57))})

    def test_not_a_model(self):
        with self.assertRaisesRegex(ValueError, "HRRR, RAP, GFS"):
            self.get({}, source="ruc")


class Stations(unittest.TestCase):
    def test_nearest_first(self):
        s = F.stations("raob", 35.2, -97.4)
        self.assertEqual(s[0]["id"], "KOUN")
        self.assertEqual([x["km"] for x in s], sorted(x["km"] for x in s))
        self.assertTrue(all(F._ID.fullmatch(x["id"]) for x in s))
        self.assertTrue(any(x["id"] == "KOKC" for x in F.stations("hrrr", 35.4, -97.6)[:5]))

    def test_balloon_sites_are_where_their_radars_are(self):
        """Iowa State's table had Omaha, Reno and others up to 140 km off (data/upperair/SOURCES.md)."""
        import csv
        from arhtmodelviewer import PROJECT
        with open(PROJECT / "data" / "radars.csv", newline="") as f:
            radars = {r["icao"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)}
        seen = 0
        for s in F.balloon_sites():
            if s["id"] in radars:
                lat, lon = radars[s["id"]]
                km = np.hypot((s["lat"] - lat) * 111.2, (s["lon"] - lon) * 111.2 * np.cos(np.radians(lat)))
                self.assertLess(km, 20, s["id"])
                seen += 1
        self.assertGreater(seen, 20)

    def test_only_sites_with_that_model(self):
        n = {m: {x["id"] for x in F.stations(m, 35.2, -97.4)} for m in F.MODELS}
        self.assertTrue(all(1400 < len(v) < 1600 for v in n.values()), {m: len(v) for m, v in n.items()})
        self.assertIn("C20", n["gfs"]); self.assertNotIn("C20", n["hrrr"])                # (Saskatchewan)
        for s in F.forecast_sites():
            self.assertTrue(F._ID.fullmatch(s["id"]) and s["name"] and s["models"] and -90 < s["lat"] < 90, s)


if __name__ == "__main__":
    unittest.main()
