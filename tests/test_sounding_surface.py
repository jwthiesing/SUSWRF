"""Surface repairs, map comparisons and unchanged bundled profiles."""
import hashlib
import sys
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer import PROJECT, server, sounding as snd, terrain


def profile(z=100, td=15, direction=180, speed=10, wyoming=False):
    rows = [(1000, z, 25, td, direction, speed), (950, 550, 21, 14, 210, 18),
            (900, 1000, 17, 10, 240, 25), (800, 2000, 10, 5, 270, 30)]
    if wyoming:
        header = "   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT\n"
        return snd.parse_any(header + "\n".join("".join(f"{v:>7}" for v in (*r[:4], 60, 10, *r[4:]))
                                               for r in rows))
    return snd.parse_any("%RAW%\n" + "\n".join(",".join(map(str, r)) for r in rows))


class SoundingSurface(unittest.TestCase):
    def test_missing_height(self):
        for wyoming in (False, True):
            for missing in ("", "NaN", -999, -9999, -10000):
                with self.subTest(wyoming=wyoming, missing=missing):
                    s = profile(missing, wyoming=wyoming)
                    self.assertEqual(s.psfc, 100000)
                    self.assertEqual(len(s.z), 4)
                    self.assertEqual(s.z[1], 550)
                    self.assertAlmostEqual(snd._hydrostatic_heights(s.p, s.T, s.qv, s.zsfc)[1], 550)
                    self.assertIn("height", s.warnings[0])
            for z in (-430, -15, 0):
                self.assertEqual(profile(z, wyoming=wyoming).zsfc, z)

    def test_json_nulls(self):
        data = dict(p=[1000, 950, 900], z=[None, None, 1000], T=[25, 21, 17],
                    Td=[None, 14, 10], wdir=[None, 210, 240], wspd=[None, 18, 25])
        s = snd.parse_any(json.dumps(data))
        self.assertEqual(s.psfc, 100000)
        self.assertAlmostEqual(s.Td[0], 268.15)
        self.assertAlmostEqual(snd._hydrostatic_heights(s.p, s.T, s.qv, s.zsfc)[2], 1000)
        self.assertEqual(s.u[0], s.u[1])
        self.assertEqual(len(s.warnings), 2)
        data["z"] = [100, 550, 1000]
        self.assertEqual(snd.parse_any(json.dumps(data)).zsfc, 100)

    def test_missing_dewpoint_and_winds(self):
        for wyoming in (False, True):
            for missing in ("", -999, -9999, -10000):
                for wind in (dict(direction=missing), dict(speed=missing)):
                    s = profile(td=missing, wyoming=wyoming, **wind)
                    self.assertAlmostEqual(s.Td[0], 268.15)
                    self.assertEqual((s.u[0], s.v[0]), (s.u[1], s.v[1]))
                    self.assertIn("wind", s.warnings[0])

    def test_tab_separated_blanks_and_no_winds(self):
        s = snd.parse_sharppy("1000\t\t25\t15\t\t\n950\t550\t21\t14\t\t\n900\t1000\t17\t10\t\t")
        self.assertEqual(s.psfc, 100000)
        self.assertEqual(len(s.warnings), 2)
        self.assertEqual((s.u[0], s.v[0]), (0, 0))

    def test_input_sounding(self):
        s = snd.parse_any("1000 300 14\n-999 300 12 4 3\n100 301 12 -9999 -999\n500 305 8 7 5")
        self.assertEqual(s.zsfc, 0)
        self.assertEqual((s.u[0], s.v[0]), (7, 5))
        self.assertIn("wind", s.warnings[0])
        self.assertEqual(s.surface_warnings(50), s.warnings)
        for ground in (51, 350):
            notes = s.surface_warnings(ground)
            self.assertEqual(len(notes), 2)
            self.assertIn("sea level", notes[-1])

    def test_possible_underground_level_stays(self):
        for winds in ("210,18", "-999,-999"):
            s = snd.parse_sharppy(f"950,550,21,14,210,18\n1000,100,25,15,{winds}\n900,1000,17,10,240,25")
            self.assertEqual(s.zsfc, 100)
            self.assertEqual(s.psfc, 100000)
            self.assertEqual(s.surface_warnings(200), s.warnings)
            for ground, side in ((550, "below"), (-10, "above")):
                note = s.surface_warnings(ground)[-1]
                for part in ("100 m", f"{ground} m", side):
                    self.assertIn(part, note)

    def test_sea_level_pressure_limits(self):
        s = profile(0)
        for p in (969, 970, 1035, 1036):
            s.p[0] = p * 100
            notes = s.surface_warnings()
            if p in (970, 1035):
                self.assertEqual(notes, [])
            else:
                self.assertIn(f"{p} hPa", notes[0])
                self.assertIn("do not fit", notes[0])

    def test_transforms(self):
        s = snd.weisman_klemp()
        s.warnings.append("Surface wind was missing.")
        for result in (s.cleaned(), s.mixed(), s.surface_heated(), s.moistened(1), s.capped(80),
                       s.ice_capped(), s.with_low_level_jet(5), s.mid_moistened(60),
                       s.with_winds_aloft(10), s.with_wind_scale(2)):
            self.assertEqual(result.warnings, s.warnings)
            self.assertIsNot(result.warnings, s.warnings)

    def test_payload(self):
        s = snd.weisman_klemp()
        centre = dict(lat0=35, lon0=-97)
        sim = SimpleNamespace(settings={"map": centre})
        with patch.object(server.APP, "sim", sim), patch.object(terrain, "dem_height", return_value=500) as dem:
            self.assertEqual(server._sounding_payload(s)["warnings"], s.surface_warnings(500))
            dem.assert_called_once_with(35, -97)
            dem.return_value = 0
            self.assertEqual(server._sounding_payload(s, centre={"map": dict(lat0=1, lon0=2)})["warnings"], [])
            dem.assert_called_with(1, 2)

    def test_bundled_arrays(self):
        # SHA-256 of the six consecutive float64 arrays parsed at a97b821.
        # OUN and ARHT: of the text. Their heights had the station's 357 m in them twice, and were corrected after that.
        expected = {
            "ARHT": "397b27f3728a2dfddeec0df38cd500c81650441b31b3022308c59777e0a69092",
            "CBN": "e2c2e38a03b19dec73303ed36899478bfc4f5d2647dc605868609ecbb2b66c0b",
            "MDSD": "439ed86696f4ff3d6f3ce93d79110dbc0d5bc56a1a443350a8aff24103c1d6d2",
            "OUN": "4676b787a8e4101f18360cb2f90d8b7d968e5d77f8e2e200878481350bfa36be",
        }
        for path in (PROJECT / "data" / "soundings").iterdir():
            s = snd.parse_file(path)
            key = path.name.split()[0]
            corrected = key in ("OUN", "ARHT")
            raw = b"\n".join(path.read_bytes().splitlines()) if corrected else b"".join(a.tobytes() for a in (s.z, s.p, s.T, s.qv, s.u, s.v))
            want = expected.pop(key)
            if corrected or sys.platform != "darwin":           # (a Mac's maths library rounds the last digit differently)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), want, path.name)
            self.assertEqual(s.surface_warnings(), [])
            if corrected:
                self.assertAlmostEqual(s.zsfc, 357, delta=.1); self.assertAlmostEqual(s.psfc, 96007, delta=5)          # (the balloon: 959 hPa)
        self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
