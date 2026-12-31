"""A sounding whose columns are not what they are read as gives a warning (sounding.misread); the formats that work give none."""
import unittest
from pathlib import Path

from arhtmodelviewer import sounding as snd

ROWS = [(1008.5, 109.0, 9.04, 1.17, 119.0, 5.6), (998.9, 188.8, 11.54, .17, 127.6, 12.8), (900.0, 1050.0, 6.0, -5.0, 180.0, 9.0),
        (850.0, 1500.0, 4.9, -10.3, 211.2, 7.5), (700.0, 3080.0, -2.0, -8.5, 290.0, 12.0), (500.0, 5680.0, -19.0, -38.0, 313.0, 31.0)]
UV = [(*r[:4], u, v) for r, (u, v) in zip(ROWS, [(4.9, 2.7), (10.1, 7.8), (.2, 9.1), (3.9, 6.4), (11.5, 3.3), (23.5, 23.1)])]


def text(rows, header="", sep=","):
    return header + "\n".join(sep.join(map(str, r)) for r in rows)


class Misread(unittest.TestCase):
    def test_wind_components(self):
        for t in (text(UV, "p,z,T,Td,u,v\n"), text(UV, "p z T Td u v\n", " "), text(UV, "pres,hght,temp,dwpt,u(kt),v(kt)\n"),
                  *(text(UV, f"p,z,T,Td,{h}\n") for h in ("u_wind,v_wind", "U-wind,V-wind", "uwnd,vwnd", "wind_u,wind_v"))):
            snd.parse_any(t)                                   # it loads, as before
            self.assertIn("u and v", snd.misread(t))

    def test_components_without_a_header(self):
        self.assertIn("impossible", snd.misread(text([(*r[:4], -r[4], r[5]) for r in UV])))

    def test_other_order(self):
        t = text([(r[0], r[1], r[2], r[3], r[5], r[4]) for r in ROWS], "p,z,T,Td,wspd,wdir\n")
        self.assertIn("another order", snd.misread(t))
        t = text([(k, *r) for k, r in enumerate(ROWS)], "time,p,z,T,Td,wdir,wspd\n")
        self.assertIn("another order", snd.misread(t))

    def test_a_title_is_no_wind(self):
        self.assertIsNone(snd.misread("%TITLE%\nKOUN 26 04 2011 35.23 -97.46\n%RAW%\n" + text(ROWS) + "\n%END%"))
        self.assertIsNone(snd.misread(text([(*r, 1, 2) for r in ROWS], "p,z,T,Td,wdir,wspd,u,v\n")))

    def test_what_works_is_left_alone(self):
        missing = [(*r[:4], m, m) for r, m in zip(ROWS, (-999, -9999., 999))] + ROWS
        for t in (text(ROWS), text(ROWS, sep=" "), text(ROWS, "p,z,T,Td,wdir,wspd\n"), text(ROWS, "LEVEL,HGHT,TEMP,DWPT,WDIR,WSPD\n"), text(missing),
                  "%TITLE%\nX\n%RAW%\n" + text(ROWS) + "\n%END%", "1000 300 14\n100 301 13 -5 -3\n500 302 12 -6 -2\n", '{"level": []}', ""):
            self.assertIsNone(snd.misread(t), t[:60])

    def test_the_soundings_that_come_with_it(self):
        files = [p for p in (Path(__file__).parents[1] / "data" / "soundings").rglob("*") if p.is_file()]
        self.assertTrue(files)
        for p in files:
            self.assertIsNone(snd.misread(p.read_text(errors="replace")), p.name)


if __name__ == "__main__":
    unittest.main()
