"""University of Wyoming TEXT:LIST soundings, as the site gives them (sounding.parse_wyoming)."""
import unittest

from arhtmodelviewer import sounding

RULE = "-" * 77 + "\n"
NAMES = "   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV\n"
UNITS = "    hPa     m      C      C      %    g/kg    deg   knot     K      K      K \n"


def row(*a):
    return "".join("%7s" % x for x in a) + "\n"


ROWS = "".join(row("%.1f" % (965 - 30 * i), 345 + int(280 * i * (1 + 0.02 * i)), "%.1f" % (26 - 1.9 * i),
                   "%.1f" % (23 - 2.2 * i), 60, "10.00", 180 + 3 * i, 15 + i, "300.0", "340.0", "302.0") for i in range(30))
AFTER = "Station information and sounding indices\n\n                         Station identifier: OUN\n"


class Wyoming(unittest.TestCase):
    def test_as_the_site_gives_it(self):
        s = sounding.parse_any("72357 OUN Norman Observations at 00Z 04 May 1999\n\n" + RULE + NAMES + UNITS + RULE + ROWS + AFTER)
        self.assertEqual(len(s.z), 30)
        self.assertAlmostEqual(float(s.p[0]), 96500.0)
        self.assertAlmostEqual(float(s.T[0]), 299.15)

    def test_without_the_units_line(self):
        self.assertEqual(len(sounding.parse_wyoming(NAMES + RULE + ROWS + AFTER).z), 30)


if __name__ == "__main__":
    unittest.main()
