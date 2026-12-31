"""One player's bad data must not reach the others or the host's map (chase.sync, chase.positions)."""
import json
import re
import unittest
from pathlib import Path

from arhtmodelviewer import chase

GOOD = {"p": [10.0, 20.0, 1.5], "q": [0.0, 0.0, 0.0, 1.0], "v": [3.0, 4.0, 0.0], "st": [0.1, 0.1], "sp": [1, 2, 3, 4],
        "L": [0.3, 0.3, 0.3, 0.3], "g": 2, "b": 0, "lb": 1, "hl": 1, "hg": 0.5, "wx": [12.0, 15.0, 180, 25.0, None, None], "sc": 120}
FOOT = [1.0, 2.0, 0.0, 0.5, 3.0, 1.0, 0, 0, 0, 0, 1.4]


class PlayerState(unittest.TestCase):
    def setUp(self):
        chase._PLAYERS.clear()
        self.a = chase.join({"name": "sender"}, "127.0.0.1", True)["token"]
        self.b = chase.join({"name": "watcher"}, "127.0.0.1", True)["token"]
        self.addCleanup(chase._PLAYERS.clear)

    def seen(self, s):
        """What the other player gets after ``s`` was sent, as strict JSON (what the WebSocket sends)."""
        chase.sync(self.a, {"s": s})
        got = chase.sync(self.b, {"s": GOOD})
        json.dumps(got, allow_nan=False)
        chase.positions()
        return got["players"][0]["s"] if got["players"] else None

    def test_a_good_state_arrives_whole(self):
        self.assertEqual(self.seen(GOOD), GOOD)
        on_foot = {**GOOD, "f": FOOT, "pas": 7}
        self.assertEqual(self.seen(on_foot), on_foot)

    def test_a_bad_car_is_not_passed_on(self):
        for bad in ({"p": [float("nan"), 0, 0]}, {"p": [float("inf"), 0, 0]}, {"p": [1, 2]}, {"p": "abc"}, {"p": None},
                    {"q": [0, 0, 0, 0]}, {"q": [0, 0, 1]}, {"v": [1, None, 2]}, {"st": []}, {"sp": [1]}, {"L": {}},
                    {"p": [10 ** 400, 0, 0]}, {"p": [True, 0, 0]}):
            chase._PLAYERS[self.a]["s"] = None
            self.assertIsNone(self.seen({**GOOD, **bad}), bad)
        self.assertEqual(self.seen(GOOD), GOOD)
        self.assertEqual(self.seen({}), GOOD, "the last good state stays")

    def test_a_bad_extra_is_left_out_and_the_car_kept(self):
        for key, bad in (("wx", ["x", "y", "z"]), ("wx", [None, 1, 2]), ("wx", [1, 2]), ("wx", [1, 2, 3, "t"]), ("f", [1, 2, 3, 4]),
                         ("f", "walk"), ("hg", float("nan")), ("pas", "me"), ("sc", float("inf")), ("extra", float("nan"))):
            got = self.seen({**GOOD, key: bad})
            self.assertEqual(got["p"], GOOD["p"])
            self.assertIsNone(got.get(key), (key, bad))

    def test_a_kind_the_game_has_no_car_for_is_an_suv(self):
        src = (Path(__file__).parents[1] / "web/js/chase/carphys.js").read_text(encoding="utf-8")
        table = src[src.index("const SPECS = {"):src.index("\n  };", src.index("const SPECS = {"))]
        self.assertEqual(set(re.findall(r"^    (\w+): \{$", table, re.M)), set(chase.KINDS))
        for sent, kept in [(k, k) for k in chase.KINDS] + [("toString", "suv"), ("__proto__", "suv"), ("x", "suv")]:
            chase.sync(self.a, {"s": GOOD, "kind": sent})
            self.assertEqual(chase.sync(self.b, {"s": GOOD})["players"][0]["kind"], kept)
        c = chase.join({"name": "third", "kind": "toString"}, "127.0.0.1", True)["token"]
        chase.sync(c, {"s": GOOD})
        self.assertEqual({p["kind"] for p in chase.sync(self.b, {"s": GOOD})["players"]}, {"suv"})

    def test_the_host_map_keeps_everyone(self):
        self.seen({**GOOD, "wx": ["x", "y", "z"]})
        self.assertEqual(sorted(p["name"] for p in chase.positions()), ["sender", "watcher"])

    def test_the_host_map_heading_is_from_north_on_foot_too(self):
        for yaw, heading in ((0.0, 90.0), (1.5707963, 0.0), (3.1415927, 270.0)):       # east, north, west
            self.seen({**GOOD, "f": [1.0, 2.0, 0.0, yaw, *FOOT[4:]]})
            got = next(p for p in chase.positions() if p["name"] == "sender")
            self.assertAlmostEqual((got["heading"] - heading + 180) % 360 - 180, 0, delta=0.1)

    def test_a_passenger_is_on_the_host_map_where_the_driver_is(self):
        driver = chase.sync(self.a, {"s": GOOD})["me"]
        chase.sync(self.b, {"s": {**GOOD, "p": [80000.0, 0.0, 0.0], "pas": driver}})
        at = {p["name"]: p for p in chase.positions()}
        self.assertEqual((at["watcher"]["x"], at["watcher"]["y"]), (at["sender"]["x"], at["sender"]["y"]))
        self.assertEqual(at["watcher"]["riding"], driver)
        chase.sync(self.a, {"s": {**GOOD, "f": [900.0, 2.0, *FOOT[2:]]}})                 # the driver walks off
        at = {p["name"]: p for p in chase.positions()}
        self.assertEqual((at["sender"]["x"], at["watcher"]["x"], at["watcher"]["foot"]), (900.0, 10.0, False))
        chase._PLAYERS.pop(self.a)
        self.assertEqual(chase.positions()[0]["x"], 80000.0, "the driver left: their own car again")


if __name__ == "__main__":
    unittest.main()
