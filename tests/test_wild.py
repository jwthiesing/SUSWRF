"""Winter mode (winter.py) and wildfires with their smoke (fire.py, firefuel.py, smoke.py)."""
import base64
import json
import math
import struct
import unittest
import zlib
from types import SimpleNamespace as N

import arhtmodelviewer  # noqa: F401 - chooses the backend
import cupy as cp
import numpy as np

from arhtmodelviewer import fire, sounding, winter
from arhtmodelviewer import firefuel as ff
from arhtmodelviewer import smoke as sm

CELL, HOT, DRY = fire.CELL, 33.0, 12.0
DRYEST = 0.5 * float(sum(ff.equilibrium(HOT, DRY)))                           # what a fire here starts with


def run(minutes, wind, dt=3.0, at=(0.0, 0.0), middle=(0.0, 0.0), each=None, **kw):
    """A fire lit at ``at`` in the middle of a grid round ``middle``, after ``minutes`` of ``wind(t)``."""
    f = fire.Fire(*middle, air=(*wind(0.0), HOT, DRY), **kw)
    f.ignite(*at, 0.0)
    f.step(0.0)
    t = 0.0
    while t < 60 * minutes - 1e-6:
        t += dt
        f.air((), (*wind(t), HOT, DRY))
        f.step(t)
        if each:
            each(f)
    return f


def steady(speed, deg=0.0):
    a = math.radians(deg)
    return lambda t: (speed * math.cos(a), speed * math.sin(a))


def burnt(f):
    """The burnt cells' middles, m."""
    j, i = np.nonzero(cp.asnumpy(~cp.isnan(f.tign)))
    return f.x0 + (i + 0.5) * CELL, f.y0 + (j + 0.5) * CELL


def head(f, deg=0.0):
    x, y = burnt(f)
    a = math.radians(deg)
    return float((x * math.cos(a) + y * math.sin(a)).max())


def cells(f):
    return set(zip(*(np.round((q - 0.5 * CELL) / CELL).astype(int).tolist() for q in burnt(f))))


class Fuel(unittest.TestCase):
    def test_published_spread(self):
        # Anderson (1982), table 1 of the 13 models: chains an hour at 8 % moisture and 5 mph at midflame; the wind here is
        # the one at WIND_Z that gives it.  Only the models of one dead size class: WRF-Fire burns the others as if all
        # their fuel were fine and dead, 1.7 to 10 times too fast.
        for k, want in ((1, 78), (3, 104), (9, 7.5)):
            got = float(ff.spread(k, 0.08, 2.235 / ff.WINDRF[k])) / 0.00558833
            self.assertTrue(0.8 < got / want < 1.25, f"model {k}: {got:.1f} ch/h, published {want}")

    def test_wet_fuel_and_no_fuel_do_not_spread(self):
        for k in range(1, ff.N):
            self.assertGreater(float(ff.spread(k, 0.05, 5.0)), 0.0)
            self.assertLess(float(ff.spread(k, ff.MCE[k] + 0.01, 5.0)), 1e-9, ff.NAMES[k])
        self.assertEqual(float(ff.spread(0, 0.05, 5.0)), 0.0)

    def test_published_flame_length(self):
        # the same table's flames (ft), by Byram's formula: they need the residence time of 384 / s minutes
        for k, want in ((1, 4.0), (3, 12.0), (9, 2.6)):
            u = 2.235 / ff.WINDRF[k]
            got = 0.0775 * float(ff.base(k, 0.08)[4] * ff.spread(k, 0.08, u)) ** 0.46 / 0.3048
            self.assertAlmostEqual(got / want, 1.0, delta=0.25, msg=ff.NAMES[k])

    def test_moisture_follows_the_air(self):
        d, w = ff.equilibrium(np.array([33.0, 10.0]), np.array([12.0, 95.0]))
        self.assertTrue(0.01 < w[0] <= d[0] < 0.05)
        self.assertGreater(w[1], 0.18)


class Spread(unittest.TestCase):
    def test_head_moves_at_rothermels_rate(self):
        for k, speed, deg, minutes in ((1, 6, 0, 15), (1, 6, 26.565, 15), (1, 3, 45, 40), (1, 6, 200, 15), (3, 5, 90, 15), (4, 8, 315, 30),
                                       (6, 8, 120, 45), (2, 8, 0, 30)):
            with self.subTest(fuel=ff.NAMES[k], wind=speed, deg=deg):
                seen = []

                def each(f):
                    if abs(f.t - 30 * minutes) < 0.1:                 # from halfway on: the lighting's size left out
                        seen.append(head(f, deg))
                f = run(minutes, steady(speed, deg), each=each, fuel_at=lambda X, Y: np.full(X.shape, k))
                want = float(ff.spread(k, float(f.mc.mean()), speed)) * 30 * minutes
                self.assertGreater(want, 5 * CELL)
                self.assertAlmostEqual((head(f, deg) - seen[0]) / want, 1.0, delta=0.05 + 0.7 * CELL / want)

    def test_calm_fire_is_round(self):
        x, y = burnt(run(120, steady(0), dt=6.0))
        r, a = np.hypot(x, y), np.arctan2(y, x)
        far = [r[np.abs(a - c) < 0.35].max() for c in np.linspace(-2.7, 2.7, 9)]
        self.assertGreater(min(far), 150)
        self.assertLess(max(far) / min(far), 1.2)

    def test_time_step_does_not_matter(self):
        a, b, c = (run(18, steady(6, 30), dt=dt) for dt in (1.0, 3.0, 6.0))
        for f in (b, c):
            self.assertAlmostEqual(f.stats["area_ha"] / a.stats["area_ha"], 1.0, delta=0.05)
            self.assertAlmostEqual(head(f, 30), head(a, 30), delta=1.5 * CELL)

    def test_faster_uphill(self):
        hill = lambda X, Y: 0.4 * X
        calm = run(60, steady(0), height=hill)
        x, _ = burnt(calm)
        self.assertGreater(x.max(), -2.5 * x.min())
        up, flat, down = (run(10, steady(3, d), height=h) for d, h in ((0, hill), (0, None), (180, hill)))
        self.assertGreater(head(up), head(flat) + 2 * CELL)
        self.assertLess(head(down, 180), head(flat) - CELL)
        want = float(ff.spread(1, float(up.mc.mean()), 3.0, 0.4)) * 600
        self.assertAlmostEqual((head(run(20, steady(3), height=hill)) - head(up)) / want, 1.0, delta=0.12)

    def test_water_stops_it(self):
        for wide in (30, 60, 300):
            with self.subTest(wide=wide):
                river = lambda X, Y: np.where((X > 900) & (X < 900 + wide), 0, 1)
                f = run(25, steady(8), fuel_at=river)
                self.assertGreater(head(f), 800)
                self.assertLess(head(f), 900)
        self.assertEqual(fire.Fire(0, 0, lambda X, Y: np.zeros(X.shape)).ignite(0, 0, 0), 0)

    def test_rain_stops_it(self):
        f = run(5, steady(6))
        n = len(cells(f))
        rain = lambda mm: (cp.stack([cp.full((40, 40), q, cp.float32) for q in (6.0, 0.0, 0.03, 0.02, mm)]), -2e4, -2e4, 1000.0)
        for k in range(1, 401):                                       # 40 mm/h
            f.air([rain(k * 3 / 90.0)])
            f.step(300 + 3 * k)
        soon = len(cells(f))
        self.assertGreater(float(f.mc.min()), ff.MCE[1])
        for k in range(401, 601):
            f.air([rain(k * 3 / 90.0)])
            f.step(300 + 3 * k)
        self.assertGreater(soon, n)
        self.assertEqual(len(cells(f)), soon)

    def test_wet_air_keeps_it_from_spreading(self):
        for k in (1, 4, 5):
            with self.subTest(fuel=ff.NAMES[k]):
                f = fire.Fire(0, 0, lambda X, Y: np.full(X.shape, k), air=(8.0, 0.0, 10.0, 98.0))
                n = f.ignite(0, 0, 0.0)
                for i in range(601):
                    f.air()
                    f.step(3.0 * i)
                self.assertGreater(float(f.mc.min()), ff.MCE[k])
                self.assertEqual(len(cells(f)), n)

    def test_a_fire_in_wet_fuel_goes_out(self):
        for k in (1, 4):
            with self.subTest(fuel=ff.NAMES[k]):
                f = fire.Fire(0, 0, lambda X, Y: np.full(X.shape, k), air=(8.0, 0.0, 10.0, 98.0))
                f.ignite(0, 0, 0.0)
                for i in range(1201):
                    f.air()
                    f.step(3.0 * i)
                self.assertTrue(f.to_json()["out"])

    def test_a_new_fire_beside_a_big_one(self):
        f = fire.Fire(0.0, 0.0)
        for x in range(0, 60000, 7000):
            f.ignite(float(x), 0.0, 0.0)
        self.assertGreater(f.n[1] * CELL, 40e3)
        w, e = f.x0, f.x0 + f.n[1] * CELL
        n = len(cells(f))
        for x in (w + 300.0, 0.5 * (w + e) + 500.0, e - 300.0):               # anywhere on its grid, up to the edge
            took = f.ignite(x, 3000.0, 10.0)
            self.assertGreater(took, 0, x)
            n += took
        self.assertEqual(len(cells(f)), n)

    def test_wind_shift_turns_the_flank_into_a_head(self):
        same, half = run(30, steady(6)), run(15, steady(6))
        shift = run(30, lambda t: (6.0, 0.0) if t < 900 else (0.0, -6.0))
        want = float(ff.spread(1, float(shift.mc.mean()), 6.0)) * 900
        self.assertAlmostEqual((head(shift, 270) - head(half, 270)) / want, 1.0, delta=0.1)
        self.assertGreater(head(shift, 270), 1.5 * head(same, 270))
        x, y = burnt(shift)
        self.assertGreater(np.ptp(x[y < y.min() + 0.5 * want]), 0.5 * head(half))     # on the flank's whole length
        self.assertIsNone(same.to_json()["shift"])
        got = shift.to_json()["shift"]
        self.assertTrue(900 <= got["t"] <= 1000, got)
        self.assertEqual(got["wdir"], 0)
        self.assertAlmostEqual(got["turn"], 90, delta=2)              # west to north: veering

    def test_growing_leaves_the_fire_as_it_was(self):
        fuel = []
        runs = []
        for mid in ((0.0, 0.0), (6000.0, 0.0)):                       # the first is lit near its edge
            got = []
            runs.append(run(20, steady(8, 20), at=(6600.0, 0.0), middle=mid, each=lambda f: got.append(f.got.sum())))
            fuel.append(float(sum(got)))
        a, b = runs
        self.assertGreater(a.n[1], b.n[1])
        A, B = cells(a), cells(b)
        self.assertGreater(len(A), 500)
        self.assertLessEqual(len(A ^ B), 0.005 * len(B))
        self.assertAlmostEqual(fuel[0] / fuel[1], 1.0, delta=0.002)
        self.assertFalse(a.full)

    def test_all_the_fuel_burns_once(self):
        for k in (1, 4):
            with self.subTest(fuel=ff.NAMES[k]):
                island = lambda X, Y: np.where(np.hypot(X, Y) < 450, k, 0)
                got = []
                f = run(120, lambda t: steady(8, 1.2 * t)(t), dt=6.0, fuel_at=island, each=lambda f: got.append(f.got.sum()))
                self.assertEqual(len(cells(f)), int((f.fuel > 0).sum()))
                self.assertAlmostEqual(float(sum(got)) / (len(cells(f)) * ff.LOAD[k]), 1.0, delta=0.01)
                self.assertTrue(f.to_json()["out"])

    def test_a_clock_gone_back_is_waited_out(self):
        f = run(10, steady(6))
        before, t = cells(f), f.t
        for back in (t - 100.0, t - 50.0, t):
            self.assertEqual(f.step(back), 0.0)
            self.assertEqual((float(f.got.sum()), f.t), (0.0, t))
        self.assertEqual(cells(f), before)
        self.assertEqual(f.step(t + 3.0), 3.0)
        self.assertGreater(float(f.got.sum()), 0.0)

    def test_a_far_click_leaves_the_fire_as_it_was(self):
        f = fire.Fire(0.0, 0.0)
        f.ignite(0.0, 0.0, 0.0)
        n = list(f.n)
        for x in (9e9, -200e3, float("nan")):
            self.assertEqual(f.ignite(x, 0.0, 10.0), -1)
        self.assertEqual((f.n, f.full), (n, False))
        self.assertGreater(f.ignite(15e3, 6e3, 10.0), 0)              # a second fire within reach
        self.assertFalse(f.full)

    def test_embers_light_fires_downwind_only(self):
        f = run(20, steady(9), fuel_at=lambda X, Y: np.full(X.shape, 6))
        new = [q for _ in range(60) for q in f.embers(lambda z: (15.0, 0.0))]
        self.assertGreater(len(new), 0)
        self.assertEqual(f.to_json()["embers"], len(new))
        got = cells(f)
        for x, y in new:
            self.assertIn((round((x - 15) / CELL), round((y - 15) / CELL)), {(i + a, j + b) for i, j in got for a in (-1, 0, 1) for b in (-1, 0, 1)})
            self.assertGreater(x, burnt(f)[0].min())


class Crowns(unittest.TestCase):
    """Fire in the trees (off unless a canopy is given), against firefuel.crown and the papers' numbers."""
    MODEL = staticmethod(lambda k: lambda x, y: np.full(np.shape(x), k, np.uint8))

    def pair(self, wind, minutes=12, fuel=10, canopy=1, **kw):
        on = run(minutes, steady(wind), fuel_at=self.MODEL(fuel), canopy_at=self.MODEL(canopy), **kw)
        return on, run(minutes, steady(wind), fuel_at=self.MODEL(fuel), **kw)

    def test_published_thresholds(self):
        # Van Wagner (1977): (0.010 x 3 m x (460 + 25.9 x 100 %))^1.5 kW/m; 3.0 kg/m2/min over 0.15 kg/m3 = 20 m/min
        C = ff.canopy_table()
        self.assertAlmostEqual(float(C[1, 0]), 875.0, delta=1.0)
        self.assertAlmostEqual(float(C[1, 1]) * 60, 20.0, places=3)
        # Cruz et al. (2005): 11.02 U^0.9 CBD^0.19 exp(-0.17 M) m/min, U km/h at 10 m
        self.assertAlmostEqual(ff.crown_rate(0.05, 25 / 3.6 / 1.15) * 60, 11.02 * 25 ** 0.9 * 0.15 ** 0.19 * math.exp(-0.85), delta=0.05)

    def test_the_heat_under_the_crowns_is_the_published_one(self):
        for k, flame in ((8, 1.0), (9, 2.6), (10, 4.8)):                      # Anderson (1982), ft
            I = float(ff.base(k, 0.08)[4] * ff.spread(k, 0.08, 2.235 / ff.WINDRF[k]) * ff.published()[1][k])
            self.assertAlmostEqual(0.0775 * I ** 0.46 / 0.3048, flame, places=6)

    def test_the_head_runs_at_the_crowns_rate(self):
        on, off = self.pair(9.0, 20)
        mc = float(on.mc.mean())
        want, share = ff.crown(10, mc, 9.0)
        self.assertGreater(want, 2.5 * float(ff.spread(10, mc, 9.0)))
        self.assertAlmostEqual(on.stats["ros"] / want, 1.0, delta=0.06)
        self.assertAlmostEqual(float(on.cfb.max()), share, delta=0.03)
        self.assertGreater(on.stats["area_ha"], 4 * off.stats["area_ha"])
        self.assertGreater(on.stats["flame_m"], 2 * off.stats["flame_m"])
        self.assertGreater(on.stats["crown"], 10.0)

    def test_light_wind_torches_trees_and_gains_no_speed(self):
        # (a mixed wood just over its threshold: not enough to go from crown to crown)
        w = next(q for q in np.arange(4.0, 12.0, 0.05) if ff.crown(10, DRYEST, q, 2)[1] > 0.15)
        self.assertEqual(ff.crown(10, DRYEST, w, 2)[0], float(ff.spread(10, DRYEST, w)))
        on, off = self.pair(w, 25, canopy=2)
        self.assertGreater(on.stats["crown_ha"], 0.05)
        self.assertEqual(cells(on), cells(off))

    def test_a_cool_surface_fire_stays_on_the_ground(self):
        on, off = self.pair(6.0, 25, fuel=8)                                  # closed timber litter
        self.assertEqual((on.stats["crown_ha"], cells(on)), (0.0, cells(off)))
        self.assertEqual(float(cp.abs(on.left - off.left).max()), 0.0)

    def test_no_trees_no_crown_fire(self):
        on, off = self.pair(9.0, canopy=0)
        self.assertEqual((on.stats["crown_ha"], cells(on)), (0.0, cells(off)))

    def test_the_needles_burn_once_and_are_given_to_the_air(self):
        seen = [0.0, 0.0]

        def each(f):
            D, W = f.give(-6000.0, -6000.0, 100.0, 120, 120)
            seen[0] += float(D.sum()) * 1e4
            surface = float((f.got / (1.0 + f.mc)).sum()) * CELL ** 2
            seen[1] += float(D.sum()) * 1e4 - surface
            wet = float((f.got * f.mc / (1.0 + f.mc)).sum()) * CELL ** 2
            self.assertAlmostEqual(float(W.sum()) * 1e4, wet + ff.WATER * float(D.sum()) * 1e4 + ff.FOLIAR * float(f.gotc.sum()) * CELL ** 2,
                                   delta=1e-3 * (1.0 + float(W.sum()) * 1e4))
        f = run(10, steady(8.0), each=each, fuel_at=self.MODEL(10), canopy_at=self.MODEL(1))
        burnt_kg = float((f.crowned - f.torch).sum()) * ff.CANOPY_LOAD[1] * CELL ** 2
        self.assertGreater(burnt_kg, 1e4)
        self.assertAlmostEqual(seen[1] / burnt_kg, 1.0, delta=0.01)

    def test_a_second_fire_far_to_the_south_west_keeps_the_first_on_the_page(self):
        f = run(5, steady(3.0))
        first = cells(f)
        self.assertGreater(f.ignite(-10000.0, -10000.0, 300.0), 0)            # (before the next step: a paused run)
        g = json.loads(json.dumps(f.to_json(), allow_nan=False))["grid"]
        a = np.frombuffer(base64.b64decode(g["arr"]), "<u2").reshape(g["ny"], g["nx"])
        self.assertEqual(np.count_nonzero(a), len(first))

    def test_growing_and_the_page(self):
        f, _ = self.pair(12.0, 15, middle=(-5500.0, 0.0))
        self.assertGreater(f.n[1], fire.SIDE0)                                # (it grew, its crowns with it)
        self.assertEqual(f.crowned.shape, tuple(f.n))
        g = json.loads(json.dumps(f.to_json(), allow_nan=False))["grid"]
        c = np.frombuffer(base64.b64decode(g["crown"]), np.uint8)
        a = np.frombuffer(base64.b64decode(g["arr"]), "<u2")
        self.assertEqual(len(c), len(a))
        self.assertEqual(np.count_nonzero(c[a == 0]), 0)
        self.assertGreater(c.max(), 240)

    def test_embers_count_once_they_have_built_up(self):
        f, _ = self.pair(9.0, 15)
        blow = lambda z: (12.0, 0.0)
        self.assertEqual([q for _ in range(60) for q in f.embers(blow)], [])
        self.assertGreater(len(f.landed), 20)
        x = head(f)
        f.t += fire.EMBER_CROWN
        hits = f.embers(blow)
        self.assertGreater(max(q[0] for q in hits), x + 300)
        self.assertEqual(f.stats["embers"], len(hits))

    def test_embers_do_not_run_away_with_the_rate(self):
        f = fire.Fire(0.0, 0.0, air=(9.0, 0.0, HOT, DRY), fuel_at=self.MODEL(10), canopy_at=self.MODEL(1))
        for i in range(-3, 4):
            f.ignite(0.0, 700.0 * i, 0.0)
        f.step(0.0)
        for t in range(3, 2703, 3):
            f.air((), (9.0, 0.0, HOT, DRY))
            f.step(float(t))
            if t % 9 == 0:
                f.embers(lambda z: (9.0 + z / 300.0, 0.0))
        self.assertGreater(f.stats["embers"], 0)
        self.assertLess(head(f) / (2700 * ff.crown(10, float(f.mc.mean()), 9.0)[0]), 1.6)


class IntoTheModel(unittest.TestCase):
    def test_give_keeps_the_mass(self):
        f = run(12, steady(6))
        want = float(f.got.sum(dtype="f8")) * CELL ** 2
        wet = float((f.got * f.mc / (1 + f.mc)).sum(dtype="f8")) * CELL ** 2
        self.assertGreater(want, 0)
        for dx, x0, y0 in ((250.0, -10e3, -9.9e3), (1000.0, -31.3e3, -40e3), (77.0, -3e3, -4e3)):
            D, W = f.give(x0, y0, dx, 160, 180)
            self.assertAlmostEqual(float(D.sum(dtype="f8")) * dx * dx / (want - wet), 1.0, delta=1e-4)
            self.assertAlmostEqual(float(W.sum(dtype="f8")) * dx * dx / (wet + ff.WATER * (want - wet)), 1.0, delta=1e-4)

    def test_heat_puts_the_fuels_joules_into_the_air(self):
        f = run(12, steady(6))
        th0, ps = 308.0, 95000.0
        for dx, dz, hill, flat in ((250.0, 60.0, 0.0, True), (1000.0, 100.0, 0.0, True), (250.0, 60.0, 1500.0, False)):
            with self.subTest(dx=dx, hill=hill):
                zw = np.arange(41) * dz * (1 + 0.02 * np.arange(41))
                deep = np.diff(zw) * (1 - hill / zw[-1])                      # its levels squeezed over high ground
                z = hill + 0.5 * (zw[1:] + zw[:-1]) * (1 - hill / zw[-1])
                nz, ny, nx = 40, 80, 90
                ex = (ps / 1e5) ** 0.2857 - 9.81 * z / (1005.0 * th0)         # a well mixed layer in balance
                full = lambda a: cp.asarray(np.broadcast_to(np.reshape(a, (-1, 1, 1)), (nz, ny, nx)), cp.float32)
                st = N(thp=full(0.0), qv=full(0.005), thb=cp.full(nz, th0, cp.float32) if flat else full(th0),
                       p=full(1e5 * ex ** 3.5), ht=cp.full((ny, nx), hill, cp.float32))
                p = N(env=N(grid=N(dx=dx), z_w=zw, base=N(thb=np.full(nz, th0)), sounding=N(psfc=ps)), state=st,
                      rect=N(ny=ny, nx=nx), world_x0=lambda: -nx * dx / 2, world_y0=lambda: -ny * dx / 2)
                fire.heat(p, f)
                m = 1e5 * ex ** 3.5 / (287.04 * th0 * ex) * deep * dx * dx    # kg of air a cell
                D, W = f.give(-nx * dx / 2, -ny * dx / 2, dx, ny, nx)
                th, qv = (cp.asnumpy(a.sum(axis=(1, 2), dtype="f8")) for a in (st.thp, st.qv - full(0.005)))
                self.assertAlmostEqual((th * ex * m).sum() * 1005.0 / (float(D.sum()) * dx * dx * ff.HEAT_J), 1.0, delta=0.01)
                self.assertAlmostEqual((qv * m).sum() / (float(W.sum()) * dx * dx), 1.0, delta=0.01)
                self.assertGreaterEqual(float(st.thp.min()), 0.0)
                self.assertGreater(th[0], th[-1])


def puff(dx=150.0, kg=0.02):
    S = sm.Smoke(0.0, 0.0, dx)
    b = cp.zeros((S.n, S.n), cp.float32)
    b[124:132, 124:132] = kg
    S.emit(b, 50.0)
    return S, 64 * kg * dx * dx * sm.PM


def decode(blob):
    """BRIEF: u32 LE header length, JSON padded to 4 bytes, nz*ny*nx bytes, ny*nx bytes of glow."""
    n, = struct.unpack_from("<I", blob)
    assert n % 4 == 0
    h = json.loads(blob[4:4 + n])
    a = np.frombuffer(blob, np.uint8, offset=4 + n)
    m = h["nz"] * h["ny"] * h["nx"]
    assert len(a) == m + h["ny"] * h["nx"]
    b = a[:m].reshape(h["nz"], h["ny"], h["nx"]).astype(float)
    return h, np.where(b > 0, h["lo"] * (2.0 ** ((b - 1) / h["k"]) - 1), 0.0), a[m:].reshape(h["ny"], h["nx"])


class SmokeBox(unittest.TestCase):
    def test_carried_by_the_wind_with_its_mass_kept(self):
        S, kg = puff()
        self.assertAlmostEqual(S.mass() / kg, 1.0, delta=0.005)
        kg = S.mass()
        S.background(np.full(sm.NZ, 12.0), np.full(sm.NZ, -5.0))
        S.W[2] = (6 * cp.exp(-((cp.asarray(sm.ZH) - 2000) / 1500) ** 2))[:, None, None]
        mid = lambda: [float((S.q * a).sum(dtype="f8") / S.q.sum(dtype="f8")) for a in (cp.arange(S.n)[None, None], cp.arange(S.n)[None, :, None])]
        a = mid()
        for _ in range(300):
            S.step(2.0)
        b = mid()
        self.assertAlmostEqual((b[0] - a[0]) * S.dx, 7200, delta=0.1 * S.dx)
        self.assertAlmostEqual((b[1] - a[1]) * S.dx, -3000, delta=0.1 * S.dx)
        self.assertAlmostEqual(S.mass() / kg, 1.0, delta=1e-4)
        self.assertGreaterEqual(float(S.q.min()), 0.0)
        z = cp.asarray(sm.ZH)
        self.assertGreater(float((S.q.sum(axis=(1, 2)) * S.dz * z).sum() / (S.q.sum(axis=(1, 2)) * S.dz).sum()), 500)

    def test_packet_decodes_to_the_field(self):
        S, _ = puff()
        S.background(np.full(sm.NZ, 9.0), np.full(sm.NZ, 4.0))
        S.W[2] = 3.0
        for _ in range(100):
            S.step(3.0)
        glow = cp.zeros((S.n, S.n), cp.float32)
        glow[140, 150] = 0.5
        h, got, light = decode(zlib.decompress(zlib.compress(S.packet(42.0, glow=glow), 1)))
        self.assertEqual((h["t"], h["dx"]), (42.0, S.dx))
        i, j = round((h["x0"] - S.x0) / S.dx), round((h["y0"] - S.y0) / S.dx)
        q = cp.asnumpy(S.q)
        want = q[:h["nz"], j:j + h["ny"], i:i + h["nx"]]
        on = want > 0.05
        self.assertLess(want.max(), h["lo"] * 2.0 ** (250 / h["k"]))          # (within what a byte holds)
        self.assertGreater(on.sum(), 500)
        step = 2 ** (1 / h["k"]) - 1
        self.assertLess(np.abs(got[on] / want[on] - 1).max(), step * (1 + h["lo"] / 0.05) + 1e-3)
        self.assertTrue(np.all(got[want < 0.004] == 0))
        q[:h["nz"], j:j + h["ny"], i:i + h["nx"]] = 0
        self.assertLessEqual(q.max(), 0.5 * h["lo"])                          # nothing left out
        self.assertEqual(light[140 - j, 150 - i], 127)
        self.assertEqual(np.count_nonzero(light), 1)
        zw = h["dz0"] * (h["r"] ** np.arange(sm.NZ + 1) - 1) / (h["r"] - 1)
        self.assertAlmostEqual(zw[-1] / sm.TOP, 1.0, delta=1e-3)
        np.testing.assert_allclose(zw, sm.ZW, rtol=1e-6)

    def test_a_coarser_packet_keeps_the_smoke(self):
        S, kg = puff()
        S.background(np.full(sm.NZ, 9.0), np.full(sm.NZ, 4.0))
        for _ in range(200):
            S.step(3.0)
        h, got, _ = decode(S.packet(0.0, side=16))
        self.assertGreater(h["dx"], S.dx)
        self.assertLessEqual(max(h["nx"], h["ny"]), 16)
        dz = np.diff(sm.ZW)[:h["nz"], None, None]
        self.assertAlmostEqual((got * dz).sum() * h["dx"] ** 2 * 1e-6 / kg, 1.0, delta=0.04)

    def test_the_thickest_smoke_is_the_last_byte(self):
        S, _ = puff(kg=500.0)
        h, got, _ = decode(S.packet(0.0))
        self.assertAlmostEqual(got.max(), h["lo"] * (2 ** (254 / h["k"]) - 1), places=6)
        self.assertGreater(got.max() * h["ext"] * S.dx, 5.0)                  # opaque within a cell

    def test_no_smoke_no_packet(self):
        self.assertIsNone(sm.Smoke(0, 0, 150.0).packet(0.0))


    def test_keeps_up_when_the_wind_jumps(self):
        S, _ = puff(dx=100.0)
        mid = lambda: float((S.q.sum((0, 1)) * cp.arange(S.n)).sum() / S.q.sum()) * S.dx
        for _ in range(3):
            S.step(3.0)
        a, kg = mid(), S.mass()
        for k in range(1, 11):
            S.background(np.full(sm.NZ, 45.0), np.zeros(sm.NZ))
            S.step(6.0)
            self.assertAlmostEqual(mid() - a, 45.0 * 6.0 * k, delta=0.02 * 270 * k)
        self.assertAlmostEqual(S.mass() / kg, 1.0, delta=1e-4)

    def test_the_box_follows_without_moving_the_smoke(self):
        S, _ = puff(dx=100.0)
        at = lambda: (S.x0 + (float((S.q.sum((0, 1)) * cp.arange(S.n)).sum() / S.q.sum()) + 0.5) * S.dx, S.mass(), S.y0)
        a, x0 = at(), S.x0
        S.follow(0.2 * S.n * S.dx, 0.0)                                       # still well inside
        self.assertEqual((at(), S.x0), (a, x0))
        S.follow(0.4 * S.n * S.dx, 0.0)
        b = at()
        self.assertGreater(S.x0, x0 + 5000)
        self.assertAlmostEqual(b[0], a[0], delta=1.0)
        self.assertAlmostEqual(b[1] / a[1], 1.0, delta=1e-5)
        self.assertEqual(b[2], a[2])


class OnARun(unittest.TestCase):
    """RunFire on an engine with no patches: a clock, the environment's wind, and its checkpoints."""

    def go(self, times, checkpoint=None, by_hand=(), cfg={}, **env):
        z = np.arange(25.0, 16000.0, 250.0)
        env = N(terrain=None, z_h=z, u_ground=np.full(len(z), 8.0), v_ground=np.zeros(len(z)),
                sounding=N(T=np.array([306.0]), Td=np.array([274.0])), **env)
        eng = N(t=0.0, patches=[], nest_patches=lambda: [], note=lambda *a: None, hold_point=None, add_start=lambda s: None, _checkpoint=None)
        r = fire.RunFire(N(engine=eng, env=env), {"spotting": False, "ignitions": [{"x": 0.0, "y": 0.0, "at_min": 0.0}], **cfg})
        clicks = list(by_hand)                                                # each once: not clicked again after a rollback
        self.took = []
        for t in times:
            eng.t = float(t)
            if t == checkpoint:
                eng._checkpoint = (eng.t,)
            while clicks and clicks[0][0] == t:
                self.took.append(r.ignite(*clicks.pop(0)[1:], eng.t))
            r.step()
        return r

    def test_a_rollback_ends_as_the_run_without_one(self):
        on, click = list(range(0, 603, 3)), [(420, -3000.0, -3000.0)]
        a = self.go(on, by_hand=click)
        b = self.go(on[:151] + list(range(300, 603, 3)), checkpoint=300, by_hand=click)      # at 450 s back to 300
        A, B = cells(a.fire), cells(b.fire)
        self.assertGreater(len(A), 100)
        self.assertLessEqual(len(A ^ B), 0.02 * len(A))
        self.assertTrue(any(i < -90 for i, _ in B))                           # the one lit by hand is there again
        self.assertAlmostEqual(b.smoke.mass() / a.smoke.mass(), 1.0, delta=0.02)
        t = [q[0] for q in b.album.all]
        self.assertEqual(t, sorted(t))

    def test_a_click_just_after_the_checkpoint_survives_a_rollback(self):
        on = list(range(0, 303, 3))
        r = self.go(on, checkpoint=300)
        r.ignite(-3000.0, -3000.0, 300.0)
        for t in list(range(303, 453, 3)) + list(range(300, 453, 3)):         # back to 300 without its fire
            r.sim.engine.t = float(t)
            r.step()
        self.assertTrue(any(i < -90 for i, _ in cells(r.fire)))

    def test_crowns_come_back_with_a_rollback(self):
        on, cfg = list(range(0, 603, 3)), {"fuel": 10, "crown": True}
        a, b = self.go(on, cfg=cfg), self.go(on[:151] + list(range(300, 603, 3)), checkpoint=300, cfg=cfg)
        A, B = cells(a.fire), cells(b.fire)
        self.assertGreater(a.fire.stats["crown_ha"], 1.0)
        self.assertLessEqual(len(A ^ B), 0.02 * len(A) + 1)
        self.assertAlmostEqual(float(b.fire.crowned.sum() / a.fire.crowned.sum()), 1.0, delta=0.03)

    def test_crown_fire_is_off_unless_asked_for(self):
        for cfg in ({"fuel": 10}, {"fuel": 10, "crown": False}):
            self.assertIsNone(self.go(range(0, 30, 3), cfg=cfg).fire.canopy)

    def test_only_conifers_and_mixed_woods_carry_it(self):
        lc = N(category=lambda x, y: np.asarray(x).astype(np.uint8))
        r = fire.RunFire(N(env=N(landcover=lc, latlon=lambda x, y: (x, y))), {"crown": True})
        self.assertEqual(r._canopy(np.array([1, 3, 5, 2, 4, 10, 17]), 0).tolist(), [1, 1, 2, 0, 0, 0, 0])

    def test_a_far_fire_after_the_first_is_out(self):
        near = lambda x, y: np.where((np.hypot(x, y) < 200) | (np.hypot(x - 200e3, y) < 5e3), 10, 17)
        r = self.go(range(0, 2703, 3), by_hand=[(60, 200e3, 0.0), (2400, 200e3, 0.0)],
                    latlon=lambda x, y: (x, y), landcover=N(category=near))
        self.assertEqual(self.took, [False, True])                            # too far while the first burns
        self.assertGreater(burnt(r.fire)[0].min(), 190e3)
        self.assertFalse(r.to_json()["out"])

    def test_smoke_drifts_downwind_of_the_fire(self):
        r = self.go(range(0, 603, 3))
        S = r.smoke
        x = float((S.q.sum((0, 1)) * (cp.arange(S.n) + 0.5)).sum() / S.q.sum()) * S.dx + S.x0
        self.assertGreater(x, burnt(r.fire)[0].mean() + 800)


class Past(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        S = cls.S = sm.Smoke(0.0, 0.0, 100.0)
        S.background(np.full(sm.NZ, 6.0), np.zeros(sm.NZ))
        r = cls.r = fire.RunFire(None, {})
        cls.seen = {}

        def each(f):
            f._since = 3.0
            S.emit(f.give(S.x0, S.y0, S.dx, S.n, S.n)[0], 50.0)
            S.step(3.0)
            r.album.add(f, S)
            cls.seen[f.t] = (f.stats["area_ha"], S.mass())
        r.fire = cls.f = run(10, steady(6), each=each)

    def test_the_picture_of_that_time(self):
        A = self.r.album
        self.assertIsNone(A.at(1.0))
        self.assertEqual(A.at(None)[0], A.all[-1][0])
        for t in (30.0, 151.5, 400.0, 1e9):
            got, stats, _, blob = A.at(t)
            self.assertTrue(got <= t and min(t, 600.0) - got < fire.PAST_EVERY + 3.0)
            h, q, _ = decode(blob)
            self.assertEqual(h["t"], got)
            area, kg = self.seen[got]
            self.assertEqual(stats["area_ha"], area)
            self.assertAlmostEqual((q * np.diff(sm.ZW)[:h["nz"], None, None]).sum() * h["dx"] ** 2 * 1e-6 / kg, 1.0, delta=0.04)

    def test_glow_lies_on_the_front(self):
        h, _, light = decode(self.r.album.at(None)[3])
        j, i = np.nonzero(light > 25)
        x, y = h["x0"] + (i + 0.5) * h["dx"], h["y0"] + (j + 0.5) * h["dx"]
        bx, by = burnt(self.f)
        self.assertGreater(len(x), 5)
        self.assertGreater(x.max(), bx.max() - 200)
        for lo, hi, q in ((bx.min(), bx.max(), x), (by.min(), by.max(), y)):
            self.assertTrue(lo - 200 < q.min() and q.max() < hi + 200)

    def test_album_keeps_to_its_memory(self):
        A, old = fire.Album(), fire.PAST_BYTES
        fire.PAST_BYTES = 3e4
        self.addCleanup(setattr, fire, "PAST_BYTES", old)
        blob = bytes(10000)
        box = N(x0=0, y0=0, dx=100.0, n=8, packet=lambda t, glow=None: blob)
        for t in range(0, 100, 5):
            A.add(N(t=float(t), lit=False, stats={}, shift=None), box)
        self.assertEqual([q[0] for q in A.all], [85.0, 90.0, 95.0])

    def test_album_cut_at_a_rollback(self):
        A = fire.Album()
        box = N(x0=0, y0=0, dx=100.0, n=8, packet=lambda t, glow=None: bytes(100))
        pic = lambda t: A.add(N(t=float(t), lit=False, stats={}, shift=None), box)
        for t in range(0, 50, 5):
            pic(t)
        A.cut(22.0)
        self.assertEqual(([q[0] for q in A.all], A.bytes), ([0.0, 5.0, 10.0, 15.0, 20.0], 500))
        pic(23)                                                               # and it goes on from there
        self.assertEqual(A.at(None)[0], 23.0)

    def test_what_the_page_gets(self):
        d = json.loads(json.dumps(self.r.to_json(), allow_nan=False))
        for k in ("ver", "t", "cell", "area_ha", "ros", "flame_m", "wind", "wdir", "mc", "gw", "embers", "shift", "full", "out", "grid"):
            self.assertIn(k, d)
        self.assertNotIn("smoke", d)
        self.assertAlmostEqual(d["wind"], 6.0, places=2)
        self.assertAlmostEqual(d["wdir"], 270.0, places=1)
        self.assertGreater(d["ros"], 0.5)
        self.assertGreater(d["gw"], 0.0)
        g = d["grid"]
        a = np.frombuffer(base64.b64decode(g["arr"]), "<u2").reshape(g["ny"], g["nx"])
        self.assertEqual(np.count_nonzero(a), len(cells(self.f)))
        self.assertAlmostEqual(np.count_nonzero(a) * d["cell"] ** 2 / 1e4, d["area_ha"], delta=0.05 * d["area_ha"])       # (counted every LOOK s)
        j, i = np.nonzero(a)
        when = g["t0"] + g["tick"] * (a[j, i] - 1.0)
        J, I = np.round((g["y0"] - self.f.y0) / CELL + j).astype(int), np.round((g["x0"] - self.f.x0) / CELL + i).astype(int)
        self.assertLess(np.abs(when - cp.asnumpy(self.f.tign)[J, I]).max(), g["tick"] + 0.01)
        self.assertNotIn("grid", self.r.to_json(d["ver"]))

    def test_the_page_behind_the_model_gets_its_own_time(self):
        now, old = self.r.to_json(), self.r.to_json(at=300.0)
        self.assertEqual(old["t"], 300.0)
        self.assertLess(old["area_ha"], 0.7 * now["area_ha"])
        self.assertEqual(self.r.to_json(at=1.0)["area_ha"], 0.0)
        g = old["grid"]
        a = np.frombuffer(base64.b64decode(g["arr"]), "<u2")
        shown = np.count_nonzero((a > 0) & (g["t0"] + g["tick"] * (a - 1.0) <= 300.0)) * CELL ** 2 / 1e4
        self.assertAlmostEqual(shown / old["area_ha"], 1.0, delta=0.12)


class Winter(unittest.TestCase):
    def test_soundings_read_back(self):
        for kind, lo, hi in (("lake", -10, -8), ("blizzard", -11, -9), ("fire", 32, 34), ("pyrocu", 30, 42)):
            s = sounding.parse_any(winter.sounding(kind))
            self.assertTrue(lo < s.T[0] - 273.15 < hi, kind)
            self.assertTrue(np.all(np.diff(s.p) < 0), kind)
            self.assertGreater(np.min(np.diff(s.theta) / np.diff(s.z)), -5e-4, kind)      # nothing superadiabatic

    def test_the_pictures_kept_stay_within_their_memory(self):
        w = winter.RunWinter.__new__(winter.RunWinter)
        w.past = []
        for k in range(300):
            w.keep(20.0 * k, [(0.0, 0.0, 1000.0, np.empty((6, 800, 800), np.float32))])
        self.assertLessEqual(sum(q[3].nbytes for _, s in w.past for q in s), w.KEEP_BYTES)
        self.assertEqual((w.past[-1][0], len(w.past)), (5980.0, 16))
        w.past = []
        for k in range(300):
            w.keep(20.0 * k, [(0.0, 0.0, 1000.0, np.empty((6, 40, 40), np.float32))])
        self.assertEqual(len(w.past), w.KEEP)

    def test_visibility(self):
        z = np.zeros(1)
        see = lambda q, w, tc, cm: float(winter.visibility_km(z + q, z, z, 1.3, z + w, z + tc, z + cm)[0][0])
        self.assertGreater(see(0, 5, -10, 10), 50)
        self.assertLess(see(0, 18, -10, 10), 0.45)            # a ground blizzard
        self.assertGreater(see(0, 18, -10, 0), 50)            # no snow to blow
        self.assertGreater(see(0, 18, 3, 10), 50)             # wet snow stays down
        self.assertLess(see(1e-3, 3, -10, 10), 0.4)           # heavy snowfall alone
        self.assertLess(see(2e-4, 16, -10, 10), see(2e-4, 5, -10, 10))

    def test_ideal_lake(self):
        L = winter.Lake.__new__(winter.Lake)
        L.real, L.a, L.b, L.angle = False, 80e3, 30e3, math.radians(270.0)
        w = L.water(np.array([0.0, -119e3, -40e3, 41e3]), np.array([0.0, 0.0, 31e3, 0.0]))
        self.assertEqual(w.tolist(), [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
