"""The radar's, the maps' and the cloud's single kernels on a Mac's GPU, against the array operations they stand for.
python -m unittest tests.test_metal_radar (a Mac with Apple silicon; elsewhere all skipped).

Exact where the two do the same roundings.  log10 is NumPy's in the one and Metal's in the other (a unit or two in the last
place), and SciPy adds a filter's products in binary64 where the kernels add in binary32.  Those tolerances are far inside what
the GPU and the processor differ by on the same route: up to 0.2 dBZ in single gates of a sweep, on steep gradients."""
import datetime
import os
import sys
import threading
import unittest
from types import SimpleNamespace as N
from unittest import mock

if sys.platform != "darwin":
    raise unittest.SkipTest("for a Mac")
if os.environ.setdefault("ARHTMODELVIEWER_BACKEND", "metal") != "metal":
    raise unittest.SkipTest("for the Metal backend")
from arhtmodelviewer import metal
if not metal.available():
    raise unittest.SkipTest(f"no Metal here ({metal.WHY})")
from arhtmodelviewer import backend, filters, geo, metal_interp, products, volume
from arhtmodelviewer import radar as rd
import cupy as cp
import numpy as np
from cupyx.scipy import ndimage
from scipy import ndimage as nd
from arhtmodelviewer.metal import kernels as K, rt

if not backend.on_metal():
    raise unittest.SkipTest("another test chose the backend")
f4 = np.float32
NZ, NY, NX, DX = 30, 80, 96, 1000.0
ZW = np.linspace(0.0, 15000.0, NZ + 1)
ZH = 0.5 * (ZW[1:] + ZW[:-1])
SWITCHES = ("FAST_VROT", "FAST_SAMPLE", "FAST_CONTAM", "FAST_NOISE")


def storm():
    """A made-up storm on the grid: Z factors (mm6/m3), winds, all smooth but for a little grain."""
    r = np.random.default_rng(4)
    z, y, x = np.meshgrid(ZH, (np.arange(NY) - NY / 2) * DX, (np.arange(NX) - NX / 2) * DX, indexing="ij")
    d = np.hypot(x, y) + 1.0
    zh = 10.0 ** (0.1 * (55.0 * np.exp(-(d / 14e3) ** 2) * np.exp(-(z / 9e3) ** 2) + r.normal(0, 1, x.shape))) * (d < 30e3)
    vt = 25.0 * (d / 3e3) * np.exp(-d / 6e3)
    f = dict(zh=zh, zv=zh * 0.8, rz=zh * 0.88, kdp=2e-5 * zh, vt=4.0 + 0.0 * x, uc=8 + z / 500 - vt * y / d + r.normal(0, .5, x.shape),
             vc=3 + vt * x / d + r.normal(0, .5, x.shape), wc=20 * np.exp(-(d / 5e3) ** 2) * np.sin(np.pi * z / 15e3) + r.normal(0, .01, x.shape), tke=1.0 + 0 * x)
    return {k: v.astype(f4) for k, v in f.items()}


S = storm()


def queued(a):
    """``a`` as the model leaves it: still being written on the GPU."""
    out = cp.asarray(a).copy()
    if out.dtype == f4:
        out += f4(0)
    return out


def host(x):
    return cp.asnumpy(x).copy() if isinstance(x, cp.ndarray) else x


def on_gpu(*names):
    """The kernels ran on the GPU, not on the processor in its place."""
    return {n: (K.LAUNCHED[n, "metal"] > 0, K.REASONS.get(n)) for n in names}


class Case(unittest.TestCase):
    def both(self, run):
        """(array operations, kernels): run() each way."""
        with mock.patch.multiple(rd, **dict.fromkeys(SWITCHES, False)), mock.patch.object(filters, "_on_gpu", lambda: False):
            plain = run()
        self.assertTrue(all(getattr(rd, k) for k in SWITCHES) and rd._gpu_kernels() and filters._on_gpu())
        return plain, run()

    def ran(self, *names):
        for n, (there, why) in on_gpu(*names).items():
            self.assertTrue(there, f"{n} did not run on the GPU: {why}")

    def same(self, a, b, what=""):
        a, b = host(a), host(b)
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), what)
        self.assertTrue(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), what)

    def near(self, a, b, tol, what=""):
        a, b = host(a), host(b)
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), what)
        self.assertTrue((np.isnan(a) == np.isnan(b)).all(), what)
        self.assertLessEqual(float(np.nanmax(np.abs(a - b))), tol, what)


class Radar(Case):
    KINDS = [("wsr88d", 0), ("wsr88d", 1), ("tdwr", 0)]

    @classmethod
    def setUpClass(cls):
        cls.proj = geo.Lambert(35.2, -97.6)
        g = {k: cp.asarray(v) for k, v in S.items()}
        logs = {n: cp.asarray(np.log(np.maximum(S[k], rd.Z_FLOOR))) for n, k in (("lzh", "zh"), ("lzv", "zv"), ("lrz", "rz"))}
        cls.field = N(patch_id=0, x0=-NX * DX / 2, y0=-NY * DX / 2, nx=NX, ny=NY, nz=NZ, dx=DX, ztop=float(ZW[-1]), hgt=None, clean_box=None,
                      tornadoes=None, tornado_winds=None, z_h=cp.asarray(ZH, dtype=cp.float32), **g, **logs)

    def radar(self, kind, k):
        r = rd.Radar(icao="KTLX", lat=35.2, lon=-97.3, kind=kind)
        r.x, r.y = (float(v) for v in self.proj.fwd(r.lat, r.lon))
        return r, r.cuts[k]

    def sampled(self, r, c):
        return rd.sample_cut(r, c, self.proj, [self.field], wind=(ZH, 5.0 + ZH / 500.0, 2.0 + 0.0 * ZH))

    @staticmethod
    def give(d):
        return {k: queued(v) if isinstance(v, np.ndarray) else v for k, v in d.items()}

    def compare(self, a, b, tol, what):
        self.assertEqual(set(a), set(b))
        for k in a:
            if isinstance(a[k], (np.ndarray, cp.ndarray)):
                self.near(a[k], b[k], tol[k], f"{what} {k}") if k in tol else self.same(a[k], b[k], f"{what} {k}")
            else:
                self.assertEqual(a[k], b[k])

    def test_vrot(self):
        for dx, cyc in ((DX, 1.0), (500.0, -1.0), (2000.0, 1.0)):
            a, b = self.both(lambda: rd.lowlevel_vrot(queued(S["uc"]), queued(S["vc"]), ZH, dx, cyc))
            self.assertGreater(float(cp.abs(a).max()), 5.0)
            self.near(a, b, 2e-6 * float(cp.abs(a).max()), f"{dx} m")       # (SciPy adds the disc in binary64)
        self.ran("arht_vrot_zeta", "arht_vrot_discs")

    def test_sweeps(self):
        """Each stage of a sweep from the same input, so that one's last digits are not taken for the next one's fault."""
        for kind, k in self.KINDS:
            with self.subTest(kind=kind, cut=k):
                r, c = self.radar(kind, k)
                a, b = self.both(lambda: {q: host(v) for q, v in self.sampled(r, c).items()})
                self.assertGreater(int((a["REF"] > 30).sum()), 200)          # there is a storm in it
                self.assertGreater(int(np.isfinite(a["_air_vel"]).sum()), 1000)      # and clear air
                self.compare(a, b, dict(REF=2e-5, ZDR=2e-6), "sample")       # (10 log10: a unit or two in the last place)
                start = a

                def noise():
                    d = self.give(start)
                    rd.add_noise(r, c, d, 1234)
                    return {q: host(v) for q, v in d.items()}
                a, b = self.both(noise)
                self.assertGreater(int((a["REF"] != start["REF"]).sum()), 1000)
                self.compare(a, b, {}, "noise")
                noisy = a

                def contam():
                    d = self.give(noisy)
                    towns = np.array([[12.0, -9.0, 9e5], [-20.0, 14.0, 4e4], [3.0, 30.0, 900.0]])
                    rd.add_contamination(r, c, d, 1800.0, (4.0, 6.0), when=datetime.datetime(1999, 5, 4, 6), towns=towns)
                    return {q: host(v) for q, v in d.items()}
                a, b = self.both(contam)
                self.assertGreater(int(a["_contam"].sum()), 1000)
                self.compare(a, b, {}, "clear air and clutter")
                dirty = a

                def codes():
                    d = self.give(dirty)
                    rd.range_fold(r, c, d)
                    return rd.encode(r, c, d)
                a, b = self.both(codes)
                self.assertEqual(list(a), list(b))
                for m in a:
                    self.assertEqual(a[m][1:], b[m][1:])
                    self.same(a[m][0], b[m][0], f"code {m}")
        self.ran("arht_sweep_moments", "arht_noise", "arht_speckle", "arht_contam", "arht_code")

    def test_aliased_velocities(self):
        r, c = self.radar("wsr88d", 1)
        r.alias = True
        d = {k: host(v) for k, v in self.sampled(r, c).items()}
        d["VEL"] = d["VEL"] * f4(3.0)
        a, b = self.both(lambda: rd.encode(r, c, self.give(d)))
        self.same(a["VEL"][0], b["VEL"][0])

    def test_contamination_takes_the_constants(self):
        """The two numbers that are text on Metal (rd._contam_fixed) are the module's."""
        text = rd._contam_fixed()
        self.assertIn(f"#define blend {float(rd.CONTAM['blend'])}f", text)
        self.assertIn(f"#define filt {float(rd.CLUTTER_FILTERED)}f", text)

    def test_fewer_waits(self):
        r, c = self.radar("wsr88d", 0)

        def whole():
            d = self.sampled(r, c)
            rd.add_noise(r, c, d, 1)
            rd.add_contamination(r, c, d, 60.0, (4.0, 6.0))
            rd.encode(r, c, d)

        def waits():
            whole()                                                          # (compiled)
            rt.sync()
            n = rt.stats()["waits"]
            whole()
            return rt.stats()["waits"] - n
        plain, fast = self.both(waits)
        self.assertLess(fast, plain / 3)


class Swaths(Case):
    def test_codes(self):
        r = np.random.default_rng(2)
        pad = lambda a, ax: np.concatenate([a, np.take(a, [-1], ax)], ax).astype(f4)
        u, v, w = pad(S["uc"], 2), pad(S["vc"], 1), pad(5 * S["wc"], 0)
        for grain, cyc in ((0.0, 1.0), (3.0, -1.0)):
            arrs = [(a + grain * r.normal(size=a.shape)).astype(f4) for a in (u, v, w)]

            def run():
                p = N(env=N(z_h=ZH, z_w=ZW, grid=N(dx=DX), cyc=cyc, motion=(12.5, -3.25)), state=N(**dict(zip("uvw", map(queued, arrs)))))
                codes, uh = products.swath_codes(p)
                return codes["uhtrack"], codes["windtrack"], host(uh)
            with mock.patch.object(cp, "__metal_backend__", False):
                plain = run()
            fast = run()
            self.assertGreater(int(plain[0].max()), 3)                       # (10 m2/s2 a code)
            for a, b, what in zip(plain, fast, ("helicity codes", "wind codes", "helicity")):
                self.same(a, b, what)
        self.ran("arht_swath_uh")


class Filters(Case):
    def test_extremes(self):
        for a, size in ((S["zh"][3], 7), (S["zh"][3].T, 14), (S["uc"], (1, 3, 3)), (S["uc"][:4, :9, :8], 15)):
            for mine, theirs in ((filters.maximum_filter, ndimage.maximum_filter), (filters.minimum_filter, ndimage.minimum_filter)):
                self.same(mine(queued(a), size=size), theirs(cp.asarray(a), size=size), str(size))
        self.ran("arht_line_filter")

    def test_gaussian(self):
        for a, sigma in ((S["uc"][3], 1.0), (S["uc"][3], 6.3), (S["uc"], (0.0, 1.0, 1.0))):
            mine, theirs = filters.gaussian_filter(queued(a), sigma=sigma), ndimage.gaussian_filter(cp.asarray(a), sigma=sigma)
            self.near(theirs, mine, 1e-6 * float(np.abs(a).max()), str(sigma))      # (binary32 sums; the processor's build of the kernel gives the same)


class Cloud(Case):
    """volume._outlines and chase_snapshot."""
    BOX = (-40e3, -40e3, 40e3, 40e3)

    def scene(self):
        z, y, x = np.meshgrid(ZH, (np.arange(NY) - NY / 2) * DX, (np.arange(NX) - NX / 2) * DX, indexing="ij")
        q = 2e-3 * np.clip(1.5 - np.hypot(x - 1.5 * z, y) / 8e3, 0, 1) * (z > 900)             # a leaning tower
        zero = np.zeros_like(q)
        w = lambda a, ax: np.concatenate([a, np.take(a, [-1], ax)], ax)
        st = {k: queued(a.astype(f4)) for k, a in dict(p=1e5 - 10 * z, qc=q, qi=0.2 * q, qr=0.5 * q, qg=zero, u=w(S["uc"], 2), v=w(S["vc"], 1),
                                                       w=w(S["wc"], 0)).items()}
        f = N(patch_id=1, nx=NX, ny=NY, dx=DX, x0=-NX * DX / 2, y0=-NY * DX / 2, z_h=cp.asarray(ZH, dtype=cp.float32), ztop=float(ZW[-1]), hgt=None)
        p = N(id=1, state=N(**st), rect=N(nx=NX, ny=NY), env=N(grid=N(dx=DX), motion=(3.0, 4.0), z_h=ZH), world_x0=lambda: f.x0, world_y0=lambda: f.y0)
        return {1: f}, {1: p}

    def packet(self, fields, patches):
        return volume.extract(fields, self.BOX, "cloud", patches, wind=True, t=0.0, drift=(0.0, 0.0), max_side=96, nz=64)

    def test_outline_is_the_processors(self):
        """The kernels on the GPU against the processor's build of the same text; and they do something."""
        fields, patches = self.scene()
        gpu = self.packet(fields, patches)
        self.ran("along", "across", "overlap", "spread", "cut_to")
        with mock.patch.object(K, "WANT", ["none"]), mock.patch.object(volume, "_OUTLINE_MOD", {}), mock.patch.object(metal_interp, "_KERNELS", {}):
            n = K.LAUNCHED["cut_to", "cpu"]
            cpu = self.packet(fields, patches)
            self.assertGreater(K.LAUNCHED["cut_to", "cpu"], n)
        self.assertEqual(gpu, cpu)
        with mock.patch.object(volume, "_outlines", lambda v, *a: v):
            self.assertNotEqual(gpu, self.packet(fields, patches))

    def test_outline_compiles_once(self):
        fields, patches = self.scene()
        self.packet(fields, patches)
        with mock.patch.object(K, "Pipeline", side_effect=AssertionError("compiled again")):
            self.packet(fields, patches)

    def nested(self, hills=False):
        """The scene with a nest at a third of its spacing in it, leaning clouds in both, on hills or not."""
        fields, patches = self.scene()
        r = np.random.default_rng(6)
        z, y, x = np.meshgrid(ZH, (np.arange(66) - 32.8) * DX / 3, (np.arange(66) - 33.1) * DX / 3, indexing="ij")
        q = (10.0 ** r.uniform(-6, -2, x.shape) * (np.hypot(x - 0.8 * z, y) < 6e3) * (z > 700)).astype(f4)
        wind = lambda *more: r.normal(0, 20, np.add(x.shape, more)).astype(f4)
        st = {k: queued(a) for k, a in dict(p=(1e5 - 10 * z).astype(f4), qc=q, qr=q[:, ::-1], u=wind(0, 0, 1), v=wind(0, 1, 0), w=wind(1, 0, 0)).items()}
        x0, y0 = -33.1 * DX / 3, -32.8 * DX / 3
        fields[2] = N(patch_id=2, nx=66, ny=66, dx=DX / 3, x0=x0, y0=y0, z_h=cp.asarray(ZH, dtype=cp.float32), ztop=float(ZW[-1]), hgt=None)
        patches[2] = N(id=2, state=N(**st), rect=N(nx=66, ny=66), env=N(grid=N(dx=DX / 3), motion=(3.0, 4.0), z_h=ZH), world_x0=lambda: x0, world_y0=lambda: y0)
        for f in fields.values():
            f.dbz, f.wc, f.uc, f.vc = (queued(r.normal(m, 20, (NZ, f.ny, f.nx)).astype(f4)) for m in (20, 0, 5, 5))
            if hills:
                X, Y = np.meshgrid(f.x0 + (np.arange(f.nx) + 0.5) * f.dx, f.y0 + (np.arange(f.ny) + 0.5) * f.dx)
                f.hgt = queued((900.0 + 800.0 * np.sin(X / 7e3) * np.cos(Y / 5e3) + 40.0 * np.sin(X / 900.0)).astype(f4))
        return fields, patches

    def test_packets_are_scipys(self):
        """Every byte: flat and over hills, the chase packets and the page's 3-D views, the detached copies and the replay's snapshots."""
        plain = lambda: mock.patch.object(volume, "_metal", lambda: None)
        n = 0
        for hills in (False, True):
            fields, patches = self.nested(hills)
            frozen = volume.chase_snapshot(fields, patches, self.BOX, True)
            makers = {k: (lambda k=k: volume.extract(fields, self.BOX, k, patches)) for k in ("cloud", "dbz", "w", "zeta")}
            makers.update(chase=lambda: self.packet(fields, patches), detached=lambda: self.packet(*frozen),
                          far=lambda: volume.extract(fields, self.BOX, "cloud", patches, max_side=60, nz=40, insets=False),
                          part=lambda: volume.extract(fields, (20e3, -60e3, 90e3, 5e3), "cloud", patches, wind=True, t=0.0),
                          outside=lambda: volume.extract(fields, (90e3, 90e3, 95e3, 95e3), "cloud", patches),
                          history=lambda: b"".join(cp.asnumpy(v).tobytes() for v in volume.snapshot(fields, patches).values()))
            for what, make in makers.items():
                with self.subTest(hills=hills, what=what):
                    with plain():
                        want = make()
                    got = make()
                    self.assertEqual(want is None, got is None)
                    if want is not None:
                        self.assertEqual(len(want), len(got))
                        off = np.frombuffer(want, np.uint8) != np.frombuffer(got, np.uint8)
                        self.assertEqual(int(off.sum()), 0)
                        n += off.size
        self.assertGreater(n, 10_000_000)
        self.ran("arht_cloud_at", "arht_cloud_levels", "arht_cloud_lay", "arht_cloud_code", "arht_cloud_ground")

    def close(self, want, got, peak):
        """SciPy's binary32 numbers, but for the few whose binary64 value lies halfway between two."""
        want, got = want.astype(f4), host(got)
        self.assertTrue((np.isnan(want) == np.isnan(got)).all())
        d = np.nan_to_num(np.abs(want.astype(np.float64) - got))
        self.assertLessEqual(int((d > 0).sum()), 1e-5 * d.size)
        self.assertTrue((d <= 1.3e-7 * np.abs(np.nan_to_num(want)) + 1e-13 * peak).all())

    def test_interpolation_rounds_as_scipy(self):
        r = np.random.default_rng(8)
        a = (r.normal(size=(21, 34, 45)) * 10.0 ** r.uniform(-9, 3, (21, 34, 45))).astype(f4)
        ny, nx = 150, 170
        J, I = (r.uniform(-1.5, n + 0.5, (ny, nx)).astype(f4) for n in a.shape[1:])
        J[:9], I[:, :9] = np.rint(J[:9]), np.rint(I[:, :9])                  # (on the points themselves too)
        K = np.concatenate([r.uniform(-1, 22, 50), np.arange(21), [np.nan]]).astype(f4)
        inside = r.random((ny, nx)) < 0.9
        got = metal_interp.at(queued(a), K, J, I, inside)
        full = [np.broadcast_to(c, got.shape) for c in (np.nan_to_num(K)[:, None, None], J, I)]
        want = np.where(inside & ~np.isnan(K)[:, None, None], nd.map_coordinates(a, np.stack(full), order=1, mode="nearest"), np.nan)
        self.close(want, got, np.abs(a).max())
        # over terrain, where SciPy is given np.interp's binary64 levels
        hg, zv = (400.0 + 390.0 * np.sin(J)).astype(f4), np.linspace(10.0, 14000.0, 60)
        zh = np.sort(r.uniform(20.0, 12000.0, 21))
        k, rest = metal_interp.levels(queued(hg), zv, zh, 15000.0)
        h = (zv.astype(f4)[:, None, None] - hg) / (f4(1.0) - hg / f4(15000.0))
        deep = np.where(h < 0, np.nan, np.interp(h.ravel(), zh.astype(f4), np.arange(21, dtype=f4), left=0.0, right=np.nan).reshape(h.shape))
        self.same(deep.astype(f4), k)
        self.assertLess(np.nanmax(np.abs(deep - (host(k).astype(np.float64) + host(rest)))), 1e-12)
        got = metal_interp.at(queued(a), k, J, I, inside, rest)
        want = nd.map_coordinates(a, np.stack([np.nan_to_num(deep), *(np.broadcast_to(c, h.shape) for c in (J, I))]), order=1, mode="nearest")
        self.close(np.where(inside & ~np.isnan(deep), want, np.nan), got, np.abs(a).max())

    def test_codes_at_their_edges(self):
        """The bytes of values at, just under and just over every edge between two codes."""
        with mock.patch.object(volume, "_metal", lambda: None):
            plain = {ch: volume._code for ch in ("cloud", "dbz", "w", "zeta", "pp")}
            tests = {}
            for ch in plain:
                scale, offset, _ = volume.FIELDS[ch]
                e = np.arange(0.5, 257.0, 0.5)
                e = (10.0 ** ((e - 1.0) / scale - 3.0) if ch == "cloud" else (e - offset) / scale).astype(f4)
                e = np.concatenate([(e.view(np.int32) + k).view(f4) for k in range(-9, 10)] + [np.array([0, -0.0, 1e-3, -1, np.nan, 1e6, -1e6], f4)])
                tests[ch] = e, host(volume._code(ch, cp.asarray(e)))
        for ch, (e, want) in tests.items():
            self.same(want, volume._code(ch, queued(e)), ch)
        self.ran("arht_cloud_code")

    def test_no_calls_in_the_kernels(self):
        """Every helper is inlined on the GPU: a kernel with calls (ysu_column) went wrong now and then while other programs used it."""
        self.packet(*self.nested(True))
        kernels = [f for n, f in metal_interp._KERNELS.items() if n != "module"]
        self.assertEqual(len(kernels), 5)
        for f in kernels:
            self.assertNotIn("noinline", f._spec["body"], f.name)

    def test_a_packet_waits_only_at_its_end(self):
        fields, patches = self.nested()
        self.packet(fields, patches)
        frozen = volume.chase_snapshot(fields, patches, self.BOX, True)
        rt.sync()
        n = rt.stats()["waits"]
        self.packet(*frozen)
        self.assertLessEqual(rt.stats()["waits"] - n, 3)                    # (once a batch it was in; was 114 for four grids)

    def test_detached_copies(self):
        """What is drawn from the copies, after the lock is released, is the moment they were made: the model steps on in another
        thread, on the same GPU queue."""
        fields, patches = self.scene()
        want = self.packet(fields, patches)
        frozen = volume.chase_snapshot(fields, patches, self.BOX, True)
        self.assertIsNotNone(frozen)
        stop, bad = threading.Event(), []

        def model():
            try:
                while not stop.is_set():
                    for a in vars(patches[1].state).values():
                        a *= f4(0.5)
                        a += f4(1.0)
                    rd.lowlevel_vrot(queued(S["uc"]), queued(S["vc"]), ZH, DX)
            except Exception as e:                                           # noqa: BLE001 - told below
                bad.append(e)
        t = threading.Thread(target=model)
        t.start()
        try:
            got = [self.packet(*frozen) for _ in range(5)]
        finally:
            stop.set()
            t.join()
        self.assertEqual(bad, [])
        self.assertTrue(all(g == want for g in got))
        self.assertNotEqual(want, self.packet(fields, patches))


if __name__ == "__main__":
    unittest.main()
