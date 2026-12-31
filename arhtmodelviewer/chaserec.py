"""Chase replays: a run recorded for chase mode, then driven afterwards at any speed with no model running.

Real-time chase holds the model to the wall clock, so its grid and tornado zoom are what the card manages in real
time.  A recording run (settings "chase_record") runs as fast or as slowly as it has to -- a finer grid, the
auto tornado zoom at its finest -- and saves what chase mode needs as it goes, into run_dir/chase/:

  s<t>.npz   every ``every`` s of model time (a full snapshot): every grid (patches and nests): the cloud (with the
             funnel volume._cloud draws), the precipitation, the wind (east, north, up) on the grid's own levels,
             coded as the page's volumes are (one byte a point), its ground, and its lowest level's air for the car
             (u, v, theta, qv, p, tke, roughness); the environment's lowest level on a coarse grid round the storms;
             the run's state (warnings, storm tracks, tornado tracks), the tornado targets and the lightning
  f<t>.npz   every ``fine_every`` s between them (a fine snapshot): the grids finer than ``fine_dx`` only (the
             tornado zoom's levels), and the targets, so a tornado moves smoothly
  frames/<t>.npz  each map frame's products and radar sweeps (the minimap)
  meta.json  the map, the start time, the run's environment numbers (Storm data page)

Replay (Replay) loads such a folder and answers chase mode's requests from it at a replay clock the page can pause,
seek and speed up (0.1-60x).  The cloud volume between two full snapshots is both volumes' extract blended (same
box, same grid: point by point), the air at the car both times' air blended; the fine grids come from the nearest
fine snapshot.  Everything else (roads, buildings, the ground picture, multiplayer) works as with a live run.
"""
from __future__ import annotations

import json
import logging
import math
import os
import struct
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

log = logging.getLogger(__name__)

DEFAULTS = {"on": False, "every": 30.0, "fine_every": 5.0, "fine_dx": 150.0}
FORMAT = 1
ZTOP_KEEP = 18500.0          # m: levels above this are never drawn (volume.ZTOP): not saved
WIND_STRIDE_DX = 400.0       # m: grids this coarse or coarser keep the wind on every other column (it only carries cloud)
ENV_N = 24                   # the environment's lowest level: ENV_N x ENV_N points round the storms
ENV_MARGIN = 60000.0         # m round the grids
SPEEDS = (0.1, 60.0)         # the replay's slowest and fastest (x real time)
MARK_GAP = 100.0             # s between a track's points: the tornado was lost, then confirmed again (points are 20 s apart)
MARK_MAX = 300               # bookmarks: at most this many tornadoes, the strongest


def folder_of(run_dir) -> Path:
    return Path(run_dir) / "chase"


def _np(a):
    if hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def _js(d) -> np.ndarray:
    return np.frombuffer(json.dumps(d, default=_jdefault).encode(), np.uint8)


def _jdefault(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _unjs(a) -> dict:
    return json.loads(bytes(np.asarray(a, np.uint8)).decode())


# ================================================================ recording (inside the run, under its lock)
class Recorder:
    def __init__(self, sim):
        self.sim = sim
        self.t_full = -1.0e9
        self.t_fine = -1.0e9
        self.frame_t = -1.0e9
        self.thread = None
        self.bytes = 0
        self.count = 0
        self.failed = None
        self.meta_done = False
        self._z0 = {}                  # (grid geometry) -> roughness grid, kept while the grid stays put

    def cfg(self) -> dict:
        c = dict(DEFAULTS)
        c.update(self.sim.settings.get("chase_record") or {})
        return c

    def on(self) -> bool:
        return bool(self.cfg().get("on"))

    def status(self) -> dict:
        c = self.cfg()
        return {"on": bool(c.get("on")), "every": float(c["every"]), "fine_every": float(c["fine_every"]),
                "snapshots": self.count, "mb": round(self.bytes / 1e6, 1), "error": self.failed,
                "last_t": None if self.t_full < -1e8 else self.t_full}

    def step(self) -> None:
        """After a model step: a snapshot when one is due (the caller holds the run's lock)."""
        sim, eng = self.sim, self.sim.engine
        if eng is None or not self.on():
            return
        c = self.cfg()
        t = float(eng.t)
        if t < self.t_full - 1e-6:                       # a rollback: the clock went back
            self.t_full = self.t_fine = -1.0e9
        if not self.meta_done:
            self._meta(c)
        self._frames()
        full = t - self.t_full >= float(c["every"]) - 1e-6
        fine = t - self.t_fine >= float(c["fine_every"]) - 1e-6
        if not (full or fine) or not eng.patches:
            return
        if self.thread is not None and self.thread.is_alive():
            if not full:
                return                                   # a fine one may be skipped; a full one waits for the disk
            self.thread.join()
        fine_dx = float(c["fine_dx"])
        grids = list(eng.patches) + list(eng.nest_patches())
        zoom_ids = _zoom_ids(eng)
        is_fine = lambda p: p.id in zoom_ids or float(p.env.grid.dx) < fine_dx
        if not full:
            grids = [p for p in grids if is_fine(p)]
        snap = {}
        try:
            k = 0
            for p in grids:
                if self._grab(p, k, snap, full, is_fine(p)):
                    k += 1
            if not full and k == 0:
                self.t_fine = t                          # no tornado zoom now: nothing finer to keep
                return
            from . import pmw
            snap["targets"] = _js(pmw.targets(sim))
            if full:
                self._extras(snap)
        except Exception as exc:                         # never stop the run over it
            self.failed = f"{type(exc).__name__}: {exc}"
            eng.note("error", f"chase recording skipped a snapshot: {exc}")
            if full:
                self.t_full = t
            self.t_fine = t
            return
        snap["t"] = np.array([t], np.float64)
        if full:
            self.t_full = t
        self.t_fine = t
        name = f"{'s' if full else 'f'}{int(round(t * 10)):08d}.npz"   # tenths of a second
        folder = folder_of(sim.run_dir)

        def write():
            try:
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / (".part_" + name)
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **snap)
                os.replace(tmp, folder / name)
                self.bytes += (folder / name).stat().st_size
                self.count += 1
            except Exception as exc:
                self.failed = f"not written: {exc}"
        self.thread = threading.Thread(target=write, name="chase-record", daemon=True)
        self.thread.start()

    def finish(self) -> None:
        if self.meta_done and self.on():
            self._frames()                 # the last map frame may have been packed after the last step
        th = self.thread
        if th is not None and th.is_alive():
            th.join(timeout=60)

    # ---- the parts
    def _meta(self, c) -> None:
        from . import chase
        sim = self.sim
        env = sim.env
        payload = None
        try:
            s = getattr(env, "sounding", None) or getattr(sim, "sounding", None)
            if s is not None:
                payload = chase.env_payload(s, "the run's environment sounding (recorded)", None, 0.0,
                                            float(getattr(env, "cyc", 1.0)) < 0.0)
        except Exception:
            payload = None
        sm = getattr(env, "storm_motion", None)
        meta = {"format": FORMAT, "run_id": sim.run_id, "start_ms": sim.start_ms, "proj": sim.proj.to_json(),
                "map": sim.settings.get("map"), "every": float(c["every"]), "fine_every": float(c["fine_every"]),
                "fine_dx": float(c["fine_dx"]), "dx": float(env.grid.dx), "grid": sim.settings.get("grid"),
                "auto_zoom": sim.settings.get("auto_zoom"), "storm_motion": list(sm) if sm is not None else None,
                "env": payload, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        folder = folder_of(sim.run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps(meta, default=_jdefault))
        self.meta_done = True

    def _frames(self) -> None:
        """The map frames made since the last look (products and radar sweeps, already compressed)."""
        sim = self.sim
        new = [f for f in list(sim.frames) if f.t > self.frame_t + 1e-6]
        if not new:
            return
        folder = folder_of(sim.run_dir) / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        for f in new:
            d = {"meta": _js({"t": f.t, "ms": f.epoch_ms, "patches": f.patches,
                              "radars": {k: sorted(v) for k, v in f.radars.items()}})}
            for name, blob in f.products.items():
                d["p_" + name] = np.frombuffer(blob, np.uint8)
            for icao, moms in f.radars.items():
                for m, blob in moms.items():
                    d[f"r_{icao}_{m}"] = np.frombuffer(blob, np.uint8)
            try:
                np.savez(folder / f"{int(round(f.t * 10)):08d}.npz", **d)
            except Exception as exc:
                self.failed = f"frame not written: {exc}"
            self.frame_t = max(self.frame_t, f.t)

    def _grab(self, p, k: int, out: dict, full: bool, fine: bool = False) -> bool:
        """Grid ``p``'s fields into ``out`` as "<k>_<name>" (numpy, on the host)."""
        import cupy as cp
        from . import volume
        st, env = p.state, p.env
        if st is None or getattr(st, "p", None) is None:
            return False
        dx = float(env.grid.dx)
        x0, y0 = float(p.world_x0()), float(p.world_y0())
        zh = np.asarray(_np(env.z_h), np.float64).ravel()
        nz = int(min(len(zh), st.p.shape[0]))
        keep = int(max(2, min(nz, np.searchsorted(zh[:nz], ZTOP_KEEP) + 1)))
        ny, nx = int(st.p.shape[1]), int(st.p.shape[2])
        ztop = float(np.asarray(_np(env.z_w)).ravel()[-1])
        ws = 2 if dx >= WIND_STRIDE_DX else 1
        out[f"{k}_meta"] = np.array([x0, y0, dx, nx, ny, ztop, keep, ws, float(getattr(env, "cyc", 1.0)), p.id,
                                     1.0 if fine else 0.0], np.float64)
        out[f"{k}_zh"] = zh[:keep].astype(np.float32)
        cl = volume._cloud(p)
        pr = volume._species(p, volume.PRECIP_SPECIES)
        out[f"{k}_cloud"] = (cp.asnumpy(volume._code("cloud", cl[:keep])) if cl is not None
                             else np.zeros((keep, ny, nx), np.uint8))
        out[f"{k}_precip"] = (cp.asnumpy(volume._code("cloud", pr[:keep])) if pr is not None
                              else np.zeros((keep, ny, nx), np.uint8))
        for ch in ("wu", "wv", "ww"):
            w = volume._wind(p, ch)[:keep, ::ws, ::ws]
            out[f"{k}_{ch}"] = cp.asnumpy(cp.where(cp.isnan(w), 128, cp.clip(cp.rint(w * volume.WIND_SCALE + 128.0),
                                                                                 1, 255)).astype(cp.uint8))
        if getattr(env, "terrain", None) is not None and getattr(st, "ht", None) is not None:
            out[f"{k}_hgt"] = cp.asnumpy(cp.asarray(st.ht, cp.float32))
        # the lowest level's air (as metars._gather), for the car
        mx, my = env.motion
        u = 0.5 * (st.u[0][:, :-1] + st.u[0][:, 1:]) + mx
        v = 0.5 * (st.v[0][:-1, :] + st.v[0][1:, :]) + my
        thb = (st.thb[0] if getattr(st, "thb", None) is not None and st.thb.ndim == 3
               else float(np.asarray(_np(env.base.thb)).ravel()[0]))
        th = st.thp[0] + thb
        tk = getattr(st, "tke", None)
        sfc = [u, v, th, st.qv[0], st.p[0], tk[0] if tk is not None else cp.full((ny, nx), -1.0)]
        out[f"{k}_sfc"] = cp.asnumpy(cp.stack([cp.asarray(a, cp.float32)[:ny, :nx] for a in sfc]))
        out[f"{k}_z1"] = np.array([zh[0]], np.float32)
        out[f"{k}_z0"] = self._roughness(p, x0, y0, dx, nx, ny)
        return True

    def _roughness(self, p, x0, y0, dx, nx, ny):
        key = (p.id, round(x0, 1), round(y0, 1), dx, nx, ny)
        z = self._z0.get(key)
        if z is not None:
            return z
        env = self.sim.env
        z0 = float(env.physics.z0)
        z = np.full((ny, nx), z0, np.float16)
        if env.roughness is not None:
            try:
                xs = x0 + (np.arange(nx) + 0.5) * dx
                ys = y0 + (np.arange(ny) + 0.5) * dx
                X, Y = np.meshgrid(xs, ys)
                z = np.asarray(env.roughness(X, Y), np.float32).reshape(ny, nx).astype(np.float16)
            except Exception:
                pass
        if len(self._z0) > 64:
            self._z0.clear()
        self._z0[key] = z
        return z

    def _extras(self, snap: dict) -> None:
        """A full snapshot's state, lightning and environment."""
        from . import chase
        sim, eng = self.sim, self.sim.engine
        try:
            info = dict(sim.info())
        except Exception:
            info = dict(getattr(sim, "_cached_info", None) or {})
        keep = ("run_id", "warnings", "tracks", "tornado_tracks", "radars", "drylines", "proj", "start_ms",
                "dx", "grid_dx", "cyclones", "lows", "domain_motion", "uh_peak", "metars_version")
        st = {k: info.get(k) for k in keep if k in info}
        st["settings"] = {"map": sim.settings.get("map"), "speed_limit": 0.0,
                          "auto_zoom": sim.settings.get("auto_zoom")}
        snap["state"] = _js(st)
        xs = [p.world_x0() for p in eng.patches] + [p.world_x0() + p.rect.nx * p.env.grid.dx for p in eng.patches]
        ys = [p.world_y0() for p in eng.patches] + [p.world_y0() + p.rect.ny * p.env.grid.dx for p in eng.patches]
        bx = (min(xs) - ENV_MARGIN, min(ys) - ENV_MARGIN, max(xs) + ENV_MARGIN, max(ys) + ENV_MARGIN)
        try:
            snap["lightning"] = _js(chase.lightning(sim, [v / 1000.0 for v in bx]))
        except Exception:
            pass
        try:
            d = max(bx[2] - bx[0], bx[3] - bx[1]) / (ENV_N - 1)
            gx = bx[0] + np.arange(ENV_N) * d
            gy = bx[1] + np.arange(ENV_N) * d
            X, Y = np.meshgrid(gx, gy)
            hg, hb = np.zeros(X.shape), np.zeros(X.shape)
            if getattr(sim.env, "terrain", None) is not None:
                try:
                    hg = np.asarray(sim.env.terrain.height(X.ravel(), Y.ravel()), float).reshape(X.shape)
                    hb = sim.env.broad_ground(X, Y)
                except Exception:
                    pass
            sts = [SimpleNamespace(x=float(x), y=float(y), hg=float(h), hb=float(b))
                   for x, y, h, b in zip(X.ravel(), Y.ravel(), hg.ravel(), hb.ravel())]
            u, v, th, qv, pp, tke = sim.metars._environment(sts)
            snap["env"] = np.stack([np.asarray(a, np.float32).reshape(X.shape) for a in (u, v, th, qv, pp, tke, hg)])
            snap["env_geo"] = np.array([gx[0], gy[0], d, float(np.asarray(_np(sim.env.z_h)).ravel()[0]),
                                        float(np.asarray(_np(sim.env.z_w)).ravel()[-1]), float(sim.env.physics.z0)],
                                       np.float64)
        except Exception:
            pass


def _zoom_ids(eng) -> set:
    """The ids of the tornado zooms' nest grids (recorded every fine_every s)."""
    out = set()
    for z in getattr(eng, "zooms", None) or []:
        for lvl in getattr(z, "chain", None) or []:
            for n in getattr(lvl, "items", None) or []:
                p = getattr(n, "patch", None)
                if p is not None:
                    out.add(p.id)
    return out


# ================================================================ replay
class _Grid:
    """A recorded grid, in the shape volume.extract reads (radar fields' x0, y0, dx, nx, ny, z_h, ztop, hgt), whose
    channels are sampled by volume._sample's replay hook (sample)."""
    replay = True

    def __init__(self, snap: dict, k: int, key: str):
        import cupy as cp
        m = snap[f"{k}_meta"]
        self.x0, self.y0, self.dx = float(m[0]), float(m[1]), float(m[2])
        self.nx, self.ny = int(m[3]), int(m[4])
        self.ztop, self.keep, self.ws, self.cyc = float(m[5]), int(m[6]), int(m[7]), float(m[8])
        self.patch_id = f"{key}:{int(m[9])}"
        self.pid = int(m[9])
        self.fine = bool(m[10]) if len(m) > 10 else None     # a tornado zoom's grid (recorded often)
        self.z_h = np.asarray(snap[f"{k}_zh"], np.float64)
        self.hgt = cp.asarray(snap[f"{k}_hgt"], cp.float32) if f"{k}_hgt" in snap else None
        self.codes = {ch: cp.asarray(snap[f"{k}_{ch}"]) for ch in ("cloud", "precip", "wu", "wv", "ww")}
        self.sfc = np.asarray(snap[f"{k}_sfc"], np.float32)
        self.z1 = float(snap[f"{k}_z1"][0])
        self.z0 = np.asarray(snap[f"{k}_z0"], np.float32)

    def holds(self, x, y) -> bool:
        return self.x0 <= x < self.x0 + self.nx * self.dx and self.y0 <= y < self.y0 + self.ny * self.dx

    def sample(self, name: str, X, Y, zv):
        """``name`` at ground points X, Y and heights zv (as volume._sample: trilinear, terrain-following, NaN
        outside), decoded from the recorded codes."""
        import cupy as cp
        from cupyx.scipy import ndimage as cnd
        from . import volume
        a = self.codes.get(name)
        if a is None:
            return None
        s = self.ws if name in ("wu", "wv", "ww") else 1
        zh = self.z_h
        gi = (X - self.x0) / self.dx - 0.5
        gj = (Y - self.y0) / self.dx - 0.5
        inside = (gi >= 0) & (gi <= self.nx - 1) & (gj >= 0) & (gj <= self.ny - 1)
        if not inside.any():
            return None
        nz, (ny, nx) = len(zv), X.shape
        hg = volume.ground(self, X, Y)
        if hg is None:
            gk = np.interp(zv, zh, np.arange(len(zh), dtype=np.float64), left=0.0, right=np.nan)
            K = cp.asarray(np.broadcast_to(gk[:, None, None], (nz, ny, nx)), dtype=cp.float32)
        else:
            h = (cp.asarray(zv, cp.float32)[:, None, None] - hg[None]) / (1.0 - hg[None] / self.ztop)
            K = cp.interp(h.ravel(), cp.asarray(zh, cp.float32), cp.arange(len(zh), dtype=cp.float32),
                          left=0.0, right=cp.nan).reshape(nz, ny, nx)
            K = cp.where(h < 0, cp.nan, K)
        # (a strided wind: its own columns, every s-th of the grid's)
        J = cp.asarray(np.broadcast_to((np.clip(gj, 0, None) / s)[None], (nz, ny, nx)), dtype=cp.float32)
        I = cp.asarray(np.broadcast_to((np.clip(gi, 0, None) / s)[None], (nz, ny, nx)), dtype=cp.float32)
        c = cnd.map_coordinates(a, cp.stack([cp.nan_to_num(K, nan=0.0), J, I]), output=cp.float32, order=1,
                                mode="nearest")
        if name in ("cloud", "precip"):
            scale = volume.FIELDS["cloud"][0]
            v = cp.where(c < 0.5, 0.0, 10.0 ** ((c - 1.0) / scale - 3.0))
        else:
            v = (c - 128.0) / volume.WIND_SCALE
        ok = cp.asarray(inside)[None] & ~cp.isnan(K)
        return cp.where(ok, v, cp.nan)


class _Snap:
    """One recorded snapshot, loaded: its grids (on the GPU), state, targets, lightning, environment."""

    def __init__(self, path: Path):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        self.t = float(d["t"][0])
        self.full = path.name.startswith("s")
        ks = sorted({int(k.split("_")[0]) for k in d if k.split("_")[0].isdigit()})
        self.grids = [_Grid(d, k, path.stem) for k in ks]
        self.state = _unjs(d["state"]) if "state" in d else None
        self.targets = _unjs(d["targets"]) if "targets" in d else None
        self.lightning = _unjs(d["lightning"]) if "lightning" in d else None
        self.env = np.asarray(d["env"], np.float32) if "env" in d else None
        self.env_geo = np.asarray(d["env_geo"], np.float64) if "env_geo" in d else None


def _lerp(a, b, w):
    return a + (b - a) * w


class Replay:
    def __init__(self, run_dir):
        from . import geo
        self.run_dir = Path(run_dir)
        self.folder = folder_of(run_dir)
        meta_p = self.folder / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"{self.run_dir.name} has no chase recording")
        self.meta = json.loads(meta_p.read_text())
        pj = self.meta["proj"]
        self.proj = geo.Lambert(pj["lat0"], pj["lon0"], pj.get("truelat1"), pj.get("truelat2"))
        self.id = self.run_dir.name
        self.run_id = "replay-" + self.id
        self.start_ms = int(self.meta.get("start_ms") or 0)
        self.full = sorted(self._times("s"))
        self.fine = sorted(self._times("f"))
        if not self.full:
            raise FileNotFoundError(f"{self.id}: no snapshots recorded yet")
        self.frames = sorted((int(p.stem) / 10.0, p) for p in (self.folder / "frames").glob("*.npz")
                             if p.stem.isdigit()) if (self.folder / "frames").is_dir() else []
        self.t0, self.t1 = self.full[0][0], max(self.full[-1][0], self.fine[-1][0] if self.fine else 0.0)
        self.lock = threading.RLock()
        self._cache: dict = {}                 # path -> _Snap (a few)
        self._vol: dict = {}                   # request key -> (t, blob)
        self.speed, self.paused, self.loop = 1.0, False, False
        self._base_t, self._base_wall = self.t0, time.monotonic()
        self.epoch, self._flash = 0, None      # moved to another time (the shared lightning starts afresh); its source
        self._marks, self._marks_v, self._marks_th = [], 0, None      # the bookmarks (marks()): version 0 until scanned

    def _times(self, prefix):
        out = []
        for p in self.folder.glob(prefix + "*.npz"):
            s = p.stem[1:]
            if s.isdigit():
                out.append((int(s) / 10.0, p))
        return out

    # ---- the clock
    def now(self) -> float:
        with self.lock:
            if self.paused:
                return self._base_t
            t = self._base_t + (time.monotonic() - self._base_wall) * self.speed
            if t >= self.t1:
                if self.loop:
                    t = self.t0 + (t - self.t0) % max(self.t1 - self.t0, 1.0)
                else:
                    self._base_t, self._base_wall, self.paused = self.t1, time.monotonic(), True
                    t = self.t1
            return t

    def control(self, speed=None, paused=None, seek=None, step=None, loop=None) -> dict:
        with self.lock:
            t = self.now()
            if seek is not None:
                t = float(seek)
            if step is not None:
                t += float(step)
            if seek is not None or step is not None:
                self.epoch += 1
            t = min(max(t, self.t0), self.t1)
            if speed is not None:
                self.speed = min(max(float(speed), SPEEDS[0]), SPEEDS[1])
            if paused is not None:
                self.paused = bool(paused)
                if not self.paused and t >= self.t1 - 1e-6 and not self.loop:
                    t = self.t0                  # play again from the start
            if loop is not None:
                self.loop = bool(loop)
            self._base_t, self._base_wall = t, time.monotonic()
        return self.describe()

    def describe(self) -> dict:
        return {"id": self.id, "t": round(self.now(), 2), "t0": self.t0, "t1": self.t1, "speed": self.speed,
                "paused": self.paused, "loop": self.loop, "snapshots": len(self.full), "fine": len(self.fine),
                "every": self.meta.get("every"), "fine_every": self.meta.get("fine_every"), "dx": self.meta.get("dx"),
                "start_ms": self.start_ms, "marks": self._marks_start()}

    # ---- the bookmarks: the tornadoes' touchdowns, peaks and ends, read once from the snapshots in the background
    def _marks_start(self) -> int:
        """The bookmarks' version (0: still being read); the first call starts the reading."""
        with self.lock:
            if self._marks_th is None:
                self._marks_th = threading.Thread(target=self._marks_scan, name="chase-marks", daemon=True)
                self._marks_th.start()
        return self._marks_v

    def marks(self) -> dict:
        v = self._marks_start()                          # (the version first: the list is set before it)
        return {"id": self.id, "v": v, "t0": self.t0, "t1": self.t1, "events": self._marks if v else []}

    def _marks_scan(self) -> None:
        """(its own thread; never holds the replay's lock, and reads only the small JSON parts of the files)"""
        w0 = time.perf_counter()
        try:
            tracks = []
            for _, p in reversed(self.full):             # the last state holds every tornado's whole track
                st = _part(p, "state")
                if st is not None and isinstance(st.get("tornado_tracks"), list):
                    tracks = st["tornado_tracks"]
                    break
            seen: dict = {}                              # id -> when the targets first had it
            for t, p in sorted(self.full + self.fine):
                for d in (_part(p, "targets") or {}).get("tornadoes") or []:
                    if isinstance(d, dict) and d.get("id") is not None:
                        seen.setdefault(d["id"], t)
            self._marks = tornado_marks(tracks, seen, self.t0, self.t1)
        except Exception:
            log.exception("chase replay %s: no bookmarks", self.id)
        self._marks_v = 1
        log.info("chase replay %s: %d bookmarks, read in %.2f s", self.id, len(self._marks), time.perf_counter() - w0)

    # ---- snapshots
    def _load(self, path: Path) -> _Snap:
        with self.lock:
            s = self._cache.pop(path, None)
        if s is None:
            s = _Snap(path)
        with self.lock:
            self._cache[path] = s
            while len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
        return s

    @staticmethod
    def _around(lst, t):
        """(before, after) entries of a sorted [(t, path)] list round t (the same one at either end)."""
        if not lst:
            return None, None
        import bisect
        i = bisect.bisect_right([e[0] for e in lst], t)
        a = lst[max(0, i - 1)]
        b = lst[min(i, len(lst) - 1)]
        return a, b

    def _nearest_fine(self, t):
        a, b = self._around(self.fine, t)
        if a is None:
            return None
        return a if abs(a[0] - t) <= abs(b[0] - t) else b

    def _fields(self, full_entry, t) -> dict:
        """The grids at t: the full snapshot's coarse grids, and its fine ones or, nearer t, a fine snapshot's."""
        s = self._load(full_entry[1])
        fine_dx = float(self.meta.get("fine_dx") or DEFAULTS["fine_dx"])
        fine = lambda g: g.fine if g.fine is not None else g.dx < fine_dx
        grids = [g for g in s.grids if not fine(g)]
        fg = [g for g in s.grids if fine(g)]
        fe = self._nearest_fine(t)
        if fe is not None and abs(fe[0] - t) < abs(s.t - t):
            fg = self._load(fe[1]).grids
        return {g.patch_id: g for g in grids + fg}

    def _pair(self, t):
        """(a, b, w): the full snapshots round t and how far t is between them."""
        a, b = self._around(self.full, t)
        w = 0.0 if b[0] <= a[0] else min(max((t - a[0]) / (b[0] - a[0]), 0.0), 1.0)
        return a, b, w

    # ---- what chase mode asks for
    def state(self) -> dict:
        t = self.now()
        a, _, _ = self._pair(t)
        st = dict(self._load(a[1]).state or {})
        st["tornado_tracks"] = _trim_tracks(st.get("tornado_tracks") or [], t)
        st["warnings"] = [w for w in (st.get("warnings") or []) if (w.get("t0") is None or w["t0"] <= t)]
        st.update({"run_id": self.run_id, "status": "running", "t": t, "model_ms": self.start_ms + int(t * 1000),
                   "start_ms": self.start_ms, "speed": 0.0 if self.paused else self.speed, "realtime": None,
                   "replay": self.describe(), "proj": self.proj.to_json(), "frames": len(self.frames_upto(t))})
        st.setdefault("settings", {"map": self.meta.get("map"), "speed_limit": 0.0})
        st["settings"] = dict(st["settings"], speed_limit=self.speed)
        return st

    def volume_time(self) -> float:
        """The model time a volume asked for now is for: the clock to a tenth of the snapshot spacing (finer at
        slow speeds is wasted: two snapshots' blend changes slowly)."""
        t = self.now()
        q = max(0.25, min(2.0, 0.05 * float(self.meta.get("every") or 30.0) * max(1.0, self.speed / 4.0)))
        return round(t / q) * q

    def volume(self, box, field, wind: bool, far: bool, side: int, nz: int, quality: dict, t=None):
        """(model t, compressed blob or None) of the cloud volume over box (m) at t (None: the clock)."""
        from . import volume as V
        t = self.volume_time() if t is None else min(max(float(t), self.t0), self.t1)
        key = (tuple(round(v, 1) for v in box), field, wind, far, side, nz, tuple(sorted(quality.items())), t)
        with self.lock:
            hit = self._vol.get(key)
        if hit is not None:
            return hit
        a, b, w = self._pair(t)
        drift = self.meta.get("storm_motion")

        def one(entry):
            fields = self._fields(entry, t)
            if far:
                return V.extract(fields, box, "cloud", None, max_side=side, nz=nz, insets=False)
            if wind:
                return V.extract(fields, box, field, None, wind=True, t=t, drift=drift, **quality)
            return V.extract(fields, box, field, None)
        if b[1] == a[1] or w <= 0.02:
            blob = one(a)
        elif w >= 0.98:
            blob = one(b) or one(a)
        else:
            ba, bb = one(a), one(b)
            blob = bb if ba is None else ba if bb is None else _blend(ba, bb, w)
        if blob is not None and wind:
            blob = _set_head(blob, t=t)
        out = (t, None if blob is None else zlib.compress(blob, 1))
        with self.lock:
            if len(self._vol) > 48:
                self._vol.clear()
            self._vol[key] = out
        return out

    def air(self, pts, grid: bool) -> dict:
        t = self.now()
        a, b, w = self._pair(t)
        ra = self._air_at(a, t, pts, grid)
        if b[1] != a[1] and w > 0.02:
            rb = self._air_at(b, t, pts, grid)
            ra = [_air_blend(x, y, w) for x, y in zip(ra, rb)]
        return {"t": t, "air": ra, "dryline": None}

    def _air_at(self, entry, t, pts, want_grid) -> list:
        from . import chase
        from .metars import GUST_MIN, GUST_SIGMA
        fields = list(self._fields(entry, t).values())
        snap = self._load(entry[1])
        out = []
        for k, (x, y) in enumerate(pts[:chase.AIR_MAX]):
            g = min((g for g in fields if g.holds(x, y)), key=lambda g: g.dx, default=None)
            near = None
            if g is not None:
                i = min(int((x - g.x0) // g.dx), g.nx - 1)
                j = min(int((y - g.y0) // g.dx), g.ny - 1)
                u, v, th, qv, pp, tke = (float(c) for c in g.sfc[:, j, i])
                hg = float(_np(g.hgt[j, i])) if g.hgt is not None else 0.0
                z1 = g.z1 * (1.0 - hg / g.ztop)
                z0 = float(g.z0[j, i])
                inside = True
                if want_grid and k == 0:
                    h = max(2, min(chase.GRID_HALF, int(chase.GRID_SPAN / (2.0 * g.dx))))
                    i0, i1 = max(0, i - h), min(g.nx - 1, i + h)
                    j0, j1 = max(0, j - h), min(g.ny - 1, j + h)
                    near = (g, i0, j0, i1 - i0 + 1, j1 - j0 + 1, g.sfc[0, j0:j1 + 1, i0:i1 + 1],
                            g.sfc[1, j0:j1 + 1, i0:i1 + 1])
            else:
                vals = _env_at(snap, x, y)
                if vals is None:
                    out.append(None)
                    continue
                u, v, th, qv, pp, tke, hg, z1, z0 = vals
                inside = False
            fac = 1.0 if z1 <= 10.0 else min(max(math.log(10.0 / max(z0, 1e-4)) / math.log(z1 / max(z0, 1e-4)), 0.4), 1.0)
            u10, v10 = u * fac, v * fac
            spd = math.hypot(u10, v10)
            sig = math.sqrt(max(tke, 0.0) * 2.0 / 3.0) * fac if tke >= 0 else 0.0
            gust = spd + max(GUST_SIGMA * sig, GUST_MIN * spd)
            tk = th * (pp / 1e5) ** 0.2857
            e = max(qv, 1e-7) * pp / (0.622 + max(qv, 1e-7)) / 100.0
            td = 243.5 * math.log(e / 6.112) / (17.67 - math.log(e / 6.112))
            ps = pp * math.exp(9.80665 * max(z1, 0.0) / (287.04 * tk * (1.0 + 0.61 * max(qv, 0.0))))
            if not all(math.isfinite(c) for c in (u10, v10, gust, tk, td, ps)):
                out.append(None)
                continue
            d = {"u": round(u10, 2), "v": round(v10, 2), "gust": round(gust, 2), "t": round(tk - 273.15, 2),
                 "td": round(min(td, tk - 273.15), 2), "p": round(ps / 100.0, 2), "inside": inside}
            if near is not None:
                g, i0, j0, nx, ny, gu, gv = near
                d["grid"] = {"x0": g.x0 + (i0 + 0.5) * g.dx, "y0": g.y0 + (j0 + 0.5) * g.dx, "dx": g.dx,
                             "nx": int(nx), "ny": int(ny),
                             "u": np.round(np.nan_to_num(gu * fac), 2).ravel().tolist(),
                             "v": np.round(np.nan_to_num(gv * fac), 2).ravel().tolist()}
            out.append(d)
        return out

    def targets(self) -> dict:
        """The tornadoes' and storms' places at the clock, glided between the snapshots round it."""
        t = self.now()
        lst = sorted(self.full + self.fine)
        a, b = self._around(lst, t)
        ta = self._load(a[1]).targets or {}
        if b[1] == a[1]:
            return dict(ta, t=t)
        tb = self._load(b[1]).targets or {}
        w = 0.0 if b[0] <= a[0] else min(max((t - a[0]) / (b[0] - a[0]), 0.0), 1.0)
        out = dict(ta, t=t)
        by = {d.get("id"): d for d in tb.get("tornadoes") or []}
        tors = []
        for d in ta.get("tornadoes") or []:
            e = by.get(d.get("id"))
            if e is not None:
                d = dict(d, x=_lerp(d["x"], e["x"], w), y=_lerp(d["y"], e["y"], w))
            tors.append(d)
        out["tornadoes"] = tors
        za, zb = ta.get("zoom"), tb.get("zoom")
        if za and zb:
            out["zoom"] = dict(za, x=_lerp(za["x"], zb["x"], w), y=_lerp(za["y"], zb["y"], w))
        pb = {d.get("id"): d for d in tb.get("patches") or []}
        out["patches"] = [dict(d, x=_lerp(d["x"], pb[d["id"]]["x"], w), y=_lerp(d["y"], pb[d["id"]]["y"], w))
                          if d.get("id") in pb else d for d in ta.get("patches") or []]
        return out

    def lightning(self, box_km) -> dict:
        t = self.now()
        a, _, _ = self._pair(t)
        lt = self._load(a[1]).lightning or {"cells": [], "total": 0.0}
        x0, y0, x1, y1 = (float(v) for v in box_km)
        cells = [c for c in lt.get("cells") or [] if x0 <= c[0] <= x1 and y0 <= c[1] <= y1]
        return {"t": t, "cells": cells, "total": round(sum(c[2] for c in cells), 4), "half": True}

    def flash_source(self) -> dict:
        """The shared lightning's source (flashes.py): the snapshot's rates, and the high cloud of its coarse grids."""
        from . import flashes
        t = self.now()
        path = self._pair(t)[0][1]
        got = self._flash
        if got is None or got[0] != path:
            s = self._load(path)
            cells = np.asarray((s.lightning or {}).get("cells") or np.zeros((0, 5)), np.float64).reshape(-1, 5)
            fine_dx = float(self.meta.get("fine_dx") or DEFAULTS["fine_dx"])
            maps = [flashes.sky(g.codes["cloud"], g.z_h, g.x0, g.y0, g.dx, g.hgt, g.ztop) for g in s.grids
                    if not (g.fine if g.fine is not None else g.dx < fine_dx)] if len(cells) else []
            got = self._flash = (path, cells, maps)
        return {"t": t, "cells": got[1], "sky": got[2]}

    def env(self) -> dict:
        e = self.meta.get("env") or {"source": "replay", "dx": None, "err": "no sounding recorded"}
        return dict(e, t=self.now())

    def frames_upto(self, t=None) -> list:
        t = self.now() if t is None else t
        return [f for f in self.frames if f[0] <= t + 1e-6] or self.frames[:1]

    def frame_list(self) -> list:
        out = []
        for i, (ft, p) in enumerate(self.frames_upto()):
            m = self._frame(p)["meta"]
            out.append({"i": i, "t": m["t"], "ms": m["ms"], "patches": m["patches"], "radars": list(m["radars"])})
        return out

    def _frame(self, path):
        with self.lock:
            fc = getattr(self, "_fcache", None)
            if fc is None:
                fc = self._fcache = {}
            d = fc.get(path)
        if d is None:
            with np.load(path) as z:
                d = {k: z[k] for k in z.files}
            d["meta"] = _unjs(d["meta"])
            with self.lock:
                if len(fc) > 8:
                    fc.clear()
                fc[path] = d
        return d

    def frame_blob(self, i: int, product: str = None, icao: str = None, moment: str = None):
        fr = self.frames_upto()
        if not fr:
            return None
        _, p = fr[i] if -len(fr) <= i < len(fr) else fr[-1]
        d = self._frame(p)
        key = f"p_{product}" if product else f"r_{(icao or '').upper()}_{(moment or 'REF').upper()}"
        a = d.get(key)
        return None if a is None else bytes(a)


def _part(path, name: str):
    """One JSON part of a snapshot file alone (the grids are not read); None if it is missing or damaged."""
    try:
        with np.load(path) as z:
            d = _unjs(z[name]) if name in z.files else None
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def _num(p, i: int):
    """p[i] as a finite float, or None."""
    try:
        v = float(p[i])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return v if math.isfinite(v) else None


def tornado_marks(tracks, seen: dict, t0: float, t1: float) -> list:
    """The bookmarks [{k, t, id, n, ef, wind}] in time order: k "down" (the track's first point: the model confirms
    a tornado TORNADO_CONFIRM s after first finding it), "peak" (its strongest wind; "open": it was still on the
    ground at the end) and "end" (only where the tornado is known to be gone).  tracks: a run state's tornado_tracks;
    seen: {id: first time in the targets}, for a tornado too short-lived to have a track ("approx": to a snapshot).
    Nothing outside the recording's t0 .. t1: what began before it has no touchdown here."""
    legs, known = [], set()                              # one leg a time on the ground: (points, id, gone)
    for tr in tracks or []:
        if not isinstance(tr, dict):
            continue
        pts = [(_num(p, 0), _num(p, 4), _num(p, 3)) for p in tr.get("pts") or [] if isinstance(p, (list, tuple))]
        pts = sorted((p for p in pts if p[0] is not None), key=lambda p: p[0])      # (t, wind, EF)
        if not pts:
            continue
        known.add(tr.get("id"))
        leg = [pts[0]]
        for p in pts[1:]:
            if p[0] - leg[-1][0] > MARK_GAP:
                legs.append((leg, tr.get("id"), True))
                leg = []
            leg.append(p)
        legs.append((leg, tr.get("id"), tr.get("active") is False))
    legs += [([(float(t), None, None)], i, None) for i, t in seen.items() if i not in known]
    strong = lambda g: (max((p[1] or 0.0 for p in g[0]), default=0.0), max((p[2] or 0.0 for p in g[0]), default=0.0))
    if len(legs) > MARK_MAX:
        legs = sorted(legs, key=strong, reverse=True)[:MARK_MAX]
    legs.sort(key=lambda g: g[0][0][0])
    out, num = [], {}

    def add(k, t, i, ef, wind, **kw):
        if t0 - 1.0 <= t <= t1 + 1.0:                    # (the tracks' times are whole seconds)
            out.append(dict(k=k, t=round(min(max(t, t0), t1), 1), id=i, n=num[i], ef=ef, wind=wind, **kw))
    for pts, i, gone in legs:
        num.setdefault(i, len(num) + 1)
        wind, ef = strong((pts,))
        has_ef = any(p[2] is not None for p in pts)
        ef = int(min(max(ef, 0), 5)) if has_ef else None
        wind = round(wind, 1) if wind > 0 else None
        if gone is None:
            add("down", pts[0][0], i, None, None, approx=True)
            continue
        add("down", pts[0][0], i, ef, wind)
        if wind is not None or ef:
            pk = max(pts, key=lambda p: (p[1] or 0.0) if wind is not None else (p[2] or 0.0))
            add("peak", pk[0], i, ef, wind, **({} if gone else {"open": True}))
        if gone:
            add("end", pts[-1][0], i, ef, wind)
    order = {"down": 0, "peak": 1, "end": 2}
    return sorted(out, key=lambda e: (e["t"], order[e["k"]]))


def _trim_tracks(tracks, t) -> list:
    out = []
    for tr in tracks:
        pts = [p for p in tr.get("pts") or [] if p and p[0] <= t + 1e-6]
        if not pts:
            continue
        tr = dict(tr, pts=pts, t1=pts[-1][0], active=bool(tr.get("active")) or pts[-1][0] > t - 60.0)
        tr["ef"] = max(p[3] for p in pts)
        tr["wind"] = max(p[4] for p in pts)
        out.append(tr)
    return out


def _env_at(snap: _Snap, x, y):
    if snap.env is None or snap.env_geo is None:
        return None
    gx0, gy0, d, z1, zt, z0 = snap.env_geo
    n = snap.env.shape[-1]
    fi = min(max((x - gx0) / d, 0.0), n - 1.0)
    fj = min(max((y - gy0) / d, 0.0), n - 1.0)
    i0, j0 = min(int(fi), n - 2), min(int(fj), n - 2)
    a, b = fi - i0, fj - j0
    E = snap.env
    v = ((1 - a) * (1 - b) * E[:, j0, i0] + a * (1 - b) * E[:, j0, i0 + 1]
         + (1 - a) * b * E[:, j0 + 1, i0] + a * b * E[:, j0 + 1, i0 + 1])
    u, vv, th, qv, pp, tke, hg = (float(c) for c in v)
    return u, vv, th, qv, pp, tke, hg, float(z1) * (1.0 - hg / float(zt)), float(z0)


def _air_blend(x, y, w):
    if x is None or y is None:
        return x if w < 0.5 else y
    out = dict(x if w < 0.5 else y)
    for k in ("u", "v", "gust", "t", "td", "p"):
        out[k] = round(_lerp(x[k], y[k], w), 2)
    gx, gy = x.get("grid"), y.get("grid")
    if gx and gy and all(gx[k] == gy[k] for k in ("x0", "y0", "dx", "nx", "ny")):
        out["grid"] = dict(gx, u=[round(_lerp(p, q, w), 2) for p, q in zip(gx["u"], gy["u"])],
                           v=[round(_lerp(p, q, w), 2) for p, q in zip(gx["v"], gy["v"])])
    return out


def _split(blob: bytes):
    n = struct.unpack("<I", blob[:4])[0]
    return json.loads(blob[4:4 + n].decode()), blob[4 + n:]


def _set_head(blob: bytes, **kw) -> bytes:
    head, body = _split(blob)
    head.update(kw)
    hb = json.dumps(head).encode()
    return struct.pack("<I", len(hb)) + hb + body


def _blend(a: bytes, b: bytes | None, w: float) -> bytes:
    """Two volumes of the same box blended point by point (w: b's share): the cloud's codes (log g/kg), the wind's
    codes; the ground is the same in both.  Volumes of a different make-up (a nest's inset moved): the nearer one."""
    ha, pa = _split(a)
    hb, pb = _split(b)
    same = (len(pa) == len(pb) and all(ha.get(k) == hb.get(k) for k in ("nx", "ny", "nz", "channels", "ground", "box"))
            and [m.get("box") for m in ha.get("insets", [])] == [m.get("box") for m in hb.get("insets", [])]
            and [m.get("nx") for m in ha.get("insets", [])] == [m.get("nx") for m in hb.get("insets", [])])
    if not same:
        return a if w < 0.5 else b
    A = np.frombuffer(pa, np.uint8).astype(np.float32)
    B = np.frombuffer(pb, np.uint8).astype(np.float32)
    # the ground (uint16 after the box's points) is the same in both: blending its bytes changes nothing
    C = np.rint(A + (B - A) * w)
    # nothing (0) on one side: the other side's code fading in from the faintest cloud, not from the middle
    za, zb = A == 0, B == 0
    C = np.where(za & ~zb, np.where(w > 0.5, B, 0), C)
    C = np.where(zb & ~za, np.where(w < 0.5, A, 0), C)
    if ha.get("ground"):                        # (keep its bytes exactly)
        n = ha["nx"] * ha["ny"] * ha["nz"] * ha["channels"]
        g = 2 * ha["nx"] * ha["ny"]
        C[n:n + g] = A[n:n + g]
    if ha.get("wind"):                          # the wind codes: a plain blend (128 is calm, never "nothing")
        wd = ha["wind"]["dims"]
        nwb = 3 * wd[0] * wd[1] * wd[2]
        start = len(pa) - sum(3 * m["wind"][0] * m["wind"][1] * m["wind"][2] for m in ha.get("insets", [])
                              if m.get("wind")) - nwb
        C[start:] = np.rint(A[start:] + (B[start:] - A[start:]) * w)
    head = dict(ha)
    return struct.pack("<I", len(json.dumps(head).encode())) + json.dumps(head).encode() + C.astype(np.uint8).tobytes()


# ================================================================ the recordings on disk
def list_recordings(runs_dir) -> list:
    out = []
    for r in sorted(Path(runs_dir).glob("*"), reverse=True):
        f = folder_of(r)
        m = f / "meta.json"
        if not m.is_file():
            continue
        try:
            meta = json.loads(m.read_text())
        except Exception:
            continue
        snaps = sorted(int(p.stem[1:]) / 10.0 for p in f.glob("s*.npz") if p.stem[1:].isdigit())
        fine = sum(1 for _ in f.glob("f*.npz"))
        size = sum(p.stat().st_size for p in f.rglob("*.npz"))
        out.append({"id": r.name, "made": meta.get("made"), "dx": meta.get("dx"), "grid": meta.get("grid"),
                    "map": meta.get("map"), "start_ms": meta.get("start_ms"),
                    "t0": snaps[0] if snaps else None, "t1": snaps[-1] if snaps else None,
                    "snapshots": len(snaps), "fine": fine, "mb": round(size / 1e6, 1)})
    return out
