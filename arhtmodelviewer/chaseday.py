"""A chase day from one sounding: an evolving storm environment around a dryline, hour by hour.

The Storm environment "Chase day from this sounding" (synoptic source "sounding") runs on the HRRR's machinery
(hrrr.HrrrWorld: the maps, fronts, soundings anywhere, the initiation field, the storm patches relaxed to the air
where they are), but its hourly fields are not downloaded: they are made here from the run's sounding, the way the
air around a Plains dryline evolves through an afternoon and evening.

* The sounding is the warm sector's air at the start.  The dryline (the one drawn in the Fronts tab, ending where
  it is drawn, else a north-south one, 600 km long, 60 km west of the map centre: CHASE_DEFAULTS; beyond its ends
  everything it does fades out over END_FADE into the open warm sector) and the boundary layer on both its sides come from the dynamic
  dryline (dryline.DrylineDay): each side's mixed layer deepening with the sun into its own profile, the line
  mixing out where the moist layer is thin, the dry side's warmth, dryness and mixed-down winds, the evening
  retreat.
* The moist sector: the mixed layer's warmth and moisture under the sounding's cap; the moist layer thinning toward
  the line (MOIST_SLOPE) with the elevated mixed layer's air above it, dew points a little lower near the line; the
  wind mixed through the boundary layer by day, backed and converging on the line where it is mixing (the line's
  circulation), and mesoscale texture (a few tenths of a kelvin, a few percent of moisture) so no two storms feed on
  the same air.
* After sunset: a nocturnal inversion at the ground (stronger on the dry side), the surface wind decoupling, and the
  low-level jet growing by the inertial oscillation of the day's ageostrophic wind about the geostrophic one
  (Blackadar 1957): supergeostrophic, veering, strongest some 6-9 h after sunset, at 300-900 m; moisture returning
  under it.
* An upper trough (none, weak or strong, arriving at a local hour): cooling aloft and, by its ascent, in the cap;
  stronger winds aloft (deep-layer shear); the low-level wind backing and strengthening as the pressure falls
  ahead of it (low-level shear and helicity), and broad ascent.
* The surface pressure: the geostrophic gradient of the sounding's low-level wind, a thermal low over the hot dry
  side, the lee trough along the line, and the trough's falls.

The world is flat (the HRRR's is flattened too); the High Plains' height is in the dry side's warmer theta."""
from __future__ import annotations

import datetime as _dt
import math
import threading

import numpy as np

from . import dryline as dl
from . import qg
from .boundaries import Boundary, signed_distance
from .hrrr import HrrrWorld, LEVELS, SFC, _HLOCK
from .sounding import EPS, G, KAPPA, P0
from .synoptic import DEFAULTS, SEASON, _Bilinear

GRID_DX = 9000.0              # m: the hourly fields' grid (as the HRRR's, kept every 3rd point)
HALF = 750e3                  # m: they cover this far each way from the map centre (nearest values beyond)
# The dryline has ends: the one drawn in the Fronts tab ends where it is drawn; the default one is length_km long,
# east_km east and north_km north of the map centre (CHASE_DEFAULTS).  Beyond its ends (along its own direction) its
# effects fade out over END_FADE: the dry air, the moist layer's thinning, the inflow's backing and convergence and the
# line's lift -- the air there is the open warm sector's (as far as A_FAR ahead of a line), so storms start only along it
END_FADE = 120e3
A_FAR = 300e3
LINE_WIDTH = 3000.0           # m: the dryline's half width (the grid makes it ~9 km anyway)
NEAR_DRY = 0.10               # the moist sector's moisture this much lower right at the line ...
NEAR_DRY_W = 30e3             # ... fading out over this far ahead of it
LINE_DEEPEN = 800.0           # m the line's convergence deepens the moist layer at its foot while it mixes ...
LINE_DEEPEN_W = 12e3          # ... over this far ahead
CONV = 2.0                    # m/s toward the line at its foot, while it mixes ...
CONV_W = 15e3                 # ... over this far ahead
LINE_BACK = 15.0              # deg the moist side's boundary-layer wind backs near the line ...
LINE_BACK_W = 40e3            # ... over this far
NIGHT_COOL_M = 6.0            # K: the nocturnal inversion at dawn (the dry side cools more: its contrast relaxes too) ...
NIGHT_DEPTH_M, NIGHT_DEPTH_D = 450.0, 350.0
NIGHT_TAU = 4.0               # ... growing over this many hours after sunset
LLJ_LAYER = (250.0, 1000.0, 1800.0)      # m: the jet's layer: full from the first, gone by the last
LLJ_DAMP = 0.5               # the oscillation's ageostrophic wind kept (the ground's friction damps it)
LLJ_MAX = 1.25               # the jet's speed at most this x the geostrophic wind's
LLJ_SURFACE = 0.4             # the 10 m wind at night, x the jet level's
RETURN = 0.06                 # the moist layer's moisture up this share by the night's jet, at most
TEXTURE = (0.35, 0.04, 70e3)  # K, moisture share, m: the warm sector's mesoscale texture
TROUGHS = {                   # an upper trough's effects at its arrival (local hour), ramped in over TROUGH_RAMP h
    "none": dict(mid=0.0, cap=0.0, aloft=0.0, back=0.0, jet=0.0, dp=0.0, w=0.0),
    "weak": dict(mid=-1.5, cap=-0.8, aloft=7.0, back=12.0, jet=2.5, dp=-2.5, w=0.03),
    "strong": dict(mid=-3.0, cap=-1.6, aloft=14.0, back=25.0, jet=5.0, dp=-5.0, w=0.06),
}
TROUGH_RAMP = 6.0
NIGHT_LIFT = 0.25             # the dryline's lift (initiation) after dark, x the afternoon's
TROUGH_FALL = {"none": 0.0, "weak": -30.0, "strong": -60.0}   # m of 500 hPa height falls at its arrival
OMEGA = 7.292e-5
CHASE_DEFAULTS = {"hours": 14, "trough": "weak", "trough_hour": 19.0, "texture": True,
                  "length_km": 600.0, "north_km": 0.0, "east_km": -60.0}


class _Env:
    """What dryline.DrylineDay reads of an environment: the sounding and its winds above the ground."""

    def __init__(self, s, z, u, v):
        self.sounding, self.z_h, self.u_ground, self.v_ground = s, z, u, v


def _ss(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rot(u, v, deg):
    """(u, v) turned counter-clockwise (backed) by deg."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return u * c - v * s, u * s + v * c


class ChaseDayWorld(HrrrWorld):
    """HrrrWorld's maps, fronts, diagnostics, initiation and storm-patch interface on hourly fields made from one
    sounding (module docstring)."""

    KEEP_HOURS = 8
    DIURNAL_IN_ANALYSIS = False
    _SHARED = ("_hlock",)

    def __init__(self, proj, start: _dt.datetime, cfg: dict | None = None, seed: int = 1, progress=None):
        from .sim import load_sounding               # (the run's own sounding, with its edits)
        self.cfg = {**DEFAULTS, **(cfg or {})}
        cd = {**CHASE_DEFAULTS, **(self.cfg.get("chaseday") or {})}
        self.cd = cd
        self.proj = proj
        self.start = start if start.tzinfo else start.replace(tzinfo=_dt.timezone.utc)
        self.start_fh = 0
        self.fh_last = int(min(max(int(cd.get("hours") or 14), 3), 36))
        self.max_hour = self.fh_last
        self.seed = int(seed)
        self.lock = threading.RLock()
        self.progress = progress or (lambda f, msg: None)
        (self.jet_lat, self.sst_gulf, self.dtheta, self.eml_src, self.t500_jet) = SEASON[self.start.month]
        self.keep_hourly = True
        self._snaps, self._diag, self._anal, self.notes = {}, {}, {}, []
        self.q = qg.QGModel()
        self.progress(0.1, "the chase day's grid")
        self._grids()
        self._hours, self._hsurf, self._hlock = {}, {}, _HLOCK
        self.n = 0
        spec = cd.get("sounding") or {"file": "data/soundings/OUN 1999-05-03 2350Z classic Plains outbreak.txt"}
        s = load_sounding(spec).cleaned()
        self.snd = s
        self._profiles(s)
        self.hour0 = ((self.start.hour + self.start.minute / 60.0) + float(proj.lon0) / 15.0) % 24.0
        self.fcor = 2.0 * OMEGA * math.sin(math.radians(float(proj.lat0)))
        self._line(cd.get("dryline"))
        tr = str(cd.get("trough") or "none")
        self.trough = TROUGHS.get(tr, TROUGHS["none"])
        self.trough_hour = float(cd.get("trough_hour", 19.0))
        # the grid of the hourly fields, in the map's own metres (so no turning of the winds)
        self.gn = int(round(2 * HALF / GRID_DX)) + 1
        g = -HALF + GRID_DX * np.arange(self.gn)
        self.GX, self.GY = np.meshgrid(g, g)
        fi, fj = self._hidx(self.X, self.Y)
        self._s25 = _Bilinear((self.gn, self.gn), fi, fj, periodic=False)
        self._inside = np.ones(self.X.shape)
        self._zs25 = np.zeros(self.X.shape)
        bl = self.dl_boundary._bl
        Lkm = self.dl_boundary.length() / 1000.0
        where = ("as drawn" if cd.get("dryline") else
                 f"N-S, {abs(float(cd.get('east_km', -60.0))):.0f} km {'west' if float(cd.get('east_km', -60.0)) < 0 else 'east'} of the centre")
        self.scenario_note = (f"Chase day from {s.title}: dryline {where}, {Lkm:.0f} km long, "
                              f"{tr} upper trough{'' if tr == 'none' else f' arriving ~{self.trough_hour:.0f}:00 local'}; moist "
                              f"layer {bl.h_moist:.0f} m under a {bl.theta_cap - bl.theta_ml:.1f} K cap, the low-level jet after "
                              f"sunset ({self.fh_last} h)")
        self.progress(1.0, "ready")

    # ------------------------------------------------------------ the sounding, the line
    def _profiles(self, s):
        z = np.asarray(s.z, float) - float(s.z[0])
        self.zsfc_msl = float(s.z[0])
        self.psfc = float(s.p[0])
        zf = np.arange(0.0, 20000.0, 25.0)
        self.zf = zf
        self.th0 = np.interp(zf, z, np.asarray(s.theta, float))
        self.q0 = np.interp(zf, z, np.asarray(s.qv, float))
        self.u0 = np.interp(zf, z, np.asarray(s.u, float))
        self.v0 = np.interp(zf, z, np.asarray(s.v, float))
        lp = np.log(np.asarray(s.p, float))
        # each pressure level's height above the ground (below it: under the ground, left out by _build)
        self.zlev = np.array([float(np.interp(-math.log(p * 100.0), -lp, z)) if p * 100.0 <= self.psfc else -50.0
                              for p in LEVELS])
        cu = np.cumsum(self.u0) * 25.0
        cv = np.cumsum(self.v0) * 25.0
        self._cu, self._cv = cu, cv
        # the geostrophic wind's stand-in: the sounding's wind over 1.5-2.5 km (above the boundary layer)
        lay = (zf >= 1500.0) & (zf <= 2500.0)
        self.ug, self.vg = float(self.u0[lay].mean()), float(self.v0[lay].mean())
        k5 = int(np.argmin(np.abs(zf - 5500.0)))
        sp = math.hypot(self.u0[k5], self.v0[k5]) or 1.0
        self.e500 = (self.u0[k5] / sp, self.v0[k5] / sp)

    def _mean_wind(self, h):
        """The sounding's mean wind (u, v) from the ground to height(s) h."""
        h = np.maximum(np.asarray(h, float), 50.0)
        return np.interp(h, self.zf, self._cu) / h, np.interp(h, self.zf, self._cv) / h

    def _line(self, d):
        """The dryline as a dynamic Boundary (with its DrylineDay) where it is at the start."""
        if d and d.get("points") and len(d["points"]) >= 2:
            P = np.asarray(d["points"], float)                  # (it ends where it is drawn)
            kw = {k: d[k] for k in ("heading", "variation", "seed") if d.get(k) is not None}
            bnd = Boundary.new("dry", P.tolist(), **kw)
            if d.get("side") is not None:
                bnd.side = 1 if float(d["side"]) >= 0 else -1
        else:
            half = 500.0 * min(max(float(self.cd.get("length_km") or 600.0), 50.0), 3000.0)
            x0 = 1000.0 * float(self.cd.get("east_km", -60.0) or 0.0)
            y0 = 1000.0 * float(self.cd.get("north_km", 0.0) or 0.0)
            bnd = Boundary.new("dry", [[x0, y0 - half], [x0, y0 + half]], heading=90.0)
            bnd.seed = self.seed % 100000 + 1
        bnd.id = 1
        bnd.dynamic, bnd.latch = True, False
        bnd.hour0 = self.hour0
        env = _Env(self.snd, self.zf, self.u0, self.v0)
        bnd._bl = dl.DrylineDay(bnd, env)
        self.dl_boundary = bnd
        hd = math.radians(float(bnd.heading))
        self.e = np.array([math.sin(hd), math.cos(hd)])

    # ------------------------------------------------------------ the HRRR's interface, on our own grid
    def _hidx(self, X, Y):
        return ((np.asarray(X, float) + HALF) / GRID_DX, (np.asarray(Y, float) + HALF) / GRID_DX)

    def _rotation(self, X, Y):
        X = np.asarray(X, float)
        return np.ones(X.shape), np.zeros(X.shape)

    def _setup_hrrr_grid(self, g):
        pass

    def _prefetch(self):
        pass

    def _hour(self, fh: int, keep: bool = True) -> dict:
        fh = int(min(max(fh, 0), self.fh_last))
        with self._hlock:
            if fh in self._hours:
                return self._hours[fh]
        d = self.make_hour(fh)
        with self._hlock:
            self._hours[fh] = d
            while len(self._hours) > self.KEEP_HOURS:
                old = max(self._hours, key=lambda k: (abs(k - fh), -k))
                if old == fh:
                    break
                del self._hours[old]
                self._hsurf.pop(old, None)
        return d

    # ------------------------------------------------------------ the hour's air
    def local_hour(self, t: float) -> float:
        return (self.hour0 + t / 3600.0) % 24.0

    def _trough(self, t: float) -> float:
        """0..1: how far the upper trough has come in by model time t."""
        H = self.hour0 + t / 3600.0                 # (hours, not wrapped: it comes once)
        arr = self.trough_hour if self.trough_hour >= self.hour0 - 1e-6 else self.trough_hour + 24.0
        return float(_ss(arr - TROUGH_RAMP, arr, H))

    def _night(self, t: float):
        """(hours since sunset, 0..1 how far into the night, the low-level jet's phase angle (rad)): the jet's
        oscillation starts as the afternoon's mixing dies, an hour before sunset, and lasts until an hour after
        sunrise (the morning's mixing then takes it apart: columns_at)."""
        H = self.local_hour(t)
        since = (H - dl.SUNSET) % 24.0
        night = since < 24.0 - (dl.SUNSET - dl.SUNRISE)
        hs = since if night else 0.0
        sj = (H - (dl.SUNSET - 1.0)) % 24.0
        jet_t = sj if sj < 24.0 - (dl.SUNSET - dl.SUNRISE - 2.0) else 0.0
        return hs, (1.0 - math.exp(-hs / NIGHT_TAU)) if night else 0.0, self.fcor * jet_t * 3600.0

    def columns_at(self, X, Y, t: float, z):
        """The chase day's air at ground points X, Y (any shape, m) and heights z (K,) above the ground, model time
        t: theta, qv, u, v (K, ...), and the surface pressure field's parts (mslp, w700) at the points."""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        z = np.asarray(z, float).reshape((-1,) + (1,) * X.ndim)
        b = self.dl_boundary
        bl = b._bl
        P = b.points_at(t)
        d, over, along = signed_distance(P, X, Y)
        a = -(d * b.side + b.bulge(along, t))                 # + ahead (the moist side)
        ends = 1.0 - _ss(0.0, END_FADE, over)                  # 1 abeam the line, 0 well beyond its ends
        a_line = a
        a = a * ends + A_FAR * (1.0 - ends)                    # beyond its ends: the open warm sector's air
        st, sk = bl.state(t), bl.sky(t)
        g = lambda arr: float(bl._at(arr, t))
        mix = st["mix"]
        hs, nf, phase = self._night(t)
        tr, TR = self._trough(t), self.trough
        zf = self.zf
        prof = lambda arr: np.interp(z, zf, arr)
        th0, q0, u0, v0 = prof(self.th0), prof(self.q0), prof(self.u0), prof(self.v0)
        # ---- the moist side: the sounding (the air at the start) plus what the day's mixing has done to it since
        # (dryline.DrylineDay's encroachment profile now less at the start), so the run starts on the sounding itself
        zi_m, thm, qm = g(bl.t_hm), g(bl.t_thm), g(bl.t_qm)
        zi0, thm0, qm0 = (float(bl._at(arr, 0.0)) for arr in (bl.t_hm, bl.t_thm, bl.t_qm))
        Mth = np.interp(z, bl.moist.z, bl.moist.th)
        enc = lambda zi, th: np.where(z <= zi, th, np.maximum(Mth, th))
        th_m = th0 + enc(zi_m, thm) - enc(zi0, thm0)
        q_m = q0 * np.where(z <= zi_m, qm, q0) / np.maximum(np.where(z <= zi0, qm0, q0), 1e-7)
        # the moist layer thinner toward the line, deepened again right at it by its convergence (the moist plume
        # it lifts, Ziegler & Rasmussen 1998); the elevated mixed layer's air above it
        D = (sk["line"] + dl.MOIST_SLOPE * np.maximum(a, 0.0)
             + LINE_DEEPEN * mix * np.exp(-np.maximum(a, 0.0) / LINE_DEEPEN_W))
        D = np.clip(D, dl.LINE_DEPTH, bl.h_moist)[None]
        eml = (z > D) & (z <= bl.h_moist + 200.0)
        th_m = np.where(eml, np.maximum(th_m, bl.theta_cap), th_m)
        q_m = np.where(eml, np.minimum(q0, bl.q_eml), q_m)
        near = 1.0 - NEAR_DRY * np.exp(-np.maximum(a, 0.0) / NEAR_DRY_W)
        jet_k = 1.0 - math.cos(min(phase, math.pi)) if phase > 0 else 0.0    # 0 .. 2 at the jet's height
        moist_layer = z <= D
        q_m = np.where(moist_layer, q_m * near[None] * (1.0 + RETURN * 0.5 * jet_k), q_m)
        th_m = th_m - nf * NIGHT_COOL_M * np.clip(1.0 - z / NIGHT_DEPTH_M, 0.0, 1.0) ** 1.5
        # ---- the dry side: its mixed layer the moist side's mixed layer + the dry line's contrast (st dT: at most
        # DTV_MAX warmer in virtual temperature, a little colder before dawn), the dry morning profile above it, then
        # the sounding's own air; the same nocturnal inversion on top of the contrast's own cooling
        zi_d = g(bl.t_hd)
        lay = self.zf <= max(zi0, 300.0)
        thm_now = float(self.th0[lay].mean()) + (thm - thm0)
        thd = thm_now + st["dT"]
        Dth = np.interp(z, bl.dry.z, bl.dry.th)
        th_d = np.where(z <= zi_d, thd, np.maximum(Dth, thd))
        th_d = np.where(z > max(zi_d, bl.h_moist + 200.0), th0, th_d)     # above it: the sounding's air
        q_d = np.where(z <= max(zi_d, bl.h_moist + 200.0), np.where(z <= zi_d, g(bl.t_qdry), bl.q_eml), q0)
        th_d = th_d - nf * NIGHT_COOL_M * np.clip(1.0 - z / NIGHT_DEPTH_D, 0.0, 1.0) ** 1.5
        # ---- the winds
        # (the moist side's winds are the sounding's by day: its own boundary layer as it was at the start)
        ud, vd = self._mean_wind(max(zi_d, 300.0))
        inbl_d = z <= max(zi_d, 300.0)
        u_m, v_m = u0 + 0.0 * a[None], v0 + 0.0 * a[None]
        # the line's own circulation: backed, converging inflow at its foot while it mixes
        bk = LINE_BACK * mix * np.exp(-np.maximum(a, 0.0) / LINE_BACK_W)[None] * (z <= 1500.0)
        u_m, v_m = _rot(u_m, v_m, bk)
        cg = CONV * mix * np.exp(-np.maximum(a, 0.0) / CONV_W)[None] * (1.0 - _ss(600.0, 1200.0, z))
        u_m, v_m = u_m - cg * self.e[0], v_m - cg * self.e[1]
        u_d = np.where(inbl_d, u0 + mix * (dl.DRY_WIND * ud - u0), u0)
        v_d = np.where(inbl_d, v0 + mix * (dl.DRY_WIND * vd - v0), v0)
        # the night: the low-level jet (the day's ageostrophic wind turning clockwise about the geostrophic one)
        if phase > 0.0:
            off = 1.0 - min(max((mix - dl.MIX_FLOOR) / (1.0 - dl.MIX_FLOOR), 0.0), 1.0)   # the day's mixing ends it
            w_j = off * _ss(30.0, LLJ_LAYER[0], z) * (1.0 - _ss(LLJ_LAYER[1], LLJ_LAYER[2], z))
            c, s_ = math.cos(phase), math.sin(phase)
            for uu, vv, k in ((u_m, v_m, 1.0), (u_d, v_d, 0.6)):
                du, dv = LLJ_DAMP * (uu - self.ug), LLJ_DAMP * (vv - self.vg)
                ju, jv = self.ug + du * c + dv * s_, self.vg - du * s_ + dv * c
                # at most LLJ_MAX x the geostrophic wind (or the wind already there, if stronger)
                lim = np.maximum(np.hypot(uu, vv), LLJ_MAX * math.hypot(self.ug, self.vg))
                f = np.minimum(1.0, lim / np.maximum(np.hypot(ju, jv), 1e-6))
                ju, jv = ju * f, jv * f
                uu += w_j * k * (ju - uu)
                vv += w_j * k * (jv - vv)
        # ---- the air: across the line
        wd = (_ss(-LINE_WIDTH, LINE_WIDTH, -a_line) * ends)[None]     # 1 on the dry side (fading beyond its ends)
        th = th_m * (1 - wd) + th_d * wd
        qv = q_m * (1 - wd) + q_d * wd
        u = u_m * (1 - wd) + u_d * wd
        v = v_m * (1 - wd) + v_d * wd
        # the ground's friction (and at night the decoupled surface layer): the 10 m wind
        fric = 1.0 - nf * (1.0 - LLJ_SURFACE) * (1.0 - _ss(20.0, 250.0, z))      # (the sounding's are surface winds)
        u, v = u * fric, v * fric
        # ---- the upper trough
        if tr > 0.0:
            th = th + tr * (TR["mid"] * np.exp(-((z - 5500.0) / 2200.0) ** 2)
                            + TR["cap"] * np.exp(-((z - 2500.0) / 1000.0) ** 2))
            ka = tr * TR["aloft"] * _ss(2500.0, 7000.0, z)
            u, v = u + ka * self.e500[0], v + ka * self.e500[1]
            low = (1.0 - _ss(1000.0, 2000.0, z)) * (1.0 - wd)
            u2, v2 = _rot(u, v, tr * TR["back"] * low)
            sp = np.hypot(u2, v2) + 1e-6
            u = u2 + tr * TR["jet"] * low * u2 / sp
            v = v2 + tr * TR["jet"] * low * v2 / sp
        # ---- the warm sector's texture
        if self.cd.get("texture", True):
            dT, dQ, L = TEXTURE
            ph = t / 14400.0
            n1 = 2.0 * dl._vnoise(X - self.ug * t, Y - self.vg * t, L, self.seed % 997 + math.floor(ph)) - 1.0
            n2 = 2.0 * dl._vnoise(X - self.ug * t, Y - self.vg * t, 0.6 * L, self.seed % 991 + 7 + math.floor(ph)) - 1.0
            inside = (z <= max(zi_m, 600.0)) * (1 - wd)
            th = th + inside * dT * n1[None]
            qv = qv * (1.0 + inside * dQ * (0.6 * n1[None] + 0.8 * n2[None]))
        qv = np.maximum(qv, 1e-7)
        # ---- the surface pressure (MSL) and the 700 hPa ascent
        rho = 1.1
        mslp = (1012.0 + rho * self.fcor * (self.vg * X - self.ug * Y) / 100.0
                - 0.35 * (th[0] - self.th0[0])
                - 1.5 * mix * np.exp(-(a / 60e3) ** 2)
                + tr * TR["dp"] * (0.6 + 0.4 * _ss(-HALF, HALF, Y - X)))
        w700 = tr * TR["w"] + 0.25 * mix * np.exp(-((a - 5000.0) / 8000.0) ** 2)
        return th, qv, u, v, mslp, w700, a, tr

    def make_hour(self, fh: int) -> dict:
        """The hour's fields as the HRRR's (hrrr.fetch_hour): levels (HGT, TMP, SPFH, UGRD, VGRD on LEVELS) and
        the surface (SFC) on our grid."""
        t = fh * 3600.0
        z = np.concatenate([[0.0], np.maximum(self.zlev, 0.0)])
        th, qv, u, v, mslp, w700, _, tr = self.columns_at(self.GX, self.GY, t, z)
        plev = np.asarray(LEVELS, float)[:, None, None] * 100.0
        T = th[1:] * (plev / P0) ** KAPPA
        zl = self.zlev[:, None, None]
        hgt = np.where(zl >= 0.0, self.zsfc_msl + zl, self.zsfc_msl - 50.0) + 0 * T
        # the heights in balance with each level's own (sounding) wind -- the maps' 500 hPa contours -- and falling
        # as the trough comes in
        ul = np.interp(np.maximum(self.zlev, 0.0), self.zf, self.u0)[:, None, None]
        vl = np.interp(np.maximum(self.zlev, 0.0), self.zf, self.v0)[:, None, None]
        up = np.clip(zl / 5500.0, 0.0, 1.6)
        hgt = hgt + up * self.fcor / G * (vl * self.GX - ul * self.GY) + tr * TROUGH_FALL[self.cd.get("trough") or "none"] * up
        levels = np.stack([hgt, T, qv[1:] / (1.0 + qv[1:]), u[1:], v[1:]]).astype(np.float32)
        ps = self.psfc
        T2 = th[0] * (ps / P0) ** KAPPA
        e = np.maximum(qv[0], 1e-7) * ps / (EPS + np.maximum(qv[0], 1e-7))
        lt = np.log(e / 611.2)
        Td2 = 273.15 + 243.5 * lt / (17.67 - lt)
        zero = np.zeros(T2.shape)
        vals = {("PRES", "surface"): ps + zero, ("HGT", "surface"): self.zsfc_msl + zero,
                ("TMP", "2 m above ground"): T2, ("DPT", "2 m above ground"): np.minimum(Td2, T2),
                ("UGRD", "10 m above ground"): u[0], ("VGRD", "10 m above ground"): v[0],
                ("MSLMA", "mean sea level"): mslp * 100.0, ("VVEL", "700 mb"): -w700 * 0.9 * G,
                ("MAXUVV", "100-1000 mb above ground"): zero, ("CAPE", "255-0 mb above ground"): zero}
        sfc = np.stack([vals[k] for k in SFC]).astype(np.float32)
        return {"levels": levels, "sfc": sfc}

    def _ci(self, d):
        """HrrrWorld's initiation, the dryline's lift (front_near) as strong as the boundary layer's mixing that drives
        its convergence: full in the afternoon, a quarter after dark (when its storms mostly stop), more with the
        trough's ascent."""
        t = float(d.get("t", 0.0))
        mix = self.dl_boundary._bl.mixing(t)
        k = max(NIGHT_LIFT, (mix - dl.MIX_FLOOR) / (1.0 - dl.MIX_FLOOR)) + self._trough(t) * self.trough["w"] / 0.12
        dd = dict(d)
        dd["front_near"] = d["front_near"] * min(k, 1.0)
        return super()._ci(dd)

    # ------------------------------------------------------------ maps
    def analysis(self, t: float) -> dict:
        """SynopticWorld's analysis (pressure centres), its fronts the chase day's own dryline where it is: its
        temperature contrast would otherwise be found as a cold front lying on it."""
        an = super().analysis(t)
        if an.get("_chaseday"):
            return an
        b = self.dl_boundary
        P = b.points_at(t)
        seg = np.hypot(*np.diff(P, axis=0).T)
        L = float(seg.sum())
        s = np.linspace(0.0, L, max(2, int(L / 25e3) + 1))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        pts = np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], axis=1)
        d = np.gradient(pts, axis=0)
        nl = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1.0)[:, None]
        pts = pts - b.side * nl * np.asarray(b.bulge(s, t))[:, None]
        inside = (np.abs(pts[:, 0]) < HALF) & (np.abs(pts[:, 1]) < HALF)
        pts = pts[inside]
        an["fronts"] = []
        if len(pts) >= 2:
            an["fronts"].append(self._front("dry", pts, -b.side))
        an["_chaseday"] = True
        return an


def from_settings(proj, start, cfg, seed, progress=None) -> ChaseDayWorld:
    return ChaseDayWorld(proj, start, cfg, seed, progress=progress)
