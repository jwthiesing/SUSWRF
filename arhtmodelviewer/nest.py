"""Storm-following refinement nests: a finer grid (ratio 2-4 x the run's) over each of the strongest storms.

A nest is an ordinary patch on a grid ``ratio`` times finer, lined up with its parent patch's cells (each
parent cell is ratio x ratio nest cells).  Every parent step (WRF's nesting, two-way):

1. FORCE: the parent's air along the nest's edges, in WRF's coupled boundary units
   (gpuwm.ingest.lateral_bc), interpolated onto the nest's edge strips: the nest's lateral boundary tables
   for the parent step, value at its start and tendency to its end (specified + relaxation zone);
2. the nest takes ``ratio`` steps of dt / ratio;
3. FEEDBACK: the nest's air, block-averaged (mass points) or face-averaged (u, v), replaces the parent's
   inside the nest (all but a margin along the nest's edges), and the parent's pressure is re-diagnosed.

So the parent carries the storm as the nest resolves it (its tracks, its cold pool, the synoptic weather
it feeds), and the radar samples the nest where there is one (radar.build_fields' holes).

A nest is placed on a storm's updraft (Engine tracks), keeps it near its centre (re-placed when the storm
has moved REPLACE_FRAC of its side: the overlap carried over, the rest interpolated from the parent), and
is dropped when its storm ends or its parent patch no longer holds it.  A rollback drops every nest (they
come back from the parent at once).

Nests stack: an inner level (Nests with ``parent``) sits inside the outer nests, on each one's low-level
mesocyclone (the 0-3 km updraft helicity maximum, UH03), stepped ``ratio`` times inside every outer sub-step
and fed back into its outer nest before that one feeds the run's grid -- 1 km everywhere, 500 m on the
storm, 250 m on the mesocyclone.

Over terrain a nest's ground is its parent grid's, interpolated (GridTerrain: the terrain data is ~1 km, so a
finer grid has nothing more to resolve, and the nest's columns then match the parent's they feed back into),
and what passes between the two grids -- the fill, the feedback -- is the full theta, geopotential and dry
mass (BASE_OF): each grid's perturbations are about its own terrain base state.
"""
from __future__ import annotations

import contextlib
import dataclasses
import inspect
import logging
import math
import time

import numpy as np

from . import nestedges
from .patch import Patch, Rect, _carried_arrays, _horizontal_kind, driver_lookup, release_freed

log = logging.getLogger(__name__)

WIDTH = 5                    # spec_bdy_width of the nest's tables (spec_zone 1 + relax_zone 4)
REPLACE_FRAC = 0.15          # re-placed when where its storm is heading is this far (x its side) off its centre
PLACE_EVERY = 60.0           # s of model time between placement checks
# A nest is centred on its storm's strongest near-ground rotation (vertical vorticity on the lowest levels, a ~1 km
# mean, within FOCUS_R of the storm's updraft: Rotation(low=True).peak_near) -- its low-level mesocyclone, its
# tornadoes -- or, without any (FOCUS_ZETA), on the updraft; FOCUS_LEAD s of the storm's motion ahead of that, about
# half the time between re-placements, so it is centred on average.  A nest put by hand goes just where it was put.
# (It used to go 240 s ahead of the updraft, 5 km at 20 m/s, so a nest put on a tornado, which sits behind and right
# of the updraft, went into the inflow and kept running from the rotation; the 0-3 km updraft helicity is no better
# a target: it is rotation x updraft, its maximum in the rotating updraft, on the inflow side.)
FOCUS_R = 12000.0            # m round a storm's updraft its near-ground rotation is looked for
FOCUS_ZETA = 0.004           # 1/s (that mean): rotation worth centring on
FOCUS_LEAD = 120.0           # s
ROT_UH = 150.0               # m2/s2 of 0-3 km UH: a storm rotating this hard ranks 2 x its updraft (Rotation.score)
SWAP_RANK = 1.6              # x: a storm this much higher ranked than an auto nest's (placed SWAP_AFTER ago) takes it
SWAP_AFTER = 900.0
HAND_HOLD = 600.0            # s a nest moved by hand stays where it was put before following its storm again
HAND_MAX = 3                 # nests added by hand (on top of the automatic ones)
MIN_AGE = 600.0              # s a storm has been followed before it gets a nest
INNER_MIN_AGE = 300.0        # s an outer nest has run (its own spin-up) before an inner one goes in it
INNER_UH03 = 40.0            # m2/s2 of 0-3 km updraft helicity: a low-level mesocyclone worth an inner nest
# A nest's sub-step is its parent's over the ratio, but its updrafts are stronger (a 250 m nest's 90-160 m/s
# core over the parent's 60) on the same levels: when |w| dt / dz would pass CFL_W the parent step is cut into
# more sub-steps (a 250 m nest of May 3, 1999 blew up at 165 m/s without this).
CFL_W = 0.9
# The specified boundary tables carry u, v, theta, phi, mu and qv, not w: gpuwm gives the edge row its inner
# neighbour's w, so an updraft reaching a nest's edge kept feeding itself there (83 m/s held in a 250 m nest's
# first row for minutes, then 165-195 m/s).  w is relaxed toward the parent's, interpolated, across the
# WIDTH-cell frame (WRF nests force w at their edges too), after every sub-step.
MEM_WAIT = 120.0             # s a level places no nest after one did not fit in the GPU's memory
LOST_AFTER = 600.0          # s a nest keeps its place once its storm is no longer followed
NEST_MS_STALE = 60.0         # s of wall time: a nest level's timing entry not updated this long is dropped
COVERED = 0.5                # of a storm nest's box under a tornado zoom's nest of the same level: the zoom's takes its place
REPLACE_PIN = 0.12           # a pinned nest is re-placed when its pin is this far (x its side) off its centre
PARENT_MARGIN = 4            # parent cells between a nest and its parent patch's edges (rim, stencils)
# the prognostic fields fed back to the parent (diagnostics such as p, al are re-diagnosed from them)
FEEDBACK = ("u", "v", "w", "thp", "php", "mup", "tke", "qv", "qc", "qr", "qi", "qs", "qg", "qh",
            "nc", "nr", "ni", "ns", "ng", "nh")
# Overlapped nests (Engine.overlap_nests, the page's "overlap nests on the GPU"): a level with two or more nests to step
# (several tornado zooms, several refinement nests) prepares them all first, then interleaves their sub-steps -- each
# nest and every level inside it on its own CUDA stream -- so a small nest's kernels run beside the others' instead of
# after them (a ~100 x 100 zoom box cannot fill a GPU alone: one after another the card waits on launches), then feeds
# them back one by one as before.  The streams are blocking streams: anything launched on the default stream (the
# parent's work, the page's) still waits for them, so nothing is read half-done.  Levels inside an overlapped one step
# in their nest's stream, not overlapped again, and the page's requests come in only between the rounds of sub-steps,
# with every stream finished.  NEST_TIMING_EVERY wall s the Log gets each level's time per model step (Engine.nest_ms).
_OVERLAP = [False]
NEST_TIMING_EVERY = 300.0
# the hydrometeors a nest's edge frame takes from its parent (_parent_hydro): the boundary tables carry only qv
HYDRO = ("qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh")
# what a scheme has beyond those (_species): NSSL's numbers and its graupel and hail volumes, P3's rime, ISHMAEL's shapes.  A mass passed on without
# them gave particles of impossible size and density in a zoom; and
# without its parent's aerosols a nest lost its own through its edges
BASE_OF = {"thp": "thb", "php": "phb", "mup": "mub2d"}   # perturbation -> its base state (terrain: per column)


def _species(state, names: tuple) -> tuple:
    """``names``, and the other water species ``state`` transports."""
    from gpuwm.core import moist
    return names + tuple(n for n in moist._extra_water_species(state) if n not in names)


class GridTerrain:
    """A parent grid's terrain seen from a finer grid: the parent's ground (terrain.height at its cell centres),
    bilinear between them.  Every other attribute is the terrain's."""

    def __init__(self, terrain, env):
        self._t, self._env = terrain, env

    def __getattr__(self, name):
        return getattr(self._t, name)

    def height(self, X, Y):
        X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
        dx = self._env.grid.dx
        ox, oy = self._env.offset_at(self._env.clock)
        fi, fj = (X - ox) / dx - 0.5, (Y - oy) / dx - 0.5
        i0, j0 = np.floor(fi), np.floor(fj)
        wi, wj = fi - i0, fj - j0
        h = lambda i, j: self._t.height((i + 0.5) * dx + ox, (j + 0.5) * dx + oy)
        return ((1 - wj) * ((1 - wi) * h(i0, j0) + wi * h(i0 + 1, j0))
                + wj * ((1 - wi) * h(i0, j0 + 1) + wi * h(i0 + 1, j0 + 1)))


def _finite(state) -> bool:
    """Are a nest's winds, theta and pressure all finite (one reduction each, on the device)?"""
    import cupy as cp
    oks = [cp.isfinite(a).all() for a in (getattr(state, n, None) for n in ("u", "v", "w", "thp", "php", "mup"))
           if a is not None]
    return bool(cp.stack(oks).all()) if oks else True        # (one read from the GPU, not one an array)


def _terrain_base(state) -> bool:
    """Is the state's base state per column (terrain)?"""
    thb = getattr(state, "thb", None)
    return thb is not None and thb.ndim == 3 and thb.shape[-1] > 1


class FineEnv:
    """The run's Environment on a grid ``ratio`` times finer: every method of the environment, run against
    this grid; every other attribute (sounding, physics, motion, air masses, clock, towns...) read live from
    the run's environment, so a change there (the grid motion, the air masses) is the nest's too."""

    def __init__(self, parent, ratio: int):
        d = self.__dict__
        d["_parent"] = parent
        d["ratio"] = int(ratio)
        g = parent.grid
        # the run's own grids of 750 m and finer take 6 acoustic sub-steps (environment.GRID_PRESETS)
        sound = max(g.sound, 6) if g.dx / ratio <= 750.0 else g.sound
        d["grid"] = dataclasses.replace(g, dx=g.dx / ratio, dt=g.dt / ratio, sound=sound)
        d["_dev_cache"] = parent.__dict__.setdefault("_dev_cache", {})   # column arrays: no dx in them
        if getattr(parent, "terrain", None) is not None:
            d["terrain"] = GridTerrain(parent.terrain, parent)

    def __getattr__(self, name):
        return getattr(self.__dict__["_parent"], name)

    def _boundary_snapshot(self):
        return self._parent._boundary_snapshot()

    def lateral_boundaries(self, nx: int, ny: int, width: int = 5, rect=None, t0=None, state=None):
        # what a new nest starts with until its first FORCE: the environment's (constant) tables
        from .environment import Environment
        return Environment.lateral_boundaries(self, nx, ny, width, None, t0)


class VFineEnv(FineEnv):
    """A FineEnv with its own vertical levels: the tornado zoom's finest nest, CM1-style -- layers from ``dz_bot`` m
    at the ground (about a fifth of its spacing, so the lowest few hundred metres are close to isotropic) growing
    by at most 8 % a layer to the run's deepest, the same model top; and LES mixing (no PBL scheme, the 3-D TKE
    closure with one mixing length (dx dy dz)^(1/3)).  Its levels' arrays are its own (built by an Environment on
    them); the profiles the run changes as it goes (its spun-up wind and turbulence, the large-scale ascent) are
    read live from the run and put on these levels."""

    # the run's level profiles a VFineEnv reads on its own levels (interpolated in height)
    LEVEL_PROFILES = ("u_ground", "v_ground", "tke_profile", "qv_env_h", "ls_dth", "ls_dqv")

    def __init__(self, parent, ratio: int, nz: int, dz_bot: float):
        super().__init__(parent, ratio)
        from .environment import Environment
        d = self.__dict__
        g = dataclasses.replace(d["grid"], nz=int(nz), dz_bot=float(dz_bot))
        phys = dataclasses.replace(parent.physics, mix_isotropic=1, les=True)
        v = Environment(parent.sounding, g, phys, motion=parent.motion)
        d.update(grid=v.grid, coord=v.coord, base=v.base, z_w=v.z_w, z_h=v.z_h, physics=v.physics, suite=v.suite,
                 _dev_cache={}, _bsnap=None, _php_top_env=None, env_column=None)

    def __getattr__(self, name):
        parent = self.__dict__["_parent"]
        if name in VFineEnv.LEVEL_PROFILES:
            a = getattr(parent, name)
            arr = None if a is None else np.asarray(a, dtype=np.float64)
            if arr is None or arr.ndim != 1 or len(arr) != len(parent.z_h):
                return a
            return np.interp(self.z_h, np.asarray(parent.z_h, np.float64), arr)
        if name in ("u_env", "v_env"):
            m = parent.motion[0 if name == "u_env" else 1]
            return getattr(self, "u_ground" if name == "u_env" else "v_ground") - m
        if name == "cd":                         # its own lowest layer is thinner: a larger coefficient
            return float(self.drag_coefficient(self.physics.z0)) if parent.cd else 0.0
        return getattr(parent, name)

    def _boundary_snapshot(self):
        from .environment import Environment
        return Environment._boundary_snapshot(self)


def _interp_matrix(src, dst) -> np.ndarray:
    """(len(dst), len(src)) weights of linear interpolation from points ``src`` to ``dst`` (constant beyond)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    order = np.argsort(src)
    s = src[order]
    W = np.zeros((len(dst), len(src)))
    for i, x in enumerate(dst):
        k = int(np.searchsorted(s, x))
        if k <= 0:
            W[i, order[0]] = 1.0
        elif k >= len(s):
            W[i, order[-1]] = 1.0
        else:
            a = (x - s[k - 1]) / (s[k] - s[k - 1])
            W[i, order[k - 1]], W[i, order[k]] = 1.0 - a, a
    return W


def _layer_matrix(src_w, dst_w) -> np.ndarray:
    """(nd, ns) weights of layer means: each destination layer (between its w levels) the mean of the source
    layers over it, each by how much of it it spans (the levels as eta: a mass-weighted mean)."""
    src_w, dst_w = np.asarray(src_w, np.float64), np.asarray(dst_w, np.float64)
    W = np.zeros((len(dst_w) - 1, len(src_w) - 1))
    for k in range(len(dst_w) - 1):
        lo, hi = sorted((dst_w[k], dst_w[k + 1]))
        for j in range(len(src_w) - 1):
            a, b = sorted((src_w[j], src_w[j + 1]))
            W[k, j] = max(0.0, min(hi, b) - max(lo, a))
        s = W[k].sum()
        if s > 0:
            W[k] /= s
    return W


class VMaps:
    """Between a parent's levels and a VFineEnv nest's, in eta (the same surface pressure and top, so the same
    eta is the same place in the column): ``up`` interpolates parent fields onto the nest's levels, ``down``
    gives the parent's levels the nest's layer means (w levels: interpolated)."""

    def __init__(self, parent_coord, nest_coord):
        import cupy as cp
        pu, pw = np.asarray(parent_coord.znu), np.asarray(parent_coord.znw)
        nu, nw = np.asarray(nest_coord.znu), np.asarray(nest_coord.znw)
        self.nzp, self.nzn = len(pu), len(nu)
        f = lambda W: cp.asarray(W, dtype=cp.float32)
        self.up_h, self.up_w = f(_interp_matrix(pu, nu)), f(_interp_matrix(pw, nw))
        self.down_h, self.down_w = f(_layer_matrix(nw, pw)), f(_interp_matrix(nw, pw))

    @staticmethod
    def _apply(W, a):
        n = a.shape[0]
        out = W @ a.reshape(n, -1).astype(W.dtype, copy=False)
        return out.reshape((W.shape[0],) + a.shape[1:])

    def up(self, a):
        """A parent-levelled array (nzp or nzp + 1 leading) on the nest's levels; anything else as it is."""
        if a.ndim >= 2 and a.shape[0] == self.nzp:
            return self._apply(self.up_h, a)
        if a.ndim >= 2 and a.shape[0] == self.nzp + 1:
            return self._apply(self.up_w, a)
        return a

    def down(self, a):
        if a.ndim >= 2 and a.shape[0] == self.nzn:
            return self._apply(self.down_h, a)
        if a.ndim >= 2 and a.shape[0] == self.nzn + 1:
            return self._apply(self.down_w, a)
        return a

    def maps(self, n_src: int, n_dst: int, up: bool) -> bool:
        """Do arrays of n_src levels go to n_dst levels through this (up: parent -> nest)?"""
        a, b = (self.nzp, self.nzn) if up else (self.nzn, self.nzp)
        return (n_src, n_dst) in ((a, b), (a + 1, b + 1))


def _base_part(st, name, j0, j1, i0, i1):
    """The base-state part of perturbation ``name`` (BASE_OF) of a state over cells [j0:j1, i0:i1], broadcastable
    to the field there (flat: a column; terrain: per column), or None."""
    bn = BASE_OF.get(name)
    b = getattr(st, bn, None) if bn else None
    if b is None:
        return None
    if b.ndim == 1:
        return b[:, None, None]
    if b.ndim == 2:
        return b[j0:j1, i0:i1] if b.shape[-1] > 1 else b
    return b[..., j0:j1, i0:i1] if b.shape[-1] > 1 else b


# ------------------------------------------------------------------ pressure between levels
# ArWen works the pressure out of theta, vapour, the dry mass and each layer's depth in geopotential.  Those put one by
# one onto other levels (straight lines between the levels they came from) no longer fit together: a layer's depth comes
# out as its old layer's, its theta does not, and the pressure was up to 10 hPa off, up and down from layer to layer --
# in all the air a tornado zoom took in when it was placed or moved, and along its edges all the time.  It left as waves.
# So the pressure itself (less the dry air's weight above: PRESSURE) goes onto the new levels, and the geopotential is
# made to fit it (_fit_phi).
PRESSURE = "_dp_dry"


def _c3(a):
    return a[:, None, None] if a.ndim == 1 else a


def _dry_p(st, mu):
    """The dry air's hydrostatic pressure on a state's mass levels under the column dry mass ``mu`` (ny, nx)."""
    return _c3(st.c3h) * mu[None] + _c3(st.c4h) + float(st.p_top)


def _theta_m(st, theta, qv):
    """Full theta as ArWen's equation of state reads it (moist, unless its thp already is)."""
    from gpuwm.core import constants as c
    return theta if qv is None or getattr(st, "use_theta_m", 0) else theta * (1.0 + c.RVOVRD * qv)


def _base_depth(st, j0, j1, i0, i1):
    """The base state's layer depths in geopotential (the float64 difference: phb's own float32 one plus its rest)."""
    f = lambda b: b if b.ndim == 1 or b.shape[-1] == 1 else b[..., j0:j1, i0:i1]
    phb, rest = f(st.phb), f(st.dphb_resid)
    return _c3((phb[1:] - phb[:-1]) + rest)


def _over_dry(st, j0: int, j1: int, i0: int, i1: int):
    """The pressure over the dry air's weight (the water's, and the motion's) in cells [j0:j1, i0:i1], as the state's
    own fields give it (gpuwm diagnostics.cu calc_p_alpha)."""
    from gpuwm.core import constants as c
    mu = st.total_mu()[j0:j1, i0:i1]
    php = st.php[:, j0:j1, i0:i1]
    depth = _base_depth(st, j0, j1, i0, i1) + (php[1:] - php[:-1])
    alpha = -_c3(st.rdnw) * depth / (_c3(st.c1h) * mu[None] + _c3(st.c2h))
    th = _theta_m(st, st.thp[:, j0:j1, i0:i1] + _base_part(st, "thp", j0, j1, i0, i1),
                  None if st.qv is None else st.qv[:, j0:j1, i0:i1])
    return (c.P0 * (c.RD * th / (c.P0 * alpha)) ** c.GAMMA - _dry_p(st, mu)).astype(st.php.dtype)


def _fit_phi(st, over, theta, qv, mu, bottom, depth_b, low):
    """php (nz + 1 levels) whose layers give the pressure ``over`` (_over_dry) with full ``theta``, ``qv`` and dry mass
    ``mu``: from ``bottom`` at the ground up; ``low``: _low_sum(nz)."""
    from gpuwm.core import constants as c
    p = _dry_p(st, mu) + over
    alpha = c.RD * _theta_m(st, theta, qv) / c.P0 * (p / c.P0) ** (-1.0 / c.GAMMA)
    d = -alpha * (_c3(st.c1h) * mu[None] + _c3(st.c2h)) / _c3(st.rdnw) - depth_b
    return VMaps._apply(low, d.astype(low.dtype)) + bottom[None]


def _low_sum(nz: int):
    """(nz + 1, nz): each w level's sum of the layers under it."""
    import cupy as cp
    return cp.asarray(np.tri(nz + 1, nz, -1), dtype=cp.float32)


def _bind_methods():
    from .environment import Environment
    skip = {"__init__", "__getattr__", "_boundary_snapshot", "lateral_boundaries"}
    for name, member in vars(Environment).items():
        if name in skip or (name.startswith("__") and name.endswith("__")):
            continue
        if inspect.isfunction(member) or isinstance(member, (property, staticmethod, classmethod)):
            setattr(FineEnv, name, member)


# ------------------------------------------------------------------ interpolation
FAST_INTERP = True        # _interp's float32 arrays in one kernel (_interp_one; False: the array operations)
_AXIS_CACHE: dict = {}
_AXIS_MAX = 512


def _axis(pos: np.ndarray, n: int):
    """(lower index, upper index, weight) on the device for fractional indices ``pos`` along an axis of n points.
    Cached: the positions a nest's tables are interpolated at are the same every step until it moves, and building
    and uploading them (three small host -> device copies) every field of every nest step cost more than using them.
    Keyed on the positions themselves (and n)."""
    import cupy as cp
    key = (int(n), np.ascontiguousarray(pos, dtype=np.float64).tobytes())
    got = _AXIS_CACHE.get(key)
    if got is not None:
        return got
    p = np.clip(pos, 0.0, n - 1.0)
    i0 = np.minimum(np.floor(p).astype(np.int64), max(n - 2, 0))
    w = p - i0
    got = (cp.asarray(i0), cp.asarray(np.minimum(i0 + 1, n - 1)), cp.asarray(w, dtype=cp.float32))
    try:
        cp.cuda.get_current_stream().synchronize()     # (ready before another nest's stream reads them)
    except Exception:                                 # noqa: BLE001 - the CPU backend
        pass
    if len(_AXIS_CACHE) >= _AXIS_MAX:
        _AXIS_CACHE.pop(next(iter(_AXIS_CACHE)))
    _AXIS_CACHE[key] = got
    return got


_SIDES = ("west", "east", "south", "north")
# a nest's boundary strips worked out on the strips alone (_frame_views) instead of on the whole nest then cut: the
# same values bit for bit, but measured slower on an RTX 3060 (2026-11-19: 16 vs 9 ms a call at 108 x 108, 12 vs 8 at
# 180 x 180) -- the nests are held up by how many GPU operations they launch, not by their points -- so off
FRAME_SIDES = False


def _frame_idx(n: int, width: int) -> np.ndarray:
    """The points of an axis of n that the boundary strips use: the first and last ``width`` (all of them when the
    axis is that short)."""
    if n <= 2 * width:
        return np.arange(n)
    return np.r_[0:width, n - width:n]


def _cut(a, sel):
    """A whole-nest array (..., ny, nx) on one of _frame_views' grids: ``sel`` is (rows, cols), one a slice."""
    import cupy as cp
    rows, cols = sel
    if isinstance(rows, slice):
        return a[..., cp.asarray(cols)]
    return a[..., cp.asarray(rows), :]


def _frame_views(make, jp, ip, mjp, mip) -> dict:
    """A field's four boundary strips, worked out on two thin grids instead of the whole nest: every row x the
    first and last WIDTH columns (west, east), the first and last WIDTH rows x every column (south, north).
    ``make(jp, ip, mjp, mip, sel)`` gives the field at those points (its own and the mass positions, and ``sel`` to
    cut a whole-nest array the same way); every expression in it is per point (bilinear in the horizontal, the
    same matrix on every column in the vertical), so the strips hold what the whole field cut would (east / north
    outermost first, as gpuwm's extract_lateral_side)."""
    w = WIDTH
    isel = _frame_idx(len(ip), w)
    jsel = _frame_idx(len(jp), w)
    we = make(jp, ip[isel], mjp, mip[isel], (slice(None), isel))
    sn = make(jp[jsel], ip, mjp[jsel], mip, (jsel, slice(None)))
    if we.ndim == 2:
        we, sn = we[None], sn[None]
    return {"west": we[..., :w], "east": we[..., -w:][..., ::-1],
            "south": sn[..., :w, :], "north": sn[..., -w:, :][..., ::-1, :]}


def _strips_to_host(strips: dict) -> dict:
    """{field: {side: strip on the device}} -> {side: {field: float64 host array}} in one copy (_extract_sides)."""
    import cupy as cp
    pieces, meta = [], []
    for name in sorted(strips):
        for side in _SIDES:
            a = strips[name][side]
            pieces.append(a)
            meta.append((side, name, a.shape))
    out = {side: {} for side in _SIDES}
    if not pieces:
        return out
    if all(isinstance(q, cp.ndarray) for q in pieces):
        dts = {q.dtype for q in pieces}
        flat = (cp.concatenate([cp.ravel(q) for q in pieces]).astype(cp.float64) if len(dts) == 1   # (one conversion)
                else cp.concatenate([cp.ravel(q).astype(cp.float64) for q in pieces])).get()
    else:
        flat = np.concatenate([np.ravel(cp.asnumpy(q) if isinstance(q, cp.ndarray) else q).astype(np.float64)
                               for q in pieces])
    off = 0
    for side, name, shape in meta:
        size = int(np.prod(shape))
        out[side][name] = flat[off:off + size].reshape(shape)
        off += size
    return out


def _extract_sides(snapshot, width: int):
    """gpuwm.ingest.lateral_bc.extract_lateral_side for all four sides at once -- the same strips (east / north
    outermost first).  float32 arrays on the GPU stay there (nestedges.Strips); others come as its float64 host
    arrays, brought from the GPU in one copy, not one blocking copy a field and side (~48 a nest step)."""
    import cupy as cp
    width = int(width)
    pieces, meta = [], []
    for name in sorted(snapshot):
        v = snapshot[name]
        if not hasattr(v, "ndim"):
            v = np.asarray(v, dtype=np.float64)
        if v.ndim == 2:
            v = v[None]
        if v.ndim != 3:
            raise ValueError(f"boundary snapshot field {name!r} must be 2-D or 3-D")
        if v.shape[-1] < width or v.shape[-2] < width:
            raise ValueError(f"boundary snapshot field {name!r} is narrower than {width}")
        for side in _SIDES:
            if side == "west":
                sel = v[..., :width]
            elif side == "east":
                sel = v[..., -width:][..., ::-1]
            elif side == "south":
                sel = v[..., :width, :]
            else:
                sel = v[..., -width:, :][..., ::-1, :]
            pieces.append(sel)
            meta.append((side, name, sel.shape))
    if pieces and all(isinstance(q, cp.ndarray) for q in pieces):
        dts = {q.dtype for q in pieces}
        if nestedges.usable(dts):
            return nestedges.Strips(cp.concatenate([cp.ravel(q) for q in pieces]), tuple(meta))
        flat = (cp.concatenate([cp.ravel(q) for q in pieces]).astype(cp.float64) if len(dts) == 1   # (one conversion)
                else cp.concatenate([cp.ravel(q).astype(cp.float64) for q in pieces])).get()
    else:
        flat = np.concatenate([np.ravel(cp.asnumpy(q) if isinstance(q, cp.ndarray) else q).astype(np.float64)
                               for q in pieces]) if pieces else np.zeros(0)
    return nestedges.split(flat, meta)


_BLEND = None


def _blend(a, target, weight) -> None:
    """a += weight * (target - a), in place, where weight > 0 (elsewhere ``a`` exactly as it was): one kernel
    (float32 arrays; others the separate operations, as before)."""
    global _BLEND
    import cupy as cp
    if a.dtype != cp.float32 or target.dtype != cp.float32:
        sel = weight > 0
        a[...] = cp.where(sel, a + weight.astype(a.dtype) * (target - a), a)
        return
    if _BLEND is None:
        # (each operation rounded on its own, no fused multiply-add: bit for bit what the separate array operations
        # it replaces gave)
        _BLEND = cp.ElementwiseKernel("float32 t, float32 w", "float32 a",
                                      "if (w > 0.0f) { a = __fadd_rn(a, __fmul_rn(w, __fsub_rn(t, a))); }",
                                      "atmos_nest_edge_blend")
    _BLEND(target, weight, a)


_INTERP_K = None


def _interp_one(a, j0, j1, wj, i0, i1, wi):
    """_interp's bilinear formula for a float32 array in one GPU kernel (it was ~11 array operations, and the nests
    are held up by how many they launch): the same operations in the same order, each rounded on its own (no fused
    multiply-add), so the same values bit for bit."""
    global _INTERP_K
    import cupy as cp
    if _INTERP_K is None:
        _INTERP_K = cp.ElementwiseKernel(
            "raw float32 a, raw int64 j0, raw int64 j1, raw float32 wj, raw int64 i0, raw int64 i1, raw float32 wi, "
            "int64 nj, int64 ni, int64 NY, int64 NX",
            "float32 y",
            """
            const long long x = i % ni, r = (i / ni) % nj, k = i / (ni * nj);
            const long long base = k * NY * NX;
            const long long ra = base + j0[r] * NX, rb = base + j1[r] * NX;
            const float w = wj[r];
            // rows = lo + (hi - lo) * wj, at the two columns this point needs
            const float lo0 = a[ra + i0[x]], hi0 = a[rb + i0[x]];
            const float lo1 = a[ra + i1[x]], hi1 = a[rb + i1[x]];
            const float l2 = __fadd_rn(lo0, __fmul_rn(__fsub_rn(hi0, lo0), w));
            const float h2 = __fadd_rn(lo1, __fmul_rn(__fsub_rn(hi1, lo1), w));
            y = __fadd_rn(l2, __fmul_rn(__fsub_rn(h2, l2), wi[x]));
            """,
            "atmos_nest_interp")
    src = a if a.flags.c_contiguous else cp.ascontiguousarray(a)
    lead = a.shape[:-2]
    nj, ni = len(j0), len(i0)
    out = cp.empty(lead + (nj, ni), dtype=cp.float32)
    _INTERP_K(src, j0, j1, wj, i0, i1, wi, nj, ni, a.shape[-2], a.shape[-1], out)
    return out


def _interp(a, jpos: np.ndarray, ipos: np.ndarray):
    """``a`` (..., ny, nx) at fractional indices jpos x ipos (bilinear; nearest for integer arrays)."""
    import cupy as cp
    j0, j1, wj = _axis(jpos, a.shape[-2])
    i0, i1, wi = _axis(ipos, a.shape[-1])
    if a.dtype == cp.float32 and FAST_INTERP and isinstance(a, cp.ndarray) and (
            not getattr(cp, "__cpu_backend__", False) or getattr(cp, "__metal_backend__", False)):
        return _interp_one(a, j0, j1, wj, i0, i1, wi)
    if not cp.issubdtype(a.dtype, cp.floating):
        jj = cp.where(wj >= 0.5, j1, j0)
        ii = cp.where(wi >= 0.5, i1, i0)
        return a[..., jj[:, None], ii[None, :]]
    lo, hi = a[..., j0, :], a[..., j1, :]
    rows = lo + (hi - lo) * wj[:, None]
    l2, h2 = rows[..., i0], rows[..., i1]
    return (l2 + (h2 - l2) * wi).astype(a.dtype)


def snapshot_patch(p: Patch) -> dict | None:
    """Host-RAM snapshot of a nest patch's carried arrays, grid spacing, vertical coordinate and base state,
    so a replacement tornado zoom can upscale, downscale or exact-copy from it after GPU memory is freed."""
    import cupy as cp
    st = getattr(p, "state", None)
    if st is None:
        return None
    nx, ny = p.rect.nx, p.rect.ny
    dx = float(p.env.grid.dx)
    ox, oy = p.env.offset
    coord = getattr(p.env, "coord", None)
    znu = np.asarray(coord.znu, dtype=np.float64) if coord is not None else np.asarray(p.env.z_h, dtype=np.float64)
    znw = np.asarray(coord.znw, dtype=np.float64) if coord is not None else np.asarray(p.env.z_w, dtype=np.float64)
    arrays = {}
    for kind, name, a in _carried_arrays(st):
        if _horizontal_kind(a.shape, nx, ny) is not None:
            arrays[(kind, name)] = cp.asnumpy(a)
    base = {}
    for name in BASE_OF:
        b = _base_part(st, name, 0, ny, 0, nx)
        if b is not None:
            base[name] = cp.asnumpy(b)
    return {
        "dx": dx,
        "ox": float(ox),
        "oy": float(oy),
        "rect": p.rect,
        "nx": nx,
        "ny": ny,
        "znu": znu,
        "znw": znw,
        "terrain": _terrain_base(st),
        "arrays": arrays,
        "base": base,
        PRESSURE: cp.asnumpy(_over_dry(st, 0, ny, 0, nx)),
        "id": p.id,
    }


def _slice_base_host(b_host, sj0: int, sj1: int, si0: int, si1: int):
    if b_host is None:
        return None
    if b_host.ndim == 2:
        return b_host[sj0:sj1, si0:si1] if (b_host.shape[-1] > 1 and b_host.shape[-2] > 1) else b_host
    if b_host.ndim == 3:
        return b_host[..., sj0:sj1, si0:si1] if (b_host.shape[-1] > 1 and b_host.shape[-2] > 1) else b_host
    return b_host


class Nest:
    """One nest: its patch (a FineEnv grid) and where it sits in its parent."""

    def __init__(self, patch: Patch, ratio: int, track_id: int | None):
        self.patch = patch
        self.ratio = ratio
        self.track_id = track_id
        self.sides = None              # the edge strips at the end of the last parent step
        self.lost_since = None         # model time its storm stopped being followed
        self.placed_at = 0.0
        self.pin = None                # Nests.pins key: a nest kept on a point given from outside (tornado.py)
        self.adopted = False           # pinned, and in a storm nest's place: one again when its zoom goes (Nests._hand_back)
        self.hand = False              # added by hand (Nests.add_on): not counted in max_nests, never swapped
        self.hold_until = -math.inf    # moved by hand (Nests.move): kept where it was put until then
        self.rank = 0.0                # its storm's Rotation.score at the last placement check

    @property
    def id(self) -> int:
        return self.patch.id

    @property
    def rect(self) -> Rect:
        return self.patch.rect

    def parent_rect(self) -> Rect:
        """The parent cells it covers."""
        r, q = self.ratio, self.patch.rect
        return Rect(q.i0 // r, q.j0 // r, q.nx // r, q.ny // r)

    def to_json(self) -> dict:
        d = self.patch.to_json()
        d.update(ratio=self.ratio, dx=self.patch.env.grid.dx, track=self.track_id,
                 level=getattr(self.patch, "nest_level", 1), pinned=self.pin is not None, hand=self.hand)
        return d


def _share(a: Rect, b: Rect) -> float:
    """How much of box ``a`` box ``b`` covers (0-1)."""
    w, h = min(a.i1, b.i1) - max(a.i0, b.i0), min(a.j1, b.j1) - max(a.j0, b.j0)
    return w * h / (a.nx * a.ny) if w > 0 and h > 0 else 0.0


def _pin_label(pin) -> str:
    """What a pinned nest is kept on, for the Log: the tornado zoom (tornado.py) or a cyclone (eyenest.py)."""
    k = str(pin)
    if k.startswith("cyclone"):
        return f"cyclone {k[len('cyclone'):]}"
    return "the vortex core" if k == "core" else "the tornado zoom"


def _overlap(todo, t0: float, dt: float, sub_step) -> None:
    """Nests of ``todo`` [(their level, nest, parent patch)] -- of one level, or of sibling levels (Siblings: each
    tornado zoom's own chain) -- stepped together (module notes, _OVERLAP): prepared one by one on the default stream,
    their sub-steps interleaved round by round each on its own stream, fed back one by one."""
    import cupy as cp
    try:
        from gpuwm.core import health_ledger
    except Exception:                        # noqa: BLE001
        health_ledger = None
    from .profiler import PROF
    jobs = []
    PROF.lap("nests/our work between sub-steps (edges relaxed, inner levels' setup)")
    for lvl, n, parent in todo:
        try:
            after = lvl._sides(n, parent)
            PROF.lap("nests/boundary strips from the parent: interpolation (a nest step)")
            before = n.sides if n.sides is not None else after
            n.patch.state.elapsed_seconds = t0
            lvl._attach(n, before, after, t0, t0 + dt)
            PROF.lap("nests/boundary tables: gpuwm builds and uploads them (a nest step)")
            nsub = lvl.ratio * lvl._extra_substeps(n, dt / lvl.ratio)
            jobs.append({"lvl": lvl, "n": n, "parent": parent, "nsub": nsub, "h": dt / nsub,
                         "w": lvl._parent_w(n, parent), "hy": lvl._parent_hydro(n, parent),
                         "stream": lvl._stream_for(n), "led": lvl._nest_ledger(n), "err": None})
        except Exception as exc:
            log.exception("nest step failed")
            lvl.drop(n, f"its step failed: {exc}")
    PROF.lap("nests/CFL check and parent's w and hydrometeors on the edges (overlapped zooms, a nest step)")
    if not jobs:
        return
    cp.cuda.get_current_stream().synchronize()            # their edges ready before their streams start
    eng = todo[0][0].engine
    cb = getattr(eng, "yield_cb", None)
    wanted = getattr(eng, "yield_wanted", None)           # (whether the page has requests waiting: sim.py)
    _OVERLAP[0] = True
    try:
        for k in range(max(j["nsub"] for j in jobs)):
            for j in jobs:
                if j["err"] is not None or k >= j["nsub"]:
                    continue
                lvl, n, h = j["lvl"], j["n"], j["h"]
                try:
                    with j["stream"]:
                        led = (health_ledger.deferring(j["led"]) if health_ledger is not None and j["led"] is not None
                               else contextlib.nullcontext())
                        with led:
                            sub_step(n.patch, t0 + k * h, h)
                            lvl._relax_w(n, j["w"])
                            lvl._relax_hydro(n, j["hy"])
                            PROF.lap("nests/our work between sub-steps (edges relaxed, inner levels' setup)")
                            if lvl.inner is not None and lvl.inner.before_step is not None:
                                try:
                                    lvl.inner.before_step(t0 + k * h)
                                except Exception:
                                    log.exception("inner level's before_step failed")
                            if lvl.inner and lvl.inner.items:
                                lvl.inner.step(t0 + k * h, h, sub_step, within=n.patch)
                except Exception as exc:     # this nest only: dropped below, the others carry on
                    j["err"] = exc
            # the page's requests: only with every stream finished -- and only when some are waiting (every stream
            # was waited for each round, requests or not, which threw part of the overlap away)
            if cb is not None and (wanted is None or wanted()):
                for j in jobs:
                    j["stream"].synchronize()
                cb()
                PROF.lap("nests/the page's requests during the zooms' sub-steps")
    finally:
        _OVERLAP[0] = False
        for j in jobs:
            try:
                j["stream"].synchronize()
            except Exception as exc:         # noqa: BLE001 - a fault in its stream: that nest goes
                j["err"] = j["err"] or exc
    for j in jobs:
        lvl, n = j["lvl"], j["n"]
        try:
            if j["err"] is not None:
                raise j["err"]
            if j["led"] is not None:
                j["led"].drain()
            n.patch.state.elapsed_seconds = t0 + dt
            if not _finite(n.patch.state):
                lvl.drop(n, "it went numerically unstable (nothing of it was fed back)")
                continue
            PROF.lap("nests/health checks (a nest step)")
            lvl._feedback(n, j["parent"])
            PROF.lap("nests/feedback into the parent (a nest step)")
            n.sides = lvl._sides(n, j["parent"])
            PROF.lap("nests/boundary strips from the parent: interpolation (a nest step)")
        except Exception as exc:
            log.exception("nest step failed")
            lvl.drop(n, f"its step failed: {exc}")


AIRMASS_FIELDS = ("thp", "qv", "u", "v")         # what forcing.apply_airmass and apply_wind_hold change


class Siblings:
    """Several nest levels side by side where one level hangs -- the run's root (Engine.nests) or inside a level (its
    ``inner``): each tornado zoom's own chain of levels, at its own detail.  It does what a level does, for each of
    them (their nests overlapped on the GPU together with Engine.overlap_nests: _overlap)."""

    def __init__(self, members):
        self.members = list(members)

    @property
    def items(self) -> list:
        return [n for m in self.members for n in m.items]

    @property
    def before_step(self):
        fs = [m.before_step for m in self.members if m.before_step is not None]
        if not fs:
            return None

        def run(t):
            for f in fs:
                f(t)
        return run

    def all_items(self) -> list:
        return [n for m in self.members for n in m.all_items()]

    def step(self, t0: float, dt: float, sub_step, within=None) -> None:
        eng = self.members[0].engine if self.members else None
        todo = [(m, n, p) for m in self.members for n, p in m._todo(within)]
        if len(todo) >= 2 and eng is not None and getattr(eng, "overlap_nests", False) and not _OVERLAP[0]:
            w0 = time.perf_counter()
            try:
                _overlap(todo, t0, dt, sub_step)
            finally:
                if within is None:
                    wall = time.perf_counter() - w0
                    eng._nest_wall_acc = getattr(eng, "_nest_wall_acc", 0.0) + wall
                    lab = "+".join(f"#{m.owner.id}" if getattr(m.owner, "id", None) else "refine" for m in self.members)
                    self.members[0]._timing(wall, len(todo), key=f"L{self.members[0].level} {lab} (overlapped)")
            return
        for m in list(self.members):
            m.step(t0, dt, sub_step, within=within)

    def drop(self, n, why: str) -> None:
        for m in self.members:
            if n in m.items:
                m.drop(n, why)
                return

    def clear(self, why: str) -> None:
        for m in list(self.members):
            m.clear(why)

    def manage(self) -> None:
        for m in list(self.members):
            m.manage()

    def manage_pins(self) -> None:
        for m in list(self.members):
            m.manage_pins()

    def check(self) -> None:
        for m in list(self.members):
            m.check()

    def find(self, nid: int):
        for m in self.members:
            got = m.find(nid)
            if got is not None:
                return got
        return None

    def holes(self) -> list:
        return [h for m in self.members for h in m.holes()]

    def to_json(self) -> list:
        return [d for m in self.members for d in m.to_json()]

    def move(self, nid: int, x: float, y: float) -> bool:
        return any(m.move(nid, x, y) for m in self.members)

    def add_on(self, x: float, y: float) -> bool:
        return False


def attach_level(eng, parent, lvl) -> None:
    """Level ``lvl`` hung inside ``parent`` (a level), or at the engine's root (None): beside what is there already
    (a Siblings), so each tornado zoom keeps its own chain."""
    holder = eng.nests if parent is None else parent.inner
    if holder is None:
        new = lvl
    elif isinstance(holder, Siblings):
        holder.members.append(lvl)
        new = holder
    else:
        new = Siblings([holder, lvl])
    if parent is None:
        eng.nests = new
    else:
        parent.inner = new


def detach_level(eng, parent, lvl) -> None:
    """Level ``lvl`` (and everything inside it) unhung from ``parent`` (or the root); a Siblings left with one member
    becomes that member again."""
    holder = eng.nests if parent is None else parent.inner
    if holder is lvl:
        new = None
    elif isinstance(holder, Siblings):
        holder.members = [m for m in holder.members if m is not lvl]
        new = holder if len(holder.members) > 1 else (holder.members[0] if holder.members else None)
    else:
        return
    if parent is None:
        eng.nests = new
    else:
        parent.inner = new


def _under(node, parent):
    """(level, nest, its parent's local cells) of the nests of ``node`` (the root, a level's ``inner``) in ``parent``."""
    for lvl in (node.members if isinstance(node, Siblings) else [node] if node is not None else []):
        for n, p in lvl._todo(parent):
            yield lvl, n, lvl._window(parent, n.parent_rect())


def held_under(node, parent) -> list:
    """The parent's air under its nests before the air masses are applied to it, for ``pass_on``."""
    out = []
    for lvl, n, win in _under(node, parent):
        out.append((lvl, n, win, {k: _face_cells(getattr(parent.state, k), k, win).copy() for k in AIRMASS_FIELDS}))
    return out


def pass_on(held, parent) -> None:
    """What the air masses' keep did to the parent (a kept front's cold air and winds), in the nests under it too, down
    every level.  Without it a nest had only its edges' air: the front, which the keep moves at its set speed, stalled
    at the nest's edge, and the nest's feedback took it out of the parent there."""
    for lvl, n, win, was in held:
        got = {k: _face_cells(getattr(parent.state, k), k, win) - a for k, a in was.items()}
        _add_down(lvl, n, parent, win, got)


def _face_cells(a, name: str, win: Rect):
    return a[:, win.j0:win.j1 + (name == "v"), win.i0:win.i1 + (name == "u")]


def _add_down(lvl, n, parent, win: Rect, got: dict) -> None:
    add = {}
    for k, a in got.items():
        jpos, ipos = lvl._positions(n.rect, win, parent, k == "u", k == "v")
        v = _interp(a, jpos, ipos)
        add[k] = v = v if lvl.vmaps is None else lvl.vmaps.up(v)
        f = getattr(n.patch.state, k)
        f += v.astype(f.dtype)
    for inner, m, w in _under(lvl.inner, n.patch):
        _add_down(inner, m, n.patch, w, {k: _face_cells(a, k, w) for k, a in add.items()})


def iter_levels(node):
    """Every level under ``node`` (the engine's root, a level or a Siblings), outer ones before those inside them."""
    if node is None:
        return
    if isinstance(node, Siblings):
        for m in list(node.members):
            yield from iter_levels(m)
        return
    yield node
    yield from iter_levels(node.inner)


def sync_overlaps(eng) -> None:
    """The air that nests of one spacing share (two tornado zooms' boxes side by side, a zoom's levels beside a storm's
    nests) made one after every step of the run, as the patches' is (overlap.py): each shared cell is, in every nest
    over it, the one of the nest it is deepest inside.  Each simulated it on its own before: their storms drifted
    apart, and the map and the radar, which go from one nest to the other halfway, had a seam there."""
    from .overlap import Overlaps
    groups = {}
    for lvl in iter_levels(eng.nests):
        for n in lvl.items:
            host = lvl._parent_of(n.parent_rect())
            if host is not None:                       # (one outside its parent was not stepped: moved or dropped next)
                key = (round(float(lvl.env.grid.dx), 3), len(lvl.env.z_h))
                groups.setdefault(key, []).append((n, host))
    store = eng.__dict__.setdefault("_nest_ovl", {})
    for key in [k for k in store if len(groups.get(k, ())) < 2]:
        del store[key]                                 # (it holds their patches)
    inside = [(n.parent_rect().expanded(PARENT_MARGIN), host) for g in groups.values() for n, host in g]
    for key, g in groups.items():
        if len(g) < 2:
            continue
        ps = [n.patch for n, _ in g]
        o = store.get(key) or store.setdefault(key, Overlaps())
        if any(q not in ps for a, b, *_ in o.pairs for q in (a, b)):
            o.key = None                               # (a nest built again on the same cells)
        had = bool(o.pairs)
        if o.refresh(ps, [(r, h) for r, h in inside if h in ps]):
            o.sync()
            if not had:
                eng.note("nest", "nests overlapping (" + ", ".join(f"{a.id}/{b.id}" for a, b, *_ in o.pairs) +
                                 f", {key[0]:.3g} m): their shared air is exchanged every step")


class Nests:
    """The engine's nests: placement, the per-step FORCE / sub-steps / FEEDBACK, radar holes."""

    def __init__(self, engine, ratio: int = 3, size_km: float = 40.0, max_nests: int = 2, parent: "Nests | None" = None,
                 vertical: tuple | None = None):
        _bind_methods()
        self.engine = engine
        self.parent = parent                  # None: nests in the run's patches; else inside that level's nests
        self.level = 1 if parent is None else parent.level + 1
        self.ratio = int(ratio)
        self.size_km = float(size_km)
        self.max_nests = int(max_nests)
        self.base = engine.env if parent is None else parent.env      # the grid this level nests in
        # vertical = (nz, dz_bot): its own levels (VFineEnv), every exchange with the parent through VMaps
        self.env = FineEnv(self.base, self.ratio) if not vertical else VFineEnv(self.base, self.ratio, *vertical)
        self.vmaps = VMaps(self.base.coord, self.env.coord) if vertical else None
        self.items: list[Nest] = []
        self.inner: Nests | None = None       # the next level in, if any
        # called with the model time before this level steps inside its parent's sub-steps (tornado.py's vortex
        # core: it looks for its vortex and re-centres there, many times per run step), or None
        self.before_step = None
        self.replace_pin = REPLACE_PIN        # x its side: how far off its pin a pinned nest may be before re-placed
        self._next_place = 0.0
        self._mem_wait = -math.inf            # model time: no new nest on this level before it (no GPU room)
        self.mem_note = None                  # why its last nest was refused (_room_for), for the page
        # points a nest of this level is kept centred on (key -> ground x, y m), besides (and not counted in)
        # the max_nests placed on storms: the tornado zoom's (tornado.py)
        self.pins: dict = {}
        self.pin_next: dict = {}              # a tornado zoom's pin -> its next level in, if any (_holder)
        self.shares: dict = {}                # a tornado zoom's pin -> the id of the other zoom's nest it goes in
        self._split = None                    # the nest a zoom's own is made beside, for _new_patch
        self.owner = None                     # the tornado zoom whose own chain this level is (tornado.py), or None

    def _parents(self) -> list:
        return self.engine.patches if self.parent is None else [n.patch for n in self.parent.items]

    def all_items(self) -> list:
        """This level's nests and every level's inside them."""
        return self.items + (self.inner.all_items() if self.inner else [])

    # ---------------------------------------------------------------- geometry
    def _parent_of(self, pr: Rect):
        """The patch that holds parent cells ``pr`` with PARENT_MARGIN to spare, or None; of overlapping patches
        that all do, the one it is deepest inside (overlap.py: the cells under it are that patch's)."""
        want = pr.expanded(PARENT_MARGIN)
        best = None
        for p in self._parents():
            q = p.rect
            if q.contains(want):
                d = min(want.i0 - q.i0, q.i1 - want.i1, want.j0 - q.j0, q.j1 - want.j1)
                if best is None or d > best[0] or (d == best[0] and p.id < best[1].id):
                    best = (d, p)
        return best[1] if best else None

    def _side_cells(self) -> int:
        """The nest's side in parent cells (a multiple of 4, so its own side is too)."""
        n = int(round(self.size_km * 1000.0 / self.base.grid.dx))
        return max(8, -(-n // 4) * 4)

    def _parent_rect_at(self, x: float, y: float) -> Rect:
        """The parent cells of a nest centred on ground point (x, y)."""
        dx = self.base.grid.dx
        ox, oy = self.engine.env.offset
        n = self._side_cells()
        return Rect(int(round((x - ox) / dx - n / 2)), int(round((y - oy) / dx - n / 2)), n, n)

    def _fit(self, pr: Rect) -> tuple[Rect, Patch] | None:
        """``pr`` moved (not resized) to fit inside the patch it most overlaps, with PARENT_MARGIN."""
        best = None
        for p in self._parents():
            q = p.rect
            if not q.intersects(pr):
                continue
            room = q.expanded(-PARENT_MARGIN)
            if room.nx < pr.nx or room.ny < pr.ny:
                continue
            i0 = min(max(pr.i0, room.i0), room.i1 - pr.nx)
            j0 = min(max(pr.j0, room.j0), room.j1 - pr.ny)
            cand = Rect(i0, j0, pr.nx, pr.ny)
            shift = abs(i0 - pr.i0) + abs(j0 - pr.j0)
            if best is None or shift < best[0]:
                best = (shift, cand, p)
        return None if best is None else (best[1], best[2])

    def holes(self) -> list:
        """What every level's nests cover, for the radar (radar.build_fields): ground (x0, y0, x1, y1), level,
        the nest's patch id, and its crossfade -- coarser grid only within ``d0`` m of the nest's edge (its
        boundary zone, driven by the parent), then over ``ramp`` m (3 parent cells) the nest taking over."""
        out = []
        for n in self.all_items():
            d = n.patch.to_json()
            dxn = n.patch.env.grid.dx
            # (from just past its specified zone, over 3 parent cells but at most a fifth of its side and at least
            # one: it waited out its whole boundary zone and then 3 parent cells -- 9 km of a 16 km, 500 m zoom
            # level under 2 km, so it never took over anywhere)
            side = min(d["x1"] - d["x0"], d["y1"] - d["y0"])
            ramp = max(min(3.0 * dxn * n.ratio, 0.2 * side), dxn * n.ratio)
            out.append((d["x0"], d["y0"], d["x1"], d["y1"], getattr(n.patch, "nest_level", 1), n.patch.id,
                        2.0 * dxn, ramp))
        return out

    # ---------------------------------------------------------------- building
    def _positions(self, nest_rect: Rect, win: Rect, parent: Patch, xs: bool, ys: bool):
        """Fractional indices, in the parent window ``win`` (the parent's local cells), of a nest array's points."""
        r = self.ratio
        oi, oj = parent.rect.i0 + win.i0, parent.rect.j0 + win.j0      # the window's first world parent cell
        i = np.arange(nest_rect.nx + (1 if xs else 0), dtype=np.float64)
        j = np.arange(nest_rect.ny + (1 if ys else 0), dtype=np.float64)
        ipos = (nest_rect.i0 + i) / r - oi if xs else (nest_rect.i0 + i + 0.5) / r - 0.5 - oi
        jpos = (nest_rect.j0 + j) / r - oj if ys else (nest_rect.j0 + j + 0.5) / r - 0.5 - oj
        return jpos, ipos

    def _window(self, parent: Patch, pr: Rect, halo: int = 2) -> Rect:
        """``pr`` plus a halo, in the parent's local cells."""
        q = parent.rect
        return Rect(pr.i0 - q.i0 - halo, pr.j0 - q.j0 - halo, pr.nx + 2 * halo, pr.ny + 2 * halo)

    def _low(self):
        got = getattr(self, "_low_cache", None)
        if got is None:
            got = self._low_cache = _low_sum(len(self.env.coord.znu))
        return got

    def _fill_from_parent(self, nest_patch: Patch, parent: Patch, pr: Rect) -> int:
        """Every array the nest carries, interpolated from the parent's (same name, same stagger)."""
        import cupy as cp
        win = self._window(parent, pr)
        pst, nst = parent.state, nest_patch.state
        pnx, pny = parent.rect.nx, parent.rect.ny
        cnx, cny = nest_patch.rect.nx, nest_patch.rect.ny
        src = {(k, n): a for k, n, a in _carried_arrays(pst)}
        terrain = _terrain_base(pst) and _terrain_base(nst)
        vm = self.vmaps
        done = 0
        for kind, name, dst in list(_carried_arrays(nst)):
            a = src.get((kind, name))
            if a is None:
                continue
            hk, pk = _horizontal_kind(dst.shape, cnx, cny), _horizontal_kind(a.shape, pnx, pny)
            if hk is None or hk != pk:
                continue
            levels = vm is not None and a.ndim == 3 and vm.maps(a.shape[0], dst.shape[0], up=True)
            if a.shape[:-2] != dst.shape[:-2] and not levels:
                continue
            xs, ys = hk
            sub = a[..., win.j0:win.j1 + (1 if ys else 0), win.i0:win.i1 + (1 if xs else 0)]
            jpos, ipos = self._positions(nest_patch.rect, win, parent, xs, ys)
            # the full value, less the nest's own base: over terrain (each grid's base per column) and between
            # levels (each grid's base on its own levels; the dry mass's is the same for both, over flat ground)
            full = kind == "attr" and name in BASE_OF and (terrain or (levels and name != "mup"))
            if full:
                sub = sub + _base_part(pst, name, win.j0, win.j1, win.i0, win.i1)
            v = _interp(sub, jpos, ipos)
            if levels:
                v = vm.up(v)
            if full:
                v = v - _base_part(nst, name, 0, cny, 0, cnx)
            dst[...] = v.astype(dst.dtype)
            done += 1
        cp.cuda.Stream.null.synchronize()
        return done

    def _seed_from_snapshots(self, nest_patch: Patch, seeds: list[dict], over=None) -> int:
        """Overlay carried fields from prior high-res zoom snapshots onto ``nest_patch`` where they overlap:
        exact-copy at matching spacing, bilinear downscale when old is coarser than new (yet finer than parent),
        and box-averaged upscale when old is finer than new (with eta vertical remapping when levels differ)."""
        import cupy as cp
        from cupyx.scipy import ndimage as cnd
        nst = nest_patch.state
        dst_rect = nest_patch.rect
        cnx, cny = dst_rect.nx, dst_rect.ny
        dx_dst = float(nest_patch.env.grid.dx)
        dx_par = float(self.base.grid.dx)
        ox_dst, oy_dst = self.engine.env.offset
        dst_coord = getattr(nest_patch.env, "coord", None)
        dst_znu = np.asarray(dst_coord.znu, dtype=np.float64) if dst_coord is not None else np.asarray(nest_patch.env.z_h, dtype=np.float64)
        dst_znw = np.asarray(dst_coord.znw, dtype=np.float64) if dst_coord is not None else np.asarray(nest_patch.env.z_w, dtype=np.float64)
        dst_terrain = _terrain_base(nst)
        dst_x0, dst_y0 = dst_rect.i0 * dx_dst + ox_dst, dst_rect.j0 * dx_dst + oy_dst
        dst_x1, dst_y1 = dst_x0 + cnx * dx_dst, dst_y0 + cny * dx_dst
        dst_items = list(_carried_arrays(nst)) + ([("attr", PRESSURE, over)] if over is not None else [])
        applied = 0
        # Coarsest to finest so finer old nests overwrite coarser old nests wherever they overlap
        for snap in sorted(seeds, key=lambda s: -s["dx"]):
            dx_src = float(snap["dx"])
            # Skip snapshots not finer than this nest's parent (parent already holds equal or finer data)
            if dx_src >= dx_par - 1e-4:
                continue
            src_rect = snap["rect"]
            snx, sny = snap["nx"], snap["ny"]
            sx0, sy0 = src_rect.i0 * dx_src + snap["ox"], src_rect.j0 * dx_src + snap["oy"]
            sx1, sy1 = sx0 + snx * dx_src, sy0 + sny * dx_src
            if sx1 <= dst_x0 or sx0 >= dst_x1 or sy1 <= dst_y0 or sy0 >= dst_y1:
                continue
            src_znu, src_znw = snap["znu"], snap["znw"]
            same_vert = (len(src_znu) == len(dst_znu) and np.allclose(src_znu, dst_znu, atol=1e-4))
            W_h = W_w = None
            if not same_vert:
                # Upscaling vertically (more levels -> fewer): mass-weighted layer average; downscaling: linear interp
                W_h = cp.asarray(_layer_matrix(src_znw, dst_znw) if len(src_znu) > len(dst_znu)
                                 else _interp_matrix(src_znu, dst_znu), dtype=cp.float32)
                W_w = cp.asarray(_interp_matrix(src_znw, dst_znw), dtype=cp.float32)
            ratio_s = dx_dst / dx_src
            d_ox = (ox_dst - snap["ox"]) / dx_src
            d_oy = (oy_dst - snap["oy"]) / dx_src
            exact_grid = (abs(dx_dst - dx_src) < 1e-4 and same_vert
                          and abs(d_ox - round(d_ox)) < 1e-4 and abs(d_oy - round(d_oy)) < 1e-4)
            terrain = bool(snap.get("terrain")) and dst_terrain
            k_box = min(15, max(1, int(round(ratio_s)))) if ratio_s > 1.05 else 1
            h_pad = max(2, k_box)
            src_arrays = snap["arrays"]
            if over is not None and snap.get(PRESSURE) is not None:
                src_arrays = {**src_arrays, ("attr", PRESSURE): snap[PRESSURE]}
            src_base = snap.get("base") or {}
            geom_cache = {}
            did_snap = 0
            for kind, name, dst in dst_items:
                a_host = src_arrays.get((kind, name))
                if a_host is None:
                    continue
                hk = _horizontal_kind(dst.shape, cnx, cny)
                pk = _horizontal_kind(a_host.shape, snx, sny)
                if hk is None or hk != pk:
                    continue
                vmap = None
                if a_host.shape[:-2] != dst.shape[:-2]:
                    if not same_vert and a_host.ndim == 3 and dst.ndim == 3:
                        if a_host.shape[0] == len(src_znu) and dst.shape[0] == len(dst_znu):
                            vmap = W_h
                        elif a_host.shape[0] == len(src_znw) and dst.shape[0] == len(dst_znw):
                            vmap = W_w
                        else:
                            continue
                    else:
                        continue
                g = geom_cache.get(hk)
                if g is None:
                    xs, ys = hk
                    dnx, dny = cnx + (1 if xs else 0), cny + (1 if ys else 0)
                    snx_a, sny_a = snx + (1 if xs else 0), sny + (1 if ys else 0)
                    i_idx = np.arange(dnx, dtype=np.float64)
                    j_idx = np.arange(dny, dtype=np.float64)
                    ipos = ((dst_rect.i0 + i_idx) * ratio_s + d_ox - src_rect.i0 if xs
                            else (dst_rect.i0 + i_idx + 0.5) * ratio_s + d_ox - 0.5 - src_rect.i0)
                    jpos = ((dst_rect.j0 + j_idx) * ratio_s + d_oy - src_rect.j0 if ys
                            else (dst_rect.j0 + j_idx + 0.5) * ratio_s + d_oy - 0.5 - src_rect.j0)
                    margin = 0 if exact_grid else (2 if min(snx, sny) > 12 else 0)
                    di = np.where((ipos >= margin) & (ipos <= snx_a - 1 - margin))[0]
                    dj = np.where((jpos >= margin) & (jpos <= sny_a - 1 - margin))[0]
                    if not len(di) or not len(dj):
                        geom_cache[hk] = False
                        continue
                    di0, di1 = int(di[0]), int(di[-1]) + 1
                    dj0, dj1 = int(dj[0]), int(dj[-1]) + 1
                    ip_sel, jp_sel = ipos[di0:di1], jpos[dj0:dj1]
                    si0 = max(0, int(math.floor(ip_sel.min())) - h_pad)
                    si1 = min(snx_a, int(math.ceil(ip_sel.max())) + h_pad + 1)
                    sj0 = max(0, int(math.floor(jp_sel.min())) - h_pad)
                    sj1 = min(sny_a, int(math.ceil(jp_sel.max())) + h_pad + 1)
                    w2d = None
                    if not exact_grid:
                        wi = np.ones(di1 - di0, dtype=np.float32)
                        wj = np.ones(dj1 - dj0, dtype=np.float32)
                        f_i = min(3, len(wi))
                        f_j = min(3, len(wj))
                        if di0 > 0 and f_i > 0:
                            wi[:f_i] *= np.linspace(1.0 / (f_i + 1), 1.0, f_i, dtype=np.float32)
                        if di1 < dnx and f_i > 0:
                            wi[-f_i:] *= np.linspace(1.0, 1.0 / (f_i + 1), f_i, dtype=np.float32)
                        if dj0 > 0 and f_j > 0:
                            wj[:f_j] *= np.linspace(1.0 / (f_j + 1), 1.0, f_j, dtype=np.float32)
                        if dj1 < dny and f_j > 0:
                            wj[-f_j:] *= np.linspace(1.0, 1.0 / (f_j + 1), f_j, dtype=np.float32)
                        if (wi < 0.999).any() or (wj < 0.999).any():
                            w2d = cp.asarray(wj[:, None] * wi[None, :], dtype=cp.float32)
                    g = geom_cache[hk] = (di0, di1, dj0, dj1, si0, si1, sj0, sj1, ip_sel - si0, jp_sel - sj0, w2d)
                if g is False:
                    continue
                di0, di1, dj0, dj1, si0, si1, sj0, sj1, ip_loc, jp_loc, w2d = g
                sub = cp.asarray(a_host[..., sj0:sj1, si0:si1])
                full = kind == "attr" and name in BASE_OF and (terrain or (vmap is not None and name != "mup"))
                if full:
                    bs = _slice_base_host(src_base.get(name), sj0, sj1, si0, si1)
                    if bs is not None:
                        sub = sub + cp.asarray(bs, dtype=sub.dtype)
                if k_box > 1 and cp.issubdtype(sub.dtype, cp.floating):
                    fsize = (1,) * (sub.ndim - 2) + (k_box, k_box)
                    sub = cnd.uniform_filter(sub.astype(cp.float32, copy=False), size=fsize, mode="nearest")
                v = _interp(sub, jp_loc, ip_loc)
                if vmap is not None:
                    v = VMaps._apply(vmap, v)
                if full:
                    bd = _base_part(nst, name, dj0, dj1, di0, di1)
                    if bd is not None:
                        v = v - bd
                if w2d is not None and cp.issubdtype(dst.dtype, cp.floating):
                    cur = dst[..., dj0:dj1, di0:di1]
                    dst[..., dj0:dj1, di0:di1] = (cur * (1.0 - w2d) + v * w2d).astype(dst.dtype)
                else:
                    dst[..., dj0:dj1, di0:di1] = v.astype(dst.dtype)
                did_snap += 1
            if did_snap:
                applied += 1
        if applied:
            cp.cuda.Stream.null.synchronize()
        return applied

    def _over_from_parent(self, nest_patch: Patch, parent: Patch, pr: Rect):
        """The parent's pressure over the dry air's weight (_over_dry), on the nest's points and levels."""
        win = self._window(parent, pr)
        jp, ip = self._positions(nest_patch.rect, win, parent, False, False)
        a = _interp(_over_dry(parent.state, win.j0, win.j1, win.i0, win.i1), jp, ip)
        return a if self.vmaps is None else self.vmaps.up(a)

    def _fit_pressure(self, st, over) -> None:
        """The state's geopotential made to give the pressure ``over`` with its theta, vapour and dry mass."""
        ny, nx = st.mup.shape
        st.php[...] = _fit_phi(st, over, st.thp + _base_part(st, "thp", 0, ny, 0, nx), st.qv, st.total_mu(),
                               st.php[0].copy(), _base_depth(st, 0, ny, 0, nx), self._low()).astype(st.php.dtype)

    def _new_patch(self, nest_rect: Rect, parent: Patch, pr: Rect, old: Nest | None, held=None) -> Patch:
        from gpuwm.core.diagnostics import update_diagnostics
        from .patch import _copy_carried
        eng = self.engine
        p = Patch(self.env, nest_rect, parent.cfg.dt / self.ratio)
        p.nest_level = self.level
        p.around = lambda: self._parent_of(pr)           # the grid it lies in now (volume._around)
        self._fill_from_parent(p, parent, pr)
        seeds = getattr(eng, "_nest_seeds", None)
        # (what is resolved already comes with its own geopotential, below: only air from other levels is fitted)
        over = self._over_from_parent(p, parent, pr) if self.vmaps is not None or (
            seeds and any(len(q["znu"]) != len(self.env.coord.znu) for q in seeds)) else None
        if seeds:
            self._seed_from_snapshots(p, seeds, over)
        if over is not None:
            self._fit_pressure(p.state, over)
        if held is not None:
            held.put(p.state, nest_rect)
        elif old is not None:                             # what the nest already resolved stays
            _copy_carried(list(_carried_arrays(old.patch.state)), old.patch.rect, p.state, nest_rect)
        elif self._split is not None and not seeds:       # (a zoom's own again, after sharing that one)
            _copy_carried(list(_carried_arrays(self._split.patch.state)), self._split.patch.rect, p.state, nest_rect)
        update_diagnostics(p.state)
        p.state.elapsed_seconds = eng.t
        p.created_at = eng.t
        from .engine import _debug_nan
        _debug_nan(p, "placement (filled from its parent)")
        return p

    def place(self, pr: Rect, track_id, old: Nest | None = None, why: str = "", pin=None) -> Nest | None:
        from .patch import HostCopy
        fit = self._fit(pr)
        if fit is None:
            return None
        pr, parent = fit
        r = self.ratio
        nest_rect = Rect(pr.i0 * r, pr.j0 * r, pr.nx * r, pr.ny * r)
        if old is not None and old.patch.rect == nest_rect:
            return old
        if not self._room_for(nest_rect, old):
            return None
        use_host = False
        if old is not None:
            per = len(self.env.z_h) * self.engine.nest_cell_bytes()
            need = nest_rect.cells * per
            use_host = need > 0.75 * self.engine.gpu_room(moving=0.0)
        p = None
        if use_host and old is not None:
            held = HostCopy(old.patch)
            old.patch.free()
            release_freed()
            try:
                p = self._new_patch(nest_rect, parent, pr, None, held=held)
            except Exception as exc:
                log.exception("nest not placed (host move)")
                old.patch.put_back(held)
                self.engine.note("nest", f"could not place a nest ({exc})")
                return None
        else:
            try:
                p = self._new_patch(nest_rect, parent, pr, old)
            except Exception as exc:
                from .engine import _out_of_memory
                if old is not None and _out_of_memory(exc):
                    # Retry moving via HostCopy so we never need 2x GPU VRAM simultaneously
                    held = HostCopy(old.patch)
                    old.patch.free()
                    release_freed()
                    try:
                        p = self._new_patch(nest_rect, parent, pr, None, held=held)
                    except Exception as exc2:
                        log.exception("nest not placed (host retry)")
                        old.patch.put_back(held)
                        self.engine.note("nest", f"could not place a nest ({exc2})")
                        return None
                else:
                    log.exception("nest not placed")
                    self.engine.note("nest", f"could not place a nest ({exc})")
                    return None
        if old is not None:
            p.id = old.patch.id
            old.patch.free()
            n = old
            n.patch, n.sides = p, None
        else:
            n = Nest(p, r, track_id)
            n.pin = pin
            self.items.append(n)
            on = (f"storm {track_id}" if self.parent is None else f"the mesocyclone in nest {track_id}") if pin is None \
                else _pin_label(pin)
            self.engine.note("nest", f"nest {p.id}: {self.env.grid.label} grid, {pr.nx * self.base.grid.dx / 1000:.0f} km "
                                     f"a side, on {on}{why}")
        n.placed_at = self.engine.t
        return n

    def _room_for(self, nest_rect: Rect, old: Nest | None = None) -> bool:
        """Is there GPU memory for a nest on ``nest_rect``? Moving an existing nest of the same or smaller
        size takes zero net extra VRAM (HostCopy fallback frees old first), so it is never blocked."""
        eng = self.engine
        if old is not None and nest_rect.cells <= old.patch.rect.cells:
            self.mem_note = None
            return True
        if eng.t < self._mem_wait:
            return False
        per = len(self.env.z_h) * eng.nest_cell_bytes()
        need = nest_rect.cells * per
        room = eng.gpu_room(moving=old.patch.rect.cells * per if old is not None else 0.0)
        if need <= room:
            self.mem_note = None
            return True
        self._mem_wait = eng.t + MEM_WAIT
        self.mem_note = (f"waiting for GPU memory: its {self.env.grid.dx:.3g} m level needs {need / 2**30:.1f} GB, "
                         f"{room / 2**30:.1f} GB free -- drag a smaller box")
        eng.note("memory", f"no {self.env.grid.label} nest for now: it would take {need / 2**30:.1f} GB of GPU memory "
                           f"and {room / 2**30:.1f} GB is left; trying again in {MEM_WAIT / 60:.0f} min (a smaller "
                           "nest, tornado-zoom box or patch makes room)")
        return False

    def drop(self, n: Nest, why: str) -> None:
        self.items.remove(n)
        # the nests inside it go with it (not one that also lies in another nest of this level: a tornado zoom's own)
        inner = self.inner.members if isinstance(self.inner, Siblings) else [self.inner] if self.inner else []
        for lvl in inner:
            for m in [m for m in lvl.items if n.patch.rect.intersects(m.parent_rect())]:
                if (m.pin is None and m.track_id == n.id) or lvl._parent_of(m.parent_rect()) is None:
                    lvl.drop(m, why)
        n.patch.free()
        release_freed()
        self.engine.note("nest", f"nest {n.id} removed ({why})")

    def clear(self, why: str) -> None:
        if self.inner:
            self.inner.clear(why)
        for n in list(self.items):
            self.drop(n, why)

    # ---------------------------------------------------------------- placement
    def manage(self) -> None:
        """Every PLACE_EVERY: nests on the strongest followed storms, each kept on its storm (an inner level:
        on its outer nests' low-level mesocyclones, _manage_inner).  Then the next level in."""
        if self.parent is None:
            self._manage_outer()
        else:
            self._manage_inner()
        self._pins_here()
        if self.inner:
            self.inner.manage()

    def _auto(self) -> list:
        """The nests placed on storms (not on pins, not added by hand): the ones max_nests counts."""
        return [n for n in self.items if n.pin is None and not n.hand]

    def _auto_count(self) -> int:
        """What counts against max_nests: the automatic nests, and those a tornado zoom has taken the place of."""
        return len(self._auto()) + sum(1 for n in self.items if n.pin is not None and n.adopted and not n.hand)

    # ---------------------------------------------------------------- storm nests and a tornado zoom's
    def _covered(self, pr: Rect) -> "Nest | None":
        """The tornado zoom's nest of this level over at least COVERED of parent cells ``pr``, or None."""
        return next((p for p in self.items if str(p.pin).startswith("tornado")
                     and _share(pr, p.parent_rect()) >= COVERED), None)

    def _storm_nest_under(self, pr: Rect) -> "Nest | None":
        """The storm nest (automatic or added by hand) most covered by a zoom's box ``pr``, if at least COVERED is."""
        n = max(self._followers(), key=lambda m: _share(m.parent_rect(), pr), default=None)
        return n if n is not None and _share(n.parent_rect(), pr) >= COVERED else None

    def _holder(self, key) -> "Nest | None":
        """The nest of another tornado zoom (one put on before) that zoom ``key``'s next level fits in: near each
        other they share it instead of simulating the same storm twice.  Shared already: as long as it fits; not yet:
        with a tenth of that level's side to spare, so it does not come and go."""
        nxt = self.pin_next.get(key)
        if nxt is None:
            return None
        pr = nxt._parent_rect_at(*self.pins[key])
        earlier = []
        for k in self.pins:
            if k == key:
                break
            earlier.append(k)
        for p in self.items:
            if p.pin not in earlier or not str(p.pin).startswith("tornado"):
                continue
            slack = 0 if self.shares.get(key) == p.id else -(-pr.nx // 10)
            if not p.patch.rect.contains(pr.expanded(PARENT_MARGIN + slack)):
                continue
            m = next((m for m in nxt.items if m.pin == key), None)       # (its next nest as it is now, too)
            if m is None or p.patch.rect.contains(m.parent_rect().expanded(PARENT_MARGIN)):
                return p
        return None

    def _share_nest(self, key, n: "Nest | None", p: "Nest") -> None:
        """Zoom ``key`` in the other zoom's nest ``p`` from now on; its own on this level (``n``), if any, goes."""
        if self.shares.get(key) != p.id:
            self.shares[key] = p.id
            self.engine.note("nest", f"nest {p.id}: shared by two tornado zooms (both fit in it)")
        if n is not None:
            p.adopted, p.hand = p.adopted or n.adopted, p.hand or n.hand
            self._inner_to(n, p)
            self.drop(n, f"nest {p.id} holds its zoom's too")

    def _inner_to(self, n: Nest, p: Nest) -> None:
        """The storm nest inside ``n``, about to go, is ``p``'s now (unless that has one)."""
        for lvl in iter_levels(self.inner):
            if lvl.parent is self and not any(m.track_id == p.id for m in lvl._followers()):
                for m in [m for m in lvl._followers() if m.track_id == n.id][:1]:
                    m.track_id = p.id

    def _hand_back(self, n: Nest) -> None:
        """A nest its tornado zoom no longer holds, taken from a storm: that storm's nest again, with all it resolved."""
        n.pin, n.adopted, n.lost_since, n.hold_until = None, False, None, -math.inf
        if self.parent is not None:
            outer = self._parent_of(n.parent_rect())
            n.track_id = outer.id if outer is not None else n.track_id
        else:
            d = n.patch.to_json()
            tr = self.engine.tracks.nearest(0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"]), self.engine.t,
                                            within=0.3 * (d["x1"] - d["x0"]))
            n.track_id = tr.id if tr is not None else n.track_id
        if n.track_id is not None and any(m.track_id == n.track_id for m in self._followers() if m is not n):
            self.drop(n, "its storm has another nest")
        else:
            self.engine.note("nest", f"nest {n.id}: a storm nest again (the tornado zoom left it)")

    def _give_way(self) -> None:
        """Automatic storm nests that have come to lie mostly under a tornado zoom's nest of this level are dropped: the
        zoom's does their work, and both cost the same.  (Not one added or just moved by hand.)"""
        for n in self._auto():
            p = self._covered(n.parent_rect()) if self.engine.t >= n.hold_until else None
            if p is None:
                continue
            p.adopted = True
            self._inner_to(n, p)
            self.drop(n, f"nest {p.id}, the tornado zoom's, covers it")

    def _followers(self) -> list:
        """Every nest kept on a storm (automatic or added by hand)."""
        return [n for n in self.items if n.pin is None]

    # ---------------------------------------------------------------- by hand
    def find(self, nid: int):
        """(level, nest) of nest ``nid`` on this level or any inside it, or None."""
        for n in self.items:
            if n.id == nid:
                return self, n
        return self.inner.find(nid) if self.inner else None

    def _rotation(self) -> "Rotation":
        """The near-ground rotation of this level's parents (what nests are centred on)."""
        return Rotation(self._parents(), low=True)

    def _aim(self, tr, low: "Rotation | None" = None) -> tuple[float, float]:
        """Where a nest on track ``tr`` is centred: the strongest near-ground rotation within FOCUS_R of its updraft
        (at least FOCUS_ZETA: its low-level mesocyclone, its tornado), else its updraft -- FOCUS_LEAD s of its
        motion ahead.  ``low``: a near-ground Rotation already made."""
        _, x, y, _ = tr.last
        vx, vy = tr.velocity(getattr(self.engine.env, "storm_motion", None) or (0.0, 0.0))
        pk = (low or self._rotation()).peak_near(x, y, FOCUS_R)
        if pk is not None and pk[2] >= FOCUS_ZETA:
            x, y = pk[0], pk[1]
        return x + vx * FOCUS_LEAD, y + vy * FOCUS_LEAD

    def move(self, nid: int, x: float, y: float) -> bool:
        """Nest ``nid`` moved by hand to ground point (x, y).  An outer nest dropped on a storm takes it (it
        follows that one from now on, from where it is heading); elsewhere, or an inner nest, it is kept where
        it was put for HAND_HOLD first."""
        got = self.find(nid)
        if got is None:
            return False
        lv, n = got
        eng = self.engine
        tr = None
        if lv.parent is None and n.pin is None:
            tr = eng.tracks.nearest(x, y, eng.t, within=15000.0)
            if tr is not None:
                n.track_id, n.lost_since = tr.id, None
            # it goes just where it was put (it follows its storm's near-ground rotation from the next check)
        moved = lv.place(lv._parent_rect_at(x, y), n.track_id, old=n)
        if moved is None:
            return eng.refuse(f"Nest {nid} cannot go there: it has to sit inside a patch (or its outer nest).")
        n.hold_until = -math.inf if tr is not None else eng.t + HAND_HOLD
        eng.note("nest", f"nest {nid} moved by hand to ({x / 1000:.0f}, {y / 1000:.0f}) km"
                         + (f", now on storm {n.track_id}" if lv.parent is None and n.track_id is not None else ""))
        return True

    def add_on(self, x: float, y: float) -> bool:
        """A nest added by hand on the storm nearest ground point (x, y) (or on the point, without one near)."""
        eng = self.engine
        if sum(1 for n in self.items if n.hand) >= HAND_MAX:
            return eng.refuse(f"No nest added: there are {HAND_MAX} added by hand already. Move one of them instead.")
        tr = eng.tracks.nearest(x, y, eng.t, within=15000.0)
        if tr is not None and any(n.track_id == tr.id for n in self._followers()):
            return eng.refuse(f"No nest added: storm {tr.id}, the nearest one to your click, has a nest already.")
        pr = self._parent_rect_at(x, y)
        self._mem_wait = -math.inf                       # (asked for by hand: look at the memory now)
        n = self.place(pr, tr.id if tr is not None else None, why=" (added by hand)")
        if n is None:
            km = pr.nx * self.base.grid.dx / 1000.0
            return eng.refuse(f"No nest added: its {km:.0f} km box has to fit inside a patch there, with some room round it."
                              if self._fit(pr) is None else
                              "No nest added: there is not enough GPU memory left for it." if self.mem_note else
                              "No nest added: it could not be built. The Console tab says why.")
        n.hand = True
        if tr is None:
            n.hold_until = eng.t + HAND_HOLD
        return True

    def manage_pins(self) -> None:
        """Pinned nests onto their pins now, this level and every level inside it (tornado.py, between manages)."""
        self._pins_here()
        if self.inner:
            self.inner.manage_pins()

    def _pins_here(self) -> None:
        """A nest centred on every pin of this level (re-placed when its parent moved off it or the pin is
        REPLACE_PIN of its side off, keeping resolved fields via old=n); a pinned nest whose pin is gone is dropped."""
        for n in [n for n in self.items if n.pin is not None and n.pin not in self.pins]:
            heir = next((k for k in self.pins if self.shares.get(k) == n.id), None)
            if heir is not None:                   # its zoom went, another one is in it too: that one's now
                n.pin = heir
                self.shares.pop(heir)
            elif n.adopted:
                self._hand_back(n)
            else:
                self.drop(n, f"{_pin_label(n.pin)}: no longer there")
        side = self._side_cells() * self.base.grid.dx
        self.shares = {k: v for k, v in self.shares.items() if k in self.pins}
        for key, (x, y) in list(self.pins.items()):
            n = next((m for m in self.items if m.pin == key), None)
            p = self._holder(key)
            if p is not None:
                self._share_nest(key, n, p)
                continue
            was = self.shares.pop(key, None)
            want = self._parent_rect_at(x, y)
            # a zoom put (or gone) where a storm nest already is takes that one over, with all it resolved, instead of
            # running a second one on the same storm
            if str(key).startswith("tornado") and (n is None or _share(want, n.parent_rect()) < COVERED):
                got = self._storm_nest_under(want)
                if got is not None:
                    got.pin, got.adopted = key, True
                    if n is not None and n.adopted:
                        self._hand_back(n)
                    elif n is not None:
                        self.drop(n, "the tornado zoom went to another storm's nest")
                    n = got
                    self.engine.note("nest", f"nest {n.id}: the tornado zoom's now, in place of a second one there")
            if n is None:
                self._split = next((m for m in self.items if m.id == was), None)
                try:
                    self.place(want, None, pin=key)
                finally:
                    self._split = None
                continue
            d = n.patch.to_json()
            outside = self._parent_of(n.parent_rect()) is None
            drifted = math.hypot(x - 0.5 * (d["x0"] + d["x1"]), y - 0.5 * (d["y0"] + d["y1"])) > self.replace_pin * side
            if outside or drifted:
                got = self.place(self._parent_rect_at(x, y), None, old=n)
                if got is None and outside:
                    # Fallback: try fitting at the nest's current centre before giving up
                    self.place(self._parent_rect_at(0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])), None, old=n)
        self._give_way()

    def _manage_inner(self) -> None:
        """One nest in each outer nest that has run INNER_MIN_AGE, on its UH03 maximum when that is a mesocyclone
        (INNER_UH03), kept on it; dropped with its outer nest or when the mesocyclone is gone LOST_AFTER."""
        eng = self.engine
        for n in list(self.items):              # its outer nest moved: moved with it (kept inside), or dropped
            if n.pin is not None:               # pinned nests (tornado zooms) are managed solely by _pins_here
                continue
            if self._parent_of(n.parent_rect()) is None:
                d = n.patch.to_json()
                got = self.place(self._parent_rect_at(0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])),
                                 n.track_id, old=n)
                if got is None:
                    self.drop(n, "its outer nest moved or ended")
        if eng.t < self._next_place:
            return
        self._next_place = eng.t + PLACE_EVERY / 2.0
        side = self._side_cells() * self.base.grid.dx
        mine = {n.track_id: n for n in self._auto()}
        for outer in self.parent.items:
            if eng.t - outer.placed_at < INNER_MIN_AGE and outer.id not in mine:
                continue
            got = uh03_peak(outer.patch)
            n = mine.get(outer.id)
            if got is None or got[2] < INNER_UH03:
                if n is not None:
                    if n.lost_since is None:
                        n.lost_since = eng.t
                    if eng.t - n.lost_since >= LOST_AFTER:
                        self.drop(n, "its mesocyclone weakened")
                continue
            # a mesocyclone (its UH03) means an inner nest; it goes on the strongest near-ground rotation within
            # 8 km of it (the UH peak is in the rotating updraft, on the inflow side of the tornado)
            x, y, _ = got
            lp = Rotation([outer.patch], low=True).peak_near(x, y, 8000.0)
            if lp is not None and lp[2] >= FOCUS_ZETA:
                x, y = lp[0], lp[1]
            tr = eng.tracks.resolve(outer.track_id)
            if tr is not None:                     # half the outer nest's lead: re-placed twice as often
                vx, vy = tr.velocity(getattr(eng.env, "storm_motion", None) or (0.0, 0.0))
                x, y = x + 0.5 * vx * FOCUS_LEAD, y + 0.5 * vy * FOCUS_LEAD
            if n is None:
                pr = self._parent_rect_at(x, y)
                if self._auto_count() < self.max_nests and self._covered(pr) is None:
                    self.place(pr, outer.id)
                continue
            n.lost_since = None
            if eng.t < n.hold_until:
                continue                           # moved by hand: stays where it was put for now
            d = n.patch.to_json()
            if math.hypot(x - 0.5 * (d["x0"] + d["x1"]), y - 0.5 * (d["y0"] + d["y1"])) > REPLACE_FRAC * side:
                self.place(self._parent_rect_at(x, y), outer.id, old=n)

    def _manage_outer(self) -> None:
        eng = self.engine
        for n in list(self.items):                 # its parent patch moved, shrank or went: refit or drop
            if n.pin is not None:                  # pinned nests (tornado zooms) are managed solely by _pins_here
                continue
            if self._parent_of(n.parent_rect()) is None:
                d = n.patch.to_json()
                got = self.place(self._parent_rect_at(0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])),
                                 n.track_id, old=n)
                if got is None:
                    self.drop(n, "its patch no longer holds it")
        if eng.t < self._next_place:
            return
        self._next_place = eng.t + PLACE_EVERY
        live = {}
        for tr in eng.tracks.live:
            if eng.t - tr.last[0] <= 180.0 and eng.t - tr.born >= MIN_AGE:
                live[tr.id] = tr
        rot = Rotation(eng.patches)
        rank = {tid: rot.score(tr.strength(), tr.last[1], tr.last[2]) for tid, tr in live.items()}
        low = Rotation(eng.patches, low=True)      # where the nests are centred (_aim)
        side = self._side_cells() * eng.env.grid.dx

        def centre(m):
            d = m.patch.to_json()
            return 0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])

        for n in self._followers():
            if eng.t < n.hold_until:
                continue                           # moved by hand: stays where it was put for now
            tr = eng.tracks.resolve(n.track_id)
            if tr is None or tr.id not in live:
                # its track ended or split: a storm still under the nest's centre is its storm
                cx, cy = centre(n)
                near = eng.tracks.nearest(cx, cy, eng.t, within=0.3 * side)
                tr = near if near is not None and near.id in live and \
                    not any(m.track_id == near.id for m in self._followers() if m is not n) else None
            if tr is not None:
                n.track_id, n.lost_since, n.rank = tr.id, None, rank.get(tr.id, 0.0)
                ax, ay = self._aim(tr, low)
                cx, cy = centre(n)
                if math.hypot(ax - cx, ay - cy) > REPLACE_FRAC * side:
                    self.place(self._parent_rect_at(ax, ay), tr.id, old=n)
                continue
            if n.lost_since is None:
                n.lost_since = eng.t
            if eng.t - n.lost_since >= LOST_AFTER:
                self.drop(n, "its storm ended")
        owned = {n.track_id for n in self.items}
        for tr in sorted(live.values(), key=lambda q: -rank[q.id]):
            if tr.id in owned:
                continue
            _, x, y, _ = tr.last
            if any(math.hypot(x - cx, y - cy) < 0.5 * side for cx, cy in map(centre, self.items)):
                continue                           # inside another nest already
            ax, ay = self._aim(tr, low)
            if self._covered(self._parent_rect_at(ax, ay)) is not None:
                continue                           # (a tornado zoom's nest does for it)
            if self._auto_count() >= self.max_nests:
                # full: a much higher ranked storm (a rotating one) takes the weakest automatic nest's place
                old = [n for n in self._auto() if eng.t - n.placed_at >= SWAP_AFTER and eng.t >= n.hold_until]
                weak = min(old, key=lambda n: n.rank, default=None)
                if weak is None or rank[tr.id] < SWAP_RANK * max(weak.rank, 1e-6):
                    break
                self.drop(weak, f"storm {tr.id} rotates harder (rank {rank[tr.id]:.0f} over {weak.rank:.0f})")
            n = self.place(self._parent_rect_at(ax, ay), tr.id)
            if n is not None:
                n.rank = rank[tr.id]
                owned.add(tr.id)

    # ---------------------------------------------------------------- the step
    def _coupled(self, parent: Patch, win: Rect, names) -> dict:
        """WRF's coupled boundary fields (lateral_bc._coupled_device_fields) of the parent's cells ``win``
        (its local cells), with the u faces / v faces on and between them."""
        import cupy as cp
        st = parent.state
        j0, j1, i0, i1 = win.j0, win.j1, win.i0, win.i1
        mu_all = st.total_mu()
        muh = mu_all[j0 - 1:j1 + 1, i0 - 1:i1 + 1]
        mu = muh[1:-1, 1:-1]
        mux = 0.5 * (muh[1:-1, :-1] + muh[1:-1, 1:])
        muy = 0.5 * (muh[:-1, 1:-1] + muh[1:, 1:-1])
        c1h, c2h = st.c1h[:, None, None], st.c2h[:, None, None]
        c1f, c2f = st.c1f[:, None, None], st.c2f[:, None, None]
        chm = c1h * mu[None] + c2h
        chf = c1f * mu[None] + c2f
        thb = st.thb if st.thb.ndim == 3 else st.thb[:, None, None]
        if thb.ndim == 3 and thb.shape[-1] > 1:
            thb = thb[:, j0:j1, i0:i1]
        out = {
            "u": (c1h * mux[None] + c2h) * st.u[:, j0:j1, i0:i1 + 1],
            "v": (c1h * muy[None] + c2h) * st.v[:, j0:j1 + 1, i0:i1],
            "theta": chm * (thb + st.thp[:, j0:j1, i0:i1] - 300.0),
            "phi": chf * st.php[:, j0:j1, i0:i1],
            "mu": st.mup[None, j0:j1, i0:i1],
        }
        for name in names:
            if name not in out:
                out[name] = chm * getattr(st, name)[:, j0:j1, i0:i1]
        return out

    def _sides(self, n: Nest, parent: Patch) -> dict:
        """The nest's W/E/S/N boundary strips (coupled, child grid) from the parent now: worked out on the strips
        alone (_frame_views) -- the same values as on the whole nest then cut (_sides_full), a fifth of the work."""
        if not FRAME_SIDES:
            return self._sides_full(n, parent)
        if self.vmaps is not None:
            return self._sides_levels(n, parent)
        names = sorted(self.env._boundary_snapshot())
        win = self._window(parent, n.parent_rect())
        cp_ = self._coupled(parent, win, names)
        strips = {}
        for name, a in cp_.items():
            xs, ys = name == "u", name == "v"
            jpos, ipos = self._positions(n.patch.rect, win, parent, xs, ys)
            strips[name] = _frame_views(lambda jp, ip, mjp, mip, sel, a=a: _interp(a, jp, ip), jpos, ipos, jpos, ipos)
        return _strips_to_host(strips)

    def _sides_full(self, n: Nest, parent: Patch) -> dict:
        """_sides as it was: every field onto the whole nest, then its strips cut (the reference)."""
        if self.vmaps is not None:
            return self._sides_levels_full(n, parent)
        names = sorted(self.env._boundary_snapshot())
        win = self._window(parent, n.parent_rect())
        cp_ = self._coupled(parent, win, names)
        snap = {}
        for name, a in cp_.items():
            xs, ys = name == "u", name == "v"
            jpos, ipos = self._positions(n.patch.rect, win, parent, xs, ys)
            snap[name] = _interp(a, jpos, ipos)
        return _extract_sides(snap, WIDTH)

    def _mass_positions(self, nest_rect: Rect, win: Rect, parent: Patch, xs: bool, ys: bool):
        """Fractional indices, in the parent window's MASS points, of a nest array's points (its faces too): to
        put the parent's dry mass on the nest's u / v faces."""
        r = self.ratio
        oi, oj = parent.rect.i0 + win.i0, parent.rect.j0 + win.j0
        i = np.arange(nest_rect.nx + (1 if xs else 0), dtype=np.float64)
        j = np.arange(nest_rect.ny + (1 if ys else 0), dtype=np.float64)
        ipos = (nest_rect.i0 + i + (0.0 if xs else 0.5)) / r - 0.5 - oi
        jpos = (nest_rect.j0 + j + (0.0 if ys else 0.5)) / r - 0.5 - oj
        return jpos, ipos

    def _cols(self):
        """The nest coordinate's c1/c2 columns on the device (constant: uploaded once)."""
        import cupy as cp
        got = getattr(self, "_cols_cache", None)
        if got is None:
            co = self.env.coord
            col = lambda a: cp.asarray(np.asarray(a, np.float64), dtype=cp.float32)[:, None, None]
            got = self._cols_cache = (col(co.c1h), col(co.c2h), col(co.c1f), col(co.c2f))
        return got

    def _sides_levels(self, n: Nest, parent: Patch) -> dict:
        """_sides_levels_full on the strips alone (_frame_views): every expression the same, per point."""
        vm = self.vmaps
        names = sorted(self.env._boundary_snapshot())
        win = self._window(parent, n.parent_rect())
        pst, nst = parent.state, n.patch.state
        j0, j1, i0, i1 = win.j0, win.j1, win.i0, win.i1
        nr = n.patch.rect
        c1h, c2h, c1f, c2f = self._cols()
        thp = pst.thp[:, j0:j1, i0:i1] + _base_part(pst, "thp", j0, j1, i0, i1)
        ground = pst.php[0, j0:j1, i0:i1] + _base_part(pst, "php", j0, j1, i0, i1)[0]
        over, depth = _over_dry(pst, j0, j1, i0, i1), _base_depth(nst, 0, nr.ny, 0, nr.nx)
        qv_w = None if pst.qv is None else pst.qv[:, j0:j1, i0:i1]
        mup_w = pst.mup[j0:j1, i0:i1]
        mu_tot = pst.total_mu()[j0:j1, i0:i1]
        nphb = _base_part(nst, "php", 0, nr.ny, 0, nr.nx)
        u_w = pst.u[:, j0:j1, i0:i1 + 1]
        v_w = pst.v[:, j0:j1 + 1, i0:i1]

        def view(make, xs=False, ys=False):
            jp, ip = self._positions(nr, win, parent, xs, ys)
            mjp, mip = self._mass_positions(nr, win, parent, xs, ys)
            return _frame_views(make, jp, ip, mjp, mip)

        def chm_at(mjp, mip):
            return c1h * _interp(mu_tot, mjp, mip)[None] + c2h

        def theta(jp, ip, mjp, mip, sel):
            return chm_at(mjp, mip) * (vm.up(_interp(thp, jp, ip)) - 300.0)

        def phi(jp, ip, mjp, mip, sel):
            mu = _interp(mu_tot, mjp, mip)
            cut = lambda b: b if b.shape[-1] == 1 else _cut(b, sel)
            return (c1f * mu[None] + c2f) * _fit_phi(
                nst, vm.up(_interp(over, jp, ip)), vm.up(_interp(thp, jp, ip)),
                None if qv_w is None else vm.up(_interp(qv_w, jp, ip)), mu,
                _interp(ground, jp, ip) - cut(nphb)[0], cut(depth), self._low())

        def u(jp, ip, mjp, mip, sel):
            return chm_at(mjp, mip) * vm.up(_interp(u_w, jp, ip))

        def v(jp, ip, mjp, mip, sel):
            return chm_at(mjp, mip) * vm.up(_interp(v_w, jp, ip))

        out = {
            "u": view(u, xs=True),
            "v": view(v, ys=True),
            "theta": view(theta),
            "phi": view(phi),
            "mu": view(lambda jp, ip, mjp, mip, sel: _interp(mup_w, jp, ip)[None]),
        }
        for name in names:
            if name not in out:
                a = getattr(pst, name)[:, j0:j1, i0:i1]
                out[name] = view(lambda jp, ip, mjp, mip, sel, a=a: chm_at(mjp, mip) * vm.up(_interp(a, jp, ip)))
        return _strips_to_host(out)

    def _sides_levels_full(self, n: Nest, parent: Patch) -> dict:
        """_sides for a nest on its own levels: the parent's air uncoupled (full theta and geopotential, the
        winds, the scalars), onto the nest's points and levels (VMaps.up), coupled again with the nest's
        coordinate and dry mass (WRF's coupled boundary units, as lateral_bc._coupled_device_fields)."""
        import cupy as cp
        from gpuwm.ingest.lateral_bc import extract_lateral_side
        vm = self.vmaps
        names = sorted(self.env._boundary_snapshot())
        win = self._window(parent, n.parent_rect())
        pst, nst = parent.state, n.patch.state
        j0, j1, i0, i1 = win.j0, win.j1, win.i0, win.i1
        nr = n.patch.rect

        def onto(a, xs=False, ys=False):            # a parent window array onto the nest's points and levels
            jp, ip = self._positions(nr, win, parent, xs, ys)
            return vm.up(_interp(a, jp, ip))

        theta = onto(pst.thp[:, j0:j1, i0:i1] + _base_part(pst, "thp", j0, j1, i0, i1))
        nphb = _base_part(nst, "php", 0, nr.ny, 0, nr.nx)
        ground = _interp(pst.php[0, j0:j1, i0:i1] + _base_part(pst, "php", j0, j1, i0, i1)[0],
                         *self._positions(nr, win, parent, False, False)) - nphb[0]
        mup = _interp(pst.mup[j0:j1, i0:i1], *self._positions(nr, win, parent, False, False))
        mu_tot = pst.total_mu()[j0:j1, i0:i1]
        mu_at = lambda xs, ys: _interp(mu_tot, *self._mass_positions(nr, win, parent, xs, ys))
        co = self.env.coord
        col = lambda a: cp.asarray(np.asarray(a, np.float64), dtype=cp.float32)[:, None, None]
        c1h, c2h, c1f, c2f = col(co.c1h), col(co.c2h), col(co.c1f), col(co.c2f)
        mu = mu_at(False, False)[None]
        chm, chf = c1h * mu + c2h, c1f * mu + c2f
        php = _fit_phi(nst, onto(_over_dry(pst, j0, j1, i0, i1)), theta,
                       None if pst.qv is None else onto(pst.qv[:, j0:j1, i0:i1]), mu[0], ground,
                       _base_depth(nst, 0, nr.ny, 0, nr.nx), self._low())
        out = {
            "u": (c1h * mu_at(True, False)[None] + c2h) * onto(pst.u[:, j0:j1, i0:i1 + 1], xs=True),
            "v": (c1h * mu_at(False, True)[None] + c2h) * onto(pst.v[:, j0:j1 + 1, i0:i1], ys=True),
            "theta": chm * (theta - 300.0),
            "phi": chf * php,
            "mu": mup[None],
        }
        for name in names:
            if name not in out:
                out[name] = chm * onto(getattr(pst, name)[:, j0:j1, i0:i1])
        return _extract_sides(out, WIDTH)

    def _attach(self, n: Nest, before: dict, after: dict, t0: float, t1: float) -> None:
        st = n.patch.state
        el = st.elapsed_seconds
        # a little past the parent step's end, so the nest's own sum of sub-steps never runs off the table
        nestedges.attach(st, before, after, t0, t1 + 1.0e-3, WIDTH)
        st.elapsed_seconds = el
        n.patch.lbc_end = math.inf

    def step(self, t0: float, dt: float, sub_step, within: Patch | None = None) -> None:
        """After the parent patches stepped from t0 to t0 + dt: force each nest, step it ``ratio`` times
        (``sub_step(patch, t, dt)`` does the step and the engine's own forcing; the next level in steps inside
        each of those), feed it back.  ``within``: only the nests of that parent (an inner level).  Two or more
        nests with Engine.overlap_nests: overlapped on the GPU (_step_overlapped)."""
        w0 = time.perf_counter()
        todo = self._todo(within)
        try:
            if len(todo) >= 2 and getattr(self.engine, "overlap_nests", False) and not _OVERLAP[0]:
                self._step_overlapped(todo, t0, dt, sub_step)
            else:
                self._step_each(todo, t0, dt, sub_step)
        finally:
            if within is None:                   # (an inner level's time is in its outer level's)
                wall = time.perf_counter() - w0
                if self.parent is None:          # all the zooms' time, for the speed target (speedgov.py)
                    self.engine._nest_wall_acc = getattr(self.engine, "_nest_wall_acc", 0.0) + wall
                self._timing(wall, len(todo))

    def _todo(self, within) -> list:
        """(nest, parent patch) of this level's nests to step: all, or those inside ``within``."""
        out = []
        for n in list(self.items):
            parent = self._parent_of(n.parent_rect())
            if parent is None or (within is not None and parent is not within):
                continue
            out.append((n, parent))
        return out

    def _timing(self, wall: float, n: int, key: str | None = None) -> None:
        """This level's wall time a model step (smoothed) on the engine (nest_ms), and now and then in the Log.
        ``key``: its name (the zooms stepped together on the GPU share one: Siblings.step).  Entries not updated for
        NEST_MS_STALE s (a zoom removed, overlapping switched) are dropped."""
        eng = self.engine
        d = eng.__dict__.setdefault("nest_ms", {})
        k = key or (f"L{self.level}" + (f" #{self.owner.id}" if self.owner is not None and getattr(self.owner, "id", None) else ""))
        old = d.get(k)
        ms = 1000.0 * wall
        now = time.time()
        d[k] = {"ms": round(ms if old is None else 0.8 * old["ms"] + 0.2 * ms, 1), "nests": n,
                "dx": round(float(self.env.grid.dx), 1),
                "overlap": bool(getattr(eng, "overlap_nests", False) and n >= 2), "at": now}
        for stale in [q for q, v in d.items() if now - v.get("at", now) > NEST_MS_STALE]:
            del d[stale]
        if self.parent is None and now - eng.__dict__.get("_nest_note", 0.0) >= NEST_TIMING_EVERY:
            eng._nest_note = now
            parts = [f"{key} ({v['dx']:g} m) {v['nests']} nest{'s' if v['nests'] != 1 else ''} {v['ms']:.0f} ms"
                     for key, v in sorted(d.items())]
            eng.note("nest", "nest time a model step: " + ", ".join(parts) +
                     (" (overlapped on the GPU)" if getattr(eng, "overlap_nests", False) else ""))

    def _stream_for(self, n: Nest):
        import cupy as cp
        s = getattr(n, "_stream", None)
        if s is None:
            s = n._stream = cp.cuda.Stream(non_blocking=False)
        return s

    def _nest_ledger(self, n: Nest):
        """A nest's own health ledger in overlapped steps (one per level would be written by two streams at once)."""
        led = getattr(n, "_health", False)
        if led is False:
            try:
                from gpuwm.core import health_ledger
                led = health_ledger.HealthLedger(label="nest step")
            except Exception:                    # noqa: BLE001 - the CPU backend's stand-in, or no device
                led = None
            n._health = led
        return led

    def _step_overlapped(self, todo, t0: float, dt: float, sub_step) -> None:
        """The nests of ``todo`` stepped together (_overlap)."""
        _overlap([(self, n, p) for n, p in todo], t0, dt, sub_step)

    def _step_each(self, todo, t0: float, dt: float, sub_step) -> None:
        """The nests of ``todo`` one after another (as always; inside an overlapped level, in its nest's stream)."""
        from .profiler import PROF
        for n, parent in todo:
            try:
                PROF.lap("nests/our work between sub-steps (edges relaxed, inner levels' setup)")
                after = self._sides(n, parent)
                PROF.lap("nests/boundary strips from the parent: interpolation (a nest step)")
                before = n.sides if n.sides is not None else after
                n.patch.state.elapsed_seconds = t0
                self._attach(n, before, after, t0, t0 + dt)
                PROF.lap("nests/boundary tables: gpuwm builds and uploads them (a nest step)")
                nsub = self.ratio * self._extra_substeps(n, dt / self.ratio)
                PROF.lap("nests/CFL check (a nest step)")
                h = dt / nsub
                w_edge = self._parent_w(n, parent)
                hydro_edge = self._parent_hydro(n, parent)
                PROF.lap("nests/parent's w and hydrometeors on the edges (a nest step)")
                from .engine import _debug_nan
                _debug_nan(n.patch, "boundary tables attached")
                # gpuwm's scheme health words (microphysics, YSU, ...) recorded on the device through the nest's
                # sub-steps and read once after them (gpuwm.core.health_ledger, as gpuwm's own driver does), not
                # one blocking read a sub-step: on a tornado zoom's ~10 m core those reads held the run thread 28 %
                # of the time (py-spy, 2026-11-11).  A sick sub-step still raises -- at the drain, still in this
                # nest's try: the nest is dropped as before
                from gpuwm.core import health_ledger
                # (inside an overlapped level, each nest's own ledger: the level's would be written by two streams)
                led = self._nest_ledger(n) if _OVERLAP[0] else self._ledger()
                with health_ledger.deferring(led):
                    for k in range(nsub):
                        sub_step(n.patch, t0 + k * h, h)
                        cb = getattr(self.engine, "yield_cb", None)     # the page's requests in, mid-step (sim.py)
                        if cb is not None and not _OVERLAP[0]:   # (overlapped: only between its rounds)
                            cb()
                        self._relax_w(n, w_edge)
                        self._relax_hydro(n, hydro_edge)
                        _debug_nan(n.patch, "edge relaxation")
                        if self.inner is not None and self.inner.before_step is not None:
                            try:
                                self.inner.before_step(t0 + k * h)
                            except Exception:
                                log.exception("inner level's before_step failed")
                        if self.inner and self.inner.items:
                            self.inner.step(t0 + k * h, h, sub_step, within=n.patch)
                PROF.lap("nests/our work between sub-steps (edges relaxed, inner levels' setup)")
                if led is not None:
                    led.drain()
                n.patch.state.elapsed_seconds = t0 + dt
                if not _finite(n.patch.state):
                    # blown up: never fed back (a ~1 m zoom's NaNs reached the run's patch through every level and
                    # rolled the whole run back); the levels inside it went with it in their own step
                    self.drop(n, "it went numerically unstable (nothing of it was fed back)")
                    continue
                PROF.lap("nests/health checks (a nest step)")
                self._feedback(n, parent)
                PROF.lap("nests/feedback into the parent (a nest step)")
                n.sides = self._sides(n, parent)
                PROF.lap("nests/boundary strips from the parent: interpolation (a nest step)")
            except Exception as exc:
                log.exception("nest step failed")
                self.drop(n, f"its step failed: {exc}")

    def _ledger(self):
        """This level's gpuwm health ledger (deferred scheme status words), or None (no CUDA: immediate reads)."""
        led = getattr(self, "_health", False)
        if led is False:
            try:
                from gpuwm.core import health_ledger
                led = health_ledger.HealthLedger(label="nest step")
            except Exception:                    # noqa: BLE001 - the CPU backend's stand-in, or no device
                led = None
            self._health = led
        return led

    def _parent_w(self, n: Nest, parent: Patch):
        """The parent's w interpolated onto the nest (its frame is all that is used)."""
        win = self._window(parent, n.parent_rect())
        sub = parent.state.w[:, win.j0:win.j1, win.i0:win.i1]
        jpos, ipos = self._positions(n.patch.rect, win, parent, False, False)
        w = _interp(sub, jpos, ipos)
        return self.vmaps.up(w) if self.vmaps is not None else w

    def _relax_w(self, n: Nest, target) -> None:
        """w across the edge frame toward ``target``: all of it on the edge row, nothing WIDTH cells in."""
        import cupy as cp
        ny, nx = n.patch.rect.ny, n.patch.rect.nx
        cache = getattr(n, "_wframe", None)
        if cache is None or cache.shape != (ny, nx):
            j = np.minimum(np.arange(ny), np.arange(ny)[::-1])[:, None]
            i = np.minimum(np.arange(nx), np.arange(nx)[::-1])[None, :]
            d = np.minimum(j, i).astype(np.float32)
            n._wframe = cache = cp.asarray(np.clip(1.0 - d / WIDTH, 0.0, 1.0))
        w = n.patch.state.w
        if target.dtype != w.dtype:
            target = target.astype(w.dtype)
        _blend(w, target, cache[None])

    def _edge_weights(self, n: Nest):
        """The hydrometeors' edge-frame weights over the whole nest (1, ny, nx): 1 on the edge row, toward 0 WIDTH
        cells in, 0 inside -- worked out exactly as _frame_cells' (in double precision, then single), so the blend
        gives what its gather and scatter gave, bit for bit."""
        import cupy as cp
        ny, nx = n.patch.rect.ny, n.patch.rect.nx
        cache = getattr(n, "_hweights", None)
        if cache is None or cache.shape != (1, ny, nx):
            j = np.minimum(np.arange(ny), np.arange(ny)[::-1])[:, None]
            i = np.minimum(np.arange(nx), np.arange(nx)[::-1])[None, :]
            d = np.minimum(j, i)
            n._hweights = cache = cp.asarray(np.clip(1.0 - d / WIDTH, 0.0, 1.0).astype(np.float32))[None]
        return cache

    def _frame_cells(self, n: Nest):
        """(rows, cols, weights) of the nest's edge frame -- the cells within WIDTH of an edge -- and each one's
        _relax_w weight (1 on the edge row, toward 0 WIDTH cells in), on the device."""
        import cupy as cp
        ny, nx = n.patch.rect.ny, n.patch.rect.nx
        cache = getattr(n, "_hframe", None)
        if cache is None or cache[0] != (ny, nx):
            j = np.minimum(np.arange(ny), np.arange(ny)[::-1])[:, None]
            i = np.minimum(np.arange(nx), np.arange(nx)[::-1])[None, :]
            d = np.minimum(j, i)
            jj, ii = np.nonzero(d < WIDTH)
            wgt = np.clip(1.0 - d[jj, ii] / WIDTH, 0.0, 1.0).astype(np.float32)
            n._hframe = cache = ((ny, nx), cp.asarray(jj), cp.asarray(ii), cp.asarray(wgt))
        return cache[1:]

    def _parent_hydro(self, n: Nest, parent: Patch) -> dict:
        """The parent's hydrometeors (masses and numbers, HYDRO) on the nest's edge frame only: {name: (nz, cells)}.
        gpuwm's specified boundary carries water vapour alone and gives every other species WRF's flow-dependent
        edge -- nothing coming in on an inflow side -- so a small nest on a hook lost the rain and hail the storm
        blew into it (an 83 m and a 42 m tornado-zoom box were near echo-free at 1 km inside a 50 dBZ core).
        WRF's nests take them from the parent; so do these, by relaxing across the frame (_relax_hydro)."""
        win = self._window(parent, n.parent_rect())
        jpos, ipos = self._positions(n.patch.rect, win, parent, False, False)
        jj, ii, _ = self._frame_cells(n)
        out = {}
        for name in _species(parent.state, HYDRO):
            src, dst = getattr(parent.state, name, None), getattr(n.patch.state, name, None)
            if src is None or dst is None or src.ndim != 3:
                continue
            full = _interp(src[:, win.j0:win.j1, win.i0:win.i1], jpos, ipos)
            if self.vmaps is not None:
                full = self.vmaps.up(full)
            if full.shape != dst.shape:
                continue
            # (the whole nest's target: _relax_hydro blends it in one kernel where the frame weight is above 0, the
            # same cells and weights as the frame's gather and scatter it replaced)
            out[name] = full if full.dtype == dst.dtype else full.astype(dst.dtype)
        return out

    def _relax_hydro(self, n: Nest, target: dict) -> None:
        """The nest's hydrometeors across its edge frame toward the parent's (_parent_hydro), as _relax_w."""
        st = n.patch.state
        frame = self._edge_weights(n)
        for name, tgt in target.items():
            _blend(getattr(st, name), tgt, frame)

    def _extra_substeps(self, n: Nest, h: float) -> int:
        """1, or more when the nest's vertical CFL number at sub-step h would pass CFL_W (CFL_W)."""
        import cupy as cp
        env = n.patch.env
        rdz = getattr(self, "_rdz", None)
        if rdz is None:
            zh = np.asarray(env.z_h, dtype=np.float64)
            r = np.zeros(len(zh) + 1, dtype=np.float32)
            r[1:-1] = 1.0 / np.diff(zh)
            if getattr(env, "terrain", None) is not None:      # squeezed over the ground (as the engine's CFL)
                r /= 1.0 - min(4500.0, env.terrain.top) / env.grid.ztop
            rdz = self._rdz = cp.asarray(r)[:, None, None]
        st = n.patch.state
        got = cp.stack([(cp.abs(st.w) * rdz).max(), cp.abs(st.u).max(), cp.abs(st.v).max()]).get()  # (one read)
        cv = float(got[0]) * h
        dx = float(env.grid.dx)
        uh = max(float(got[1]), float(got[2]))
        ch = uh * h / max(dx, 1e-3)
        if not (math.isfinite(cv) and math.isfinite(ch)):
            raise FloatingPointError("non-finite wind")
        return max(1, int(math.ceil(max(cv / CFL_W, ch / 0.85) - 1e-9)))

    def _feedback(self, n: Nest, parent: Patch) -> None:
        """The nest's air into the parent's cells it covers, but for a margin along its edges."""
        import cupy as cp
        from gpuwm.core.diagnostics import update_diagnostics
        r = self.ratio
        m = max(2, -(-(WIDTH + 2) // r))                 # parent cells clear of the nest's boundary zone
        pr = n.parent_rect()
        q = parent.rect
        I0, J0 = pr.i0 - q.i0 + m, pr.j0 - q.j0 + m      # parent local cells fed back
        NI, NJ = pr.nx - 2 * m, pr.ny - 2 * m
        if NI <= 0 or NJ <= 0:
            return
        a0, b0 = m * r, m * r                            # the same cells' first nest cell
        pst, nst = parent.state, n.patch.state
        if self.vmaps is not None:
            self._feedback_levels(n, parent, I0, J0, NI, NJ, a0, b0)
            return
        terrain = _terrain_base(pst) and _terrain_base(nst)
        for name in _species(pst, FEEDBACK):
            src, dst = getattr(nst, name, None), getattr(pst, name, None)
            if src is None or dst is None:
                continue
            bn = BASE_OF.get(name) if terrain else None
            if bn:                                       # the full value, less the parent's own base
                s = (src + getattr(nst, bn))[..., b0:b0 + NJ * r, a0:a0 + NI * r]
                blk = s.reshape(s.shape[:-2] + (NJ, r, NI, r)).mean(axis=(-3, -1))
                dst[..., J0:J0 + NJ, I0:I0 + NI] = (blk - getattr(pst, bn)[..., J0:J0 + NJ, I0:I0 + NI]).astype(dst.dtype)
                continue
            if name == "u":                              # parent faces I0..I0+NI: the nest faces on them, mean along y
                s = src[:, b0:b0 + NJ * r, a0:a0 + NI * r + 1:r]
                dst[:, J0:J0 + NJ, I0:I0 + NI + 1] = s.reshape(s.shape[0], NJ, r, NI + 1).mean(axis=2)
            elif name == "v":
                s = src[:, b0:b0 + NJ * r + 1:r, a0:a0 + NI * r]
                dst[:, J0:J0 + NJ + 1, I0:I0 + NI] = s.reshape(s.shape[0], NJ + 1, NI, r).mean(axis=3)
            else:
                s = src[..., b0:b0 + NJ * r, a0:a0 + NI * r]
                lead = s.shape[:-2]
                blk = s.reshape(lead + (NJ, r, NI, r)).mean(axis=(-3, -1))
                dst[..., J0:J0 + NJ, I0:I0 + NI] = blk.astype(dst.dtype)
        update_diagnostics(pst)

    def _feedback_levels(self, n: Nest, parent: Patch, I0: int, J0: int, NI: int, NJ: int, a0: int, b0: int) -> None:
        """_feedback for a nest on its own levels: block means over each parent cell (faces: along them), then the
        nest's layers onto the parent's (VMaps.down: layer means; w levels interpolated); theta and the
        geopotential as full values, less the parent's own base."""
        from gpuwm.core.diagnostics import update_diagnostics
        r, vm = self.ratio, self.vmaps
        pst, nst = parent.state, n.patch.state
        terrain = _terrain_base(pst) and _terrain_base(nst)
        jb, ib = slice(b0, b0 + NJ * r), slice(a0, a0 + NI * r)
        for name in _species(pst, FEEDBACK):
            src, dst = getattr(nst, name, None), getattr(pst, name, None)
            if src is None or dst is None:
                continue
            full = name in BASE_OF and (name != "mup" or terrain)
            if name == "u":
                s = src[:, jb, a0:a0 + NI * r + 1:r]
                blk = s.reshape(s.shape[0], NJ, r, NI + 1).mean(axis=2)
                dst[:, J0:J0 + NJ, I0:I0 + NI + 1] = vm.down(blk).astype(dst.dtype)
                continue
            if name == "v":
                s = src[:, b0:b0 + NJ * r + 1:r, ib]
                blk = s.reshape(s.shape[0], NJ + 1, NI, r).mean(axis=3)
                dst[:, J0:J0 + NJ + 1, I0:I0 + NI] = vm.down(blk).astype(dst.dtype)
                continue
            s = src[..., jb, ib]
            if full:
                s = s + _base_part(nst, name, jb.start, jb.stop, ib.start, ib.stop)
            blk = s.reshape(s.shape[:-2] + (NJ, r, NI, r)).mean(axis=(-3, -1))
            if blk.ndim == 3:
                blk = vm.down(blk)
            if full:
                blk = blk - _base_part(pst, name, J0, J0 + NJ, I0, I0 + NI)
            dst[..., J0:J0 + NJ, I0:I0 + NI] = blk.astype(dst.dtype)
        update_diagnostics(pst)

    # ---------------------------------------------------------------- health, status
    def check(self) -> None:
        import cupy as cp
        if self.inner:
            self.inner.check()
        for n in list(self.items):
            st = n.patch.state
            w = float(cp.abs(st.w).max())
            if not math.isfinite(w) or w > 320.0 or not bool(cp.isfinite(st.thp).all()):
                self.drop(n, f"its air went bad (|w| {w:.0f} m/s)")

    def to_json(self) -> list:
        return [n.to_json() for n in self.all_items()]


def uh03_map(patch):
    """A patch's 0-3 km updraft helicity (sum of w x vertical vorticity x dz, updrafts only), m2/s2 per cell."""
    import cupy as cp
    st, env = patch.state, patch.env
    dx = env.grid.dx
    k3 = max(int(np.searchsorted(env.z_h, 3000.0)), 2)
    u = 0.5 * (st.u[:k3, :, 1:] + st.u[:k3, :, :-1])
    v = 0.5 * (st.v[:k3, 1:, :] + st.v[:k3, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1))   # cyclonic +
    w = cp.maximum(0.5 * (st.w[:k3] + st.w[1:k3 + 1]), 0.0)
    dz = cp.asarray(np.diff(np.asarray(env.z_w))[:k3], dtype=cp.float32)[:, None, None]
    return (w * zeta * dz).sum(axis=0)


def low_zeta_map(patch):
    """A patch's near-ground rotation: vertical vorticity on its lowest two levels, a ~1 km mean, 1/s per cell."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    st, dx = patch.state, patch.env.grid.dx
    uc = 0.5 * (st.u[:2, :, 1:] + st.u[:2, :, :-1])
    vc = 0.5 * (st.v[:2, 1:, :] + st.v[:2, :-1, :])
    z = getattr(patch.env, "cyc", 1.0) * (cp.gradient(vc, dx, axis=2) - cp.gradient(uc, dx, axis=1)).mean(axis=0)
    return cnd.uniform_filter(z, max(3, int(round(1000.0 / dx))) | 1, mode="nearest")


class Rotation:
    """The 0-3 km updraft helicity of a set of patches (``low``: their near-ground vorticity, low_zeta_map), made
    once (on the host, max-pooled to ~2 km so a lookup is a slice): how strongly the storm at a point rotates, for
    ranking storms (a supercell's or a QLCS's low-level mesocyclone over a stronger but plain updraft); the
    near-ground one is where a nest is centred (Nests._aim: UH peaks in the updraft, on the inflow side)."""

    def __init__(self, patches, low: bool = False):
        import cupy as cp
        self.maps = []
        for p in patches:
            if getattr(p, "state", None) is None:
                continue
            try:
                uh = low_zeta_map(p) if low else uh03_map(p)
            except Exception:
                continue
            dx = p.env.grid.dx
            b = max(1, int(round(2000.0 / dx)))
            ny, nx = (uh.shape[0] // b) * b, (uh.shape[1] // b) * b
            if ny == 0 or nx == 0:
                continue
            pooled = cp.asnumpy(uh[:ny, :nx].reshape(ny // b, b, nx // b, b).max(axis=(1, 3)))
            self.maps.append((p.world_x0(), p.world_y0(), b * dx, pooled))

    def near(self, x: float, y: float, r: float = 8000.0) -> float:
        """The largest UH03 within ``r`` m of ground point (x, y) (0 outside every patch)."""
        best = 0.0
        for x0, y0, d, a in self.maps:
            i0, i1 = int((x - r - x0) // d), int((x + r - x0) // d) + 1
            j0, j1 = int((y - r - y0) // d), int((y + r - y0) // d) + 1
            i0, j0 = max(i0, 0), max(j0, 0)
            i1, j1 = min(i1, a.shape[1]), min(j1, a.shape[0])
            if i1 > i0 and j1 > j0:
                best = max(best, float(a[j0:j1, i0:i1].max()))
        return best

    def peak_near(self, x: float, y: float, r: float):
        """(x, y, UH) of the largest UH03 within ``r`` m of ground point (x, y) -- the centre of its ~2 km pooled
        cell -- or None outside every patch."""
        best = None
        for x0, y0, d, a in self.maps:
            i0, i1 = max(int((x - r - x0) // d), 0), min(int((x + r - x0) // d) + 1, a.shape[1])
            j0, j1 = max(int((y - r - y0) // d), 0), min(int((y + r - y0) // d) + 1, a.shape[0])
            if i1 <= i0 or j1 <= j0:
                continue
            sub = a[j0:j1, i0:i1]
            k = int(np.argmax(sub))
            j, i = divmod(k, sub.shape[1])
            val = float(sub[j, i])
            if best is None or val > best[2]:
                best = (x0 + (i0 + i + 0.5) * d, y0 + (j0 + j + 0.5) * d, val)
        return best

    def score(self, w: float, x: float, y: float) -> float:
        """A storm's rank: its updraft, up to 3 x for a strongly rotating one (ROT_UH and more: x 3)."""
        return w * (1.0 + min(max(self.near(x, y), 0.0) / ROT_UH, 2.0))


def uh03_peak(patch):
    """(x, y, UH) ground m and m2/s2 of a patch's 0-3 km updraft helicity maximum (sum of w x vertical
    vorticity x dz, updrafts only): where its low-level mesocyclone is."""
    import cupy as cp
    dx = patch.env.grid.dx
    uh = uh03_map(patch)
    m = int(np.clip(int(round(8.0 * 333.0 / dx)), 1, 12))            # not within ~8 coarse cells of an edge
    core = uh[m:-m, m:-m]
    if core.size == 0:
        return None
    k = int(cp.argmax(core))
    j, i = divmod(k, core.shape[1])
    val = float(core[j, i])
    return patch.world_x0() + (i + m + 0.5) * dx, patch.world_y0() + (j + m + 0.5) * dx, val
