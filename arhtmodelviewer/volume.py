"""3-D views of the storms (the page's volume window, web/js/volume.js), like GR2Analyst's volume explorer: a box of
the run's latest radar fields (radar.PatchRadarFields: reflectivity, the winds) resampled onto an even grid, one byte
a point (over terrain, then the ground under each column, uint16 m; heights are above the model's zero, the
sounding's ground).  Patches (and nests) that overlap are combined by their largest value.  "cloud" (the page's cloud mode): two
bytes a point, the cloud (cloud water, ice, snow) and the precipitation (rain, graupel, hail) in g/kg, log-coded."""
from __future__ import annotations

import json
import math
import struct

import numpy as np

MAX_SIDE = 200                   # points along the box's longer side
NZ = 72                          # levels, evenly from the ground to ZTOP
ZTOP = 18000.0                   # m
# field: (what is in the fields, byte = clip(value * scale + offset, 1, 255), 0 = nothing there, units)
FIELDS = {
    "dbz": (2.0, 66.0, "dBZ"),           # -32.5 .. 94.5 dBZ in half-dB steps
    "w": (2.0, 128.0, "m/s"),            # -63.5 .. 63.5 m/s
    "zeta": (2000.0, 128.0, "1/s"),      # vertical vorticity, -0.0635 .. 0.0635 /s
    "cloud": (40.0, 121.0, "log10 g/kg"),  # byte 1 + 40 (log10 q + 3): 0.001 .. 31 g/kg
    "pp": (2.0, 200.0, "hPa"),           # pressure perturbation (the tornado view): -99.5 .. 27.5 hPa
}
LIVE_NZ = 96                     # the tornado view's levels, ground to its top
# nests in the ordinary view: up to INSET_MAX of the finest grids in the box ride along at their own spacing
# (INSET_SIDE points a side at most), so a tornado zoom's 55 m grid is not smeared onto the box's ~500 m one
INSET_MAX = 4
INSET_SIDE = 160
# chase mode's moving clouds (extract(..., wind=True)): the ground-relative wind on every WIND_STRIDE-th point of the
# box and of each inset, three bytes a point (east, north, up: clip(rint(m/s * WIND_SCALE + 128), 1, 255); 128 is calm
# and "no data"), so the page can carry the cloud along the wind between two volumes instead of fading one into the next
WIND_STRIDE = 2
WIND_SCALE = 2.0                 # 0.5 m/s steps, +-63.5 m/s


def levels_for(dx: float) -> tuple:
    """(top m, levels) of a grid of spacing dx m in the 3-D view: the box's own levels for storm-scale grids,
    finer ones low down for the fine nests (where the tornado and its funnel are)."""
    if dx >= 400.0:
        return ZTOP, NZ
    if dx >= 150.0:
        return 8000.0, 96
    return 5000.0, 112
# what the cloud is made of; the rest falls out of it (qi2, qi3: the further ice types of P3 two-category and ISHMAEL)
CLOUD_SPECIES = ("qc", "qi", "qi2", "qi3", "qs")
PRECIP_SPECIES = ("qr", "qg", "qh")

# The funnel: condensation where a tornado's pressure drop is, drawn from the cloud channel.  The model's own cloud
# (Thompson, gpuwm) is saturation-limited at the grid's pressure, and a tornado's core pressure deficit is only
# partly resolved, so its funnel is thin or missing.  Where there IS a tornado, the pressure drop (below each
# level's mean over the air around: _around) is counted FUNNEL_BOOST times as deep when asking whether the air condenses: the
# extra expansion cools the air dry-adiabatically and whatever vapour that saturates is drawn as cloud.  Only
# tornado-strength vortices count -- the zoom's own EF0 test (tornado.CORE_ON_WIND near-ground wind AND
# tornado.CORE_ON_ZETA vorticity), found on a grid fine enough to resolve a funnel -- so a mesocyclone, a
# rotating-wall-cloud or any other vorticity blob condenses exactly as the model has it.
FUNNEL_BOOST = 2.0               # x the pressure drop when asking whether air condenses (1 = the model's own)
FUNNEL_MAX_DX = 150.0            # m: coarser grids cannot resolve a funnel, so are left alone
FUNNEL_WIND_R = 100.0            # m: how far from the strongest vorticity the EF0 wind may be found
FUNNEL_AROUND = 3000.0           # m: the pressure drop is from the mean over a grid at least this wide (_around)
FUNNEL_REACH = 150.0             # m: how far from a tornado's core the lowered threshold reaches (fading out)


def _metal():
    """The Metal backend's own kernels for what follows (metal_interp.py), else None: CuPy's functions."""
    from . import backend
    if not backend.on_metal():
        return None
    from . import metal_interp
    return metal_interp


def _live_patch(patches, pid):
    """Patch ``pid`` of ``patches`` if it has a state to read now, else None (the radar fields alone): a nest being
    re-placed has none for a moment, and a volume asked for then failed ('NoneType' object has no attribute 'p')."""
    p = (patches or {}).get(pid)
    return p if p is not None and getattr(p, "state", None) is not None else None


def _species(patch, names):
    """Sum of the state's mixing ratios ``names`` that exist, in g/kg."""
    st = patch.state
    a = None
    for n in names:
        q = getattr(st, n, None)
        if q is not None and q.ndim == 3:
            a = q.astype("float32") if a is None else a + q
    return None if a is None else 1000.0 * a


def _around(patch):
    """Each of ``patch``'s levels' pressure (Pa) in the air around a tornado: the mean over the smallest grid that holds
    the patch and is FUNNEL_AROUND wide (the patch itself, if it is).  Not over a narrower one: the ~0.8 km vortex core's
    own mean has the tornado in it and changed with where the tornado was in it, so a steady funnel grew thinner as it
    neared the core's edge and was wide again in one step when the core re-centred, every ~18 s."""
    import cupy as cp
    q = patch
    while min(q.state.p.shape[1:]) * q.env.grid.dx < FUNNEL_AROUND:
        up = getattr(q, "around", None)
        up = up() if up is not None else None
        if up is None or getattr(up, "state", None) is None:
            break
        q = up
    mean = q.state.p.astype(cp.float32).mean(axis=(1, 2))
    if q is patch:
        return mean[:, None, None]

    def heights(g):
        z = np.asarray(cp.asnumpy(g.env.z_h) if hasattr(g.env.z_h, "device") else g.env.z_h, np.float64).ravel()
        ht = getattr(g.state, "ht", None) if getattr(g.env, "terrain", None) is not None else None
        return z[:g.state.p.shape[0]] + (float(ht.mean()) if ht is not None else 0.0)
    z, zq, lp = heights(patch), heights(q), np.log(cp.asnumpy(mean).astype(np.float64))
    k = np.clip(np.searchsorted(zq, z) - 1, 0, len(zq) - 2)      # (log-linear, carried on past the ends)
    out = np.exp(lp[k] + (lp[k + 1] - lp[k]) * (z - zq[k]) / (zq[k + 1] - zq[k]))
    return cp.asarray(out, dtype=cp.float32)[:, None, None]


def _funnel(patch, win):
    """The cloud (g/kg) the air condenses under a tornado's lowered pressure threshold, on the patch's cells ``win``
    (j0, j1, i0, i1), or None where there is no tornado (or the grid is too coarse to hold a funnel).  See FUNNEL_BOOST."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    from .sounding import KAPPA, P0
    from .tornado import CORE_ON_WIND, CORE_ON_ZETA
    st, env = patch.state, patch.env
    dx = env.grid.dx
    if dx > FUNNEL_MAX_DX or FUNNEL_BOOST <= 1.0 or getattr(st, "qv", None) is None or getattr(st, "thp", None) is None:
        return None
    j0, j1, i0, i1 = win
    # is there a tornado here?  Tornado.vortex()'s measures: near-ground (lowest two levels) vertical vorticity, 3-cell
    # mean, with the strongest ground-relative wind close by -- both at the zoom's own EF0 line
    u = 0.5 * (st.u[:2, j0:j1, i0:i1] + st.u[:2, j0:j1, i0 + 1:i1 + 1])
    v = 0.5 * (st.v[:2, j0:j1, i0:i1] + st.v[:2, j0 + 1:j1 + 1, i0:i1])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1)).mean(axis=0)
    zeta = cnd.uniform_filter(zeta, 3, mode="nearest")
    mx, my = env.motion
    speed = cp.sqrt((u[0] + mx) ** 2 + (v[0] + my) ** 2)
    kw = 2 * max(1, int(round(FUNNEL_WIND_R / dx))) + 1
    wind_near = cnd.uniform_filter((speed >= CORE_ON_WIND).astype(cp.float32), kw, mode="nearest") > 0.0
    core = (zeta >= CORE_ON_ZETA) & wind_near
    if not bool(core.any()):
        return None
    kr = 2 * max(1, int(round(FUNNEL_REACH / dx))) + 1
    near = cp.clip(cnd.uniform_filter(core.astype(cp.float32), kr, mode="constant") * 4.0, 0.0, 1.0)[None]
    # the air's temperature and pressure there; the pressure drop below the air around (_around), counted deeper
    p = st.p[:, j0:j1, i0:i1].astype(cp.float32)
    thb = cp.asarray(np.asarray(env.base.thb, dtype=np.float32))[:, None, None]
    T = (thb + st.thp[:, j0:j1, i0:i1]) * (p / P0) ** KAPPA
    deficit = cp.maximum(_around(patch) - p, 0.0)
    p2 = p - near * (FUNNEL_BOOST - 1.0) * deficit
    T2 = T * (p2 / p) ** KAPPA                                   # the extra expansion cools it (dry adiabatically)
    es = 611.2 * cp.exp(17.67 * (T2 - 273.15) / (T2 - 29.65))
    qsat = 0.622 * es / cp.maximum(p2 - es, 1.0)
    extra = cp.maximum(st.qv[:, j0:j1, i0:i1] - qsat, 0.0)
    return 1000.0 * extra * (near > 0.0)


def _cloud(patch, win=None):
    """The patch's cloud in g/kg (cloud water, ice, snow) on its cells ``win`` (j0, j1, i0, i1; all when None), with
    the funnel a tornado's lowered pressure threshold condenses drawn in where the model's own cloud is less."""
    a = _species(patch, CLOUD_SPECIES)
    if a is None:
        return None
    if win is None:
        win = (0, a.shape[1], 0, a.shape[2])
    j0, j1, i0, i1 = win
    a = a[:, j0:j1, i0:i1]
    try:
        f = _funnel(patch, win)
    except Exception:                      # a diagnostic: never take the cloud (or the 3-D view) down with it
        f = None
    if f is not None:
        import cupy as cp
        a = cp.maximum(a, f)
    return a


def ground(f, X, Y):
    """The model's ground (m above its zero) under ground points X, Y from radar fields ``f`` (cupy, bilinear;
    NaN outside the patch), or None on a flat run."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    if getattr(f, "hgt", None) is None:
        return None
    gi = cp.asarray((X - f.x0) / f.dx - 0.5, cp.float32)
    gj = cp.asarray((Y - f.y0) / f.dx - 0.5, cp.float32)
    mi = _metal()
    if mi:
        return mi.at(f.hgt[None], np.zeros(1), gj, gi, (gi >= 0) & (gi <= f.nx - 1) & (gj >= 0) & (gj <= f.ny - 1))[0]
    v = cnd.map_coordinates(f.hgt, cp.stack([gj, gi]), order=1, mode="nearest")
    return cp.where((gi >= 0) & (gi <= f.nx - 1) & (gj >= 0) & (gj <= f.ny - 1), v, cp.nan)


LIVE_CHANNELS = ("cloud", "precip", "wu", "wv", "ww")


def _live_origin(f, patch):
    """Where the grid's west / south edge is (m) for what is read from ``patch``'s state now: the patch's own place
    now, not its radar fields' (made up to RADAR_FIELDS_EVERY s of model time ago) -- a nest that moves (the tornado
    zoom's levels re-centring, its ~10 m vortex core following the vortex every 0.5 s) was drawn where it had been."""
    if patch is not None:
        try:
            return float(patch.world_x0()), float(patch.world_y0())
        except (AttributeError, TypeError):
            pass
    return f.x0, f.y0


class _LiveGrid:
    """A grid's geometry read from its patch now, in place of its radar fields (live_grids): what the cloud, the
    precipitation and the wind -- read from the patch's state -- need to be placed and sampled."""

    def __init__(self, p):
        import cupy as cp
        env, st = p.env, p.state
        self.patch_id = p.id
        self.x0, self.y0 = float(p.world_x0()), float(p.world_y0())
        self.nz, self.ny, self.nx = (int(v) for v in st.p.shape)
        self.dx = float(env.grid.dx)
        self.z_h = env.column_device("z_h") if hasattr(env, "column_device") else cp.asarray(env.z_h, dtype=cp.float32)
        self.ztop = float(env.z_w[-1])
        self.hgt = (cp.ascontiguousarray(st.ht, dtype=cp.float32)
                    if getattr(env, "terrain", None) is not None else None)
        self.cyc = float(getattr(env, "cyc", 1.0))
        self.uc = self.vc = self.wc = None


def live_grids(fields: dict, patches: dict) -> dict:
    """For the cloud (chase mode's sky, the 3-D view's cloud): each live grid's radar fields if they are still for
    its spacing and shape, else its geometry read from the grid now (_LiveGrid).  The radar fields are made every
    20-45 s of model time, and after a regrid, a re-fit or a zoom's nests rebuilt their entries were for grids that
    are gone (or another shape) and the new grids had none: chase mode's storms vanished until the next ones."""
    out = {}
    for pid, p in (patches or {}).items():
        if _live_patch(patches, pid) is None:
            f = fields.get(pid)
            if f is not None:
                out[pid] = f                     # (being re-placed this moment: as it was)
            continue
        f = fields.get(pid)
        st = p.state
        if (f is not None and abs(float(f.dx) - float(p.env.grid.dx)) < 1e-6
                and (int(f.ny), int(f.nx)) == tuple(int(v) for v in st.p.shape[1:])):
            out[pid] = f
            continue
        try:
            out[pid] = _LiveGrid(p)
        except Exception:                        # never take the cloud down with it
            if f is not None:
                out[pid] = f
    return out


def _extent(f, patches):
    """The ground box (m) a field's data can cover: its radar fields' and its patch's now (see _live_origin)."""
    x0, y0, x1, y1 = f.x0, f.y0, f.x0 + f.nx * f.dx, f.y0 + f.ny * f.dx
    lx, ly = _live_origin(f, _live_patch(patches, f.patch_id))
    return min(x0, lx), min(y0, ly), max(x1, lx + f.nx * f.dx), max(y1, ly + f.ny * f.dx)


def chase_snapshot(fields, patches, box, wind):
    """Detach the visible channels before releasing sim.lock. None requests
    the serialized fallback when a copy would risk paging or a grid is moving."""
    from types import SimpleNamespace as N
    from . import backend
    if backend.is_cpu():
        return None
    import cupy as cp
    x0,y0,x1,y1 = box
    keep = []
    size = 0
    for pid, f in fields.items():
        ex = _extent(f, patches)
        if ex[0] > x1 or ex[2] < x0 or ex[1] > y1 or ex[3] < y0:
            continue
        p = _live_patch(patches, pid)
        if p is None:
            return None
        keep.append((pid, f, p))
        size += p.state.p.size * (20 if wind else 8) + f.nx*f.ny*4
    if size > 384*1024**2 or cp.cuda.runtime.memGetInfo()[0] < size + 768*1024**2:
        return None
    out, grids = {}, {}
    for pid, f, p in keep:
        ox, oy = _live_origin(f, p)
        z = cp.asnumpy(f.z_h) if hasattr(f.z_h,'device') else np.array(f.z_h, copy=True)
        out[pid] = N(patch_id=pid, nx=f.nx, ny=f.ny, dx=f.dx, x0=f.x0, y0=f.y0, z_h=z,
                     ztop=getattr(f,'ztop',ZTOP), hgt=f.hgt.copy() if getattr(f,'hgt',None) is not None else None)
        arrays = dict(cloud=_cloud(p), precip=_species(p, PRECIP_SPECIES))
        if wind:
            arrays.update((ch, _wind(p,ch)) for ch in ('wu','wv','ww'))
        grids[pid] = N(state=True, detached=arrays, world_x0=lambda x=ox:x, world_y0=lambda y=oy:y)
    if not backend.on_metal():               # (there the copies are in the one queue, before anything the model does next)
        cp.cuda.get_current_stream().synchronize()
    return out, grids


# Between two model levels far apart (100-400 m on a parent nest) a plain blend in g/kg stretches each level's cloud
# almost to the next level (a tenth of a dense cloud's water is still opaque): a leaning funnel or wall cloud became a
# staircase of flat floors and lids at the model's levels.  _outlines moves the cloud's outline from one level's to
# the next's instead (the outlines' signed distances blended: shape-based interpolation, Raya and Udupa 1990).  It
# only ever takes away from the plain blend, never below the lower of the two levels' own values, and only where
# exactly one of the two has cloud.  Nothing is taken where a level's cloud does not overlap the next's (a rope
# leaning by more than its width stays the plain blend), nor far from an outline (flat bases and tops).
OUTLINE_CUT = 0.03               # g/kg: the outline of a level's cloud
OUTLINE_GAP = 1.5                # only between levels further apart than this many of the volume's own
_OUTLINE_SRC = r"""
#define R 8
#define AT(l,j,i) ((size_t)(l)*ny*nx + (size_t)(j)*nx + (i))
__device__ inline float ss(float a, float b, float x) {
    float t = fminf(1.0f, fmaxf(0.0f, (x - a) / (b - a))); return t * t * (3.0f - 2.0f * t);
}
#define CELL int n = blockIdx.x * blockDim.x + threadIdx.x; if (n >= nl * ny * nx) return; \
    int i = n % nx, j = (n / nx) % ny, l = n / (nx * ny);
// each cell's distance along x to the nearest cloud (low 4 bits) and the nearest clear air (high), at most R + 1
extern "C" __global__ void along(const float* q, unsigned char* h, int nl, int ny, int nx, float cut) {
    CELL
    int in = R + 1, out = R + 1;
    for (int k = -R; k <= R; k++) {
        int x = min(nx - 1, max(0, i + k)), d = abs(k);
        if (q[AT(l,j,x)] > cut) in = min(in, d); else out = min(out, d);
    }
    h[n] = (unsigned char)(in | (out << 4));
}
// the signed distance (cells, + inside) to the level's outline
extern "C" __global__ void across(const float* q, const unsigned char* h, float* d, int nl, int ny, int nx, float cut) {
    CELL
    bool c = q[n] > cut;
    int m = R * R;
    for (int k = -R; k <= R; k++) {
        int v = h[AT(l, min(ny - 1, max(0, j + k)), i)], a = c ? v >> 4 : v & 15;
        m = min(m, a * a + k * k);
    }
    d[n] = (c ? 1.0f : -1.0f) * (sqrtf((float)m) - 0.5f);
}
// how well two neighbouring levels' clouds overlap (0 .. 1)
extern "C" __global__ void overlap(const float* q, const float* d, float* s, int nl, int ny, int nx, float cut) {
    CELL
    size_t u = (size_t)n + (size_t)ny * nx;
    s[n] = ss(0.5f, 2.5f, fminf(d[n], d[u])) * ss(cut, 0.2f, fminf(q[n], q[u]));
}
// ... carried a cell further through one level's own cloud
extern "C" __global__ void spread(const float* d, const float* s, float* o, int nl, int ny, int nx, int up) {
    CELL
    float m = s[n];
    if (d[(size_t)n + (size_t)up * ny * nx] > 0.0f)
        for (int b = max(0, j - 1); b <= min(ny - 1, j + 1); b++)
            for (int a = max(0, i - 1); a <= min(nx - 1, i + 1); a++) m = fmaxf(m, s[AT(l,b,a)]);
    o[n] = m;
}
// K: the level (from the first of q's) of each point of v; per column where kc is 1, else the same for all
extern "C" __global__ void cut_to(float* v, const float* K, int kc, const float* q, const float* d, const float* s0,
                                  const float* s1, int nl, int ny, int nx, int nq) {
    CELL
    float k = K[kc ? n : l];
    if (!(k > 0.0f && k < (float)(nq - 1)) || !(v[n] > 0.0f)) return;
    int b = min(nq - 2, (int)k);
    float f = k - b;
    size_t p = AT(b,j,i), u = p + (size_t)ny * nx;
    float da = d[p], db = d[u];
    if ((da > 0.0f) == (db > 0.0f)) return;
    float lo = fminf(fminf(q[p], q[u]), v[n]);
    float w = (da > 0.0f ? s0[p] : s1[p]) * (1.0f - ss(0.6f * R, 0.95f * R, fminf(fabsf(da), fabsf(db))));
    v[n] = lo + (v[n] - lo) * (1.0f - w * (1.0f - ss(-0.75f, 0.75f, da + (db - da) * f)));
}
"""


_OUTLINE_MOD: dict = {}


def _outlines(v, a, K, J, I, zh, zv):
    """The cloud ``v`` (nz, ny, nx; g/kg, the plain blend) of levels ``a`` at the level coordinates ``K`` (a 1-D or
    3-D array), J, I (2-D): its outline carried from level to level (see above).  In place; ``v`` itself is returned."""
    from . import backend
    if backend.is_cpu() or len(zv) < 2 or len(zh) < 2:
        return v
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    gap = np.nonzero((np.diff(zh) > OUTLINE_GAP * (zv[1] - zv[0])) & (zh[:-1] < zv[-1]))[0]
    if not len(gap):
        return v
    l0, l1 = int(gap[0]), int(gap[-1]) + 1                   # the levels on either side of the wide gaps
    mi = _metal()
    if not mi:                                               # (on Metal the answer costs more than the levels without cloud)
        has = np.nonzero(cp.asnumpy(cp.asarray(a[l0:l1 + 1]).max(axis=(1, 2)) > OUTLINE_CUT))[0]
        if not len(has):
            return v
        l0, l1 = max(l0, l0 + int(has[0]) - 1), min(l1, l0 + int(has[-1]) + 1)
    nq, (ny, nx) = l1 - l0 + 1, J.shape
    if nq < 2:
        return v
    if mi:
        q = mi.at(a[l0:l1 + 1], np.arange(nq), J, I)
    else:
        L = cp.broadcast_to(cp.arange(nq, dtype=cp.float32)[:, None, None], (nq, ny, nx))
        q = cnd.map_coordinates(cp.asarray(a[l0:l1 + 1], dtype=cp.float32),
                                cp.stack([L, cp.broadcast_to(cp.asarray(J, cp.float32), L.shape),
                                          cp.broadcast_to(cp.asarray(I, cp.float32), L.shape)]), order=1, mode="nearest")
    if backend.on_metal():                                   # (its CuPy stand-in would compile and keep one a call)
        mod = _OUTLINE_MOD.get("m") or _OUTLINE_MOD.setdefault("m", cp.RawModule(code=_OUTLINE_SRC))
    else:
        mod = cp.RawModule(code=_OUTLINE_SRC)                # (CuPy keeps the compiled module)
    def run(name, nl, *args):
        n = nl * ny * nx
        mod.get_function(name)(((n + 255) // 256,), (256,), args)
    i32, cut = np.int32, np.float32(OUTLINE_CUT)
    dims = lambda nl: (i32(nl), i32(ny), i32(nx))
    h, d = cp.empty(q.shape, cp.uint8), cp.empty(q.shape, cp.float32)
    run("along", nq, q, h, *dims(nq), cut)
    run("across", nq, q, h, d, *dims(nq), cut)
    s = cp.empty((nq - 1, ny, nx), cp.float32)
    run("overlap", nq - 1, q, d, s, *dims(nq - 1), cut)
    sides, spare = [], cp.empty_like(s)
    for up in (0, 1):
        x, y = s.copy(), spare
        for _ in range(8):
            run("spread", nq - 1, d, x, y, *dims(nq - 1), i32(up))
            x, y = y, x
        sides.append(x)
        spare = y
    v, K = cp.ascontiguousarray(v, dtype=cp.float32), cp.ascontiguousarray(cp.asarray(K, dtype=cp.float32) - l0)
    run("cut_to", len(zv), v, K, i32(K.ndim == 3), q, d, *sides, *dims(len(zv)), i32(nq))
    return v


def _sample(f, name: str, X, Y, zv, patch=None, shared: dict | None = None, part: bool = False):
    """``name`` of radar fields ``f`` at ground points X, Y (2-D, m) and heights zv (m): trilinear, NaN outside.
    The cloud's "cloud" / "precip" (and the wind) come from the patch's state, placed where the patch is now.
    ``shared``: a dict for several names of the same fields at the same points: where the points lie is worked out once.
    ``part`` (Metal, _lay): only the part of X, Y the fields reach: (its rows and columns, the values there)."""
    if getattr(f, "replay", False):           # a chase replay's recorded grid (chaserec._Grid)
        v = f.sample(name, X, Y, zv)
        return v if not part or v is None else (None, v)
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    if getattr(patch, "detached", None) is not None:
        a = patch.detached[name]
    elif name == "dbz":
        a = f.dbz
    elif name == "w":
        a = f.wc
    elif name in ("cloud", "precip"):
        a = (_cloud(patch) if name == "cloud" else _species(patch, PRECIP_SPECIES)) if patch is not None else None
        if a is None:
            return None
    elif name in ("wu", "wv", "ww"):
        # the wind, ground-relative: the patch's state now (the cloud's own moment), else the radar fields'
        a = _wind(patch, name) if patch is not None else {"wu": f.uc, "wv": f.vc, "ww": f.wc}[name]
    else:
        a = getattr(f, "cyc", 1.0) * (cp.gradient(f.vc, f.dx, axis=2) - cp.gradient(f.uc, f.dx, axis=1))
    if a is None:                 # (a grid read from its patch, which has no state this moment: none of it now)
        return None
    zh = np.asarray(cp.asnumpy(f.z_h) if hasattr(f.z_h, "device") else f.z_h, np.float64)
    ox, oy = _live_origin(f, patch) if name in LIVE_CHANNELS and patch is not None else (f.x0, f.y0)
    key = (float(ox), float(oy), a.shape[-3:])
    if shared is None or key not in shared:
        at = _sample_points(f, X, Y, zv, zh, ox, oy, a.shape)
        if shared is not None:
            shared[key] = at
    else:
        at = shared[key]
    if at is None:
        return None
    region, gj, gi, gk, coords, ok = at
    mi = _metal()
    if mi:
        v = mi.at(a, coords[0], gj, gi, ok, coords[1])
        if name == "cloud":
            v = _outlines(v, a, gk, gj, gi, zh, zv)
        if part:
            return region, v
        return v if X.shape == gi.shape else mi.lay(None, v, (len(zv), *X.shape), region)
    v = cnd.map_coordinates(cp.asarray(a, dtype=cp.float32), coords, order=1, mode="nearest")
    if name == "cloud":
        v = _outlines(v, a, gk, gj, gi, zh, zv)
    sampled = cp.where(ok, v, cp.nan)
    if X.shape == gi.shape:
        return sampled
    result = cp.full((len(zv), *X.shape), cp.nan, dtype=sampled.dtype)
    result[(slice(None),*region)] = sampled
    return result


def _sample_points(f, X, Y, zv, zh, ox, oy, shape):
    """Where _sample's points lie in a grid of ``shape`` with its corner at ox, oy: (the part of X, Y inside it, their
    grid coordinates j, i (host) and k (1-D, host; 3-D over terrain), all three on the GPU, which points are in it), or
    None: none are."""
    import cupy as cp
    gi = (X - ox) / f.dx - 0.5
    gj = (Y - oy) / f.dx - 0.5
    # to the outer cells' edges, not their middles: an inset's first and last points lie on those middles, and a moving
    # grid's rounding (-1e-12 of a cell) put a whole side of it outside, a gap in the cloud there that came and went
    inside = (gi >= -0.5) & (gi <= shape[-1] - 0.5) & (gj >= -0.5) & (gj <= shape[-2] - 0.5)
    if not inside.any():
        return None
    # Regular meshgrids: don't interpolate a tiny inset over the entire sky.
    rows, cols = np.where(inside)
    region = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
    X,Y,gi,gj,inside = (a0[region] for a0 in (X,Y,gi,gj,inside))
    nz, (ny, nx) = len(zv), X.shape
    hg = ground(f, X, Y)
    mi = _metal()
    if mi:                        # (metal_interp.at's K, the rest of its rounding and its points)
        gj, gi, inside = (cp.asarray(g.astype(t)) for g, t in ((gj, np.float32), (gi, np.float32), (inside, np.uint8)))
        if hg is None:
            K, rest = np.interp(zv, zh, np.arange(len(zh), dtype=np.float64), left=0.0, right=np.nan), None
        else:
            K, rest = mi.levels(hg, zv, zh, f.ztop)
        return region, gj, gi, K, (K, rest), inside[None]
    if hg is None:
        gk = np.interp(zv, zh, np.arange(len(zh), dtype=np.float64), left=0.0, right=np.nan)
        K = cp.broadcast_to(cp.asarray(gk.astype(np.float32))[:, None, None], (nz, ny, nx))
    else:                         # over terrain: each column's levels squeezed over its ground (as sample_sweep)
        h = (cp.asarray(zv, cp.float32)[:, None, None] - hg[None]) / (1.0 - hg[None] / f.ztop)
        K = cp.interp(h.ravel(), cp.asarray(zh, cp.float32), cp.arange(len(zh), dtype=cp.float32),
                      left=0.0, right=cp.nan).reshape(nz, ny, nx)
        gk = K = cp.where(h < 0, cp.nan, K)
    J, I = (cp.broadcast_to(cp.asarray(g.astype(np.float32))[None], (nz, ny, nx)) for g in (gj, gi))
    return (region, gj, gi, gk, cp.stack([cp.nan_to_num(K, nan=0.0), J, I]),
            cp.asarray(inside)[None] & ~cp.isnan(K))


def _lay(best, f, name, X, Y, zv, patch, shared, larger):
    """On Metal: ``best`` (None: nothing yet) with ``name`` of ``f`` (_sample) laid on it, the larger of the two or all of it."""
    got = _sample(f, name, X, Y, zv, patch, shared, part=True)
    return best if got is None else _metal().lay(best, got[1], (len(zv), *X.shape), got[0], larger)


def _wind(patch, name):
    """The patch's ground-relative wind now on its mass points: "wu" east, "wv" north (+ the grid's motion), "ww" up."""
    st = patch.state
    if name == "ww":
        return 0.5 * (st.w[:-1] + st.w[1:])
    mx, my = patch.env.motion
    if name == "wu":
        return 0.5 * (st.u[:, :, :-1] + st.u[:, :, 1:]) + mx
    return 0.5 * (st.v[:, :-1, :] + st.v[:, 1:, :]) + my


def _wind_codes(fields, patches, box, nx, ny, ztop, nz):
    """The wind (WIND_STRIDE) under a grid of nx, ny, nz points over box to ztop: (bytes, [nx, ny, nz]) of the coarser
    grid, the finest field holding each point (a coarse grid's wind would smear a nest's vortex), calm elsewhere."""
    import cupy as cp
    x0, y0, x1, y1 = box
    wx, wy, wz = (max(2, int(math.ceil(n / WIND_STRIDE))) for n in (nx, ny, nz))
    xs = x0 + (np.arange(wx) + 0.5) * (x1 - x0) / wx
    ys = y0 + (np.arange(wy) + 0.5) * (y1 - y0) / wy
    X, Y = np.meshgrid(xs, ys)
    zv = (np.arange(wz) + 0.5) * ztop / wz
    mi = _metal()
    best = [cp.full((wz, wy, wx), cp.nan, cp.float32) for _ in range(3)]
    for f in sorted(fields, key=lambda f: -f.dx):                  # coarse first: the finer ones overwrite
        ex = _extent(f, patches)
        if ex[0] > x1 or ex[2] < x0 or ex[1] > y1 or ex[3] < y0:
            continue
        p = _live_patch(patches, f.patch_id)
        shared: dict = {}
        for c, ch in enumerate(("wu", "wv", "ww")):
            if mi:
                best[c] = _lay(best[c], f, ch, X, Y, zv, p, shared, False)
                continue
            v = _sample(f, ch, X, Y, zv, p)
            if v is not None:
                best[c] = cp.where(cp.isnan(v), best[c], v)
    if mi:
        return _bytes(mi.codes(best, WIND_SCALE, 128.0, none=128)), [wx, wy, wz]
    codes = [cp.where(cp.isnan(b), 128, cp.clip(cp.rint(b * WIND_SCALE + 128.0), 1, 255)).astype(cp.uint8) for b in best]
    return cp.asnumpy(cp.stack(codes, axis=-1)).tobytes(), [wx, wy, wz]


def _live_field(patch, name: str, win):
    """``name`` on the patch's mass points in its local cells ``win`` (j0, j1, i0, i1), from its state now."""
    import cupy as cp
    st = patch.state
    j0, j1, i0, i1 = win
    if name == "cloud":
        return _cloud(patch, win)
    if name == "precip":
        a = _species(patch, PRECIP_SPECIES)
        return None if a is None else a[:, j0:j1, i0:i1]
    if name == "w":
        return 0.5 * (st.w[:-1, j0:j1, i0:i1] + st.w[1:, j0:j1, i0:i1])
    if name == "pp":                  # from each level's mean over the window: the vortex's own drop, in hPa
        p = st.p[:, j0:j1, i0:i1].astype(cp.float32)
        return (p - p.mean(axis=(1, 2), keepdims=True)) / 100.0
    if name == "zeta":
        dx = patch.env.grid.dx
        u = 0.5 * (st.u[:, j0:j1, i0:i1] + st.u[:, j0:j1, i0 + 1:i1 + 1])
        v = 0.5 * (st.v[:, j0:j1, i0:i1] + st.v[:, j0 + 1:j1 + 1, i0:i1])
        return getattr(patch.env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1))
    raise ValueError(f"the tornado view has no field {name!r}")


def extract_live(patches, box, name: str = "cloud", ztop: float = 6000.0) -> bytes | None:
    """Like extract, from the patches' (and nests') state now instead of the radar fields, the finest grid wherever
    one holds a point (not the largest value: a coarse grid's smoothed vortex would hide the fine one's), on
    LIVE_NZ levels from the ground to ztop m (heights above the ground, the model's levels as if flat)."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    if name not in FIELDS or name == "dbz":
        raise ValueError(f"the tornado view has no field {name!r}")
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    hold = [p for p in patches if p.state is not None
            and p.world_x0() < x1 and p.world_x0() + p.rect.nx * p.env.grid.dx > x0
            and p.world_y0() < y1 and p.world_y0() + p.rect.ny * p.env.grid.dx > y0]
    if not hold:
        return None
    hold.sort(key=lambda p: -p.env.grid.dx)                  # coarse first: the finer ones overwrite
    res = max(min(p.env.grid.dx for p in hold) / 2.0, max(x1 - x0, y1 - y0) / MAX_SIDE)
    nx = max(2, int(math.ceil((x1 - x0) / res)))
    ny = max(2, int(math.ceil((y1 - y0) / res)))
    zv = (np.arange(LIVE_NZ) + 0.5) * ztop / LIVE_NZ
    channels = ("cloud", "precip") if name == "cloud" else (name,)
    best = _live_sample(hold, (x0, y0, x1, y1), nx, ny, zv, channels)
    if best is None:
        return None
    scale, offset, units = FIELDS[name]
    data = _live_codes(best, name, ny, nx)
    # the grids finer than the box's points (a tornado zoom's ~10 m vortex core in its 4 km box, 20 m apart) also at
    # their own spacing, as insets (volume.js nested()), finest first
    insets = []
    for q in sorted((q for q in hold if q.env.grid.dx < 0.7 * res), key=lambda q: q.env.grid.dx)[:INSET_MAX]:
        d = q.env.grid.dx
        ib = (max(x0, q.world_x0()), max(y0, q.world_y0()),
              min(x1, q.world_x0() + q.rect.nx * d), min(y1, q.world_y0() + q.rect.ny * d))
        w, h = ib[2] - ib[0], ib[3] - ib[1]
        r = max(d, max(w, h) / INSET_SIDE)
        if r >= 0.7 * res or min(w, h) < 3 * r:
            continue
        inx, iny = max(2, int(math.ceil(w / r))), max(2, int(math.ceil(h / r)))
        sub = [g for g in hold if g.env.grid.dx <= d]          # this grid and any finer inside it
        ib_best = _live_sample(sub, ib, inx, iny, zv, channels)
        if ib_best is None:
            continue
        insets.append(({"box": list(ib), "nx": inx, "ny": iny, "nz": LIVE_NZ, "ztop": ztop, "dx": d},
                       cp.asnumpy(_live_codes(ib_best, name, iny, inx)).tobytes()))
    head = {"field": name, "units": units, "nx": nx, "ny": ny, "nz": LIVE_NZ, "box": [x0, y0, x1, y1],
            "ztop": ztop, "scale": scale, "offset": offset, "channels": len(channels), "ground": False,
            "live": True, "dx": min(p.env.grid.dx for p in hold)}
    return _pack(name, head, cp.asnumpy(data).tobytes(), insets)


def _live_sample(hold, box, nx: int, ny: int, zv, channels):
    """extract_live's points: (channels) x (nz, ny, nx) on an nx x ny grid over ``box`` (m), the finest of ``hold``
    (sorted coarse first) wherever one holds a point; None when none does."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    x0, y0, x1, y1 = box
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    X, Y = np.meshgrid(xs, ys)
    best = [None] * len(channels)
    for p in hold:
        dx = p.env.grid.dx
        gi = (X - p.world_x0()) / dx - 0.5                   # mass points of the whole patch
        gj = (Y - p.world_y0()) / dx - 0.5
        inside = (gi >= 0) & (gi <= p.rect.nx - 1) & (gj >= 0) & (gj <= p.rect.ny - 1)
        if not inside.any():
            continue
        # only the patch's cells under the box (+1 for the stencils and the interpolation)
        i0 = max(0, int(math.floor(gi[inside].min())) - 1)
        i1 = min(p.rect.nx, int(math.ceil(gi[inside].max())) + 2)
        j0 = max(0, int(math.floor(gj[inside].min())) - 1)
        j1 = min(p.rect.ny, int(math.ceil(gj[inside].max())) + 2)
        gk =np.interp(zv, np.asarray(p.env.z_h, np.float64), np.arange(len(p.env.z_h), dtype=np.float64),
                       left=0.0, right=np.nan)
        nz = len(zv)
        K = np.broadcast_to(gk[:, None, None], (nz, ny, nx))
        J = np.broadcast_to((gj - j0)[None], (nz, ny, nx))
        I = np.broadcast_to((gi - i0)[None], (nz, ny, nx))
        coords = cp.asarray(np.stack([np.nan_to_num(K, nan=0.0), J, I]), dtype=cp.float32)
        ok = cp.asarray(inside[None] & ~np.isnan(K))
        for c, ch in enumerate(channels):
            a = _live_field(p, ch, (j0, j1, i0, i1))
            if a is None:
                continue
            v = cnd.map_coordinates(a.astype(cp.float32), coords, order=1, mode="nearest")
            prev = best[c] if best[c] is not None else cp.full((nz, ny, nx), cp.nan, cp.float32)
            best[c] = cp.where(ok, v, prev)
    return None if best[0] is None else best


def _live_codes(best, name: str, ny: int, nx: int):
    """extract_live's points as the field's codes, channels last (device)."""
    import cupy as cp
    scale, offset, _ = FIELDS[name]
    codes = []
    for b in best:
        if b is None:
            codes.append(cp.zeros((LIVE_NZ, ny, nx), cp.uint8))
        elif name == "cloud":
            codes.append(cp.where(cp.isnan(b) | (b < 1e-3), 0, cp.clip(cp.rint(
                (cp.log10(cp.maximum(b, 1e-3)) + 3.0) * scale + 1.0), 1, 255)).astype(cp.uint8))
        else:
            codes.append(cp.where(cp.isnan(b), 0, cp.clip(cp.rint(b * scale + offset), 1, 255)).astype(cp.uint8))
    return cp.stack(codes, axis=-1) if len(codes) > 1 else codes[0]


def _points(side, r):
    """How many points ``r`` m apart a ``side`` (m) takes: a moving grid's rounding is not one more."""
    return max(2, int(math.ceil(side / r - 1e-3)))


def _plan_insets(entries, box, res, crop=False, limit=INSET_SIDE, count=INSET_MAX):
    """The insets of the box: of ``entries`` [(key, x0, y0, x1, y1, dx) m], the finest (up to count) finer
    than the box's spacing ``res`` that overlap it, finest first, each its overlap with the box at its own
    spacing (or limit points a side): [(key, (x0, y0, x1, y1), spacing, nx, ny)].  ``crop``: a nest too wide
    for limit points at its own spacing is cut down to its middle limit points instead of thinned
    (chase mode's 100 km box took a tornado zoom's whole 37 m nest at 72 m, which thinned the funnel; the nest
    is centred on the tornado, and its parent nest covers the rest)."""
    x0, y0, x1, y1 = box
    out = []
    for key, a, b, c, d, dx in sorted(entries, key=lambda e: e[5]):
        if dx >= 0.7 * res or a >= x1 or c <= x0 or b >= y1 or d <= y0:
            continue
        if crop:
            half = limit * dx / 2
            mx, my = (a + c) / 2, (b + d) / 2
            a, b, c, d = max(a, mx - half), max(b, my - half), min(c, mx + half), min(d, my + half)
            if a >= x1 or c <= x0 or b >= y1 or d <= y0:
                continue
        ib = (max(x0, a), max(y0, b), min(x1, c), min(y1, d))
        w, h = ib[2] - ib[0], ib[3] - ib[1]
        r = max(dx, max(w, h) / limit)
        if r >= 0.7 * res or min(w, h) < 3 * r:
            continue
        out.append((key, ib, r, _points(w, r), _points(h, r)))
        if len(out) >= count:
            break
    return out


def _bytes(a):
    """The bytes of a GPU array; on Metal the array itself, for _pack to wait for them all at once."""
    import cupy as cp
    return a if _metal() else cp.asnumpy(a).tobytes()


def _pack(name, head: dict, main, insets, winds=b"") -> bytes:
    """Header (with the insets' boxes, sizes and levels) then the box's points, its ground, the insets' points (and,
    with the wind, the box's wind and each inset's).  ``main``, ``winds``: bytes, or on Metal lists of _bytes."""
    head["insets"] = [m for m, _ in insets]
    hb = json.dumps(head).encode()
    if isinstance(main, list):
        import cupy as cp
        parts = [*main, *(d for _, d in insets), *winds]
        return b"".join([struct.pack("<I", len(hb)), hb, *(cp.asnumpy(d) for d in parts)])
    return struct.pack("<I", len(hb)) + hb + main + b"".join(d for _, d in insets) + winds


def _stack(codes):
    import cupy as cp
    return _bytes(cp.stack(codes, axis=-1) if len(codes) > 1 else codes[0])


def _insets_live(fields, box, name, res, patches, winds=None, limit=INSET_SIDE, count=INSET_MAX):
    """The live insets (_plan_insets) from the radar fields of the nests (and their patches' cloud); ``winds`` (a
    list): each one's wind (_wind_codes) appended to it, its size in the inset's "wind" -- chase mode's, whose
    nests are cropped to their own spacing (_plan_insets crop)."""
    import cupy as cp
    by = {f.patch_id: f for f in fields.values()}
    # each nest where its cloud is now (_live_origin): the vortex core moves every 0.5 s, its fields every 20 s
    ent = []
    for f in fields.values():
        lx, ly = _live_origin(f, _live_patch(patches, f.patch_id))
        ent.append((f.patch_id, lx, ly, lx + f.nx * f.dx, ly + f.ny * f.dx, f.dx))
    channels = ("cloud", "precip") if name == "cloud" else (name,)
    mi = _metal()
    out = []
    for key, ib, r, nx, ny in _plan_insets(ent, box, res, crop=winds is not None, limit=limit, count=count):
        if winds is not None:
            ztop_, nz_ = levels_for(by[key].dx)
            wb, wd = _wind_codes(list(fields.values()), patches, ib, nx, ny, ztop_, nz_)
            winds.append((wd, wb))
        f = by[key]
        ztop, nz = levels_for(f.dx)
        xs = ib[0] + (np.arange(nx) + 0.5) * (ib[2] - ib[0]) / nx
        ys = ib[1] + (np.arange(ny) + 0.5) * (ib[3] - ib[1]) / ny
        X, Y = np.meshgrid(xs, ys)
        zv = (np.arange(nz) + 0.5) * ztop / nz
        codes, shared = [], {}
        for ch in channels:
            if mi:
                codes.append(_lay(None, f, ch, X, Y, zv, _live_patch(patches, f.patch_id), shared, False))
                continue
            v = _sample(f, ch, X, Y, zv, _live_patch(patches, f.patch_id))
            codes.append(_code(ch, v) if v is not None else cp.zeros((nz, ny, nx), cp.uint8))
        meta = {"box": list(ib), "nx": nx, "ny": ny, "nz": nz, "ztop": ztop, "dx": f.dx}
        if winds is not None:
            meta["wind"] = winds[-1][0]
        out.append((meta, _bytes(_codes(name, codes, (nz, ny, nx))) if mi else _stack(codes)))
    return out


def extract(fields: dict, box, name: str = "dbz", patches: dict | None = None, wind: bool = False,
            t: float | None = None, drift=None, max_side: int = MAX_SIDE, nz: int = NZ,
            insets: bool = True, sky=None, inset_side=INSET_SIDE, inset_count=INSET_MAX) -> bytes | None:
    """The volume of ``name`` in box (x0, y0, x1, y1, ground m) from the run's radar fields (and, for "cloud",
    ``patches``: the patches by id): a JSON header (dims, box, heights, scale, channels) then nz * ny * nx points
    (x fastest) of ``channels`` bytes.  None if no patch overlaps the box.  ``wind``: the wind too (_wind_codes;
    the header's "wind": its size, scale), with the model time t s and the storm's motion ``drift`` (m/s) in the
    header.  ``max_side``, ``nz``:
    the grid's points along the longer side and its levels; ``insets`` False: no nests (chase mode's far cloud,
    extract_far), and no grid finer than the box's own spacing read (its parent has the cloud at that scale).
    ``sky``: for "cloud", a callable (X, Y, heights) -> (nz, ny, nx) g/kg or None, the cloud outside the storms (a
    dynamic dryline's cumulus: sim.dryline_sky) laid under the patches' own -- with it a box no patch reaches still
    gets a volume."""
    import cupy as cp
    if name not in FIELDS:
        raise ValueError(f"unknown field {name!r}")
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    dxmin = min((f.dx for f in fields.values()), default=1000.0)
    res = max(dxmin, max(x1 - x0, y1 - y0) / max_side)
    nx = max(2, int(math.ceil((x1 - x0) / res)))
    ny = max(2, int(math.ceil((y1 - y0) / res)))
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    X, Y = np.meshgrid(xs, ys)
    zv = (np.arange(nz) + 0.5) * ZTOP / nz
    channels = ("cloud", "precip") if name == "cloud" else (name,)
    best = [None] * len(channels)
    gnd = None
    coarsest = max((f.dx for f in fields.values()), default=1000.0)
    mi = _metal()
    for f in fields.values():
        ex = _extent(f, patches)
        if ex[0] > x1 or ex[2] < x0 or ex[1] > y1 or ex[3] < y0:
            continue
        if not insets and f.dx < min(res / 4.0, coarsest):
            continue                          # a fine nest seen from far: its parent's grid shows it
        g = ground(f, X, Y)
        if g is not None:
            gnd = g if gnd is None else cp.fmax(gnd, g) if not mi else mi.lay(gnd[None], g[None], (1, ny, nx))[0]
        p = _live_patch(patches, f.patch_id)
        shared: dict = {}
        for c, ch in enumerate(channels):
            if mi:
                best[c] = _lay(best[c], f, ch, X, Y, zv, p, shared, True)
                continue
            v = _sample(f, ch, X, Y, zv, p)
            if v is None:
                continue
            best[c] = v if best[c] is None else cp.fmax(best[c], v)
    if sky is not None and name == "cloud":
        try:
            cu = sky(X, Y, zv)
        except Exception:                      # never take the cloud down with it
            cu = None
        if cu is not None:
            cu = cp.asarray(cu)
            best[0] = cu if best[0] is None else cp.fmax(best[0], cu)
    if best[0] is None:
        return None
    scale, offset, units = FIELDS[name]
    codes = []
    for b in best if not mi else ():
        if b is None:
            codes.append(cp.zeros((nz, ny, nx), cp.uint8))
            continue
        if name == "cloud":                   # log-coded; nothing below 0.001 g/kg
            code = cp.where(cp.isnan(b) | (b < 1e-3), 0,
                            cp.clip(cp.rint((cp.log10(cp.maximum(b, 1e-3)) + 3.0) * scale + 1.0), 1, 255))
        else:
            code = cp.where(cp.isnan(b), 0, cp.clip(cp.rint(b * scale + offset), 1, 255))
        codes.append(code.astype(cp.uint8))
    data = _codes(name, best, (nz, ny, nx)) if mi else cp.stack(codes, axis=-1) if len(codes) > 1 else codes[0]
    head = {"field": name, "units": units, "nx": nx, "ny": ny, "nz": nz, "box": [x0, y0, x1, y1],
            "ztop": ZTOP, "scale": scale, "offset": offset, "channels": len(best), "ground": gnd is not None}
    if mi:
        main = [data] + ([mi.ground(gnd)] if gnd is not None else [])
    else:
        main = cp.asnumpy(data).tobytes()
    if gnd is not None and not mi:          # then the ground under each point, uint16 m above the model's zero
        main += cp.asnumpy(cp.clip(cp.rint(cp.nan_to_num(gnd, nan=0.0)), 0, 65535).astype(cp.uint16)).tobytes()
    if not insets:
        return _pack(name, head, main, [])
    if not wind:
        return _pack(name, head, main, _insets_live(fields, (x0, y0, x1, y1), name, res, patches))
    wb, wd = _wind_codes(list(fields.values()), patches, (x0, y0, x1, y1), nx, ny, ZTOP, nz)
    iw: list = []
    insets = _insets_live(fields, (x0, y0, x1, y1), name, res, patches, iw, inset_side, inset_count)
    head.update({"wind": {"dims": wd, "scale": WIND_SCALE, "offset": 128.0}, "t": t,
                 "drift": list(drift or (0.0, 0.0))})
    return _pack(name, head, main, insets, [wb, *(b for _, b in iw)] if mi else wb + b"".join(b for _, b in iw))


# ---------------------------------------------------------------- the history (the page's 3-D replay)
# Every radar frame (at most every HISTORY_EVERY s of model time) the run keeps each patch's volume on an even grid
# (HISTORY_SIDE points a side at most, the NZ levels to ZTOP), coded as the page gets it, in run_dir/vol3d/
# t<seconds>.npz; extract_past cuts a box out of the one nearest a time like extract does from the live fields.
HISTORY_EVERY = 60.0             # s of model time
HISTORY_SIDE = 256               # points along a patch's longer side
HISTORY_MAX_MB = 1500            # a run's snapshots past this: kept half as often (sim._vol_history)
HISTORY_CHANNELS = ("dbz", "w", "zeta", "cloud", "precip")
_PAST: dict = {}                 # path -> the loaded snapshot (a few, newest used last)


def _codes(name, channels, shape):
    """On Metal: the channels (or None: nothing there) of ``name``'s volume as bytes, a point's side by side."""
    import cupy as cp
    scale, offset, _ = FIELDS[name]
    if all(b is None for b in channels):
        return cp.zeros((*shape, len(channels)) if len(channels) > 1 else shape, cp.uint8)
    return _metal().codes(channels, scale, offset, logs=name == "cloud")


def _code(name, b):
    import cupy as cp
    if _metal() and isinstance(b, cp.ndarray):
        return _codes("cloud" if name == "precip" else name, [b], b.shape)
    if name in ("cloud", "precip"):
        scale = FIELDS["cloud"][0]
        return cp.where(cp.isnan(b) | (b < 1e-3), 0,
                        cp.clip(cp.rint((cp.log10(cp.maximum(b, 1e-3)) + 3.0) * scale + 1.0), 1, 255)).astype(cp.uint8)
    scale, offset, _ = FIELDS[name]
    return cp.where(cp.isnan(b), 0, cp.clip(cp.rint(b * scale + offset), 1, 255)).astype(cp.uint8)


def snapshot(fields: dict, patches: dict | None = None) -> dict:
    """The volumes of every patch's radar fields (and, for the cloud, ``patches``' state) now, ready
    for save_snapshot (numpy arrays, and CuPy ones of its own still on the GPU, so the run need not wait for them): per patch "<k>_meta" (first point x, y m, spacing m, nx, ny, top m, levels) and "<k>_<channel>"
    (levels, ny, nx) uint8 codes (levels_for: fine nests on finer levels low down), "<k>_ground" uint16 m over
    terrain."""
    import cupy as cp
    out = {}
    for k, f in enumerate(fields.values()):
        ztop, nz = levels_for(f.dx)
        zv = (np.arange(nz) + 0.5) * ztop / nz
        s = max(1, int(math.ceil(max(f.nx, f.ny) / HISTORY_SIDE)))
        nx, ny = (f.nx + s - 1) // s, (f.ny + s - 1) // s
        xs = f.x0 + (np.arange(nx) * s + 0.5) * f.dx
        ys = f.y0 + (np.arange(ny) * s + 0.5) * f.dx
        X, Y = np.meshgrid(xs, ys)
        p = _live_patch(patches, f.patch_id)
        out[f"{k}_meta"] = np.array([xs[0], ys[0], s * f.dx, nx, ny, ztop, nz], np.float64)
        shared = {}
        for ch in HISTORY_CHANNELS:
            v = _sample(f, ch, X, Y, zv, p, shared)
            out[f"{k}_{ch}"] = (_code(ch, v) if v is not None else np.zeros((nz, ny, nx), np.uint8))
        g = ground(f, X, Y)
        if g is not None:
            out[f"{k}_ground"] = cp.clip(cp.rint(cp.nan_to_num(g, nan=0.0)), 0, 65535).astype(cp.uint16)
    return out


def save_snapshot(folder, t: float, snap: dict) -> int:
    """Write a snapshot (snapshot()) of model time t s to folder/t<s>.npz (written aside, then renamed); its bytes."""
    import os
    from pathlib import Path
    for k in list(snap):                       # off the GPU (and its copy let go) one at a time
        if not isinstance(snap[k], np.ndarray):
            import cupy as cp
            snap[k] = cp.asnumpy(snap[k])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"t{int(round(t)):07d}.npz"
    tmp = folder / (".part_" + name)
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **snap)
    os.replace(tmp, folder / name)
    return (folder / name).stat().st_size


def history_times(folder) -> list:
    """Model times (s) of the snapshots in folder, oldest first."""
    from pathlib import Path
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(int(p.stem[1:]) for p in folder.glob("t*.npz") if p.stem[1:].isdigit())


def _load(path):
    if path in _PAST:
        d = _PAST.pop(path)
    else:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        while len(_PAST) >= 4:
            _PAST.pop(next(iter(_PAST)))
    _PAST[path] = d
    return d


def extract_past(folder, t: float, box, name: str = "dbz"):
    """Like extract, from the snapshot in folder nearest model time t (s): (the volume's bytes or None, its time)."""
    from pathlib import Path
    try:
        import cupy as xp
        from cupyx.scipy import ndimage as nd
    except ImportError:                 # no GPU here: the same on the CPU
        xp = np
        from scipy import ndimage as nd
    if name not in FIELDS or name == "pp":
        raise ValueError(f"the 3-D replay has no field {name!r}")
    times = history_times(folder)
    if not times:
        return None, None
    tt = min(times, key=lambda s: abs(s - t))
    snap = _load(str(Path(folder) / f"t{tt:07d}.npz"))
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    keys = sorted({k.split("_")[0] for k in snap})
    metas = {k: snap[f"{k}_meta"] for k in keys}
    over = [k for k in keys if metas[k][0] - metas[k][2] < x1 and metas[k][0] + metas[k][3] * metas[k][2] > x0
            and metas[k][1] - metas[k][2] < y1 and metas[k][1] + metas[k][4] * metas[k][2] > y0]
    if not over:
        return None, tt
    res = max(min(metas[k][2] for k in over), max(x1 - x0, y1 - y0) / MAX_SIDE)
    nx = max(2, int(math.ceil((x1 - x0) / res)))
    ny = max(2, int(math.ceil((y1 - y0) / res)))
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    X, Y = np.meshgrid(xs, ys)
    channels = ("cloud", "precip") if name == "cloud" else (name,)
    best = [None] * len(channels)
    gnd = None
    zv = (np.arange(NZ) + 0.5) * ZTOP / NZ
    for k in over:
        sx, sy, d, mx, my = metas[k][:5]
        etop, enz = (metas[k][5], int(metas[k][6])) if len(metas[k]) > 6 else (ZTOP, NZ)
        gi, gj = (X - sx) / d, (Y - sy) / d
        inside = (gi >= -0.5) & (gi <= mx - 0.5) & (gj >= -0.5) & (gj <= my - 0.5)
        if not inside.any():
            continue
        J = np.broadcast_to(np.clip(gj, 0, my - 1)[None], (NZ, ny, nx))
        I = np.broadcast_to(np.clip(gi, 0, mx - 1)[None], (NZ, ny, nx))
        kz = zv / etop * enz - 0.5                        # the box's levels on the snapshot's own
        Kz = np.broadcast_to(np.clip(kz, 0, enz - 1)[:, None, None], (NZ, ny, nx))
        coords = xp.asarray(np.stack([Kz, J, I]), dtype=xp.float32)
        ok = xp.asarray(np.broadcast_to(inside[None] & (zv <= etop)[:, None, None], (NZ, ny, nx)))
        for c, ch in enumerate(channels):
            a = xp.asarray(snap[f"{k}_{ch}"], dtype=xp.float32)
            v = nd.map_coordinates(a, coords, order=1, mode="nearest")
            v = xp.where(ok, v, xp.nan)
            best[c] = v if best[c] is None else xp.fmax(best[c], v)
        if f"{k}_ground" in snap:
            g = nd.map_coordinates(xp.asarray(snap[f"{k}_ground"], dtype=xp.float32), coords[1:, 0], order=1,
                                   mode="nearest")
            g = xp.where(xp.asarray(inside), g, xp.nan)
            gnd = g if gnd is None else xp.fmax(gnd, g)
    if best[0] is None:
        return None, tt
    scale, offset, units = FIELDS[name]
    data = xp.stack([xp.where(xp.isnan(b), 0, xp.clip(xp.rint(b), 0, 255)).astype(xp.uint8) for b in best], axis=-1)
    if len(best) == 1:
        data = data[..., 0]
    head = {"field": name, "units": units, "nx": nx, "ny": ny, "nz": NZ, "box": [x0, y0, x1, y1],
            "ztop": ZTOP, "scale": scale, "offset": offset, "channels": len(best), "ground": gnd is not None, "t": tt}
    host = (lambda a: a.get()) if xp is not np else (lambda a: a)
    main = host(data).tobytes()
    if gnd is not None:
        main += host(xp.clip(xp.rint(xp.nan_to_num(gnd, nan=0.0)), 0, 65535).astype(xp.uint16)).tobytes()
    # the nests' insets, on the snapshot's own levels
    ent = [(k, m[0] - m[2] / 2, m[1] - m[2] / 2, m[0] + (m[3] - 0.5) * m[2], m[1] + (m[4] - 0.5) * m[2], m[2])
           for k, m in metas.items()]
    insets = []
    for k, ib, r, inx, iny in _plan_insets(ent, (x0, y0, x1, y1), res):
        sx, sy, d, mx, my = metas[k][:5]
        etop, enz = (metas[k][5], int(metas[k][6])) if len(metas[k]) > 6 else (ZTOP, NZ)
        xs = ib[0] + (np.arange(inx) + 0.5) * (ib[2] - ib[0]) / inx
        ys = ib[1] + (np.arange(iny) + 0.5) * (ib[3] - ib[1]) / iny
        IX, IY = np.meshgrid(xs, ys)
        J = np.broadcast_to(np.clip((IY - sy) / d, 0, my - 1)[None], (enz, iny, inx))
        I = np.broadcast_to(np.clip((IX - sx) / d, 0, mx - 1)[None], (enz, iny, inx))
        Kz = np.broadcast_to(np.arange(enz, dtype=np.float64)[:, None, None], (enz, iny, inx))
        coords = xp.asarray(np.stack([Kz, J, I]), dtype=xp.float32)
        codes = [xp.clip(xp.rint(nd.map_coordinates(xp.asarray(snap[f"{k}_{ch}"], dtype=xp.float32), coords, order=1,
                                                    mode="nearest")), 0, 255).astype(xp.uint8) for ch in channels]
        dat = xp.stack(codes, axis=-1) if len(codes) > 1 else codes[0]
        insets.append(({"box": list(ib), "nx": inx, "ny": iny, "nz": enz, "ztop": float(etop), "dx": float(d)},
                       host(dat).tobytes()))
    return _pack(name, head, main, insets), tt
