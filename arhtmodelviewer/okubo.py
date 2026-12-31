"""The Okubo-Weiss parameter of the resolved horizontal wind, and its run-minimum swath.

    OW = Sn^2 + Ss^2 - zeta^2        (1/s2; Bachman 2021, J. Phys. Oceanogr. 51(10), Eq. 11: W = s^2 - w^2)
    Sn = du/dx - dv/dy,  Ss = dv/dx + du/dy,  zeta = dv/dx - du/dy

OW < 0: rotation outweighs deformation; OW > 0: deformation outweighs rotation; near 0: they balance, or both are
weak.  Not divided by 4, no Coriolis, no smoothing, and the sign says nothing about which way the air turns.
What it can and cannot tell in a storm: docs/Okubo-Weiss.md.

Derivatives.  The C-grid winds are averaged to the cell centres and differenced over 2 dx there (one-sided on the
outermost row), as the "vort" product does.  All four derivatives have to come from the same centred winds: the
C-grid's own du/dx and dv/dy span one dx only, and mixed with cross derivatives over 2 dx they would answer
differently to a vortex a few cells wide, which reads as deformation that is not there.  They are taken along the
model levels (as "vort" is), so over steep ground the slope's part of a horizontal derivative is missing.

The arithmetic is Sn^2 + 4 (dv/dx)(du/dy), which is the same thing without taking one large square from another.

Heights: levels are above ground.  "ow1km" ... differentiate the wind interpolated (linearly) to that height;
"ow01" / "ow03" are the lowest OW of any level with its centre in the layer, each level's own, not a mean wind's.
"""
from __future__ import annotations

import math

import numpy as np

# The 8-bit code: code = asinh(OW / ASINH_S) * CODE_SCALE + 128, 0 = no data.  It keeps the sign and the exact zero
# (128), is linear within ASINH_S of zero and logarithmic beyond, out to +-OW_MAX.
ASINH_S = 1.0e-6
OW_MAX = 10.0
CODE_OFFSET = 128.0
CODE_SCALE = 127.0 / math.asinh(OW_MAX / ASINH_S)

HEIGHTS = {"ow1km": 1000.0, "ow3km": 3000.0, "ow5km": 5000.0}
LAYERS = {"ow01": 1000.0, "ow03": 3000.0}
PRODUCTS = ("ow", "ow01", "ow03", "ow1km", "ow3km", "ow5km")

EDGE = 6               # cells at a grid's edge left out of the swath: its boundary zone (5) and the difference across it
TILE = 128             # cells a side of a swath tile
PACK_DX = 10.0         # m: the swath's map tiles are no finer than this (the lowest of the cells in each pixel)
COVERED = 0.95         # of a coarse cell under finer ones: it need not be drawn under them


def okubo_weiss(u, v, dx, dy=None):
    """OW (1/s2) of cell-centre winds ``u``, ``v`` (m/s; (..., ny, nx)) on a dx by dy (m) grid."""
    import cupy as cp
    dy = dx if dy is None else dy
    sn = cp.gradient(u, dx, axis=-1) - cp.gradient(v, dy, axis=-2)
    return sn * sn + 4.0 * cp.gradient(v, dx, axis=-1) * cp.gradient(u, dy, axis=-2)


def encode(val) -> np.ndarray:
    """OW values (NumPy) as codes; anything not finite is no data."""
    val = np.asarray(val, np.float64)
    ok = np.isfinite(val)
    code = np.clip(np.rint(np.arcsinh(np.where(ok, val, 0.0) / ASINH_S) * CODE_SCALE + CODE_OFFSET), 1, 255)
    return np.where(ok, code, 0).astype(np.uint8)


def decode(code) -> np.ndarray:
    """The OW each code stands for; NaN for no data."""
    code = np.asarray(code, np.float64)
    return np.where(code > 0, ASINH_S * np.sinh((code - CODE_OFFSET) / CODE_SCALE), np.nan)


# ------------------------------------------------------------------ kernels
# (raw C-grid winds in, so no cell-centre or derivative volumes are made)
_OW_AT = """
#define UM(K, J, I) (0.5f * (u[(K) * ush + (ptrdiff_t)(J) * (nx + 1) + (I) + 1] + u[(K) * ush + (ptrdiff_t)(J) * (nx + 1) + (I)]))
#define VM(K, J, I) (0.5f * (v[(K) * vsh + (ptrdiff_t)((J) + 1) * nx + (I)] + v[(K) * vsh + (ptrdiff_t)(J) * nx + (I)]))
#define GRAD(K, UX, UY, VX, VY) \\
    const float UX = (UM(K, jj, i1) - UM(K, jj, i0)) * rx, UY = (UM(K, j1, ii) - UM(K, j0, ii)) * ry; \\
    const float VX = (VM(K, jj, i1) - VM(K, jj, i0)) * rx, VY = (VM(K, j1, ii) - VM(K, j0, ii)) * ry;
#define OW(UX, UY, VX, VY) (((UX) - (VY)) * ((UX) - (VY)) + 4.0f * (VX) * (UY))
"""
_PLACE = """
    const ptrdiff_t ush = (ptrdiff_t)ny * (nx + 1), vsh = (ptrdiff_t)(ny + 1) * nx;
    const int ii = (int)(i % nx), jj = (int)(i / nx);
    const int i0 = ii > 0 ? ii - 1 : 0, i1 = ii < nx - 1 ? ii + 1 : ii;
    const int j0 = jj > 0 ? jj - 1 : 0, j1 = jj < ny - 1 ? jj + 1 : jj;
    const float rx = 1.0f / ((i1 - i0) * dx), ry = 1.0f / ((j1 - j0) * dy);
"""
# whether a swath takes this cell: inside the grid's edge and in none of the finer grids' boxes (_holes)
_COUNTS = """
    bool counts = ii >= edge && jj >= edge && ii < nx - edge && jj < ny - edge;
    for (int h = 0; h < nh; ++h)
        if (ii >= holes[4 * h] && jj >= holes[4 * h + 1] && ii < holes[4 * h + 2] && jj < holes[4 * h + 3]) counts = false;
"""
_KERNELS = {}


def _kernel(name):
    import cupy as cp
    if name not in _KERNELS:
        if name == "maps":
            # the six maps in one pass: "ow", the two layer minima, the three heights (k < 0: above the top, no data)
            _KERNELS[name] = cp.ElementwiseKernel(
                "raw float32 u, raw float32 v, float32 dx, float32 dy, int32 ny, int32 nx, int32 n1, int32 n3, "
                "raw int32 kh, raw float32 th", "raw float32 out", _PLACE + """
                const ptrdiff_t n = (ptrdiff_t)ny * nx;
                float m1 = 0.0f, m3 = 0.0f, low = 0.0f;
                for (int k = 0; k < n3; ++k) {
                    GRAD(k, ux, uy, vx, vy)
                    const float o = OW(ux, uy, vx, vy);
                    if (k == 0) { low = m3 = o; }
                    else if (!(o >= m3)) m3 = isnan(m3) ? m3 : o;          // (a NaN level makes the column no data)
                    if (k < n1) m1 = m3;
                }
                out[i] = low; out[n + i] = m1; out[2 * n + i] = m3;
                for (int h = 0; h < 3; ++h) {
                    const int k = kh[h];
                    if (k < 0) { out[(3 + h) * n + i] = (float)(NAN); continue; }
                    const float b = th[h], a = 1.0f - b;
                    GRAD(k, ux, uy, vx, vy)
                    GRAD(k + 1, px, py, qx, qy)
                    out[(3 + h) * n + i] = OW(a * ux + b * px, a * uy + b * py, a * vx + b * qx, a * vy + b * qy);
                }
                """, "arht_ow_maps", preamble=_NAN + _OW_AT)
        elif name == "codes":
            _KERNELS[name] = cp.ElementwiseKernel(
                "float32 x, float32 s, float32 a, float32 b", "uint8 y",
                "y = isfinite(x) ? (unsigned char)min(max(rintf(asinhf(x / s) * a + b), 1.0f), 255.0f) : 0;",
                "arht_ow_codes")
        else:
            _KERNELS[name] = cp.ElementwiseKernel(
                "raw float32 u, raw float32 v, float32 dx, float32 dy, int32 ny, int32 nx, int32 edge, "
                "raw int32 holes, int32 nh", "raw float32 low", _PLACE + _COUNTS + """
                if (counts) {
                    GRAD(0, ux, uy, vx, vy)
                    const float o = OW(ux, uy, vx, vy);
                    if (isfinite(o) && o < low[i]) low[i] = o;
                }
                """, "arht_ow_swath", preamble=_NAN + _OW_AT)
    return _KERNELS[name]


_NAN = "#ifndef NAN\n#define NAN __int_as_float(0x7fffffff)\n#endif\n"


def _spacing(env):
    dx = float(env.grid.dx)
    return dx, float(getattr(env.grid, "dy", None) or dx)


def _winds(st, nz=None):
    import cupy as cp
    u, v = (a if nz is None else a[:nz] for a in (st.u, st.v))
    return cp.ascontiguousarray(u, dtype=cp.float32), cp.ascontiguousarray(v, dtype=cp.float32)


def patch_fields(patch):
    """The six OW maps of a patch (PRODUCTS' order), float32 (6, ny, nx) in 1/s2, on the device."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh = np.asarray(env.z_h, np.float64).ravel()
    ny, nx = st.w.shape[1:]
    nz = min(len(zh), st.u.shape[0])
    n1, n3 = (max(1, int(np.searchsorted(zh[:nz], z, side="right"))) for z in LAYERS.values())
    kh, th = [], []
    for z in HEIGHTS.values():
        k = int(np.searchsorted(zh[:nz], z)) - 1
        ok = 0 <= k < nz - 1
        kh.append(k if ok else -1)
        th.append((z - zh[k]) / (zh[k + 1] - zh[k]) if ok else 0.0)
    u, v = _winds(st, min(nz, max(n3, max(kh) + 2)))
    out = cp.empty((len(PRODUCTS), ny, nx), cp.float32)
    dx, dy = _spacing(env)
    _kernel("maps")(u, v, dx, dy, ny, nx, n1, n3, cp.asarray(kh, dtype=cp.int32), cp.asarray(th, dtype=cp.float32),
                    out, size=ny * nx)
    return out


def patch_codes(patch) -> dict:
    """{product: uint8 (ny, nx)} of a patch's six OW maps, on the host (one transfer)."""
    import cupy as cp
    codes = cp.asnumpy(_kernel("codes")(patch_fields(patch), ASINH_S, CODE_SCALE, CODE_OFFSET))
    return dict(zip(PRODUCTS, codes))


# ------------------------------------------------------------------ the run-minimum swath
_HOLES = {}


def _holes(patch, nests) -> tuple:
    """(int32 boxes on the device, how many) of the cells of ``patch`` that lie whole inside a finer grid, its outer EDGE
    cells aside."""
    import cupy as cp
    dx, dy = _spacing(patch.env)
    ny, nx = patch.state.w.shape[1:]
    out = []
    for q in nests:
        qx, qy = _spacing(q.env)
        if qx >= 0.999 * dx or q.state is None:
            continue
        my, mx = q.state.w.shape[1:]
        x0, y0 = q.world_x0() - patch.world_x0(), q.world_y0() - patch.world_y0()
        i0, i1 = math.ceil((x0 + EDGE * qx) / dx - 1e-3), math.floor((x0 + (mx - EDGE) * qx) / dx + 1e-3)
        j0, j1 = math.ceil((y0 + EDGE * qy) / dy - 1e-3), math.floor((y0 + (my - EDGE) * qy) / dy + 1e-3)
        i0, i1, j0, j1 = max(i0, 0), min(i1, nx), max(j0, 0), min(j1, ny)
        if i1 > i0 and j1 > j0:
            out += [i0, j0, i1, j1]
    key = tuple(out)
    if key not in _HOLES:
        if len(_HOLES) > 64:
            _HOLES.clear()
        _HOLES[key] = cp.asarray(out or [0, 0, 0, 0], dtype=cp.int32)
    return _HOLES[key], len(out) // 4


class MinSwath:
    """The lowest lowest-level OW each place on the ground has had ("owtrack"), as float32.

    Every grid keeps its own running minimum on the device, added to after each of its own steps (a nest's sub-steps
    too: a zoom's vortex crosses several of its cells in one step of the run's grid).  Those go onto tiles fixed to
    the ground, one layer of tiles per grid spacing, when a map frame is made and whenever a grid moves, is resized
    or is gone, so a moving nest's past stays where it happened.

    OW depends on the grid spacing (it is made of squared differences), so the layers are never merged into one field:
    the map shows, at each place, the lowest value any grid had there, and each map tile says which spacing it is of.
    A grid leaves out the ground under a finer one (add).

    What came after the engine's last checkpoint waits in ``recent``: if the watchdog takes the run back to that
    checkpoint, the winds that made it (perhaps a blow-up's) never happened, and it is dropped."""

    own_edge = EDGE                      # cells left out round the run's own patches (nests: always EDGE)

    def __init__(self):
        self.kept: dict = {}             # dx (m, to 0.001) -> {(ti, tj): float32 (TILE, TILE), +inf = none}
        self.recent: dict = {}
        self.bufs: dict = {}             # patch id -> {"key", "dx", "i0", "j0", "a": float32 (ny, nx) on the device}
        self.t = -math.inf
        self.checkpoint = None

    def add(self, patch, edge: int = EDGE, nests=()) -> None:
        """One grid's winds now (after a step of its own), without its outer ``edge`` cells and without those under a
        finer one of ``nests``, which records that ground itself: so the coarse grid's value stands only for the times
        no finer grid was there."""
        import cupy as cp
        st = patch.state
        if st is None or getattr(st, "u", None) is None:
            return
        dx, dy = _spacing(patch.env)
        ny, nx = st.w.shape[1:]
        i0, j0 = int(round(patch.world_x0() / dx)), int(round(patch.world_y0() / dy))
        key = (i0, j0, nx, ny, dx)
        b = self.bufs.get(patch.id)
        if b is not None and b["key"] != key:
            self._put(self.bufs.pop(patch.id))
            b = None
        if b is None:
            b = self.bufs[patch.id] = {"key": key, "dx": dx, "i0": i0, "j0": j0,
                                       "a": cp.full((ny, nx), cp.inf, cp.float32)}
        self._low(patch, b["a"], edge, *_holes(patch, nests))

    def _low(self, patch, a, edge, holes, nh) -> None:
        """The grid's value now into its running minimum ``a``."""
        u, v = _winds(patch.state, 1)
        dx, dy = _spacing(patch.env)
        ny, nx = a.shape
        _kernel("swath")(u, v, dx, dy, ny, nx, edge, holes, nh, a, size=ny * nx)

    def step(self, t: float, patches, live, checkpoint=None, nests=()) -> None:
        """After each step of the run to ``t``: its own grids ``patches`` added, the grids not in ``live`` (ids) put
        away; ``checkpoint``: the time of the engine's last one; ``nests``: the finer grids over them (add)."""
        if t < self.t:                                        # taken back to it
            self.bufs.clear()
            self.recent.clear()
        elif checkpoint != self.checkpoint:
            self.flush()
            for dx, tiles in self.recent.items():
                _merge(self.kept.setdefault(dx, {}), tiles)
            self.recent = {}
        self.t, self.checkpoint = t, checkpoint
        for pid in [k for k in self.bufs if k not in live]:
            self._put(self.bufs.pop(pid))
        for p in patches:
            self.add(p, self.own_edge, nests)

    def flush(self) -> None:
        """Every grid's minimum so far onto the tiles (the grids go on from there)."""
        import cupy as cp
        for b in self.bufs.values():
            self._put(b)
            b["a"].fill(cp.inf)

    def _put(self, b) -> None:
        import cupy as cp
        a = cp.asnumpy(b["a"])                                # (+inf where the edge was left out)
        if not np.isfinite(a).any():
            return
        tiles = self.recent.setdefault(round(b["dx"], 3), {})
        i0, j0 = b["i0"], b["j0"]
        ny, nx = a.shape
        for tj in range(j0 // TILE, (j0 + ny - 1) // TILE + 1):
            for ti in range(i0 // TILE, (i0 + nx - 1) // TILE + 1):
                a0, a1 = max(ti * TILE, i0), min((ti + 1) * TILE, i0 + nx)
                b0, b1 = max(tj * TILE, j0), min((tj + 1) * TILE, j0 + ny)
                part = a[b0 - j0:b1 - j0, a0 - i0:a1 - i0]
                if not np.isfinite(part).any():
                    continue
                tile = tiles.get((ti, tj))
                if tile is None:
                    tile = tiles[(ti, tj)] = np.full((TILE, TILE), np.inf, np.float32)
                view = tile[b0 - tj * TILE:b1 - tj * TILE, a0 - ti * TILE:a1 - ti * TILE]
                np.minimum(view, part, out=view)

    def snapshot(self) -> dict:
        """{dx: {(ti, tj): tile}} now, its own copy (packed on another thread: pack)."""
        self.flush()
        out = {dx: {k: a.copy() for k, a in tiles.items()} for dx, tiles in self.kept.items()}
        for dx, tiles in self.recent.items():
            _merge(out.setdefault(dx, {}), tiles)
        return out


def _merge(into: dict, tiles: dict) -> None:
    for k, a in tiles.items():
        if k in into:
            np.minimum(into[k], a, out=into[k])
        else:
            into[k] = a.copy()


def _sample(tiles: dict, dx: float, x, y) -> np.ndarray:
    """A layer's values at points x (nx), y (ny) world m: (ny, nx), +inf where it has none."""
    i, j = np.floor(x / dx).astype(np.int64), np.floor(y / dx).astype(np.int64)
    out = np.full((len(j), len(i)), np.inf, np.float32)
    ti, tj = i // TILE, j // TILE
    for b in np.unique(tj):
        for a in np.unique(ti):
            tile = tiles.get((int(a), int(b)))
            if tile is not None:
                jj, ii = np.nonzero(tj == b)[0], np.nonzero(ti == a)[0]
                out[np.ix_(jj, ii)] = tile[np.ix_(j[jj] - b * TILE, i[ii] - a * TILE)]
    return out


def _onto(tiles: list, dc: float) -> dict:
    """What a finer layer ([(x0, y0, side, values)]) has in each cell of a coarser spacing ``dc``: {(ti, tj): (the highest,
    the area with a value in m2)}, on that spacing's tiles.  A pixel belongs to the cell its middle is in."""
    out = {}
    for x0, y0, side, a in tiles:
        n, has = a.shape[0], np.isfinite(a)
        mid = (np.arange(n) + 0.5) * side / n
        i, j = (np.floor((c + mid) / dc).astype(np.int64) for c in (x0, y0))
        ic, jc = (np.nonzero(np.diff(k, prepend=k[0] - 1))[0] for k in (i, j))          # where each cell begins
        hi = np.maximum.reduceat(np.maximum.reduceat(np.where(has, a, -np.inf), ic, axis=1), jc, axis=0)
        area = np.add.reduceat(np.add.reduceat(has.astype(np.float32), ic, axis=1), jc, axis=0) * (side / n) ** 2
        ci, cj = i[ic], j[jc]
        for tj in np.unique(cj // TILE):
            for ti in np.unique(ci // TILE):
                r, c = np.nonzero(cj // TILE == tj)[0], np.nonzero(ci // TILE == ti)[0]
                high, cov = out.setdefault((int(ti), int(tj)), (np.full((TILE, TILE), -np.inf, np.float32),
                                                                np.zeros((TILE, TILE), np.float32)))
                at, pick = np.ix_(cj[r] - tj * TILE, ci[c] - ti * TILE), np.ix_(r, c)
                high[at] = np.maximum(high[at], hi[pick])
                cov[at] += area[pick]
    return out


def map_tiles(layers: dict) -> list:
    """The swath for the map: [(meta, float32 (n, n))], coarse grids first (finer ones are drawn over them).  Where a
    coarser grid had the lower value the finer tile is left empty, so what shows is the lowest of any grid, on a tile
    whose ``dx`` is the spacing of the grid it came from; a coarse cell that finer ones hide whole is left empty too
    (their colours can be see-through)."""
    out, finer = [], []                                       # finer: (its tiles as kept) of each finer spacing
    order = sorted(layers)
    for k, dx in enumerate(order):                            # finest first
        f = 1
        while dx * f < PACK_DX and f < TILE:
            f *= 2
        n, side = TILE // f, TILE * dx
        kept = [(ti * side, tj * side, side, a.reshape(n, f, n, f).min(axis=(1, 3)) if f > 1 else a)
                for (ti, tj), a in sorted(layers[dx].items())]
        under = [_onto(q, dx) for q in finer] if f == 1 else []
        mine = []
        for (ti, tj), (x0, y0, _, a) in zip(sorted(layers[dx]), kept):
            a, mid = a.copy(), (np.arange(n) + 0.5) * side / n
            hide = np.zeros(a.shape, bool)
            for dc in order[k + 1:]:
                hide |= _sample(layers[dc], dc, x0 + mid, y0 + mid) < a
            for u in under:
                high, cov = u.get((ti, tj), (None, None))
                if high is not None:
                    hide |= (high <= a) & (cov >= COVERED * dx * dx)
            a[hide] = np.inf
            if np.isfinite(a).any():
                mine.append(({"x0": x0, "y0": y0, "x1": x0 + side, "y1": y0 + side, "nx": n, "ny": n, "dx": dx}, a))
        finer.append(kept)
        out = mine + out
    return out


def pack(t: float, layers: dict) -> bytes | None:
    """The "owtrack" map product of a snapshot, or None if there is nothing in it yet."""
    from .products import pack_frame_product
    lst = [(meta, encode(a)) for meta, a in map_tiles(layers)]
    return pack_frame_product(t, "owtrack", lst) if lst else None
