"""The run-maximum swaths: storm tracks (2-5 km updraft helicity), wind and vorticity at the lowest level.

Kept as the Okubo-Weiss swath is (okubo.MinSwath): every grid, the nests and tornado zooms too, has its own running
maximum on tiles fixed to the ground, one layer of tiles per grid spacing, a coarser grid only where no finer one is at
the time.  The map shows each place at the spacing of the grid that had the highest value there (okubo.map_tiles), so a
nest's track is drawn with the nest's cells and stays so once the nest has moved on.

Wind and vorticity are added after each of a grid's own steps (a nest's sub-steps too: a tornado crosses several of a
zoom's cells in one step of the run's grid), updraft helicity every sim.SWATH_EVERY s.  The stores hold the values with
their sign turned: the lowest of -x is the highest x.
"""
from __future__ import annotations

import numpy as np

from . import okubo

NAMES = ("uhtrack", "windtrack", "vorttrack")

_KERNELS = {}


def _kernel(name):
    import cupy as cp
    if name not in _KERNELS:
        if name == "field":
            _KERNELS[name] = cp.ElementwiseKernel(
                "raw float32 x, int32 ny, int32 nx, int32 edge, raw int32 holes, int32 nh", "raw float32 low", """
                const int ii = (int)(i % nx), jj = (int)(i / nx);""" + okubo._COUNTS + """
                if (counts && isfinite(x[i]) && -x[i] < low[i])
                    low[i] = -x[i];
                """, "arht_swath_field")
        else:
            what = {"windtrack": """
                    const float a = UM(0, jj, ii) + p, b = VM(0, jj, ii) + q;
                    const float x = sqrtf(a * a + b * b);""",
                    "vorttrack": """
                    GRAD(0, ux, uy, vx, vy)
                    const float x = p * (vx - uy);"""}[name]
            _KERNELS[name] = cp.ElementwiseKernel(
                "raw float32 u, raw float32 v, float32 dx, float32 dy, float32 p, float32 q, int32 ny, int32 nx, "
                "int32 edge, raw int32 holes, int32 nh", "raw float32 low", okubo._PLACE + okubo._COUNTS + """
                if (counts) {""" + what + """
                    if (isfinite(x) && -x < low[i]) low[i] = -x;
                }
                """, "arht_swath_" + name, preamble=okubo._NAN + okubo._OW_AT)
    return _KERNELS[name]


class MaxSwath(okubo.MinSwath):
    """One of the run-maximum swaths (NAMES)."""
    # the run's own patches count to their edge for wind and helicity, as these swaths always did; a difference across
    # the edge is no vorticity
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.fields: dict = {}            # patch id -> its helicity as last added (sim._update_swaths reads and clears it)
        self.own_edge = okubo.EDGE if name == "vorttrack" else 0

    def _low(self, patch, a, edge, holes, nh) -> None:
        env, st = patch.env, patch.state
        ny, nx = a.shape
        if self.name == "uhtrack":
            from . import products
            uh = self.fields[patch.id] = products.swath_uh(patch)
            _kernel("field")(uh, ny, nx, edge, holes, nh, a, size=ny * nx)
            return
        u, v = okubo._winds(st, 1)
        dx, dy = okubo._spacing(env)
        p, q = env.motion if self.name == "windtrack" else (getattr(env, "cyc", 1.0), 0.0)
        _kernel(self.name)(u, v, dx, dy, float(p), float(q), ny, nx, edge, holes, nh, a, size=ny * nx)


def encode(a, name: str) -> np.ndarray:
    """A store's values (sign turned) as the product's codes; none: 0."""
    from .products import ASINH, CODECS
    scale, offset = CODECS[name][:2]
    ok = np.isfinite(a)
    x = -np.where(ok, a, 0.0).astype(np.float64)
    if name in ASINH:
        x = np.arcsinh(x / ASINH[name])
    return np.where(ok, np.clip(np.rint(x * scale + offset), 1, 255), 0).astype(np.uint8)


def map_tiles(layers: dict, name: str) -> list:
    """[(meta, codes)] of a snapshot, coarse grids first (what the map and the placefiles draw)."""
    return [(meta, encode(a, name)) for meta, a in okubo.map_tiles(layers)]
