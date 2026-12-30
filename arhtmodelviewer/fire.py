"""Wildfires on the GPU, after WRF-Fire: a fire that spreads through fuels with the model's wind, the slope and the fuel's
moisture, and gives its heat, water and smoke back to the model's air.

* Spread: Rothermel (1972) with Anderson's 13 fuel models (firefuel.py): that is the head's rate, wind and slope added
  as vectors.  Round the front the rate is Anderson's (1983) ellipse, as in FARSITE.  WRF-Fire instead puts the wind
  along the front's normal into Rothermel's formula; about squared there, it pinches a fire lit at a point into a sharp
  tip that runs at only half the head's rate (measured here, at 10 m cells too), and its flanks hardly spread.
* The front is a level set (lfn < 0 burnt) on a CELL m grid: WENO3 / Godunov upwinding, three-stage Runge-Kutta, kept
  near a distance function.
* Fuel: burns down exponentially at each fuel's own rate behind the front, a cell the front is crossing in proportion to
  the share of it passed, so the heat does not come in pulses.  All of a cell's fuel burns once.
* Moisture: the 1 h dead fuel's, following the air's temperature and humidity (Van Wagner & Pickett 1985) and rain.
* Heat and water go into the patches' lowest levels, falling off over HEAT_Z m or more.  The updraft, the indraft and, where the
  air allows it, the pyrocumulus are then the model's own: no cloud is drawn in.  Smoke: smoke.py.
* Embers (``spotting``): thrown ahead with the wind from the hottest parts of the front.  How many, how high and how
  often they take are tuned numbers (EMBER_*), not a published model.

* Crown fire (``crown``, off unless asked for; WRF-Fire has none): where conifers stand and the surface fire is hot enough
  it climbs into them (Van Wagner 1977), and with wind enough runs from crown to crown at the rate
  of Cruz et al. (2005), put together as in FARSITE (firefuel.crown).  The needles add their heat, water, smoke and embers.

Left out: people fighting it, roads and rivers narrower than a cell.  With the land cover the fuels are a
rough reading of its categories (firefuel.COVER), not a fuel map.
"""
from __future__ import annotations

import base64
import copy
import math
import threading

import numpy as np

from . import firefuel as ff
from . import smoke as sm

CELL = 30.0                          # m
SIDE0, GROW, MAX_SIDE = 512, 256, 2048
EDGE = 32                            # cells: the grid grows when the front is this near its edge
VISC = 0.03                          # of the level set, in cells
STEP = 1.0                           # s of model time between spreads, at least
DT_MAX = 2.0                         # s: the longest level set step (6 m/s: 0.4 of a cell)
HEAT_Z = 50.0                        # m the heat and smoke fall off over (WRF-Fire's) ...
HEAT_DX = 0.4                        # ... and this share of the grid spacing at least: a plume narrower than a cell is not
                                     # resolved, and all its heat in 50 m of a 500 m cell made +90 K air that could not rise
LOOK = 10.0                          # s of model time between readings of the front (stats, growth, embers)
PAST_EVERY, PAST_BYTES = 5.0, 256e6  # s between the smoke pictures kept, and how much of the PC's memory they may take
EMBER_KM, EMBER_H, EMBER_FALL = 1.5, 7.2, 3.0    # a LOOK and km of front; m of height per (MW/m)^0.5; m/s
EMBER_CROWN = 900.0                  # s before an ember from the crowns counts: a new fire takes 10-20 min to come to its full
                                     # rate, and those the front overruns by then are in the rate already, taken from fires seen
EMBER_FLAME = 7.2                    # m: no embers from a front whose longest flames are shorter
DEFAULTS = {"on": False, "curing": 95.0, "heat": True, "spotting": True, "crown": False, "fuel": 0, "ignitions": []}

_SRC = r"""
#define CELL int n = blockIdx.x * blockDim.x + threadIdx.x; if (n >= ny * nx) return; int i = n % nx, j = n / nx;
// a patch's surface fields (nf of them) at the fire's cells it holds, bilinear
extern "C" __global__ void air(float* A, const float* F, int ny, int nx, int py, int px, int nf, float x0, float y0, float dx, float pdx) {
    CELL
    float a = (x0 + (i + 0.5f) * dx) / pdx - 0.5f, b = (y0 + (j + 0.5f) * dx) / pdx - 0.5f;
    if (a < 0.0f || b < 0.0f || a > px - 1.0f || b > py - 1.0f) return;
    int p = min((int)a, px - 2), q = min((int)b, py - 2);
    float s = a - p, t = b - q;
    for (int f = 0; f < nf; f++) {
        const float* G = F + (size_t)f * py * px + (size_t)q * px + p;
        A[(size_t)f * ny * nx + n] = (1 - t) * ((1 - s) * G[0] + s * G[1]) + t * ((1 - s) * G[px] + s * G[px + 1]);
    }
}
__device__ inline float w3(float a, float b, float c) {          // WENO3 of the one-sided slopes a (far), b, c (across)
    float s0 = (b - a) * (b - a) + 1e-6f, s1 = (c - b) * (c - b) + 1e-6f, r0 = 1.0f / (s0 * s0), r1 = 2.0f / (s1 * s1);
    return (r0 * (1.5f * b - 0.5f * a) + r1 * 0.5f * (b + c)) / (r0 + r1);
}
__device__ inline float god(float l, float r) { l = fmaxf(l, 0.0f); r = fminf(r, 0.0f); return l > -r ? l : r; }
#define P(a, b) p[(size_t)min(max(j + (b), 0), ny - 1) * nx + min(max(i + (a), 0), nx - 1)]
__device__ inline float tab(const float* T, int q, int k, float m, int nm, float dm, int nk) {
    float g = fminf(m / dm, nm - 1.001f); int a = (int)g; const float* R = T + ((size_t)q * nk + k) * nm + a;
    return R[0] + (R[1] - R[0]) * (g - a);
}
// the share of the crowns burnt where the front goes at r (Van Wagner 1993)
#define SHARE(r) (1.0f - expf(-2.302585f * ((r) - G[0] / E) / (0.9f * fmaxf(G[1] - G[0] / E, 0.01f))))
// one Runge-Kutta stage: o = p0 + c dt (-R |grad p| + viscosity); R (m/s) left in ros
extern "C" __global__ void stage(const float* p0, const float* p, float* o, float* ros, const unsigned char* fuel, const float* A,
    const float* mc, const float* gx, const float* gy, const float* T, int ny, int nx, int nk, int nm, float dm, float cdt, float dx, float visc, int slope,
    const unsigned char* can, const float* Q, float* cfb, int crown) {
    CELL
    int k = fuel[n];
    if (crown) cfb[n] = 0.0f;
    if (k == 0) { o[n] = p0[n]; ros[n] = 0.0f; return; }
    float r = 1.0f / dx;
    float xm2 = (P(-1,0) - P(-2,0)) * r, xm = (P(0,0) - P(-1,0)) * r, xp = (P(1,0) - P(0,0)) * r, xp2 = (P(2,0) - P(1,0)) * r;
    float ym2 = (P(0,-1) - P(0,-2)) * r, ym = (P(0,0) - P(0,-1)) * r, yp = (P(0,1) - P(0,0)) * r, yp2 = (P(0,2) - P(0,1)) * r;
    float dX = god(w3(xm2, xm, xp), w3(xp2, xp, xm)), dY = god(w3(ym2, ym, yp), w3(yp2, yp, ym));
    float g = sqrtf(dX * dX + dY * dY);
    float cx = 0.5f * (xm + xp), cy = 0.5f * (ym + yp), cg = sqrtf(cx * cx + cy * cy) + 1e-6f;
    float nX = cx / cg, nY = cy / cg;
    const float* K = T + ((size_t)4 * nk + k) * nm;              // load, burn time, wind share, wind power, chaparral
    size_t M = (size_t)ny * nx;
    float r0 = tab(T, 0, k, mc[n], nm, dm, nk), R = 0.0f;
    if (r0 > 0.0f) {
        // the head's rate and direction: the wind's and the slope's factors added as vectors
        float U = A[n], V = A[n + M], W = sqrtf(U * U + V * V) + 1e-6f, u = fminf(W * K[2], 30.0f), hx, hy, H, ue = u;
        if (K[4] > 0.5f) { H = fmaxf(1.2974f * powf(u, 1.41f), 0.03333f); hx = U / W; hy = V / W; }
        else {
            float C = tab(T, 1, k, mc[n], nm, dm, nk), f = C * powf(u * 196.85f, K[3]);
            hx = f * U / W; hy = f * V / W;
            if (slope) {
                float s = sqrtf(gx[n] * gx[n] + gy[n] * gy[n]), q = tab(T, 2, k, mc[n], nm, dm, nk) * s;
                hx += q * gx[n]; hy += q * gy[n];
            }
            f = sqrtf(hx * hx + hy * hy) + 1e-9f;
            hx /= f; hy /= f; H = r0 * (1.0f + f);
            ue = powf(f / C, 1.0f / K[3]) / 196.85f;             // the wind that alone would do as much
        }
        H = fminf(H, 6.0f);
        // into the crowns, if the head is hot enough (firefuel.crown); all of the front then goes in proportion.  (Each part by
        // its own test pinches the head to a point that lags the rate, as the wind along the normal does)
        const float* G = Q + (crown ? 4 * can[n] : 0);           // (without crowns ``can`` is no canopy: past Q's end)
        float E = crown && can[n] ? tab(T, 3, k, mc[n], nm, dm, nk) * K[6] : 0.0f, up = 1.0f;
        if (H * E > G[0]) {
            float Rc = H + SHARE(H) * fmaxf(fminf(G[3] * powf(W, 0.9f) * expf(-17.0f * mc[n]), 6.0f) - H, 0.0f);
            if (Rc >= G[1]) up = Rc / H;
        }
        // round it: Anderson's (1983) ellipse, lit at its rear focus; its speed along the front's normal
        float lb = fminf(fmaxf(0.936f * expf(0.2566f * ue) + 0.461f * expf(-0.1548f * ue) - 0.397f, 1.0f), 8.0f);
        float e = sqrtf(1.0f - 1.0f / (lb * lb)), a = H / (1.0f + e), c = nX * hx + nY * hy;
        R = up * (a * e * c + a * sqrtf(c * c + (1.0f - c * c) / (lb * lb)));
        if (R * E > G[0]) cfb[n] = SHARE(R);
    }
    ros[n] = R;
    o[n] = fminf(p0[n], p0[n] + cdt * (-R * g + visc * R * ((xp - xm) + (yp - ym))));       // (what is burnt stays burnt)
}
// kept near a distance function away from the front, which it leaves where it is; then when each cell took fire
extern "C" __global__ void tidy(const float* old, const float* p, float* o, float* tign, int ny, int nx, float t, float dt, float dx,
    const float* cfb, float* crowned, float* torch, int crown) {
    CELL
    float r = 1.0f / dx, c = P(0,0);
    if (fabsf(c) > 1.5f * dx) {
        float s = c > 0.0f ? 1.0f : -1.0f;
        float dX = god(s * (c - P(-1,0)) * r, s * (P(1,0) - c) * r), dY = god(s * (c - P(0,-1)) * r, s * (P(0,1) - c) * r);
        float e = c + 0.05f * dx * s * (1.0f - sqrtf(dX * dX + dY * dY));
        o[n] = c > 0.0f ? fmaxf(e, 1.4f * dx) : fminf(e, -1.4f * dx);
    } else o[n] = c;
    if (c < 0.0f && !(old[n] < 0.0f)) {
        tign[n] = t - dt + dt * old[n] / fmaxf(old[n] - c, 1e-6f);
        if (crown) crowned[n] = torch[n] = cfb[n];
    }
}
// the crowns alight (torch: share still to burn) burnt down for dt s: kg/m2 of dry needles
extern "C" __global__ void needles(float* torch, float* got, const unsigned char* can, const float* Q, int ny, int nx, float dt, float tau) {
    CELL
    float f = torch[n], g = f * expf(-dt / tau);
    if (g < 1e-4f) g = 0.0f;
    got[n] = Q[4 * can[n] + 2] * (f - g); torch[n] = g;
}
// the 1 h dead fuel's moisture after dt s; A's fields 2-4: drying and wetting equilibrium, rain so far (mm)
extern "C" __global__ void moist(float* mc, float* rain0, const float* A, int ny, int nx, float dt) {
    CELL
    size_t M = (size_t)ny * nx;
    float d = A[n + 2 * M], w = A[n + 3 * M], r = A[n + 4 * M], I = fmaxf(r - rain0[n], 0.0f) / dt * 3600.0f - 0.05f, m = mc[n];
    rain0[n] = r;
    if (I > 0.0f) m += (2.5f - m) * (1.0f - expf(-dt / (1.4f * 3600.0f) * (1.0f - expf(-I / 8.0f))));
    else m += (fmaxf(fminf(m, d), w) - m) * (1.0f - expf(-dt / 3600.0f));
    mc[n] = m;
}
// the fuel left (share), and what burnt: kg/m2 of fuel with its moisture
extern "C" __global__ void burn(const float* p, float* left, float* got, const unsigned char* fuel, const float* T, int ny, int nx, int nk, int nm, float dt, float dx) {
    CELL
    int k = fuel[n];
    got[n] = 0.0f;
    if (k == 0 || p[n] > 0.5f * dx) return;
    const float* K = T + ((size_t)4 * nk + k) * nm;
    float un = fminf(fmaxf(0.5f + p[n] / dx, 0.0f), 1.0f), f = left[n];
    if (f <= un) return;
    float g = un + (f - un) * expf(-dt / K[1]);
    if (g < 1e-4f) g = 0.0f;
    got[n] = K[0] * (f - g); left[n] = g;
}
// what burnt summed onto another grid (kg/m2 there): the dry fuel, and the water given off
extern "C" __global__ void give(const float* got, const float* mc, float* D, float* W, int ny, int nx, int py, int px, float x0, float y0, float dx, float pdx, int rim, const float* gotc, float foliar) {
    CELL
    float c = gotc ? gotc[n] : 0.0f;
    if (got[n] <= 0.0f && c <= 0.0f) return;
    int a = (int)floorf((x0 + (i + 0.5f) * dx) / pdx), b = (int)floorf((y0 + (j + 0.5f) * dx) / pdx);
    if (a < rim || b < rim || a >= px - rim || b >= py - rim) return;
    c *= (dx / pdx) * (dx / pdx);
    float s = got[n] * (dx / pdx) * (dx / pdx), w = mc[n] / (1.0f + mc[n]);
    atomicAdd(D + (size_t)b * px + a, s * (1.0f - w) + c);
    atomicAdd(W + (size_t)b * px + a, s * (w + 0.56f * (1.0f - w)) + c * (foliar + 0.56f));
}
"""
_MOD: dict = {}


def _run(name, n, *args):
    import cupy as cp
    if "m" not in _MOD:
        _MOD["m"] = cp.RawModule(code=_SRC)
    _MOD["m"].get_function(name)(((n + 255) // 256, 1, 1), (256, 1, 1), args)


I4, F4 = np.int32, np.float32


class Fire:
    """Every fire of a run on one grid.  ``fuel_at(x, y)``: fuel models (firefuel) at ground points (m), None: all short
    grass; ``height(x, y)``: the ground's (m), None: flat; ``canopy_at(x, y)``: firefuel's canopies, None: no crown fire."""

    def __init__(self, x: float, y: float, fuel_at=None, curing: float = 100.0, height=None, air=(0.0, 0.0, 25.0, 30.0), seed: int = 1, canopy_at=None):
        import cupy as cp
        self.fuel_at, self.height, self.env, self.canopy_at = fuel_at, height, tuple(air), canopy_at
        self.n = [SIDE0, SIDE0]                                              # ny, nx
        self.x0 = math.floor(x / CELL) * CELL - SIDE0 // 2 * CELL
        self.y0 = math.floor(y / CELL) * CELL - SIDE0 // 2 * CELL
        self.T, self.Q = cp.asarray(ff.tables(curing)), cp.asarray(ff.canopy_table())
        self.lfn = self.tign = None
        self._cover()
        self.t = None
        self.version, self.full, self.lit = 0, False, False
        self.stats = {"area_ha": 0.0, "ros": 0.0, "flame_m": 0.0, "wind": 0.0, "wdir": 0.0, "mc": 0.0, "gw": 0.0, "embers": 0,
                      "fk": 0.0, "fc": 0.0, "crown": 0.0, "crown_ha": 0.0}
        self.box = None                                                      # the burnt part: j0, j1, i0, i1
        self.front_at = None                                                 # x, y of the front's middle
        self.shift = None                                                    # the last wind shift noticed
        self._dirs, self._look, self._since = [], -math.inf, 0.0
        self.landed = []                                                     # embers yet to count: t, x, y
        self.rng = np.random.default_rng(seed)
        self._wire = (-1, None)

    # ---------------------------------------------------------------- the grid
    def _cover(self, pad=None) -> None:
        """The grid's arrays for its size and place now; with ``pad`` ((s, n), (w, e)) the old ones carried over."""
        import cupy as cp
        ny, nx = self.n
        X, Y = np.meshgrid(self.x0 + (np.arange(nx) + 0.5) * CELL, self.y0 + (np.arange(ny) + 0.5) * CELL)
        f = np.ones((ny, nx), np.uint8) if self.fuel_at is None else np.asarray(self.fuel_at(X, Y), np.uint8)
        self.fuel = cp.asarray(f)
        d, w = (float(q) for q in ff.equilibrium(self.env[2], self.env[3]))
        new = {"lfn": 1e4, "tign": np.nan, "left": 1.0, "mc": 0.5 * (d + w), "rain0": 0.0}
        if self.canopy_at is not None:
            new.update(crowned=0.0, torch=0.0)
        for k, v in new.items():
            a = getattr(self, k, None)
            if a is None or pad is None:
                a = cp.full((ny, nx), v, cp.float32)
            else:
                a = cp.pad(a, pad, mode="edge") if k == "lfn" else cp.pad(a, pad, constant_values=v)
            setattr(self, k, a)
        if pad is not None:                          # (beyond the old edge the distance goes on growing)
            ax = [cp.maximum(cp.maximum(p[0] - cp.arange(n), cp.arange(n) - (n - 1 - p[1])), 0) for p, n in zip(pad, self.n)]
            self.lfn += CELL * cp.hypot(ax[0][:, None], ax[1][None]).astype(cp.float32)
        self.got, self.ros, self._a, self._b = (cp.zeros((ny, nx), cp.float32) for _ in range(4))
        self.A = cp.zeros((5, ny, nx), cp.float32)
        self.canopy = self.cfb = self.gotc = None
        if self.canopy_at is not None:
            self.canopy = cp.asarray(np.asarray(self.canopy_at(X, Y), np.uint8))
            self.cfb, self.gotc = (cp.zeros((ny, nx), cp.float32) for _ in range(2))
        self.slope = self.height is not None
        if self.slope:
            h = np.asarray(self.height(X, Y), np.float32)
            gy, gx = np.gradient(h, CELL)
            self.gx, self.gy = cp.asarray(gx, cp.float32), cp.asarray(gy, cp.float32)
        else:
            self.gx = self.gy = self.got

    def _grow(self, need) -> bool:
        """Cells added on the sides ``need`` (west, east, south, north): False at the largest size."""
        w, e, s, n = (GROW if q else 0 for q in need)
        ny, nx = self.n
        if nx + w + e > MAX_SIDE or ny + s + n > MAX_SIDE:
            self.full = True
            return False
        self.x0 -= w * CELL
        self.y0 -= s * CELL
        self.n = [ny + s + n, nx + w + e]
        if self.box:
            self.box = (self.box[0] + s, self.box[1] + s, self.box[2] + w, self.box[3] + w)
        self._cover(((s, n), (w, e)))
        return True

    def ignite(self, x: float, y: float, t: float, radius: float = 60.0) -> int:
        """Set fire to the burnable cells within ``radius`` of (x, y); how many took.  -1: too far from the fires
        already burning for one grid to hold both (left as it was)."""
        import cupy as cp
        reach = [max(self.x0 + self.n[1] * CELL, x) - min(self.x0, x), max(self.y0 + self.n[0] * CELL, y) - min(self.y0, y)]
        within = self.x0 <= x < self.x0 + self.n[1] * CELL and self.y0 <= y < self.y0 + self.n[0] * CELL
        if not math.isfinite(x + y) or (not within and max(reach) > (MAX_SIDE - 2 * EDGE) * CELL):
            return -1
        for _ in range(2 * MAX_SIDE // GROW):
            i, j = (x - self.x0) / CELL, (y - self.y0) / CELL
            need = (i < EDGE, i > self.n[1] - EDGE, j < EDGE, j > self.n[0] - EDGE)
            if not any(need):
                break
            if not self._grow(need):
                if within:
                    break
                return -1
        X = self.x0 + (cp.arange(self.n[1]) + 0.5) * CELL - x
        Y = self.y0 + (cp.arange(self.n[0]) + 0.5) * CELL - y
        d = (cp.hypot(X[None], Y[:, None]) - radius).astype(cp.float32)
        took = (d < 0) & (self.lfn >= 0) & (self.fuel > 0)
        n = int(took.sum())
        if n:
            self.tign[took] = t
            self.lfn = cp.where((self.fuel > 0) | (d >= 0), cp.minimum(self.lfn, d), cp.maximum(cp.minimum(self.lfn, 0.5 * CELL), 0.0))
            self.lit = True
            self.version += 1
            self._look = -math.inf
        return n

    # ---------------------------------------------------------------- the spread
    def air(self, surfaces=(), env=None) -> None:
        """The air over the fire: ``env`` (u, v at WIND_Z, C, %), then each of ``surfaces`` ((5, ny, nx), x0, y0, dx:
        ``surface``) where it holds a cell, the finest last."""
        if env is not None:
            self.env = tuple(env)
        d, w = ff.equilibrium(self.env[2], self.env[3])
        for k, v in enumerate((self.env[0], self.env[1], float(d), float(w), 0.0)):
            self.A[k] = v
        ny, nx = self.n
        for F, x0, y0, dx in surfaces:
            _run("air", ny * nx, self.A, F, I4(ny), I4(nx), I4(F.shape[1]), I4(F.shape[2]), I4(5), F4(self.x0 - x0), F4(self.y0 - y0), F4(CELL), F4(dx))

    def step(self, t: float) -> float:
        """The fire brought to model time ``t`` in the air last given; what burnt is in ``got``.  Returns the s it went.
        A clock gone back (a rollback) is waited out."""
        if self.t is None:
            self.t = t
        if t <= self.t or not self.lit:
            self.t = max(t, self.t)
            self.got[...] = 0.0
            if self.gotc is not None:
                self.gotc[...] = 0.0
            return 0.0
        span, t0 = t - self.t, self.t
        ny, nx = self.n
        S = (I4(ny), I4(nx))
        nt = (I4(ff.N), I4(ff.M_N))
        _run("moist", ny * nx, self.mc, self.rain0, self.A, *S, F4(span))
        on = self.canopy is not None
        none = np.uint64(0)
        crown = (self.canopy, self.Q, self.cfb, I4(1)) if on else (self.fuel, self.Q, self.got, I4(0))
        alight = (self.cfb, self.crowned, self.torch, I4(1)) if on else (none, none, none, I4(0))
        k = max(1, int(math.ceil(span / DT_MAX)))
        dt = span / k
        for q in range(k):
            a = self.lfn
            for c, src, dst in ((1 / 3, a, self._a), (0.5, self._a, self._b), (1.0, self._b, self._a)):
                _run("stage", ny * nx, a, src, dst, self.ros, self.fuel, self.A, self.mc, self.gx, self.gy, self.T, *S, *nt,
                     F4(ff.M_STEP), F4(c * dt), F4(CELL), F4(VISC), I4(self.slope), *crown)
            _run("tidy", ny * nx, a, self._a, self._b, self.tign, *S, F4(t0 + (q + 1) * dt), F4(dt), F4(CELL), *alight)
            self.lfn, self._b = self._b, a
        _run("burn", ny * nx, self.lfn, self.left, self.got, self.fuel, self.T, *S, *nt, F4(span), F4(CELL))
        if on:
            _run("needles", ny * nx, self.torch, self.gotc, self.canopy, self.Q, *S, F4(span), F4(ff.CROWN_S))
        self.t = t
        if t - self._look >= LOOK:
            self._read(span)
        return span

    def _read(self, span) -> None:
        """The front's numbers, off the card; the grid grown where the front nears its edge."""
        import cupy as cp
        self._look = self.t
        burnt = self.lfn < 0
        front = (cp.abs(self.lfn) < CELL) & (self.ros > 0)
        m = self.mc / ff.M_STEP
        hpa = self.T[3][self.fuel, cp.clip(m, 0, ff.M_N - 1).astype(cp.int32)]
        fl = cp.where(front, 0.0775 * cp.maximum(hpa * self.ros, 1e-6) ** 0.46, 0.0)
        zero = cp.zeros((), cp.float32)
        fc = cfb = chigh = got_c = zero
        if self.canopy is not None:                  # flames over the crowns: Thomas (1963), as far as they burn
            fc = cp.where(front & (self.canopy > 0), 0.0266 * (hpa * self.T[4, :, 5][self.fuel] + self.Q[:, 2][self.canopy] * ff.HEAT_J / 1e3) ** (2 / 3), 0.0)
            cfb, chigh, got_c = self.cfb * front, self.crowned > 0.1, self.gotc.sum()
            fl += cfb * cp.maximum(fc * self.ros ** (2 / 3) - fl, 0.0)
        nf = cp.maximum(front.sum(), 1)
        f8 = lambda a: a.astype(cp.float64)
        mean = lambda a: f8((a * front).sum() / nf)
        ny, nx = self.n
        head = cp.stack([f8(burnt.sum()), f8(front.sum()), f8((self.ros * front).max()), f8(fl.max()), mean(self.A[0]), mean(self.A[1]),
                         mean(self.mc), f8(self.got.sum() + got_c), mean(cp.arange(nx, dtype=cp.float32)[None]), mean(cp.arange(ny, dtype=cp.float32)[:, None]),
                         f8((0.0775 * cp.maximum(hpa, 1e-6) ** 0.46 * front).max()), f8(fc.max()), f8(cfb.sum() / nf), f8(chigh.sum())])
        host = cp.asnumpy(cp.concatenate([head, f8(burnt.any(axis=1)), f8(burnt.any(axis=0)), f8(front.any(axis=1)), f8(front.any(axis=0))]))
        area, n, ros, flame, u, v, mc, got, ci, cj, fk, fc, crown, crown_n = host[:14]
        bj, bi, fj, fi = np.split(host[14:] > 0, [ny, ny + nx, 2 * ny + nx])
        span_ = lambda a: (int(np.argmax(a)), len(a) - int(np.argmax(a[::-1])))
        self.box = (*span_(bj), *span_(bi)) if area else None
        ha = area * CELL * CELL / 1e4
        if ha != self.stats["area_ha"]:
            self.version += 1
        self.front_at = (self.x0 + (ci + 0.5) * CELL, self.y0 + (cj + 0.5) * CELL) if n else None
        self.stats.update(area_ha=ha, ros=float(ros), flame_m=float(flame), mc=100.0 * float(mc), fk=float(fk), fc=float(fc),
                          crown=100.0 * float(crown), crown_ha=crown_n * CELL * CELL / 1e4,
                          gw=float(got) * CELL * CELL * ff.HEAT_J / max(span, 1e-3) / 1e9)
        if n:
            self.stats.update(wind=math.hypot(u, v), wdir=math.degrees(math.atan2(-u, -v)) % 360.0)
            self._watch(self.t, float(u), float(v))
            (j0, j1), (i0, i1) = span_(fj), span_(fi)
            need = (i0 < EDGE, i1 > nx - EDGE, j0 < EDGE, j1 > ny - EDGE)
            if any(need) and not self.full:
                keep, keep_c = self.got, self.gotc
                if self._grow(need):                 # (what burnt this step still has to be given off)
                    w, s = (GROW if need[0] else 0), (GROW if need[2] else 0)
                    self.got[s:s + ny, w:w + nx] = keep
                    if keep_c is not None:
                        self.gotc[s:s + ny, w:w + nx] = keep_c
        elif got <= 0.0:
            self.lit = False

    def embers(self, wind) -> list:
        """New fires ahead of the front from its embers: (x, y) of those that took.  ``wind(z)``: u, v at height z (m)."""
        import cupy as cp
        out = []
        while self.landed and self.landed[0][0] <= self.t:
            _, x, y = self.landed.pop(0)
            if self.ignite(x, y, self.t, 0.75 * CELL) > 0:
                self.stats["embers"] += 1
                out.append((x, y))
        if not self.lit or self.stats["flame_m"] < EMBER_FLAME:
            return out
        at = cp.flatnonzero((cp.abs(self.lfn) < 0.7 * CELL) & (self.ros > 0.05))
        km = len(at) * CELL / 1000.0
        k = self.rng.poisson(min(EMBER_KM * km, 40.0)) if len(at) else 0
        if not k:
            return out
        at = at[cp.asarray(self.rng.integers(0, len(at), k))]
        P = cp.asnumpy(cp.stack([at.astype(cp.float64), self.ros.ravel()[at], self.fuel.ravel()[at], self.mc.ravel()[at],
                                  cp.zeros(k) if self.canopy is None else self.cfb.ravel()[at] * self.Q[:, 2][self.canopy.ravel()[at]]]))
        for c, ros, fuel, mc, needles in P.T:
            hpa = float(ff.base(int(fuel), mc)[4]) + needles * ff.HEAT_J / 1e3
            if self.rng.random() > (0.15 if int(fuel) in ff.GRASS and not needles else 1.0):         # grass makes few that last
                continue
            z = min(EMBER_H * math.sqrt(hpa * ros / 1000.0) * self.rng.exponential(), 1500.0)
            u, v = wind(0.5 * z)
            i, j = c % self.n[1] + 0.5 + u * z / EMBER_FALL / CELL, c // self.n[1] + 0.5 + v * z / EMBER_FALL / CELL
            if not (EDGE <= i < self.n[1] - EDGE and EDGE <= j < self.n[0] - EDGE) or self.rng.random() > math.exp(-mc / 0.05):
                continue
            x, y = self.x0 + i * CELL, self.y0 + j * CELL
            if math.hypot(i - c % self.n[1], j - c // self.n[1]) <= 3:
                continue
            if needles:
                self.landed.append((self.t + EMBER_CROWN, x, y))
            elif self.ignite(x, y, self.t, 0.75 * CELL) > 0:
                self.stats["embers"] += 1
                out.append((x, y))
        return out

    def _watch(self, t, u, v):
        """A wind shift over the fire: 35 degrees or more within 15 minutes, with 4 m/s or more behind it."""
        if self._dirs and t - self._dirs[-1][0] < 30.0:
            return
        self._dirs.append((t, u, v))
        self._dirs = [d for d in self._dirs if t - d[0] <= 900.0]
        _, a, b = self._dirs[0]
        if math.hypot(u, v) < 4.0 or math.hypot(a, b) < 2.0:
            return
        turn = math.degrees(math.atan2(a * v - b * u, a * u + b * v))
        if abs(turn) >= 35.0 and (self.shift is None or t - self.shift["t"] > 900.0):
            self.shift = {"t": t, "turn": round(-turn), "wdir": round(math.degrees(math.atan2(-u, -v)) % 360.0)}

    def give(self, x0: float, y0: float, dx: float, ny: int, nx: int, rim: int = 0):
        """What burnt in the last step summed onto a grid: (dry fuel, water), kg/m2 of that grid."""
        import cupy as cp
        D, W = cp.zeros((ny, nx), cp.float32), cp.zeros((ny, nx), cp.float32)
        _run("give", self.n[0] * self.n[1], self.got, self.mc, D, W, I4(self.n[0]), I4(self.n[1]), I4(ny), I4(nx),
             F4(self.x0 - x0), F4(self.y0 - y0), F4(CELL), F4(dx), I4(rim),
             np.uint64(0) if self.gotc is None else self.gotc, F4(ff.FOLIAR))
        return D, W

    # ---------------------------------------------------------------- for the page
    def to_json(self, since: int = -1, at: float | None = None, stats: dict | None = None, shift="now") -> dict:
        """The fire now, or ``at`` a time before with that time's ``stats`` (the burnt map holds when each cell took
        fire, so the page hides what burns later than "t")."""
        import cupy as cp
        t = self.t or 0.0
        d = {"ver": self.version, "t": t if at is None else min(at, t), "cell": CELL,
             **{k: round(v, 3) if math.isfinite(v) else 0.0 for k, v in (stats or self.stats).items()},
             "shift": self.shift if shift == "now" else shift, "full": self.full, "out": not self.lit}
        if since != self.version and self.box is not None:
            if self._wire[0] != self.version:
                j0, j1, i0, i1 = self.box
                sub = self.tign[j0:j1, i0:i1]
                first = float(cp.nanmin(sub))
                # s since the first fire + 1, in 4 s steps; 0 unburnt
                code = cp.where(cp.isnan(sub), 0, cp.clip((cp.nan_to_num(sub) - first) / 4.0 + 1, 1, 65535)).astype(cp.uint16)
                self._wire = (self.version, {"x0": self.x0 + i0 * CELL, "y0": self.y0 + j0 * CELL, "nx": i1 - i0, "ny": j1 - j0,
                                             "t0": first, "tick": 4.0, "arr": base64.b64encode(cp.asnumpy(code).tobytes()).decode()})
                if self.canopy is not None:          # the share of the crowns burnt, 0-255
                    c = cp.asnumpy((255.0 * self.crowned[j0:j1, i0:i1] + 0.5).astype(cp.uint8))
                    self._wire[1]["crown"] = base64.b64encode(c.tobytes()).decode()
            d["grid"] = self._wire[1]
        return d


# ------------------------------------------------------------------ on a run
def _log_wind(z1: float) -> float:
    z0 = 0.05                                                                # (over grass, whatever the run's z0)
    return 1.0 if z1 <= ff.WIND_Z else math.log(ff.WIND_Z / z0) / math.log(z1 / z0)


def surface(p, box):
    """Patch p's lowest air over ``box`` (world m) for Fire.air, or None where they do not meet."""
    import cupy as cp
    from .sounding import KAPPA
    env, st, dx = p.env, p.state, p.env.grid.dx
    X0, Y0 = p.world_x0(), p.world_y0()
    i0, i1 = max(0, int((box[0] - X0) // dx) - 1), min(p.rect.nx, int((box[2] - X0) // dx) + 2)
    j0, j1 = max(0, int((box[1] - Y0) // dx) - 1), min(p.rect.ny, int((box[3] - Y0) // dx) + 2)
    if i1 - i0 < 2 or j1 - j0 < 2:
        return None
    s = (slice(j0, j1), slice(i0, i1))
    mx, my = env.motion
    fac = _log_wind(float(env.z_h[0]))
    u = (0.5 * (st.u[0, j0:j1, i0:i1] + st.u[0, j0:j1, i0 + 1:i1 + 1]) + mx) * fac
    v = (0.5 * (st.v[0, j0:j1, i0:i1] + st.v[0, j0 + 1:j1 + 1, i0:i1]) + my) * fac
    thb = getattr(st, "thb", None)
    th = st.thp[0][s] + (thb[0][s] if thb is not None and thb.ndim == 3 else float(env.base.thb[0]))
    pr, q = st.p[0][s], st.qv[0][s]
    tc = th * (pr / 1e5) ** KAPPA - 273.15
    es = 611.2 * cp.exp(17.67 * tc / (tc + 243.5))
    H = cp.clip(100.0 * q * pr / (0.622 + q) / es, 1.0, 100.0)
    w = 0.18 * (21.1 - tc) * (1.0 - cp.exp(-0.115 * H))                      # (firefuel.equilibrium)
    d = 0.942 * H ** 0.679 + 0.000499 * cp.exp(0.1 * H) + w
    a = 0.618 * H ** 0.753 + 0.000454 * cp.exp(0.1 * H) + w
    r = getattr(st, "_scratch", {}).get("mp_rainnc")
    rain = r[s] if r is not None and r.shape == (p.rect.ny, p.rect.nx) else cp.zeros_like(tc)
    F = cp.stack([cp.asarray(c, cp.float32) for c in (u, v, cp.maximum(cp.maximum(d, a), 0) * 0.01, cp.maximum(cp.minimum(d, a), 0) * 0.01, rain)])
    return F, X0 + i0 * dx, Y0 + j0 * dx, dx


def _depth(dx: float) -> float:
    return max(HEAT_Z, HEAT_DX * dx)


def heat(p, fire: Fire) -> None:
    """What burnt in the fire's last step into patch p's lowest levels as heat and vapour."""
    import cupy as cp
    env, st, dx = p.env, p.state, p.env.grid.dx
    D, W = fire.give(p.world_x0(), p.world_y0(), dx, p.rect.ny, p.rect.nx, rim=6)      # (not in its boundary zone)
    zw = np.asarray(env.z_w, float)
    depth = max(_depth(dx), zw[1] - zw[0])
    n = max(1, int(np.searchsorted(zw, 6.0 * depth)))
    share = sm.shares(zw[:n + 1], depth)
    # per kg of the model's own air (its layers are thinner over high ground), the heat as potential temperature
    thb = st.thb if st.thb.ndim == 3 else st.thb[:, None, None]
    ex = (st.p[:n] / 1e5) ** 0.2857
    rho = st.p[:n] / (287.04 * (thb[:n] + st.thp[:n]) * ex)
    ht = getattr(st, "ht", None)
    w = cp.asarray(share / np.diff(zw[:n + 1]), cp.float32)[:, None, None] / (rho if ht is None else rho * (1.0 - ht / zw[-1])[None])
    st.thp[:n] += (w * (ff.HEAT_J / 1005.0) / ex * D[None]).astype(st.thp.dtype)
    st.qv[:n] += (w * W[None]).astype(st.qv.dtype)


class Album:
    """The fire's numbers and smoke every PAST_EVERY s, for a page whose clock runs behind the model's."""

    def __init__(self):
        self.all, self.bytes, self._next = [], 0, -math.inf

    def add(self, fire: Fire, box) -> None:
        if fire.t < self._next:
            return
        import cupy as cp
        self._next = fire.t + PAST_EVERY
        # its light on the smoke over it: what is burning now, 0-1
        glow = None
        if fire.lit:
            D, _ = fire.give(box.x0, box.y0, box.dx, box.n, box.n)
            glow = cp.minimum(1.0, 1.6 * cp.sqrt(D / max(fire._since, 0.1) / 0.01))
        blob = box.packet(fire.t, glow=glow)
        self.all.append((fire.t, dict(fire.stats), fire.shift, blob))
        self.bytes += len(blob or b"")
        while self.bytes > PAST_BYTES and len(self.all) > 1:
            self.bytes -= len(self.all.pop(0)[3] or b"")

    def cut(self, t: float) -> None:
        """Without what was after ``t`` (a rollback)."""
        self.all = [q for q in self.all if q[0] <= t]
        self.bytes, self._next = sum(len(q[3] or b"") for q in self.all), -math.inf

    def at(self, t: float | None):
        """(t, stats, shift, smoke) of the last picture at or before ``t`` (None: the last), or None."""
        if t is None:
            return self.all[-1] if self.all else None
        return next((q for q in reversed(self.all) if q[0] <= t + 1e-6), None)


class RunFire:
    """The fires of a run (sim._wild_step), on the run's thread between model steps."""

    def __init__(self, sim, cfg: dict):
        self.sim, self.cfg, self.fire, self.smoke = sim, {**DEFAULTS, **cfg}, None, None
        self.todo = sorted(({"x": float(g["x"]), "y": float(g["y"]), "at": 60.0 * float(g.get("at_min") or 0.0)}
                            for g in self.cfg["ignitions"]), key=lambda g: g["at"])
        self.album = Album()
        self.next, self._embers, self._said = 0.0, 0.0, None
        self.hand = []                       # lit by anything but the setup: lit again after a rollback
        self._held, self._ck, self._seen, self._holds = None, None, -math.inf, False

    def _fuel(self, X, Y):
        lc, one = getattr(self.sim.env, "landcover", None), int(self.cfg.get("fuel") or 0)
        cat = lc.category(*self.sim.env.latlon(X, Y)) if lc is not None else np.full(np.shape(X), 10, np.uint8)
        f = ff.COVER[cat]
        return np.where(f > 0, min(max(one, 1), 13), 0).astype(np.uint8) if one else f

    def _canopy(self, X, Y):
        lc, one = getattr(self.sim.env, "landcover", None), int(self.cfg.get("fuel") or 0)
        if one:
            return np.where(self._fuel(X, Y) > 0, np.uint8(one in ff.TIMBER), 0)
        return np.zeros(np.shape(X), np.uint8) if lc is None else ff.CANOPY_COVER[lc.category(*self.sim.env.latlon(X, Y))]

    def ignite(self, x: float, y: float, t: float, why: str = "") -> bool:
        """A fire lit at (x, y) (ground m) at model time ``t`` by hand or by anything else (``why``); on the run's
        thread (from another: sim.command("ignite", ...))."""
        self.hand.append({"x": x, "y": y, "at": t, "why": why})
        return self._light(x, y, t, why)

    def _light(self, x: float, y: float, t: float, why: str = "") -> bool:
        note = self.sim.engine.note
        if self.fire is None:
            self.fire = self._new(x, y)
        n = self.fire.ignite(x, y, t)
        if n < 0 and not self.fire.lit and math.isfinite(x + y):     # (far from one burnt out: its grid is given up)
            v, self.fire = self.fire.version, self._new(x, y)
            self.fire.version = v + 1
            n = self.fire.ignite(x, y, t)
        at = f"({x / 1000:.1f}, {y / 1000:.1f}) km"
        if n < 0:
            note("fire", f"no fire at {at}: too far from the one burning")
        elif n:
            self._patch(x, y)
            note("fire", f"fire lit at {at}{' by ' + why if why else ''}")
        else:
            note("fire", f"nothing to burn at {at} (water, bare ground or already burnt)")
        return n > 0

    def _new(self, x: float, y: float) -> Fire:
        ter = self.sim.env.terrain
        return Fire(x, y, self._fuel, self.cfg["curing"], ter.height if ter is not None else None, self._environment(),
                    canopy_at=self._canopy if self.cfg["crown"] else None)

    # The engine's watchdog can go back to its checkpoint: the fire keeps one of its own from the same time, or the air
    # would be run again without its heat.
    _ARR = ("lfn", "tign", "left", "mc", "rain0", "crowned", "torch")
    _KEEP = ("x0", "y0", "t", "full", "lit", "box", "front_at", "shift", "_dirs", "_look", "stats", "n", "landed")

    def _hold(self) -> None:
        import cupy as cp
        f, S = self.fire, self.smoke
        self._held = {"t": self.sim.engine.t, "todo": list(self.todo), "f": f,
                      "arr": f and {k: cp.asnumpy(getattr(f, k)) for k in self._ARR if hasattr(f, k)},
                      "keep": f and {k: copy.copy(getattr(f, k)) for k in self._KEEP},
                      "smoke": S and (cp.asnumpy(S.q), S.x0, S.y0, S.dx)}

    def _back(self, t: float) -> None:
        import cupy as cp
        h = self._held
        if h is None or h["t"] > t + 60.0:
            return
        self.next = self._embers = t
        # (one lit by hand at the hold's own time came after it)
        self.todo = sorted(h["todo"] + [g for g in self.hand if g["at"] >= h["t"]], key=lambda g: g["at"])
        self.album.cut(h["t"])
        ver = self.fire.version if self.fire is not None else 0
        f = self.fire = h["f"]
        if f is not None:
            f.n, f.x0, f.y0 = list(h["keep"]["n"]), h["keep"]["x0"], h["keep"]["y0"]
            f._cover()
            for k, a in h["arr"].items():
                setattr(f, k, cp.asarray(a))
            for k, v in h["keep"].items():
                setattr(f, k, copy.copy(v))
            f.version = ver + 1
        self.smoke = None
        if h["smoke"] is not None:
            q, x0, y0, dx = h["smoke"]
            self.smoke = sm.Smoke(x0, y0, dx)
            self.smoke.q, self.smoke.x0, self.smoke.y0 = cp.asarray(q), x0, y0

    def place(self) -> None:
        """The air over the first fire planned, from the start: a run without a patch waits for storms."""
        if self.todo and not self.sim.engine.patches:
            self._patch(self.todo[0]["x"], self.todo[0]["y"])

    def _patch(self, x: float, y: float) -> None:
        """Model air over the fire: a patch round it where there is none, kept there while no storm asks for one."""
        eng = self.sim.engine
        if any(p.world_x0() < x < p.world_x0() + p.rect.nx * p.env.grid.dx
               and p.world_y0() < y < p.world_y0() + p.rect.ny * p.env.grid.dx for p in eng.patches):
            return
        from .forcing import StormStart
        if not eng.patches and eng.hold_point is None:
            eng.hold_point, self._holds = (x, y, 8000.0), True
        eng.add_start(StormStart(x=x, y=y, t0=eng.t, kind="bubble", radius=8000.0, strength=0.0, why="fire"))

    def _environment(self):
        env = self.sim.env
        fac = _log_wind(float(env.z_h[0]))
        s = env.sounding
        tc, td = float(s.T[0]) - 273.15, float(s.Td[0]) - 273.15
        rh = 100.0 * math.exp(17.67 * td / (td + 243.5) - 17.67 * tc / (tc + 243.5))
        return float(env.u_ground[0]) * fac, float(env.v_ground[0]) * fac, tc, rh

    def _profile(self, z):
        env = self.sim.env
        return np.interp(z, env.z_h, env.u_ground), np.interp(z, env.z_h, env.v_ground)

    def _box(self, grids) -> sm.Smoke:
        """The smoke's box, made at the first fire: the fire upwind of its middle; moved on when the fire nears its edge."""
        f = self.fire
        x, y = f.front_at or (f.x0 + 0.5 * f.n[1] * CELL, f.y0 + 0.5 * f.n[0] * CELL)
        if self.smoke is None:
            u, v = (float(q) for q in self._profile(2000.0))
            w = max(math.hypot(u, v), 1.0)
            k = min(w / 8.0, 1.0)
            fine = min((p.env.grid.dx for p in grids), default=1000.0)
            self.smoke = sm.Smoke(x, y, min(max(0.6 * fine, 100.0), 400.0), (k * u / w, k * v / w))
        elif f.lit and f.front_at:
            self.smoke.follow(x, y)
        return self.smoke

    def step(self) -> None:
        eng = self.sim.engine
        ck = eng._checkpoint[0] if eng._checkpoint else None
        if eng.t < self._seen - 1e-6:
            self._back(eng.t)
        self._seen = eng.t
        self._advance(eng, eng.t)
        if ck is not None and ck != self._ck:
            self._ck = ck
            self._hold()

    def _advance(self, eng, t: float) -> None:
        while self.todo and self.todo[0]["at"] <= t:
            g = self.todo.pop(0)
            self._light(g["x"], g["y"], t, g.get("why", ""))
        f = self.fire
        if f is None or t < self.next:
            return
        self.next = t + STEP
        grids = [p for p in list(eng.patches) + list(eng.nest_patches()) if p.state is not None]
        if f.lit:
            j0, j1, i0, i1 = f.box or (0, f.n[0], 0, f.n[1])
            m = 2 * EDGE
            box = (f.x0 + (i0 - m) * CELL, f.y0 + (j0 - m) * CELL, f.x0 + (i1 + m) * CELL, f.y0 + (j1 + m) * CELL)
            f.air([s for s in (surface(p, box) for p in grids) if s is not None], self._environment())
        last = f.t
        dt = f.step(t)
        f._since = dt
        S = self._box(grids)
        if dt > 0.0:
            if self.cfg["heat"]:
                for p in grids:
                    heat(p, f)
            S.emit(f.give(S.x0, S.y0, S.dx, S.n, S.n)[0], _depth(min((p.env.grid.dx for p in grids), default=0.0)))
            if self._holds and f.front_at:
                eng.hold_point = (*f.front_at, 8000.0)
            if self.cfg["spotting"] and t >= self._embers:
                self._embers = t + LOOK
                f.embers(self._profile)
        if last is not None and t > last:
            S.background(*self._profile(sm.ZH))
            for p in grids:
                S.wind_from(p)
            S.step(t - last)
            self.album.add(f, S)
        if f.shift is not None and f.shift is not self._said:
            self._said = f.shift
            eng.note("fire", f"wind shift over the fire: {abs(f.shift['turn'])} deg, now from {f.shift['wdir']:03d}: "
                             "a flank is becoming the head")

    def to_json(self, since: int = -1, at: float | None = None) -> dict:
        now = self.fire.t or 0.0
        if at is None or at >= now - PAST_EVERY:
            return self.fire.to_json(since)
        old = self.album.at(at)
        return self.fire.to_json(since, at, old[1] if old else dict.fromkeys(self.fire.stats, 0.0), old[2] if old else None)


# ------------------------------------------------------------------ chase mode's test scene (no model)
class Demo:
    """The fire and its smoke alone in a made-up wind for chase mode's ?scene=fire: a south-westerly, then a shift to the
    north-west after SHIFT s, and a made-up updraft over the front.  Follows the wall clock."""
    SHIFT, LEAD, STEP = 420.0, 900.0, 3.0

    def __init__(self, x: float, y: float, now: float):
        self.t0, self.album = now, Album()
        self.fire = Fire(x, y, None, 95.0, air=(6.0, 6.0, 33.0, 12.0))
        self.smoke = sm.Smoke(x, y, 100.0, (0.7, 0.7))
        self.fire.ignite(x, y, 0.0)
        self.fire.step(0.0)
        self.at(self.LEAD)

    def wind(self, t, z=ff.WIND_Z):
        a = math.radians(225.0 + 90.0 * min(max((t - self.LEAD - self.SHIFT) / 60.0, 0.0), 1.0))
        s = 9.0 * (1.0 + 0.2 * np.minimum(np.asarray(z) / 500.0, 4.0))
        return -s * math.sin(a), -s * math.cos(a)

    def at(self, t: float) -> None:
        import cupy as cp
        f, S = self.fire, self.smoke
        c = S.dx * (cp.arange(S.n) + 0.5)
        zh = cp.asarray(sm.ZH)[:, None, None]
        while f.t < t - 1e-6:
            b = min(f.t + self.STEP, t)
            f.air((), (*self.wind(b), 33.0, 12.0))
            dt = f._since = f.step(b)
            S.emit(f.give(S.x0, S.y0, S.dx, S.n, S.n)[0], HEAT_Z)
            u, v = self.wind(b, sm.ZH)
            S.background(u, v)
            if f.front_at:                               # the updraft: over the front, leaning with the wind, to 4 km
                up = 9.0
                X = S.x0 + c[None, None] - f.front_at[0] - cp.asarray(u)[:, None, None] * zh / up
                Y = S.y0 + c[None, :, None] - f.front_at[1] - cp.asarray(v)[:, None, None] * zh / up
                r2 = (X * X + Y * Y) / (500.0 + 0.25 * zh) ** 2
                S.W[2] = (up * cp.exp(-r2) * cp.minimum(zh / 300.0, 1.0) * cp.clip((4500.0 - zh) / 1500.0, 0, 1)).astype(cp.float32)
            S.step(dt)
            self.album.add(f, S)
            del self.album.all[:-1]                      # (only the last is shown)

    def poll(self, now: float, since: int) -> dict:
        self.at(self.LEAD + min(now - self.t0, 5400.0))
        u, v = self.wind(self.fire.t)
        return {**self.fire.to_json(since), "u": float(u), "v": float(v)}


_DEMO: dict = {}
_DEMO_LOCK = threading.Lock()


def demo(x: float, y: float, now: float, since: int) -> dict:
    """The demo fire lit near (x, y): the one under way while it is polled, a new one after a minute's silence."""
    with _DEMO_LOCK:
        d = _DEMO.get("d")
        if d is None or now - _DEMO["seen"] > 60.0:
            d = _DEMO["d"] = Demo(x, y, now)
        _DEMO["seen"] = now
        return d.poll(now, since)


def demo_smoke():
    """The demo fire's last smoke, or None."""
    d = _DEMO.get("d")
    return d.album.at(None) if d is not None else None
