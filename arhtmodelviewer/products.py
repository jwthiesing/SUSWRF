"""Map products of the ArWen patches, packed as 8-bit codes for the browser.

Every product is a (ny, nx) uint8 array per patch; ``CODECS`` gives the
value of a code (value = (code - offset) / scale, code 0 = no data), the
same convention the Level II moments use.  The products in ``ASINH`` carry
the asinh of their value over that number instead (okubo.py).
"""
from __future__ import annotations

import logging
import zlib

import numpy as np

from . import okubo

log = logging.getLogger(__name__)

# name: (scale, offset, units, label)
CODECS = {
    "cref": (2.0, 66.0, "dBZ", "Composite reflectivity"),
    "ref1km": (2.0, 66.0, "dBZ", "1 km AGL reflectivity"),
    "reflow": (2.0, 66.0, "dBZ", "Lowest-level reflectivity"),
    "thp": (8.0, 128.0, "K", "Surface theta' (cold pools)"),
    # +-0.25 hPa steps from -42 to +21 hPa: mesolows and cold-pool highs fit, a violent tornado's core clips at the low end
    "pprime": (4.0, 170.0, "hPa", "Surface pressure perturbation"),
    "wmax": (2.0, 1.0, "m/s", "Max updraft"),
    "uh25": (0.1, 1.0, "m2/s2", "2-5 km updraft helicity"),
    "wspd": (2.0, 1.0, "m/s", "Lowest-level wind speed"),
    "wspdsr": (2.0, 1.0, "m/s", "Lowest-level storm-relative wind speed"),
    "vort": (500.0, 128.0, "1/s", "Lowest-level vertical vorticity"),    # +-0.254: tornado-like vortices fit
    "conv": (1000.0, 128.0, "1/s", "Surface convergence"),               # +-0.127 1/s in 0.001 1/s steps
    "rain": (8.0, 1.0, "mm", "Accumulated rain (log2 scale)"),
    "uhtrack": (0.1, 1.0, "m2/s2", "Run-max 2-5 km UH (storm tracks)"),
    "windtrack": (2.0, 1.0, "m/s", "Run-max lowest-level wind (wind swaths)"),
    "efswath": (2.0, 1.0, "m/s", "EF swath: the tornadoes' run-max wind (grids of 200 m or finer)"),
    # Okubo-Weiss (okubo.py): the codes are of asinh(value / ASINH[name])
    "ow": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "Lowest-level Okubo-Weiss"),
    "ow01": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "0-1 km minimum Okubo-Weiss"),
    "ow03": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "0-3 km minimum Okubo-Weiss"),
    "ow1km": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "1 km AGL Okubo-Weiss"),
    "ow3km": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "3 km AGL Okubo-Weiss"),
    "ow5km": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "5 km AGL Okubo-Weiss"),
    "owtrack": (okubo.CODE_SCALE, okubo.CODE_OFFSET, "1/s2", "Run-min lowest-level Okubo-Weiss (each grid at its own spacing)"),
    # hurricane runs (hurricane.py)
    "ir": (1.5, 166.0, "C", "Simulated IR satellite (10.3 um)"),
    "sst": (7.0, 1.0, "C", "Sea-surface temperature"),
    "slp": (1.6, -1407.0, "hPa", "Sea-level pressure"),
    "vis": (15.0, 1.0, "km", "Visibility in snow (winter mode)"),
    "snow": (2.0, 1.0, "cm", "Snow on the ground (winter mode)"),
    "wind10": (2.0, 1.0, "m/s", "10 m wind (1-min sustained)"),
}

ASINH = dict.fromkeys(okubo.PRODUCTS + ("owtrack",), okubo.ASINH_S)

TRACK_TILE = 64


class TrackStore:
    """Run-max swaths on world-anchored tiles (they outlive the patches)."""

    def __init__(self):
        self.tiles = {}   # (name, ti, tj) -> uint8 (T, T)

    def update(self, name: str, rect, codes: np.ndarray) -> None:
        T = TRACK_TILE
        i0, j0, ny, nx = rect.i0, rect.j0, codes.shape[0], codes.shape[1]
        for tj in range(j0 // T, (j0 + ny - 1) // T + 1):
            for ti in range(i0 // T, (i0 + nx - 1) // T + 1):
                a0, a1 = max(ti * T, i0), min((ti + 1) * T, i0 + nx)
                b0, b1 = max(tj * T, j0), min((tj + 1) * T, j0 + ny)
                sub = codes[b0 - j0:b1 - j0, a0 - i0:a1 - i0]
                if not sub.any():
                    continue
                key = (name, ti, tj)
                tile = self.tiles.get(key)
                if tile is None:
                    tile = self.tiles[key] = np.zeros((T, T), np.uint8)
                view = tile[b0 - tj * T:b1 - tj * T, a0 - ti * T:a1 - ti * T]
                np.maximum(view, sub, out=view)

    def rescale(self, factor: int) -> None:
        """The swaths onto a grid ``factor`` (2) times coarser -- each new cell the most of the 2 x 2 it covers -- or
        (-2) twice finer (each cell repeated): the run's grid was regridded (Engine.regrid)."""
        T = TRACK_TILE
        old, self.tiles = self.tiles, {}
        for (name, ti, tj), a in old.items():
            j, i = np.nonzero(a)
            if not len(j):
                continue
            I, J = ti * T + i, tj * T + j               # world cells
            v = a[j, i]
            if factor == 2:
                pts = [(I // 2, J // 2, v)]
            else:
                pts = [(2 * I + di, 2 * J + dj, v) for di in (0, 1) for dj in (0, 1)]
            for II, JJ, vv in pts:
                ti2, tj2 = II // T, JJ // T
                for key in set(zip(ti2.tolist(), tj2.tolist())):
                    m = (ti2 == key[0]) & (tj2 == key[1])
                    tile = self.tiles.setdefault((name,) + key, np.zeros((T, T), np.uint8))
                    np.maximum.at(tile, (JJ[m] - key[1] * T, II[m] - key[0] * T), vv[m])

    def pack(self, t: float, name: str, dx: float) -> bytes | None:
        T = TRACK_TILE
        items = [((ti, tj), a) for (n, ti, tj), a in self.tiles.items() if n == name]
        if not items:
            return None
        lst = [({"x0": ti * T * dx, "y0": tj * T * dx, "x1": (ti + 1) * T * dx, "y1": (tj + 1) * T * dx,
                 "nx": T, "ny": T}, a.copy()) for (ti, tj), a in items]
        return pack_frame_product(t, name, lst)


def _encode(val, name, mask=None):
    import cupy as cp
    scale, offset, _, _ = CODECS[name]
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return cp.asnumpy(code.astype(cp.uint8))


def updraft_helicity(patch):
    """2-5 km updraft helicity (m2/s2, WRF's definition: the integral of w * zeta, >= 0), (ny, nx)."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh, dx = env.z_h, env.grid.dx
    k2 = int(np.searchsorted(zh, 2000.0))
    k5 = int(np.searchsorted(zh, 5000.0))
    dz = cp.asarray(np.diff(env.z_w)[k2:k5], dtype=cp.float32)[:, None, None]
    u = st.u[k2:k5]
    v = st.v[k2:k5]
    # vorticity at cell centres from the C-grid winds
    um = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vm = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(vm, dx, axis=2) - cp.gradient(um, dx, axis=1))   # cyclonic +
    wm = 0.5 * (st.w[k2:k5] + st.w[k2 + 1:k5 + 1])
    return cp.maximum((wm * zeta * dz).sum(axis=0), 0.0)


PPRIME_SMOOTH_M = 30000.0       # over terrain: the scale of the terrain-following background that is taken out


def pressure_perturbation(patch):
    """Lowest-level pressure perturbation (hPa), (ny, nx), on the GPU.

    On flat ground it is the model's own p' = p - pb: the full pressure less the base state's at that level.
    Over terrain the base pressure differs column to column with the ground's height, so the background is
    a wide (~30 km) running mean of the lowest-level pressure instead; mesolows, cold-pool highs and the
    tornado's own pressure drop are all narrower than that and stay in."""
    import cupy as cp
    env, st = patch.env, patch.state
    p0 = st.p[0].astype(cp.float32)
    if getattr(env, "terrain", None) is None:
        pb0 = float(np.asarray(env.base.pb, dtype=np.float64).reshape(-1)[0])
        return (p0 - pb0) * 0.01
    import cupyx.scipy.ndimage as cnd
    w = max(3, int(round(PPRIME_SMOOTH_M / env.grid.dx)) | 1)
    return (p0 - cnd.uniform_filter(p0, w, mode="nearest")) * 0.01


def low_wind(patch):
    """Lowest-level ground-relative wind speed (m/s) and the cell-centre grid-relative winds."""
    import cupy as cp
    st = patch.state
    u0 = 0.5 * (st.u[0, :, 1:] + st.u[0, :, :-1])
    v0 = 0.5 * (st.v[0, 1:, :] + st.v[0, :-1, :])
    mx, my = patch.env.motion
    return cp.sqrt((u0 + mx) ** 2 + (v0 + my) ** 2), u0, v0


def storm_relative_speed(patch, u0, v0, storm_motion):
    """Speed (m/s) of low_wind's cell-centre winds less the storm motion.  ``storm_motion`` is ground-relative and along
    the model's grid (Environment.storm_motion), so the grid's own motion goes back onto the winds first."""
    import cupy as cp
    mx, my = patch.env.motion
    cx, cy = (float(c) for c in storm_motion)
    return cp.sqrt((u0 + mx - cx) ** 2 + (v0 + my - cy) ** 2)


def surface_convergence(patch):
    """Lowest-level horizontal convergence -div(V_h) (1/s) on the Arakawa C-grid."""
    st, dx = patch.state, float(patch.env.grid.dx)
    dudx = (st.u[0, :, 1:] - st.u[0, :, :-1]) / dx
    dvdy = (st.v[0, 1:, :] - st.v[0, :-1, :]) / dx
    return -(dudx + dvdy)


_SWATH = {}


def _swath_kernels():
    """swath_codes' arithmetic in two kernels: every operator rounded, in the order of updraft_helicity, low_wind and
    _encode (the results are theirs to the bit); the sum over the levels stays CuPy's own between them."""
    import cupy as cp
    if "codes" not in _SWATH:
        _SWATH["uh"] = cp.ElementwiseKernel(
            "raw float32 u, raw float32 v, raw float32 w, raw float32 dz, float32 d1, float32 d2, float32 cyc, "
            "int32 ny, int32 nx", "float32 y", """
            const int ii = i % nx, jj = (i / nx) % ny, kk = i / ((ptrdiff_t)ny * nx);     // (i: CuPy's flat index)
            #define UM(J) __fmul_rn(0.5f, __fadd_rn(u[kk * ush + (ptrdiff_t)(J) * (nx + 1) + ii + 1], \\
                                                    u[kk * ush + (ptrdiff_t)(J) * (nx + 1) + ii]))
            #define VM(I) __fmul_rn(0.5f, __fadd_rn(v[kk * vsh + (ptrdiff_t)(jj + 1) * nx + (I)], \\
                                                    v[kk * vsh + (ptrdiff_t)jj * nx + (I)]))
            const ptrdiff_t ush = (ptrdiff_t)ny * (nx + 1), vsh = (ptrdiff_t)(ny + 1) * nx, wsh = (ptrdiff_t)ny * nx;
            const int i0 = ii > 0 ? ii - 1 : 0, i1 = ii < nx - 1 ? ii + 1 : ii;
            const int j0 = jj > 0 ? jj - 1 : 0, j1 = jj < ny - 1 ? jj + 1 : jj;
            const float gx = __fdiv_rn(__fsub_rn(VM(i1), VM(i0)), i1 - i0 == 2 ? d2 : d1);
            const float gy = __fdiv_rn(__fsub_rn(UM(j1), UM(j0)), j1 - j0 == 2 ? d2 : d1);
            const float zeta = __fmul_rn(cyc, __fsub_rn(gx, gy));
            const ptrdiff_t c = kk * wsh + (ptrdiff_t)jj * nx + ii;
            const float wm = __fmul_rn(0.5f, __fadd_rn(w[c], w[c + wsh]));
            y = __fmul_rn(__fmul_rn(wm, zeta), dz[kk]);
            #undef UM
            #undef VM
            """, "arht_swath_uh", options=("-fmad=false",))
        _SWATH["codes"] = cp.ElementwiseKernel(
            "float32 s, raw float32 u, raw float32 v, float32 mx, float32 my, float32 a0, float32 b0, float32 a1, "
            "float32 b1, int32 nx, int32 n", "float32 uh, raw uint8 out", """
            #define CODE(x, a, b) (unsigned char)(min(max(rintf(__fadd_rn(__fmul_rn((x), (a)), (b))), 1.0f), 255.0f))
            const int j = i / nx, c = i % nx;
            uh = isnan(s) ? (float)(NAN) : max(s, 0.0f);
            const float uu = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(u[i + j + 1], u[i + j])), mx);
            const float vv = __fadd_rn(__fmul_rn(0.5f, __fadd_rn(v[i + nx], v[i])), my);
            const float ws = __fsqrt_rn(__fadd_rn(__fmul_rn(uu, uu), __fmul_rn(vv, vv)));
            out[i] = isnan(uh) ? 0 : CODE(uh, a0, b0);
            out[n + i] = isnan(ws) ? 0 : CODE(ws, a1, b1);
            #undef CODE
            """, "arht_swath_codes", options=("-fmad=false",),
            preamble="#ifndef NAN\n#define NAN __int_as_float(0x7fffffff)\n#endif\n")          # (cp.maximum's)
    return _SWATH["uh"], _SWATH["codes"]


def swath_codes(patch):
    """One patch's part of the run-max swaths now: ({"uhtrack": codes, "windtrack": codes}, the
    2-5 km UH itself, on the GPU)."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh, dx, cyc, (mx, my) = env.z_h, env.grid.dx, getattr(env, "cyc", 1.0), env.motion
    ny, nx = st.w.shape[1:]
    k2, k5 = int(np.searchsorted(zh, 2000.0)), int(np.searchsorted(zh, 5000.0))
    # (Python numbers only: a NumPy one would make the original's arithmetic double)
    plain = getattr(cp, "__cpu_backend__", False) and not getattr(cp, "__metal_backend__", False)     # (the CPU backend)
    if (plain or k5 <= k2 or ny < 2 or nx < 2
            or not all(type(a) in (int, float) for a in (dx, cyc, mx, my))
            or not all(a.dtype == cp.float32 and a.flags.c_contiguous for a in (st.u, st.v, st.w))
            or st.u.shape[1:] != (ny, nx + 1) or st.v.shape[1:] != (ny + 1, nx)):
        uh = updraft_helicity(patch)
        return {"uhtrack": _encode(uh, "uhtrack"), "windtrack": _encode(low_wind(patch)[0], "windtrack")}, uh
    key = (id(env.z_w), k2, k5)
    dz = _SWATH.get("dz")
    if dz is None or dz[0] != key:
        dz = _SWATH["dz"] = (key, cp.asarray(np.diff(env.z_w)[k2:k5], dtype=cp.float32), env.z_w)
    term, codes = _swath_kernels()
    y = term(st.u[k2:k5], st.v[k2:k5], st.w[k2:k5 + 1], dz[1], dx, 2.0 * dx, cyc, ny, nx,
             cp.empty((k5 - k2, ny, nx), cp.float32))
    out = cp.empty((2, ny, nx), cp.uint8)
    (a0, b0), (a1, b1) = CODECS["uhtrack"][:2], CODECS["windtrack"][:2]
    uh = cp.empty((ny, nx), cp.float32)
    codes(y.sum(axis=0), st.u[0], st.v[0], mx, my, a0, b0, a1, b1, nx, ny * nx, uh, out)
    out = cp.asnumpy(out)
    return {"uhtrack": out[0], "windtrack": out[1]}, uh


def patch_products(patch, fields=None) -> dict:
    """{name: uint8 (ny, nx)} for one patch.  ``fields`` (radar.PatchRadarFields)
    supplies the ArWen reflectivity if it is already computed."""
    import cupy as cp
    from .radar import PatchRadarFields

    env, st = patch.env, patch.state
    # (the radar fields are cached between their refreshes, but a nest that follows its vortex or is resized keeps
    # its patch's id, and so does a re-fit: fields from before, drawn at the new place -- the odd frame of echo
    # offset inside a zoom's box, made at once when the auto zoom changes a zoom -- so they are made again unless
    # they are for this place and shape)
    if (fields is None or fields.patch_id != patch.id or fields.nx != patch.rect.nx or fields.ny != patch.rect.ny
            or abs(fields.dx - patch.env.grid.dx) > 1e-6 or abs(fields.x0 - patch.world_x0()) > 1e-3
            or abs(fields.y0 - patch.world_y0()) > 1e-3):
        fields = PatchRadarFields(patch)
    dbz = fields.dbz
    out = {}
    out["cref"] = _encode(dbz.max(axis=0), "cref", dbz.max(axis=0) > -30)
    zh = env.z_h
    k1 = int(np.clip(np.searchsorted(zh, 1000.0) - 1, 0, len(zh) - 2))
    t1 = float((1000.0 - zh[k1]) / (zh[k1 + 1] - zh[k1]))
    d1 = dbz[k1] * (1 - t1) + dbz[k1 + 1] * t1
    out["ref1km"] = _encode(d1, "ref1km", d1 > -30)
    out["reflow"] = _encode(dbz[0], "reflow", dbz[0] > -30)
    out["thp"] = _encode(st.thp[0], "thp")
    out["pprime"] = _encode(pressure_perturbation(patch), "pprime")
    out["wmax"] = _encode(cp.maximum(st.w.max(axis=0), 0.0), "wmax")
    out["uh25"] = _encode(updraft_helicity(patch), "uh25")
    dx = env.grid.dx
    wspd, u0, v0 = low_wind(patch)
    out["wspd"] = _encode(wspd, "wspd")
    sm = getattr(env, "storm_motion", None)
    if sm is not None and np.isfinite(sm).all():         # (without one there is no such map, and the page says so)
        out["wspdsr"] = _encode(storm_relative_speed(patch, u0, v0, sm), "wspdsr")
    z0 = cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0)
    out["vort"] = _encode(z0, "vort")
    out["conv"] = _encode(surface_convergence(patch), "conv")
    out.update(okubo.patch_codes(patch))
    rain = st._scratch.get("mp_rainnc") if hasattr(st, "_scratch") else None
    if rain is not None and rain.shape == (patch.rect.ny, patch.rect.nx):
        out["rain"] = _encode(cp.log2(1.0 + rain), "rain", rain > 0.05)
    from . import hurricane
    # the simulated IR satellite in every run (its anvils, overshooting tops and cold rings), not only hurricanes
    try:
        out["ir"] = _encode(hurricane.ir_brightness(patch), "ir")
    except Exception:                                    # a state without what it needs: no IR, never no frame
        log.debug("no IR for patch %s", patch.id, exc_info=True)
    cfg = getattr(env, "winter", None)
    if cfg is not None:
        from . import winter
        w = winter.fields(patch, cfg)
        out["vis"] = _encode(w["vis"], "vis")
        out["snow"] = _encode(w["snow"], "snow", w["snow"] > 0.25)
    ocean = getattr(env, "ocean", None)
    if ocean is not None:
        sst, water = ocean.maps(patch, env.clock)
        out["sst"] = _encode(sst - 273.15, "sst", water)
        out["slp"] = _encode(hurricane.surface_pressure(env, st) / 100.0, "slp")
        out["wind10"] = _encode(hurricane.ten_metre_wind(env, st), "wind10")
    return out


def pack_frame_product(t: float, name: str, patches: list, storm_motion: dict | None = None) -> bytes:
    """Binary payload: u32 header length, JSON header, then each patch's codes.
    ``patches``: list of (rect_json, uint8 array).  ``storm_motion``: what a storm-relative map took off its winds."""
    import json
    header = {"t": t, "product": name, "codec": CODECS[name][:3], "patches": []}
    if name in ASINH:
        header["asinh"] = ASINH[name]
    if storm_motion is not None:
        header["storm_motion"] = storm_motion
    blobs = []
    off = 0
    for meta, arr in patches:
        m = dict(meta)
        m["offset"] = off
        header["patches"].append(m)
        b = np.ascontiguousarray(arr).tobytes()
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode()
    pad = (-(4 + len(hj))) % 4
    return len(hj + b" " * pad).to_bytes(4, "little") + hj + b" " * pad + b"".join(blobs)


def compress(b: bytes) -> bytes:
    return zlib.compress(b, 1)
