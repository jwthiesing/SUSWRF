"""GR2Analyst / Supercell-Wx placefiles of a run's run-max swaths: storm tracks (2-5 km updraft
helicity), wind swaths and vorticity swaths, the page's ``uhtrack``, ``windtrack`` and ``vorttrack``.

The swath is one PNG on the viewer's map grid (Lambert), drawn by the placefile's Image statement
as a mesh of triangles whose corners carry their latitude and longitude, so the picture follows the
viewer's own projection; a label marks the run's strongest UH.  GR2Analyst 3 reads each Image vertex
as "%f,%f,%f,%f" (no space before a comma), needs a Font for a Text, and re-reads the placefile
every RefreshSeconds; each new swath gets a new image URL, so a picture it cached is never shown
again.  The same viewer that polls the radars (127.0.0.1, or another computer with --lan) reads it
from /poll/<name>.txt.
"""
from __future__ import annotations

import math
import struct
import zlib

import numpy as np

from .products import ASINH, CODECS

# the page's palettes (web/js/colors.js: uh, wspd, vortmax), linear between stops, transparent below the first
STOPS = {
    "uhtrack": [(0, (0, 0, 0, 0)), (25, (90, 90, 120, 140)), (75, (60, 150, 230, 255)), (150, (60, 220, 90, 255)),
                (300, (245, 230, 40, 255)), (500, (245, 130, 30, 255)), (800, (230, 30, 30, 255)),
                (1200, (250, 110, 240, 255)), (2000, (255, 255, 255, 255))],
    "windtrack": [(0, (20, 20, 40, 0)), (5, (50, 70, 120, 160)), (10, (40, 140, 210, 255)), (15, (50, 200, 120, 255)),
                  (20, (240, 230, 40, 255)), (25, (245, 150, 30, 255)), (32, (230, 30, 30, 255)),
                  (40, (250, 100, 240, 255)), (55, (255, 255, 255, 255))],
    "vorttrack": [(0.002, (240, 200, 160, 0)), (0.005, (240, 190, 90, 170)), (0.01, (245, 150, 60, 255)), (0.03, (230, 30, 30, 255)),
                  (0.1, (255, 120, 255, 255)), (0.3, (255, 255, 255, 255)), (1.0, (110, 255, 255, 255))],
}
TITLES = {"uhtrack": "run-max 2-5 km updraft helicity (m2/s2)", "windtrack": "run-max lowest-level wind (m/s)",
          "vorttrack": "run-max lowest-level cyclonic vorticity (1/s)"}
NAMES = {"uhtrack": "storm tracks (run-max UH)", "windtrack": "wind swaths (run-max)",
         "vorttrack": "vorticity swaths (run-max)"}
# transparent below: over the radar, the faint low end (on the page the patches' ambient wind, weak
# UH under every updraft) would only veil the echo
VISIBLE = {"uhtrack": 25.0, "windtrack": 15.0, "vorttrack": 0.005}
MAX_SIDE = 4096               # px: a larger swath is max-pooled down (viewers' texture limit)
MESH_KM = 20.0                # km between the mesh's corners (the projections differ by far less inside one)


def lut(name: str) -> np.ndarray:
    """RGBA (256, 4) for a swath's codes; code 0 (no data) transparent."""
    scale, offset, _, _ = CODECS[name]
    vals = (np.arange(256) - offset) / scale
    v = np.array([s[0] for s in STOPS[name]], float)
    low = max(v[0], VISIBLE[name])
    if name in ASINH:                              # evenly in the codes' own scale, as the page draws it
        v, low = np.arcsinh(v / ASINH[name]), math.asinh(low / ASINH[name])
    c = np.array([s[1] for s in STOPS[name]], float)
    out = np.stack([np.interp(vals, v, c[:, k]) for k in range(4)], axis=1)
    out[vals < low] = 0.0
    out[0] = 0.0
    return np.rint(out).astype(np.uint8)


def first_code(name: str) -> int:
    """The lowest code drawn (VISIBLE)."""
    scale, offset, _, _ = CODECS[name]
    v = VISIBLE[name]
    return int(math.ceil((math.asinh(v / ASINH[name]) if name in ASINH else v) * scale + offset))


def png(rgba: np.ndarray) -> bytes:
    """An RGBA image (h, w, 4) uint8 as PNG."""
    h, w = rgba.shape[:2]
    raw = np.zeros((h, 1 + 4 * w), np.uint8)          # filter byte 0 (none) on every row
    raw[:, 1:] = rgba.reshape(h, 4 * w)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))


def mosaic(tiles: list, name: str, min_code: int | None = None):
    """A swath's map tiles (swaths.map_tiles: coarse grids first, finer ones over them) pieced together at the finest
    spacing among them and cropped to where it reaches ``min_code`` (default: where it is drawn, VISIBLE): (codes
    (ny, nx) uint8, row 0 the north edge, the highest of the cells in each pixel where it would be over MAX_SIDE a side;
    (x0, y0, x1, y1) in map metres), or None if it has none yet."""
    min_code = first_code(name) if min_code is None else min_code
    lst = []
    for m, a in tiles:
        jj, ii = np.nonzero(a >= min_code)
        if jj.size:
            h = (m["x1"] - m["x0"]) / m["nx"]
            lst.append((h, m["x0"], m["y0"], a, m["x0"] + (int(ii.min()) - 1) * h, m["y0"] + (int(jj.min()) - 1) * h,
                        m["x0"] + (int(ii.max()) + 2) * h, m["y0"] + (int(jj.max()) + 2) * h))
    if not lst:
        return None
    x0, y0 = min(q[4] for q in lst), min(q[5] for q in lst)
    x1, y1 = max(q[6] for q in lst), max(q[7] for q in lst)
    px = max(min(q[0] for q in lst), max(x1 - x0, y1 - y0) / MAX_SIDE)
    nx, ny = (min(MAX_SIDE, max(1, math.ceil(d / px - 1e-6))) for d in (x1 - x0, y1 - y0))
    full = np.zeros((ny, nx), np.uint8)
    for h, tx, ty, a, *_ in lst:
        n = a.shape[0]
        if h > 0.999 * px:                       # its cells are pixels or larger: each pixel from the cell it is in
            i, j = (np.floor((c0 + (np.arange(m) + 0.5) * px - t) / h).astype(int) for c0, m, t in ((x0, nx, tx), (y0, ny, ty)))
            c, r = np.nonzero((i >= 0) & (i < n))[0], np.nonzero((j >= 0) & (j < n))[0]
            if c.size and r.size:
                at = np.ix_(r, c)
                full[at] = np.maximum(full[at], a[np.ix_(j[r], i[c])])
        else:                                    # smaller: the highest of those in it
            i, j = (np.floor((t + (np.arange(n) + 0.5) * h - c0) / px).astype(int) for c0, t in ((x0, tx), (y0, ty)))
            jj, ii = np.nonzero(a)
            ok = (i[ii] >= 0) & (i[ii] < nx) & (j[jj] >= 0) & (j[jj] < ny)
            np.maximum.at(full, (j[jj[ok]], i[ii[ok]]), a[jj[ok], ii[ok]])
    return full[::-1].copy(), (x0, y0, x0 + nx * px, y0 + ny * px)


def image(tiles: list, name: str):
    """(PNG bytes, (x0, y0, x1, y1)) of a swath, or None."""
    m = mosaic(tiles, name)
    if m is None:
        return None
    codes, box = m
    return png(lut(name)[codes]), box


def text(name: str, box, proj, image_url: str | None, title: str, refresh: int = 30, peak: dict | None = None,
         label: str = "") -> str:
    """The placefile: the swath's image over ``box`` (map metres, None: no swath yet) and, for the
    storm tracks, a label on the run's strongest UH (``peak``: value, x, y, hover text in ``label``)."""
    lines = [f"; Atmos-WRF: {TITLES[name]}", f"Title: {title}", f"RefreshSeconds: {int(refresh)}",
             "Threshold: 999"]
    if box is not None and image_url:
        x0, y0, x1, y1 = box
        nqx = min(max(1, math.ceil((x1 - x0) / (MESH_KM * 1000.0))), 48)
        nqy = min(max(1, math.ceil((y1 - y0) / (MESH_KM * 1000.0))), 48)
        tu = np.linspace(0.0, 1.0, nqx + 1)
        tv = np.linspace(0.0, 1.0, nqy + 1)
        X, Y = np.meshgrid(x0 + tu * (x1 - x0), y1 - tv * (y1 - y0))       # tv 0 at the top (north)
        lat, lon = proj.inv(X, Y)
        v = lambda a, b: f"{lat[b, a]:.5f},{lon[b, a]:.5f},{tu[a]:.5f},{tv[b]:.5f}"
        lines.append(f"Image: {image_url}")
        for b in range(nqy):
            for a in range(nqx):
                lines += [v(a, b), v(a + 1, b), v(a + 1, b + 1), v(a, b), v(a + 1, b + 1), v(a, b + 1)]
        lines.append("End:")
    if peak:
        la, lo = proj.inv(peak["x"], peak["y"])
        uh = round(peak["value"])
        lines += ['Font: 1, 13, 1, "Arial"', "Color: 255 255 255",
                  f'Text: {float(la):.5f}, {float(lo):.5f}, 1, "UH {uh}", "{label}"']
    return "\n".join(lines) + "\n"
