"""The aerosols of Thompson's aerosol-aware schemes (mp_physics 28 and 38, and TEMPO): what a run starts from and what blows in through its edges.

START.  WRF's monthly climatology of water- and ice-friendly aerosols (QNWFA_QNIFA_SIGMA_MONTHLY.dat: 1 degree, 30 levels, 12 months), at the run's
place and date, as real.exe takes it for use_aero_icbc: ArWen's port (gpuwm.ingest.wif_climatology), with its own NumPy forms of WRF's operators.
Without the file a run takes the one profile thompson_init makes up, the same everywhere and all year (gpuwm fills it in where the fields are empty).

EDGES.  gpuwm lets nothing but the driving fields in through a specified edge.  Rain is right to start at none there; aerosol is not: an hour's storm
lost 99 % of it at mid levels behind its inflow edges, and its clouds formed too few drops.  So the outermost cells keep what they started with.

    python -m arhtmodelviewer.aerosols      fetches the file (155 MB, 225 MB unpacked) from NCAR, held to ArWen's size and SHA-256
"""
from __future__ import annotations

import functools
import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FIELDS = ("nwfa", "nifa")
RING = 3                    # cells: as far as the advection scheme reads
STRIDE = 25e3               # m between the columns the climatology (1 degree) is worked out in; bilinear between
MOST = 12                   # of them along a side


def climatology_path() -> Path | None:
    from gpuwm.ingest.wif_dataset import WIF_DATASET_BYTES, WIF_DATASET_FILE, resolve_wif_data_root
    p = resolve_wif_data_root() / WIF_DATASET_FILE
    return p if p.is_file() and p.stat().st_size == WIF_DATASET_BYTES else None


@functools.lru_cache(maxsize=2)
def _on_day(path: str, date: str):
    """(latitudes, longitudes, {qnwfa, qnifa, pressure: (level, lat, lon)}) on a day: the months either side, weighted as real.exe does."""
    from gpuwm.ingest import wif_climatology as wif
    records, lat, lon = wif.read_wps_intermediate(path)
    m1, m2, w1, w2, den = wif.monthly_interp_weights(date)

    def month(prefix, m):
        by_level = records[f"{prefix}_{wif._MONTHS[m - 1]}"]
        return np.stack([by_level[k] for k in sorted(by_level)]).astype(np.float32)
    return lat, lon, {n: (month(p, m1) * np.float32(w1) + month(p, m2) * np.float32(w2)) / np.float32(den)
                      for n, p in (("qnwfa", "QNWFA"), ("qnifa", "QNIFA"), ("pressure", "P_WIF"))}


def columns(path, date: str, lat, lon, pressure):
    """The climatology's (nwfa, nifa, the lowest level's nwfa) in the columns at ``lat``, ``lon`` ((ny, nx)) on the model's ``pressure`` ((nz, ny, nx), Pa)."""
    from gpuwm.ingest import wif_climatology as wif
    la, lo, day = _on_day(str(path), date)
    here = {n: wif.four_pt_bilinear(a, la, lo, lat, lon) for n, a in day.items()}
    p, (w, i) = wif.orient_bottom_up(here["pressure"], here["qnwfa"], here["qnifa"])
    target = np.maximum(np.asarray(pressure, np.float32), p[-1][None])           # (above its top: the top's value)
    return wif.vert_interp_wif_column_grid(w, p, target), wif.vert_interp_wif_column_grid(i, p, target), w[0]


def _sampled(n: int, dx: float) -> np.ndarray:
    return np.unique(np.linspace(0, n - 1, min(n, MOST, 2 + math.ceil(n * dx / STRIDE))).round().astype(int))


def _spread(a, jj, ii, ny: int, nx: int):
    """Columns ``a`` ((nz, len(jj), len(ii))) at cells (jj, ii) -> every cell, bilinear."""
    import cupy as cp
    a = cp.asarray(a, dtype=cp.float32)
    for at, n, axis in ((jj, ny, 1), (ii, nx, 2)):
        if len(at) == 1:
            a = cp.repeat(a, n, axis=axis)
            continue
        x = np.arange(n)
        k = np.clip(np.searchsorted(at, x, side="right") - 1, 0, len(at) - 2)
        w = cp.asarray(((x - at[k]) / (at[k + 1] - at[k])).astype(np.float32).reshape([-1 if d == axis else 1 for d in range(3)]))
        a = cp.take(a, cp.asarray(k), axis=axis) * (1 - w) + cp.take(a, cp.asarray(k + 1), axis=axis) * w
    return a


def start(st, lat, lon, date: str, dx: float) -> bool:
    """A new state's aerosols from the climatology; False where the scheme has none, or the file is not here (gpuwm then fills in WRF's own profile)."""
    if any(getattr(st, n, None) is None for n in (*FIELDS, "nwfa2d")):
        return False
    path = climatology_path()
    if path is None:
        return False
    import cupy as cp
    try:
        nz, ny, nx = st.nwfa.shape
        jj, ii = _sampled(ny, dx), _sampled(nx, dx)

        def at_columns(a, n):
            a = cp.asnumpy(a)
            return np.broadcast_to(a[:, None, None], (n, len(jj), len(ii))) if a.ndim == 1 else a[np.ix_(range(n), jj, ii)]
        lat, lon = (np.asarray(a, np.float64)[np.ix_(jj, ii)] for a in (lat, lon))
        w, i, low = columns(path, date, lat, lon, at_columns(st.pb, nz))
        phb = at_columns(st.phb, nz + 1)
        st.nwfa[...] = _spread(w, jj, ii, ny, nx)
        st.nifa[...] = _spread(i, jj, ii, ny, nx)
        st.nwfa2d[...] = _spread((low * 0.000196 * 50.0 / ((phb[1] - phb[0]) / 9.81))[None], jj, ii, ny, nx)[0]   # (module_initialize_real.F:4530)
        st.nifa2d[...] = 0.0
        return True
    except Exception as exc:                            # noqa: BLE001 - a run is worth more than its aerosols' month
        log.warning("the aerosol climatology was not used: %s", exc)
        for n in (*FIELDS, "nwfa2d"):
            getattr(st, n)[...] = 0.0
        return False


# ------------------------------------------------------------------ edges
def _sides(ny: int, nx: int):
    r = min(RING, ny // 2, nx // 2)
    return ((slice(0, r), slice(None)), (slice(ny - r, ny), slice(None)), (slice(None), slice(0, r)), (slice(None), slice(nx - r, nx)))


def keep_edges(st, names=FIELDS) -> None:
    """Note a new state's edge cells, for :func:`hold_edges`."""
    st._aerosol_edges = [(n, s, getattr(st, n)[(slice(None), *s)].copy()) for n in names if getattr(st, n, None) is not None
                         for s in _sides(*getattr(st, n).shape[1:])]


def hold_edges(st) -> None:
    for n, s, was in getattr(st, "_aerosol_edges", ()):
        getattr(st, n)[(slice(None), *s)] = was


# ------------------------------------------------------------------ the file
def fetch(root: Path | None = None) -> bool:
    """The file into ``root`` (ArWen's place for it); True when it was missing."""
    import bz2
    import hashlib
    import ssl
    import urllib.request
    from gpuwm.ingest.wif_dataset import WIF_DATASET_BYTES, WIF_DATASET_DOWNLOAD_BASE, WIF_DATASET_FILE, WIF_DATASET_SHA256, resolve_wif_data_root
    try:
        import certifi
        trust = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        trust = ssl.create_default_context()
    root = Path(root or resolve_wif_data_root())
    root.mkdir(parents=True, exist_ok=True)
    to, part = root / WIF_DATASET_FILE, root / (WIF_DATASET_FILE + ".part")
    if to.is_file() and to.stat().st_size == WIF_DATASET_BYTES:
        return False
    try:
        for left in (2, 1, 0):
            try:
                sha, size, unpack = hashlib.sha256(), 0, bz2.BZ2Decompressor()
                with urllib.request.urlopen(f"{WIF_DATASET_DOWNLOAD_BASE}/{WIF_DATASET_FILE}.bz2", timeout=30, context=trust) as r, open(part, "wb") as f:
                    while (block := r.read(1 << 20)) and not unpack.eof and size <= WIF_DATASET_BYTES:
                        out = unpack.decompress(block)
                        sha.update(out)
                        size += f.write(out)
                if size == WIF_DATASET_BYTES and sha.hexdigest() == WIF_DATASET_SHA256:
                    break
                raise OSError(f"{WIF_DATASET_FILE} did not arrive as ArWen knows it")
            except (OSError, EOFError):
                if not left:
                    raise
        part.replace(to)
    finally:
        part.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    import arhtmodelviewer  # noqa: F401  -- names the place
    try:
        print("WRF's monthly aerosols: " + ("downloaded and checked" if fetch() else "already there"))
    except OSError as e:
        raise SystemExit(f"WRF's monthly aerosols were not downloaded: {e}")
