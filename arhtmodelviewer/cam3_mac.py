"""CAM3 radiation's tables on a Mac: what ArWen's start-up library does, without the library.

ArWen reads them through a compiled library, ``rw_cam_tables`` (``gpuwm.core.cam3_tables``), of which its package has Windows and
Linux builds only, and no source.  It is called when a run starts, and for a few numbers at each radiation step.  It does what
WRF 4.6.1's ``camradinit`` does (phys/module_ra_cam.F, phys/module_ra_cam_support.F) and hands over CAM's module variables as one
block of bytes, laid out by ArWen's data/cam3/state-layout.json:

* the values WRF compiles in (ArWen's state-defaults.json);
* the tables of CAM_ABS_DATA and CAM_AEROPT_DATA (big-endian Fortran records of binary64);
* what WRF works out from them: aerosol optics over 1000 humidities, saturation vapour pressure, constants.  WRF writes most
  of its constants as binary32 literals and widens them; :data:`f` marks those.  Words WRF never sets are 0;
* ozone by month and latitude, and the greenhouse gases of a date (phys/module_ra_clWRF_support.F).

Each file is held to ArWen's size and SHA-256.  tests/test_cam3_mac.py checks the numbers.  A library that is there (built, or
named by ``GPUWM_CAM_TABLES_LIB``) is used instead.  Nothing here acts on Windows or Linux.

    python -m arhtmodelviewer.cam3_mac      fetches the six files (21 MB) from WRF's repository, as Setup.cmd does on Windows
"""
from __future__ import annotations

import ctypes
import calendar
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE = "https://raw.githubusercontent.com/wrf-model/WRF/v4.6.1/run/"
ABSORPTION = ("ah2onw", "eh2onw", "ah2ow", "cn_ah2ow", "cn_eh2ow", "ln_ah2ow", "ln_eh2ow")           # (as they follow in CAM_ABS_DATA)
BANDS, HUMIDITIES = 19, 1000
LEVELS, LATITUDES = 59, 64                                                                          # (of the ozone climatology)


def f(x) -> float:
    """A default-real (binary32) literal of WRF's, widened."""
    return float(np.float32(x))


def _data(name):
    import gpuwm
    return json.loads((Path(gpuwm.__file__).parent / "data/cam3" / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _layout() -> dict:
    return {row["name"]: row for row in _data("state-layout.json")}


def _checked(root: Path) -> dict:
    """The six files' bytes by name, each as ArWen knows it."""
    import hashlib
    from gpuwm.table_assets import CAM3_TABLE_ASSETS
    blobs = {}
    for a in CAM3_TABLE_ASSETS:
        blob = blobs[a.filename] = (root / a.filename).read_bytes()
        found = hashlib.sha256(blob).hexdigest()
        if found != a.sha256:
            raise RuntimeError(f"CAM table {root / a.filename}: SHA-256 {found}, not {a.sha256}")
    return blobs


def _records(name: str, blob: bytes) -> list:
    """The Fortran sequential records of a big-endian file of binary64 numbers."""
    out, at = [], 0
    while at < len(blob):
        size = int.from_bytes(blob[at:at + 4], "big")
        end = at + 4 + size
        if size % 8 or blob[end:end + 4] != blob[at:at + 4]:
            raise RuntimeError(f"CAM table {name}: the record at byte {at} is not whole")
        out.append(np.frombuffer(blob, ">f8", size // 8, at + 4).astype(np.float64))
        at = end + 4
    return out


def _over_humidity(rh, table, exponential):
    """exp_interpol / lin_interpol of each band's column (humidity, band) / its first value, on WRF's even grid of humidities."""
    y = 1.0 / HUMIDITIES * np.arange(HUMIDITIES)
    k = np.clip(np.searchsorted(rh, y, side="left") - 1, 0, len(rh) - 2)            # (x(k) < y <= x(k+1))
    first = table[0]
    g = table / first
    dx = (rh[k + 1] - rh[k])[:, None]
    away = (y - rh[k])[:, None]
    if not exponential:
        return (g[k] + (g[k + 1] - g[k]) / dx * away) * first
    ratio = _each(math.log, g[1:] / g[:-1])
    return g[k] * _each(math.exp, ratio[k] / dx * away) * first


def _each(function, a):
    """The C library's function: NumPy's own exp and log are a unit in the last place off more often."""
    return np.array([function(x) for x in a.ravel().tolist()]).reshape(a.shape)


def _aerosol_optics(blob) -> dict:
    """aer_optics_initialize"""
    rec = iter(_records("CAM_AEROPT_DATA", blob))
    next(rec)
    rh = next(rec)

    def take(rows):
        return next(rec).reshape(rows, BANDS, order="F")

    sul, ssam, sscm, cphil = ([take(len(rh)) for _ in range(3)] for _ in range(4))   # extinction, single scattering albedo, asymmetry
    out = {}
    for kind, rows in (("cb", 1), ("dst", 4), ("bg", 1), ("volc", 1)):
        out |= {q + kind: take(rows) for q in "kwg"}
    w = f(np.float32(6) / np.float32(7))                                             # sea salt: 1/7 accumulation, 6/7 coarse mode
    a = [(1.0 - w) * ssam[0], w * sscm[0]]
    ksslt = a[0] + a[1]
    a = [a[0] * ssam[1], a[1] * sscm[1]]
    wsslt = (a[0] + a[1]) / ksslt
    gsslt = (a[0] * ssam[2] + a[1] * sscm[2]) / (ksslt * wsslt)
    for kind, tables in (("sul", sul), ("sslt", (ksslt, wsslt, gsslt)), ("cphil", cphil)):
        for q, table in zip("kwg", tables):
            out[q + kind] = _over_humidity(rh, table, q == "k")
    return out | {q + "cphob": table[0] for q, table in zip("kwg", cphil)}


def _saturation(t: float, tmelt: float, ice: bool) -> float:
    """gffgch: Goff and Gratch's saturation vapour pressure over water; with ``ice``, over ice, mixed over 20 K below ``tmelt``."""
    tr = 20.0 if ice else 0.0
    water = 0.0
    if not (ice and t < tmelt - tr):
        ts = f(373.16)
        e1 = f(11.344) * (1.0 - t / ts)
        e2 = f(-3.49149) * (ts / t - 1.0)
        f1 = f(-7.90298) * (ts / t - 1.0)
        f2 = f(5.02808) * math.log10(ts / t)
        f3 = f(-1.3816) * (math.pow(10.0, e1) - 1.0) / 10000000.0
        f4 = f(8.1328) * (math.pow(10.0, e2) - 1.0) / 1000.0
        water = math.pow(10.0, f1 + f2 + f3 + f4 + math.log10(f(1013.246))) * 100.0
        if t >= tmelt or not ice:
            return water
    r = tmelt / t
    es = f(575.185606e10) * math.exp(-(f(2.01889049) / r + f(3.56654) * math.log(r) + f(20.947031) * r))
    if t < tmelt - tr:
        return es
    weight = min((tmelt - t) / tr, 1.0)
    return weight * es + (1.0 - weight) * water


def _constants(physical, mxaerl) -> dict:
    """camradinit, radini, esinti, gestbl and radaeini: what depends on the model's constants.  Arithmetic between WRF's REAL
    arguments and literals is binary32, as Fortran does it."""
    g, cp, ep2, stbolt, rd, rv = np.float32(physical[:6])
    epsqs, latvap, latice, _rh2o, _cpair, tmelt = (float(x) for x in physical[6:])
    out = dict(mxaerl=mxaerl)
    gravit, sslp = float(np.float32(100) * g), 1.01325e6
    out.update(gravit=gravit, rga=1.0 / gravit, gravmks=float(g), cpair=float(np.float32(1e4) * cp), epsilo=float(ep2), sslp=sslp,
               stebol=float(np.float32(1e3) * stbolt), rgsslp=0.5 / (gravit * sslp))
    v0, amd = f(22.4136), f(28.9644)
    out.update(cplos=v0 / (amd * float(g)) * 100.0, cplol=v0 / (amd * float(g) * (f(0.1) * sslp)) * 0.5 * 100.0)
    out.update(cappa=float(rd / cp), rair=float(rd), zvir=float(rv / rd - np.float32(1)), latvap=latvap, latice=latice,
               r_universal=float(np.float32(6.02214e26) * stbolt), tmelt=tmelt, epsqs=epsqs)
    tmin, tmax = f(173.16), f(375.16)
    n = int(tmax - tmin + f(2.000001))
    es = np.full(250, -99999.0)
    t = tmin - 1.0
    for i in range(n):
        t += 1.0
        es[i] = _saturation(t, tmelt, True)
    out.update(tmin=tmin, tmax=tmax, estbl=es)
    return out


def _fixed(blobs, defaults) -> dict:
    """The rest of the same routines: nothing here depends on the run."""
    out = dict(zip(ABSORPTION, _records("CAM_ABS_DATA", blobs["CAM_ABS_DATA"]), strict=True))
    out |= _aerosol_optics(blobs["CAM_AEROPT_DATA"])
    j, k = (defaults[n].reshape(3, 2, order="F") for n in ("coefj", "coefk"))
    out.update(c16=j[2, 0] / j[1, 0], c17=k[2, 0] / k[1, 0], c26=j[2, 1] / j[1, 1], c27=k[2, 1] / k[1, 1],
               c28=0.5, c29=f(.002053), c30=f(.1), c31=f(3.0e-5), fwcoef=f(.1), fwc1=f(.30), fwc2=4.5, fc1=f(2.6))
    out.update(mwdry=f(28.966), mwco2=44.0, mwh2o=f(18.016), mwch4=16.0, mwn2o=44.0, mwf11=136.0, mwf12=120.0,
               p0=1013250.0, amd=f(28.966), amco2=44.0, dpfo3=f(2.5e-3), dpfco2=f(5.0e-3), dayspy=365.0, pie=f(math.pi))
    out["pcf"] = np.array([f(x) for x in (5.04469588506e-01, -5.47288442819e+00, -3.67471858735e-01, -8.95963532403e-03,
                                          -7.78053686625e-05)] + [0.0])
    # (one value more than WRF fills: a word it never sets)
    out["estblh2o"] = np.array([_saturation(float(t), 0.0, False) for t in range(160, 352)] + [0.0])
    out.update(ntoplw=1, ozncyc=1, indirect=1, ixcldliq=2, ixcldice=3, levsiz_ozone_save=LEVELS,
               # (WRF's Registry: scalars count from 2)
               idxsul=2, idxsslt=3, idxdustfirst=4, idxocpho=8, idxcarbonfirst=8, idxbcpho=9, idxocphi=10, idxbcphi=11, idxbg=12, idxvolc=13)
    return out


def _put(state, values):
    for name, value in values.items():
        row = _layout()[name]
        a = np.asarray(value).ravel(order="F").astype(np.float64 if row["dtype"] == "double precision" else np.int32)
        if a.size != row["count"]:
            raise RuntimeError(f"CAM's {name} has {a.size} values, not {row['count']}")
        state[row["offset"]:row["offset"] + row["bytes"]] = a.view(np.uint8)


def _binary32(state):
    """The layout of ArWen's fast kernels: a binary64 field's values as binary32, side by side from the field's own offset."""
    out = state.copy()
    for row in _layout().values():
        if row["dtype"] == "double precision":
            at, half = row["offset"], row["bytes"] // 2
            a = state[at:at + row["bytes"]].view(np.float64).astype(np.float32)
            out[at:at + half] = a.view(np.uint8)
            out[at + half:at + 2 * half] = 0
    return out


def _gas_table(text: str):
    """(years, days of the year, gases (5, years)) of CAMtr_volume_mixing_ratio: I4, 1X, F8.3, 1X, 4(F10.3, 1X) under two lines of heading."""
    lines = [line for line in text.splitlines()[2:] if line.strip()]
    years = [int(line[:4]) for line in lines]
    gases = np.array([[float(line[a:b]) for a, b in ((5, 13), (14, 24), (25, 35), (36, 46), (47, 57))] for line in lines])
    if not (gases[:, 0] > 0).all():                         # (WRF looks for the nearest years with a value; ArWen's file has them all)
        raise RuntimeError("CAMtr_volume_mixing_ratio has years without a value")
    # mid-year: the whole part of 165.5, 166.5 in a leap year
    return years, [165 + calendar.isleap(y) for y in years], gases.T


class Tables:
    """``gpuwm.core.cam3_tables.Cam3Tables`` without its library."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        blobs = _checked(self.root)
        rows = _data("state-defaults.json")["fields"]
        defaults = {r["name"]: np.frombuffer(bytes.fromhex(r["hex"]), "<f8" if _layout()[r["name"]]["dtype"] == "double precision" else "<i4")
                    for r in rows}
        self.state = np.zeros(max(r["offset"] + r["bytes"] for r in _layout().values()), np.uint8)
        _put(self.state, defaults)
        _put(self.state, _fixed(blobs, defaults))

        def numbers(name):
            return np.array(blobs[name].split(), dtype=np.float32)

        self.pin = numbers("ozone_plev.formatted") * np.float32(100)
        self.latitude = numbers("ozone_lat.formatted")
        self.ozone = np.ascontiguousarray(numbers("ozone.formatted").reshape(12, LATITUDES, LEVELS).transpose(2, 1, 0))
        self.hybi = np.array(_data("aerosol-grid.json")["float32_bits"], np.uint32).view(np.float32)
        if self.pin.shape != (LEVELS,) or self.latitude.shape != (LATITUDES,):
            raise RuntimeError("CAM's ozone files do not have 59 levels and 64 latitudes")
        for a in (self.state, self.pin, self.latitude, self.ozone, self.hybi):
            a.setflags(write=False)
        self._gases = _gas_table(blobs["CAMtr_volume_mixing_ratio"].decode("ascii"))

    def initialized_state(self, physical, mxaerl, *, fast=False):
        physical = np.ascontiguousarray(physical, np.float64)
        if physical.shape != (12,):
            raise ValueError("CAM initialization requires twelve physical inputs")
        if not (np.isfinite(physical).all() and (physical > 0).all() and int(mxaerl) > 0):
            raise ValueError("CAM initialization requires positive finite physical inputs and a positive aerosol layer count")
        state = self.state.copy()
        _put(state, _constants(physical, int(mxaerl)))
        return _binary32(state) if fast else state

    def gases(self, year, julian):
        """CO2, N2O, CH4, CFC-11 and CFC-12 (volume mixing ratios) on a day: WRF's read_CAMgases, whose days are binary32."""
        real = np.float32
        julian, year = real(julian), int(year)
        if not np.isfinite(julian):
            raise ValueError("CAM gas interpolation requires a finite WRF Julian day")
        years, days, table = self._gases
        n = len(years)
        at = next((i for i in range(n) if years[i] > year or (years[i] == year and days[i] + 0.5 > julian)), n)
        # (past the end WRF takes the two years before the last; so it does for the last one itself)
        at = n - 2 if at + 2 >= n else max(at, 1)
        first, last = years[at - 1], years[at]
        x, x1, x2 = julian, real(days[at - 1]), real(days[at])
        for y in range(min(year, first), max(year, last)):
            length = real(365 + calendar.isleap(y))
            x1 = x1 + length if y < first else x1
            x = x + length if y < year else x
            x2 = x2 + length if y < last else x2
        gas = table[:, at - 1] * float((x2 - x) / (x2 - x1)) + table[:, at] * float((x - x1) / (x2 - x1))
        if (gas < 0).any():                                 # (extrapolated away: CAM's constants)
            return np.array([f(3.55e-4), f(0.311e-6), f(1.714e-6), f(0.280e-9), f(0.503e-9)])
        return np.maximum(gas, [270.0, 270.0, 700.0, 0.0, 0.0]) * [f(1e-6), f(1e-9), f(1e-9), f(1e-12), f(1e-12)]

    def ozone_columns(self, latitude):
        """Ozone (columns, 59 levels, 12 months) at each latitude: WRF's lin_interpol2, in binary32."""
        from gpuwm.ingest.wrf_ozone import OzoneClimatology, interp_ozone_to_latitudes
        latitude = np.ascontiguousarray(latitude, np.float32).reshape(-1)
        return interp_ozone_to_latitudes(latitude, OzoneClimatology(self.pin, self.latitude, self.ozone))

    def close(self):
        pass


def missing(root: Path | None = None) -> bool:
    """Whether one of CAM's files is not there (by name and size; reading them checks the rest)."""
    from gpuwm.table_assets import CAM3_TABLE_ASSETS
    root = Path(root or os.environ.get("GPUWM_CAM_TABLE_ROOT") or Path.home() / ".gpuwm/tables/cam3").expanduser()
    return any(not (root / a.filename).is_file() for a in CAM3_TABLE_ASSETS)


def fetch(root: Path | None = None) -> bool:
    """CAM's six files into ``root``, each held to ArWen's size and SHA-256 before it takes its name; True when one was missing."""
    import ssl
    import urllib.request
    from gpuwm.table_assets import CAM3_TABLE_ASSETS
    from .wrf_tables_mac import _sha
    try:
        import certifi
        trust = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        trust = ssl.create_default_context()
    root = Path(root or os.environ.get("GPUWM_CAM_TABLE_ROOT") or Path.home() / ".gpuwm/tables/cam3").expanduser()
    root.mkdir(parents=True, exist_ok=True)
    names = {r["filename"]: r.get("source_filename", r["filename"]) for r in _data("table-assets.json")["assets"]}
    due = [a for a in CAM3_TABLE_ASSETS if not (root / a.filename).is_file() or _sha(root / a.filename) != a.sha256]
    for a in due:
        part = root / (a.filename + ".part")
        try:
            for left in (2, 1, 0):
                try:
                    with urllib.request.urlopen(SOURCE + names[a.filename], timeout=30, context=trust) as r, open(part, "wb") as out:
                        while block := r.read(1 << 20):
                            out.write(block)
                    if _sha(part) == a.sha256:
                        break
                    raise OSError(f"{a.filename} did not arrive as ArWen knows it")
                except OSError:
                    if not left:
                        raise
            part.replace(root / a.filename)
        finally:
            part.unlink(missing_ok=True)
    return bool(due)


def _arrays_over_memory():
    """``cupy.ndarray(shape, dtype, memptr=...)``, with which ArWen's CAM step cuts its fields out of one block of memory: a view of
    the array the pointer came from.  The stand-ins' array takes only NumPy's arguments; this belongs in cpu/arrays.py."""
    from .cpu.arrays import ndarray
    if "__new__" in vars(ndarray):
        return

    def new(cls, shape, dtype=float, memptr=None, **how):
        if memptr is None:
            return np.ndarray.__new__(cls, shape, dtype, **how)
        block = memptr._owner
        if not how and not isinstance(block, np.ndarray) and (block is not None or memptr.mem is not None):        # a module's own table (get_global)
            size = math.prod((shape,) if isinstance(shape, int) else shape) * np.dtype(dtype).itemsize
            return np.ndarray.__new__(cls, shape, dtype, buffer=(ctypes.c_char * size).from_address(memptr.ptr))
        if how or block is None or not block.flags.c_contiguous:
            raise TypeError("an array over memory needs a pointer that came from a contiguous array")
        shape, dtype = (shape,) if isinstance(shape, int) else tuple(shape), np.dtype(dtype)
        at = memptr.ptr - block.data.ptr
        return block.reshape(-1).view(np.uint8)[at:at + math.prod(shape) * dtype.itemsize].view(dtype).reshape(shape)

    ndarray.__new__ = new


def _traps():
    """CAM's kernels stop on input that cannot be with ``asm("trap;")``, which the CPU stand-in does not translate; it has CUDA's
    ``__trap()``, the same thing.  This belongs in cpu/kernels.py (``_cpp_source``)."""
    from gpuwm.core import cam3_fast
    own = cam3_fast.fast_source
    if not hasattr(own, "_arwen"):
        def fast_source(source):
            return own(source).replace('asm("trap;")', "__trap()")
        fast_source._arwen = own
        cam3_fast.fast_source = fast_source


def install() -> bool:
    """Puts :class:`Tables` in ``gpuwm.core.cam3_tables``, whose ``cached_tables`` looks its class up at each use.  True when it is there."""
    if sys.platform != "darwin":
        return False
    try:
        from gpuwm.core import cam3_fast, cam3_tables    # noqa: F401
    except ImportError:                                     # ArWen not installed (yet), or one without CAM
        return False
    _arrays_over_memory()
    _traps()
    own = cam3_tables.Cam3Tables
    if hasattr(own, "_library"):
        return True

    def tables(root):
        try:
            cam3_tables.resolve()
        except FileNotFoundError:
            if os.environ.get(cam3_tables.CAM_TABLES_ENV):
                raise                                       # (a library named by hand and not there: say so)
            return Tables(root)
        return own(root)

    tables._library = own
    cam3_tables.Cam3Tables = tables
    return True


if __name__ == "__main__":
    import arhtmodelviewer  # noqa: F401  -- names the table root
    try:
        print("CAM3 radiation's tables: " + ("downloaded and checked" if fetch() else "already there and right"))
    except OSError as e:
        raise SystemExit(f"CAM3 radiation's tables were not downloaded: {e}")
