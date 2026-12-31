"""Real soundings by station and time: weather balloons, and the forecast models' soundings at airports.

Balloons (RAOB): Iowa State's IEM archive, back to the 1940s at the oldest sites, usually 00 and 12 UTC and on active days between.
Forecasts (BUFKIT): Penn State's newest run of the HRRR, RAP, GFS and RRFS, hour by hour at airports.  (A run older than MAX_AGE is
refused, should a feed stop, as the NAM's did on November 3, 2026: ENDED has its last run.)  An earlier run: Iowa State's IEM has about the last three months; an older HRRR's column is read from NOAA's archive (hrrr.py, since July 2014, ~70 MB an hour).

Neither needs an account.  What comes back is saved with the imported soundings as SHARPpy text, so a run keeps it, and it can be used
again without internet.  Where to look and what to expect there was learned from sounderpy (Kyle J. Gillett, MIT License,
https://github.com/kylejgillett/sounderpy); none of its code is used."""
from __future__ import annotations

import csv
import datetime as _dt
import functools
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from . import PROJECT
from .sounding import EPS, KT, Sounding, dewpoint_from_qv, dirspd_to_uv, es_water

RAOB_URL = "https://mesonet.agron.iastate.edu/json/raob.py?"
BUFKIT_URL = "https://www.meteo.psu.edu/bufkit/data/{folder}/latest/{file}_{station}.buf"
PAST_URL = "https://mesonet.agron.iastate.edu/api/1/nws/bufkit.txt?"
FIRST_HRRR = _dt.datetime(2014, 7, 30, tzinfo=_dt.timezone.utc)
RUN_EVERY = {"hrrr": 1, "rap": 1}                              # h between runs (the others: 6)
#: the name (also Iowa State's), and Penn State's folder and file
MODELS = {"hrrr": ("HRRR", "HRRR", "hrrr"), "rap": ("RAP", "RAP", "rap"), "gfs": ("GFS", "GFS", "gfs3"), "rrfs": ("RRFS", "RRFS", "rrfs"),
          "nam": ("NAM", "NAM", "nam"), "nam4km": ("NAM4KM", "NAMNEST", "namnest")}
ENDED = {m: _dt.datetime(2026, 11, 3, 6, tzinfo=_dt.timezone.utc) for m in ("nam", "nam4km")}
UA = "Atmos-WRF soundings"
TIMEOUT = 25
KEEP = 600.0                   # s: a forecast file is asked for again after this
MAX_AGE = 48.0                 # h: an older "newest run" is a feed that has stopped
NEAR_KM, NEAR_N = 150.0, 6     # a forecast's stand-ins for an airport that has none
SAME_KM = 15.0                 # OUN and KOUN are one place if they are this near
BALLOON_HOURS = (0, -1, 1, -2, 2, -3, 3)      # where to look around the hour asked for
MAX_LEVELS = 400               # (the newest balloons report every second)
_ID = re.compile(r"[A-Z0-9]{3,5}")

_files: dict = {}
_lock = threading.Lock()


class NotThere(LookupError):
    """The source answered, and has no such sounding."""


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    host = urllib.parse.urlsplit(url).hostname
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.read(32 << 20)
    except urllib.error.HTTPError as e:
        if e.code == 404 or (e.code == 422 and url.startswith(PAST_URL)):          # (422: no such station, or no such run)
            raise NotThere(e.read(300).decode("latin-1") if e.code == 422 else url) from None
        raise ValueError(f"{host} refused the request (error {e.code}): try again later") from None
    except OSError as e:                       # no internet, or a server that does not answer
        raise ValueError(f"{host} could not be reached ({getattr(e, 'reason', None) or e})") from None


# ---------------------------------------------------------------- stations
def _csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [dict(r, lat=float(r["lat"]), lon=float(r["lon"])) for r in csv.DictReader(f)]


@functools.lru_cache(maxsize=1)
def balloon_sites() -> list[dict]:
    return _csv(PROJECT / "data" / "upperair" / "stations.csv")


@functools.lru_cache(maxsize=1)
def forecast_sites() -> list[dict]:
    """The sites Penn State has forecast files for, and of which models (its map pages of December 31, 2026; the places are the files' own)."""
    return [dict(r, first="", last="", models=[m for m in MODELS if r[m] == "1"]) for r in _csv(PROJECT / "data" / "upperair" / "forecasts.csv")]


@functools.lru_cache(maxsize=1)
def airports() -> list[dict]:
    """Where a forecast may be asked for by its airport: the nearest site with one is used."""
    return [dict(id=r["icao"], name=r["name"], lat=r["lat"], lon=r["lon"], first="", last="")
            for r in _csv(PROJECT / "data" / "metar" / "stations.csv") if r["country"] in ("US", "CA", "MX", "PR")]


def _km(lat0, lon0, lat, lon) -> float:
    a, b = math.radians(lat0), math.radians(lat)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(math.radians(lon - lon0) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(min(h, 1.0)))


def stations(kind: str, lat: float, lon: float, count: int | None = None) -> list[dict]:
    """The sites that have a source's soundings ("raob" or a model), the nearest to a point first."""
    sites = balloon_sites() if kind == "raob" else [s for s in forecast_sites() if kind in s["models"]]
    out = [dict(id=s["id"], name=s["name"], lat=s["lat"], lon=s["lon"], first=s["first"], last=s["last"],
                km=round(_km(lat, lon, s["lat"], s["lon"]))) for s in sites]
    return sorted(out, key=lambda s: s["km"])[:count]


def _station(text) -> str:
    s = str(text or "").strip().upper()
    if len(s) == 3 and s.isalpha() and any(x["id"] == "K" + s for x in balloon_sites() + airports()):
        s = "K" + s                            # OUN for KOUN (a forecast's own OUN is found again in forecast)
    if not _ID.fullmatch(s):
        raise ValueError("give a station id, such as KOUN")
    return s


# ---------------------------------------------------------------- a column from its levels
def _column(p, z, t, td, wd, ws, title: str, source: str) -> tuple[Sounding, list[str]]:
    """Levels (hPa, m, C, C, degrees, knots; NaN = not reported) -> the sounding, and what to know about it.

    Balloons report winds and temperatures at different levels, leave gaps, and list pressure levels that lie under the ground."""
    p, z, t, td, wd, ws = (np.asarray(x, dtype=np.float64) for x in (p, z, t, td, wd, ws))
    order = np.argsort(-p, kind="stable")
    p, z, t, td, wd, ws = (x[order] for x in (p, z, t, td, wd, ws))
    ok = np.isfinite(p) & (p > 0)
    known = ok & np.isfinite(z)
    if known.sum() >= 2:                       # a height that is missing: along ln p between its neighbours
        z = np.where(known, z, np.interp(-np.log(np.where(ok, p, 1.0)), -np.log(p[known]), z[known], left=np.nan, right=np.nan))
    air = ok & np.isfinite(z) & np.isfinite(t)
    if air.sum() < 10:
        raise ValueError(f"{title} has temperatures at only {int(air.sum())} levels: too few to use")
    notes = []
    ground = z[air].min()
    wind = ok & np.isfinite(z) & np.isfinite(wd) & np.isfinite(ws) & (z >= ground - 1.0)
    if wind.sum() < 5:
        raise ValueError(f"{title} has winds at only {int(wind.sum())} levels: too few to use")
    wz, first = np.unique(z[wind], return_index=True)
    u, v = dirspd_to_uv(wd[wind][first], ws[wind][first] * KT)
    p, z, t, td = p[air], z[air], t[air], td[air]
    if p[-1] > 300.0:
        raise ValueError(f"{title} stops at {p[-1]:.0f} hPa: it does not reach the top of a storm")
    if p[-1] > 100.0:
        notes.append(f"it ends at {p[-1]:.0f} hPa")
    if wz[-1] < z[-1] - 3000.0:
        notes.append(f"its winds end at {(wz[-1] - ground) / 1000:.0f} km, and the last one is used above")
    low = z <= ground + 12000.0
    gap = np.diff(z[low]).max(initial=0.0)
    if gap > 2000.0:
        notes.append(f"it has a gap of {gap / 1000:.1f} km between levels")
    wgap = np.diff(wz[wz <= ground + 6000.0]).max(initial=0.0)
    if wgap > 2000.0:
        notes.append(f"its winds have a gap of {wgap / 1000:.1f} km in the lowest 6 km")
    damp = np.isfinite(td)
    if damp[t > -40.0].sum() < 0.5 * (t > -40.0).sum():
        raise ValueError(f"{title} has too few dewpoints to use")
    dd = np.interp(z, z[damp], (t - td)[damp])                # the dewpoint depression between, as dry as the last one above
    if (z[~damp] > z[damp].max()).any():
        dd = np.where(z > z[damp].max(), np.maximum(dd, 30.0), dd)
    if len(z) > MAX_LEVELS:                                   # evenly, with the ground and the top
        k = np.unique(np.linspace(0, len(z) - 1, MAX_LEVELS).round().astype(int))
        p, z, t, dd = p[k], z[k], t[k], dd[k]
    pa, e = p * 100.0, es_water(t - np.maximum(dd, 0.0) + 273.15)
    s = Sounding(z, pa, t + 273.15, EPS * e / (pa - e), np.interp(z, wz, u), np.interp(z, wz, v), title, source).cleaned()
    return s, notes


# ---------------------------------------------------------------- weather balloons
def parse_raob(data: dict, station: str) -> list[tuple[_dt.datetime, dict]]:
    out = []
    for f in data.get("profiles") or []:
        when = _dt.datetime.fromisoformat(f["valid"].replace("Z", "+00:00"))
        lev = f.get("profile") or []
        out.append((when, {k: np.array([np.nan if x.get(k) is None else x[k] for x in lev], dtype=np.float64)
                           for k in ("pres", "hght", "tmpc", "dwpc", "drct", "sknt")}))
    return out


def balloon(station: str, when: _dt.datetime) -> dict:
    """The balloon sounding at ``when`` (UTC), or the nearest one flown within 3 h."""
    sid = _station(station)
    when = when.astimezone(_dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    if when > _dt.datetime.now(_dt.timezone.utc):
        raise ValueError("that is in the future: balloons are observed soundings (pick a forecast model instead)")
    for h in BALLOON_HOURS:
        t = when + _dt.timedelta(hours=h)
        q = urllib.parse.urlencode({"ts": t.strftime("%Y%m%d%H00"), "station": sid})
        try:
            got = parse_raob(json.loads(_get(RAOB_URL + q)), sid)
        except NotThere:
            got = []
        except (json.JSONDecodeError, KeyError, TypeError):
            raise ValueError("the balloon archive's answer could not be read: try again later") from None
        if got:
            break
    else:
        raise NotThere(f"no balloon from {sid} within 3 hours of {when:%Y-%m-%d %H} UTC. Most fly at 00 and 12 UTC")
    valid, c = got[0]
    title = f"{sid} {valid:%Y-%m-%d %H}Z balloon"
    s, notes = _column(c["pres"], c["hght"], c["tmpc"], c["dwpc"], c["drct"], c["sknt"], title, "raob")
    if valid != when:
        notes.insert(0, f"none was flown at {when:%H} UTC, so this is the one from {valid:%H} UTC")
    return _result(s, notes, sid, valid)


# ---------------------------------------------------------------- forecast soundings
def parse_bufkit(text: str) -> list[dict]:
    """A BUFKIT file's soundings: [{station, valid, hour, lat, lon, levels: {name: values}}].  Each names its columns in SNPARM."""
    m = re.search(r"SNPARM\s*=\s*(\S+)", text)
    if not m:
        raise ValueError("not a BUFKIT file")
    names = [x for x in m.group(1).split(";") if x]
    head = text.split("STN YYMMDD/HHMM")[0]                   # (the surface table after the soundings)
    out = []
    for block in re.split(r"(?m)^\s*(?=STID\s*=)", head)[1:]:
        g = {k: re.search(rf"\b{k}\s*=\s*(\S+)", block) for k in ("STID", "TIME", "SLAT", "SLON", "STIM")}
        at = re.search(rf"(?m)^\s*{names[0]}\s+{names[1]}\b", block)
        if not (at and g["TIME"]):
            continue
        words = block[at.start():].split()
        if words[:len(names)] != names:
            continue
        v = np.array(words[len(names):len(names) + (len(words) // len(names) - 1) * len(names)], dtype=np.float64).reshape(-1, len(names))
        v[v <= -9998.0] = np.nan
        out.append(dict(station=g["STID"].group(1) if g["STID"] else "", hour=int(float(g["STIM"].group(1))) if g["STIM"] else len(out),
                        valid=_dt.datetime.strptime(g["TIME"].group(1), "%y%m%d/%H%M").replace(tzinfo=_dt.timezone.utc),
                        lat=float(g["SLAT"].group(1)) if g["SLAT"] else None, lon=float(g["SLON"].group(1)) if g["SLON"] else None,
                        levels={n: v[:, i] for i, n in enumerate(names)}))
    if not out:
        raise ValueError("the forecast file has no soundings in it")
    return out


def _forecast_file(model: str, sid: str, start: _dt.datetime | None = None) -> list[dict]:
    """A site's forecast from the newest run, or from the one that began at ``start``."""
    now = time.monotonic()
    with _lock:
        got = _files.get((model, sid, start))
    if got and now - got[0] < KEEP:
        return got[1]
    name, folder, file = MODELS[model]
    if start is None:
        url = BUFKIT_URL.format(folder=folder, file=file, station=sid.lower())
    else:
        url = PAST_URL + urllib.parse.urlencode({"model": name, "station": sid, "runtime": start.strftime("%Y-%m-%dT%H:%M"), "fall": 1})
    run = parse_bufkit(_get(url).decode("latin-1"))
    with _lock:
        for k in [k for k, x in _files.items() if now - x[0] >= KEEP]:
            del _files[k]
        _files[model, sid, start] = (now, run)
    return run


def _grid_turn(model: str, lat: float, lon: float) -> float:
    """Degrees to add to a BUFKIT file's wind directions.  The HRRR's and RAP's files have the winds along the model's grid, not from true
    north (against balloons on two days in December 2026: up to 19 and 31 degrees off towards the coasts, as the grids' shapes give; the
    GFS, RRFS and NAMs were within 5)."""
    if model == "hrrr":                                        # Lambert: 38.5 N, 97.5 W
        return math.sin(math.radians(38.5)) * ((lon + 97.5 + 180.0) % 360.0 - 180.0)
    if model == "rap":                                         # a turned latitude-longitude grid around 54 N, 106 W
        c, a, d = math.radians(54.0), math.radians(lat), math.radians(lon + 106.0)
        return math.degrees(math.atan2(math.sin(c) * math.sin(d), math.cos(c) * math.cos(a) + math.sin(c) * math.sin(a) * math.cos(d)))
    return 0.0


def _archive(site: dict, start: _dt.datetime, hour: int) -> dict:
    """The HRRR's column at a site from NOAA's archive (its nearest point of every third), as one of parse_bufkit's."""
    from . import hrrr
    valid = start + _dt.timedelta(hours=hour)
    try:
        d = hrrr.fetch_hour(start, hour)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            raise NotThere(f"NOAA's archive has no hour {hour} of the HRRR run from {start:%Y-%m-%d %H} UTC. Try an earlier hour or another run") from None
        raise ValueError(f"NOAA's archive refused the request (error {e.code}): try again later") from None
    except OSError as e:
        raise ValueError(f"NOAA's archive could not be reached ({getattr(e, 'reason', None) or e})") from None
    except RuntimeError as e:                                  # no decoder, or nothing in the file
        raise ValueError(str(e)) from None
    g, lat, lon = d["grid"], site["lat"], site["lon"]
    proj = hrrr.Lambert(g["LaDInDegrees"], g["LoVInDegrees"], g["Latin1InDegrees"])
    x0, y0 = proj.fwd(g["latitudeOfFirstGridPointInDegrees"], g["longitudeOfFirstGridPointInDegrees"])
    x, y = proj.fwd(lat, lon)
    step = g["DxInMetres"] * hrrr.STRIDE
    i, j = int(round(float(x - x0) / step)), int(round(float(y - y0) / step))
    if not (0 <= j < d["sfc"].shape[1] and 0 <= i < d["sfc"].shape[2]):
        raise ValueError(f"{site['id']} is outside the HRRR's area")
    s = {n: float(d["sfc"][hrrr.SFC.index(k), j, i]) for n, k in (
        ("p", ("PRES", "surface")), ("z", ("HGT", "surface")), ("t", ("TMP", "2 m above ground")), ("td", ("DPT", "2 m above ground")),
        ("u", ("UGRD", "10 m above ground")), ("v", ("VGRD", "10 m above ground")))}
    z, t, q, u, v = (d["levels"][hrrr.LVARS.index(n), :, j, i].astype(np.float64) for n in ("HGT", "TMP", "SPFH", "UGRD", "VGRD"))
    p = np.array(hrrr.LEVELS, dtype=np.float64)
    up = (p * 100.0 < s["p"] - 200.0) & (z > s["z"] + 20.0) & np.isfinite(t)          # (the levels under the ground are made up)
    p, z, t, u, v = (np.r_[a0, a[up]] for a0, a in ((s["p"] / 100.0, p), (s["z"], z), (s["t"], t), (s["u"], u), (s["v"], v)))
    q = np.maximum(q[up], 1e-7)
    td = np.r_[s["td"], dewpoint_from_qv(p[1:] * 100.0, q / (1.0 - q))]
    x2, y2 = proj.fwd(lat + 0.02, lon)                         # the winds are along the grid: turned to true north
    a = math.atan2(float(x2 - x), float(y2 - y))
    u, v = u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)
    return dict(station=site["id"], valid=valid, hour=hour, lat=lat, lon=lon, true_north=True, levels=dict(
        PRES=p, HGHT=z, TMPC=t - 273.15, DWPC=td - 273.15, DRCT=np.degrees(np.arctan2(-u, -v)) % 360.0, SKNT=np.hypot(u, v) / KT))


def _run(model: str, text) -> _dt.datetime | None:
    """The start of the run asked for (UTC); None for the newest."""
    if not text:
        return ENDED.get(model)
    try:
        t = _dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("give the run's date and hour (UTC)") from None
    t = (t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)).astimezone(_dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    if t > _dt.datetime.now(_dt.timezone.utc):
        raise ValueError("that run is in the future")
    if t.hour % RUN_EVERY.get(model, 6):
        raise ValueError(f"the {MODELS[model][0]} runs at 00, 06, 12 and 18 UTC")
    return t


def forecast(model: str, station: str, hour: int = 0, run_at=None) -> dict:
    """A run's sounding ``hour`` hours into its forecast (the newest run, or the one that began at ``run_at``), at the station or the nearest
    airport that has one."""
    if model not in MODELS:
        raise ValueError("the model has to be one of " + ", ".join(m[0] for m in MODELS.values()))
    asked, name, notes = _station(station), MODELS[model][0], []
    began = _run(model, run_at)
    if model in ENDED:
        if began > ENDED[model]:
            raise ValueError(f"the {name} ended: its last run is from {ENDED[model]:%Y-%m-%d %H} UTC")
        if not run_at:
            notes.append(f"the {name} ended, so this is its last run, from {began:%Y-%m-%d %H} UTC")
    # Penn State's three-letter ids are its own: OUN is KOUN, but SPA is in New Jersey and KSPA in South Carolina
    typed, listed = str(station or "").strip().upper(), {s["id"]: s for s in forecast_sites() if model in s["models"]}
    here = next((s for s in forecast_sites() + airports() + balloon_sites() if s["id"] == asked), None)
    if typed != asked and typed in listed:                     # its own id, typed or picked from the list
        km = _km(here["lat"], here["lon"], listed[typed]["lat"], listed[typed]["lon"])
        if km > SAME_KM:
            notes.append(f"{typed} is a forecast site {listed[typed]['name']}, {km:.0f} km from the airport {asked}")
        asked, here = typed, listed[typed]
    elif asked not in listed and asked[0] == "K" and asked[1:] in listed:
        twin = listed[asked[1:]]
        if here is None or _km(here["lat"], here["lon"], twin["lat"], twin["lon"]) <= SAME_KM:
            asked = asked[1:]
    near = [s["id"] for s in stations(model, here["lat"], here["lon"], NEAR_N + 1) if s["id"] != asked and s["km"] <= NEAR_KM] if here else []
    for sid in [asked] + near[:NEAR_N]:
        try:
            run = _forecast_file(model, sid, began)
            break
        except NotThere as e:
            if began and "nknown station" not in str(e):       # the run is not there, wherever one asks
                run = None
                break
    else:
        run = None
    if run is None and began and model == "hrrr" and began >= FIRST_HRRR and here:
        sid, run = asked, [_archive(dict(here, id=asked), began, hour)]
        notes.append("from NOAA's archive, on 25 pressure levels")
    if run is None and began:
        raise NotThere(f"no {name} run from {began:%Y-%m-%d %H} UTC was found" + (
            ". The HRRR's archive starts in July 2014" if model == "hrrr" and here else ". Runs of about the last three months can be had"
            + ("; the HRRR goes back to 2014" if model != "hrrr" else " at this station")) + ". A very new run may not be in yet")
    if run is None:
        raise NotThere(f"the {name} has no forecast sounding at {asked}" + (" or the airports around it" if near else ": try a larger airport"))
    start = run[0]["valid"] - _dt.timedelta(hours=run[0]["hour"])
    age = (_dt.datetime.now(_dt.timezone.utc) - start).total_seconds() / 3600.0
    if age > MAX_AGE and not began:
        raise ValueError(f"the newest {name} run there is from {start:%Y-%m-%d %H} UTC: that feed seems to have stopped")
    f = min(run, key=lambda r: abs(r["hour"] - hour))
    if sid != asked:
        notes.append(f"the {name} has none at {asked}, so this is {sid}")
    if f["hour"] != hour:
        notes.append(f"this run has no hour {hour}, so this is hour {f['hour']}")
    c = f["levels"]
    if not {"PRES", "TMPC", "DWPC", "DRCT", "SKNT", "HGHT"} <= set(c):
        raise ValueError("the forecast file lacks some of the columns a sounding needs")
    title = f"{sid} {name} F{f['hour']:03d} {f['valid']:%Y-%m-%d %H}Z"          # (30 characters show in the page's summary)
    wd = np.asarray(c["DRCT"], dtype=np.float64)
    if not f.get("true_north"):
        wd = np.where(wd >= 0, (wd + _grid_turn(model, f["lat"], f["lon"])) % 360.0, wd)          # (missing ones are negative)
    s, more = _column(c["PRES"], c["HGHT"], c["TMPC"], c["DWPC"], wd, c["SKNT"], title, "bufkit")
    return dict(_result(s, notes + more, sid, f["valid"], f["lat"], f["lon"]), run=start.strftime("%Y-%m-%dT%H:00:00Z"), hour=f["hour"],
                last=run[-1]["hour"] if len(run) > 1 else None)


def _result(s, notes, sid, valid, lat=None, lon=None) -> dict:
    site = next((x for x in balloon_sites() + forecast_sites() if x["id"] == sid), None)
    if lat is None and site:
        lat, lon = site["lat"], site["lon"]
    return dict(title=s.title, text=s.to_sharppy(), station=sid, valid=valid.strftime("%Y-%m-%dT%H:%M:00Z"), lat=lat, lon=lon,
                notes=notes, levels=len(s.z))


def fetch(body: dict) -> dict:
    """The page's request: {source: "raob" or a model, station, time (raob, UTC), hour (forecast)}."""
    source = str(body.get("source") or "raob").lower()
    if source != "raob":
        return forecast(source, body.get("station"), max(int(float(body.get("hour") or 0)), 0), body.get("run"))
    try:
        t = _dt.datetime.fromisoformat(str(body.get("time") or "").replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("give a date and an hour (UTC)") from None
    return balloon(body.get("station"), t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc))
