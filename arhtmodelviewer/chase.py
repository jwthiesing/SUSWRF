"""Chase mode (web/chase.html at /chase): driving under the run's storms, alone or with friends.

The buildings: FEMA's USA Structures footprints (ArcGIS Online), or OpenStreetMap's (OpenFreeMap, Overpass) where
FEMA has none (outside the US), fetched in cells (BUILDING_CELL degrees) by a background thread and kept in
output/cache/osm/structures, like landscape.py's roads; a request returns the footprints there are (world km) with
a height and a kind, and how many cells are still on their way.

The air at the cars (air()): the model's lowest-level wind (ground-relative, at 10 m), gust, temperature and
moisture at each point, from the finest grid holding it (the tornado zoom where it is), for the wind's sound and the
rain or snow.

Multiplayer: the PC running the viewer hosts.  Hosting is off until switched on from the chase page on this PC;
then a six-digit join code lets friends on the network (or over a VPN such as Tailscale) open /chase, join and
drive.  A joined page gets a token; with it, and only while hosting is on, other computers may read what the
page draws (the run's state, the cloud volume, the land cover, the roads and buildings, the map) and post their
car to /api/c/sync, which answers with everyone else's -- nothing that changes the run or the files.  Wrong codes
are slowed down per address.  A page may join as a spectator instead (join's 'spectate', or /api/c/role later):
no car, never in the cars' lists or on the host's map; its syncs say only whom it watches ('watch', a player id),
and every sync answers with the spectators too.  It reads everything a driver's page does and can chat."""
from __future__ import annotations

import atexit
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse
import urllib.request

import numpy as np
from pathlib import Path

from . import osmfetch
from .landscape import OSM_CACHE

# ---------------------------------------------------------------- buildings
BUILDING_CELL = 0.05             # degrees
BUILDING_DIR = OSM_CACHE / "structures"          # FEMA's (OpenStreetMap's outside the US); "buildings": OSM's only
FEMA_URL = ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/USA_Structures_View/"
            "FeatureServer/0/query")
FEMA_PAGE, FEMA_THREADS, FEMA_TIMEOUT = 2000, 4, 60.0
# kinds: 0 house, 1 shop / office, 2 farm / industrial, 3 tall (flats, hotel), 4 shed / garage, 5 civic (church, school)
_KIND = {"house": 0, "detached": 0, "residential": 0, "semidetached_house": 0, "bungalow": 0, "terrace": 0,
         "static_caravan": 0, "cabin": 0, "farm": 0, "yes": 0,
         "commercial": 1, "retail": 1, "office": 1, "supermarket": 1, "kiosk": 1, "service": 1,
         "industrial": 2, "warehouse": 2, "barn": 2, "farm_auxiliary": 2, "agricultural": 2, "hangar": 2,
         "greenhouse": 2, "storage_tank": 2, "silo": 2, "manufacture": 2,
         "apartments": 3, "hotel": 3, "dormitory": 3, "hospital": 3,
         "garage": 4, "garages": 4, "shed": 4, "carport": 4, "roof": 4, "hut": 4,
         "church": 5, "school": 5, "public": 5, "civic": 5, "government": 5, "university": 5, "college": 5,
         "fire_station": 5, "sports_hall": 5}
_HEIGHT = {0: 5.5, 1: 6.5, 2: 7.0, 3: 12.0, 4: 3.2, 5: 9.0}


def _num(s) -> float | None:
    m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(s or ""))
    return float(m.group(1)) if m else None


def _b_file(la: float, lo: float):
    return BUILDING_DIR / f"{la:+08.2f}_{lo:+08.3f}.json"


def _fema_get(params: dict) -> dict:
    url = FEMA_URL + "?" + urllib.parse.urlencode(params)
    err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Atmos-WRF chase mode"})
            with urllib.request.urlopen(req, timeout=FEMA_TIMEOUT) as r:
                d = json.load(r)
            if "error" in d:
                raise RuntimeError(str(d["error"])[:200])
            return d
        except Exception as e:                   # a busy moment on ArcGIS Online: again, a little later
            err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"FEMA USA Structures: {err}")


def _fema_kind(a: dict, area: float, h: float) -> int:
    """A kind (see _KIND) from the structure's FEMA occupancy class and type."""
    occ, prim = (a.get("OCC_CLS") or "").lower(), (a.get("PRIM_OCC") or "").lower()
    if a.get("OUTBLDG") not in (None, "", 0, "0", "N", "No", "NO"):
        return 4
    if occ == "residential":
        if "multi" in prim or "lodging" in prim or "dormitor" in prim or "nursing" in prim:
            return 3 if h >= 9.0 or area > 1200.0 else 0
        return 4 if area < 30.0 else 0
    if occ == "commercial":
        return 3 if h >= 12.0 else 1
    if occ in ("industrial", "agriculture"):
        return 2
    if occ in ("education", "government", "religious", "assembly"):
        return 5
    return _kind_by_size(area, h)


def fema_buildings(la: float, lo: float, step: float) -> list:
    """The buildings of a cell from FEMA's USA Structures (every structure over 450 sq ft in the US and its
    territories, footprints from imagery and lidar, with an occupancy class and a height), as chase's files have
    them: [[height m, kind, [lat ...], [lon ...]], ...].  Pages of FEMA_PAGE, several at a time."""
    from concurrent.futures import ThreadPoolExecutor
    base = {"where": "1=1", "geometry": f"{lo:.5f},{la:.5f},{lo + step:.5f},{la + step:.5f}",
            "geometryType": "esriGeometryEnvelope", "inSR": "4326", "spatialRel": "esriSpatialRelIntersects",
            "f": "json"}
    n = int(_fema_get({**base, "returnCountOnly": "true"}).get("count") or 0)
    if n == 0:
        return []
    q = {**base, "outFields": "OCC_CLS,PRIM_OCC,HEIGHT,OUTBLDG,SQMETERS", "returnGeometry": "true", "outSR": "4326",
         "geometryPrecision": "6", "orderByFields": "OBJECTID", "resultRecordCount": str(FEMA_PAGE)}
    offsets = list(range(0, n, FEMA_PAGE))
    with ThreadPoolExecutor(max_workers=FEMA_THREADS) as ex:
        pages = list(ex.map(lambda o: _fema_get({**q, "resultOffset": str(o)}), offsets))
    out = []
    for d in pages:
        for f in d.get("features", []):
            g, a = f.get("geometry") or {}, f.get("attributes") or {}
            rings = g.get("rings") or []
            if not rings or len(rings[0]) < 4:
                continue
            ring = rings[0]                         # the outline (inner rings: courtyards, left out)
            area = float(a.get("SQMETERS") or 0.0)
            h0 = a.get("HEIGHT")
            h = float(h0) if h0 not in (None, "") and float(h0) >= 2.5 else None
            k = _fema_kind(a, area, h or 0.0)
            if h is None:
                h = _HEIGHT[k]
            elif k == 0:
                h = max(h, 4.5)                     # room for the gable roof over the walls
            h = min(h, 300.0)
            out.append([round(h, 1), k, [round(p[1], 6) for p in ring], [round(p[0], 6) for p in ring]])
    return out


def _b_fetch(la: float, lo: float) -> None:
    try:                                         # FEMA's USA Structures first (the US); OpenStreetMap elsewhere
        out = fema_buildings(la, lo, BUILDING_CELL)
    except Exception:
        out = None
    if out:
        _b_write(la, lo, out)
        return
    q = (f'[out:json][timeout:150];way["building"]({la:.4f},{lo:.4f},{la + BUILDING_CELL:.4f},'
         f'{lo + BUILDING_CELL:.4f});out geom tags;')
    try:                                         # OpenFreeMap's tiles first (fast, a CDN), Overpass if it fails
        out = osmfetch.ofm_buildings(la, lo, BUILDING_CELL, _kind_by_size)
    except Exception:
        out = None
    if out is not None:
        _b_write(la, lo, out)
        return
    d = osmfetch.overpass(q)
    out = []
    for w in d.get("elements", []):
        g, tags = w.get("geometry"), w.get("tags", {})
        if not g or len(g) < 4:
            continue
        b = tags.get("building", "yes")
        if b in ("no", "construction", "ruins", "collapsed"):
            continue
        k = _KIND.get(b, 0)
        h = _num(tags.get("height"))
        if h is None and _num(tags.get("building:levels")) is not None:
            h = 3.1 * _num(tags["building:levels"]) + (1.5 if k == 0 else 0.5)
        h = min(max(h if h is not None else _HEIGHT[k], 2.5), 300.0)
        out.append([round(h, 1), k, [round(p["lat"], 6) for p in g], [round(p["lon"], 6) for p in g]])
    _b_write(la, lo, out)


def _b_write(la: float, lo: float, out: list) -> None:
    f = _b_file(la, lo)
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_name(f.name + ".part")
    part.write_text(json.dumps(out))
    part.replace(f)


def _kind_by_size(area: float, h: float) -> int:
    """A building's kind from its footprint (m^2) and height when the map has no type (OpenFreeMap)."""
    if h >= 12.0:
        return 3
    if area < 30.0:
        return 4
    if area <= 450.0:
        return 0
    if area >= 1500.0:
        return 2 if h <= 9.0 else 1
    return 1


_BUILDINGS = osmfetch.CellQueue("buildings", _b_fetch)


def buildings(proj, box_km) -> dict:
    """The buildings in the box (world km): {"b": [[height m, kind, [x, y, x, y, ...] km], ...], "pending": n}; cells
    not fetched yet are queued (nearest the box's middle first) and counted."""
    x0, y0, x1, y1 = (float(v) for v in box_km)
    xs = np.array([x0, x1, x0, x1, (x0 + x1) / 2, (x0 + x1) / 2, x0, x1]) * 1000.0
    ys = np.array([y0, y0, y1, y1, y0, y1, (y0 + y1) / 2, (y0 + y1) / 2]) * 1000.0
    lat, lon = (np.asarray(v) for v in proj.inv(xs, ys))
    S = BUILDING_CELL
    clat, clon = float(lat[4:6].mean()), float(lon[6:8].mean())
    cells = [(round(a * S, 2), round(b * S, 3))
             for a in range(int(math.floor(lat.min() / S)), int(math.floor(lat.max() / S)) + 1)
             for b in range(int(math.floor(lon.min() / S)), int(math.floor(lon.max() / S)) + 1)]
    if len(cells) > 100:
        raise ValueError("the box is too big for the buildings")
    cells.sort(key=lambda c: (c[0] + S / 2 - clat) ** 2 + ((c[1] + S / 2 - clon) * 0.8) ** 2)
    out, pending = [], 0
    for c in cells:
        f = _b_file(*c)
        if not f.is_file():
            pending += _BUILDINGS.want(c)
            continue
        items = json.loads(f.read_text())
        if not items:
            continue
        # one projection for the whole cell
        n = [len(it[2]) for it in items]
        la = np.concatenate([np.asarray(it[2]) for it in items])
        lo = np.concatenate([np.asarray(it[3]) for it in items])
        X, Y = proj.fwd(la, lo)
        X, Y = np.asarray(X) / 1000.0, np.asarray(Y) / 1000.0
        i = 0
        for it, m in zip(items, n):
            bx, by = X[i:i + m], Y[i:i + m]
            i += m
            if bx.max() < x0 or bx.min() > x1 or by.max() < y0 or by.min() > y1:
                continue
            xy = np.empty(2 * m)
            xy[0::2], xy[1::2] = bx, by
            out.append([it[0], it[1], np.round(xy, 5).tolist()])
    return {"b": out, "pending": pending, "busy": bool(pending) and osmfetch.busy()}


# ---------------------------------------------------------------- the damage
# The run's peak 3-s gust at 10 m where it reached DMG_MIN, from the model's own fields: each grid's lowest level
# (ground-relative) taken down to 10 m with the log law, plus GUST_SIGMA standard deviations of its turbulence (its
# TKE), at least GUST_MIN over the wind -- as the cars' gusts (air()).  Kept on two sparse grids that outlive the
# patches: DMG_FINE m cells from the grids of DMG_FINE_DX m or finer (the tornado nests), DMG_COARSE m cells from the
# rest.  A thread samples the model about once a second of wall time while chase mode asks for it; chase mode turns
# each building's peak gust into its degree of damage (the EF scale's, by the kind of building).
DMG_MIN = 26.0                   # m/s: the weakest gust that does visible damage (EF0's lower end ~29 m/s)
DMG_FINE, DMG_COARSE, DMG_FINE_DX = 25.0, 250.0, 150.0
_DMG = {"run": None, "t": -1.0, "fine": {}, "coarse": {}, "ver": 0, "thread": None, "sim": None, "asked": 0.0}
_DMG_LOCK = threading.Lock()


def _damage_scan(sim) -> list:
    """One look at the model: every grid's gusts at DMG_MIN or more, [(fine, x0, y0, dx, jj, ii, gusts)] for
    _damage_merge (on the host: the merge runs without the model's lock).  Caller holds sim.lock."""
    import cupy as cp
    from . import products
    from .metars import GUST_MIN, GUST_SIGMA
    eng, env = sim.engine, sim.env
    if eng is None:
        return []
    if _DMG["run"] != sim.run_id or eng.t < _DMG["t"] - 1.0:        # a new run, or rolled back: start again
        with _DMG_LOCK:
            _DMG.update(run=sim.run_id, fine={}, coarse={}, t=-1.0)
            _DMG["ver"] += 1
    if eng.t == _DMG["t"]:
        return []
    _DMG["t"] = float(eng.t)
    z0 = max(float(env.physics.z0), 1e-4)
    out = []
    for p in list(eng.patches) + list(eng.nest_patches()):
        st, pe = p.state, p.env
        if st is None:
            continue
        dx = float(pe.grid.dx)
        W = products.low_wind(p)[0]
        z1 = float(pe.z_h[0])
        fac = 1.0 if z1 <= 10.0 else min(max(math.log(10.0 / z0) / math.log(z1 / z0), 0.4), 1.0)
        spd = W * fac
        tke = getattr(st, "tke", None)
        sig = cp.sqrt(cp.maximum(tke[0], 0.0) * (2.0 / 3.0)) * fac if tke is not None else 0.0 * spd
        gust = spd + cp.maximum(GUST_SIGMA * sig, GUST_MIN * spd)
        jj, ii = cp.nonzero(gust >= DMG_MIN)
        if jj.size == 0:
            continue
        out.append((dx <= DMG_FINE_DX, p.world_x0(), p.world_y0(), dx, cp.asnumpy(jj), cp.asnumpy(ii),
                    cp.asnumpy(gust[jj, ii]).astype(float)))
    return out


def _damage_merge(samples) -> None:
    """_damage_scan's gusts into the peak maps: each cell's peak and the version it last rose in."""
    changed = False
    with _DMG_LOCK:
        ver = _DMG["ver"] + 1
        for fine, x0, y0, dx, jj, ii, g in samples:
            cell, store = (DMG_FINE, _DMG["fine"]) if fine else (DMG_COARSE, _DMG["coarse"])
            n = max(1, int(round(dx / cell)))
            for j, i, v in zip(jj.tolist(), ii.tolist(), g.tolist()):
                ci = int(math.floor((x0 + i * dx) / cell))
                cj = int(math.floor((y0 + j * dx) / cell))
                for a in range(n):
                    for b in range(n):
                        k = (ci + a, cj + b)
                        if v > store.get(k, (0.0, 0))[0] + 0.05:
                            store[k] = (v, ver)
                            changed = True
        if changed:
            _DMG["ver"] = ver


def _damage_loop(sim) -> None:
    while _DMG["thread"] is threading.current_thread():
        if time.time() - _DMG["asked"] > 120:                  # nobody chasing: stop until asked again
            _DMG["thread"] = _DMG["sim"] = None
            return
        try:
            tape = getattr(sim, "tape", None)
            if tape is not None and sim.ra_on():
                # the run-ahead buffer: the gusts recorded after each step, merged as the display clock passes them
                # (scanned live, the damage showed up to the lead before its tornado was seen to get there)
                for samples in tape.damage_upto(sim.display_t()):
                    _damage_merge(samples)
            else:
                with sim.lock:
                    samples = _damage_scan(sim)
                if _DMG["thread"] is threading.current_thread():       # (not into the maps of a run begun meanwhile)
                    _damage_merge(samples)
        except Exception:
            pass
        time.sleep(1.0)


def damage(sim, box_km, since: int = -1) -> dict:
    """The run's peak gusts in the box (world km): {"ver", "fine": [[i, j, gust m/s x10], ...] (DMG_FINE m cells:
    x = i * cell), "coarse": [...] (DMG_COARSE m), "cell": [fine, coarse]}: the cells that rose after version
    ``since`` (all with -1); "reset": true when a new run or a rollback started the maps again."""
    _DMG["asked"] = time.time()
    th = _DMG["thread"]
    if th is None or not th.is_alive() or _DMG["sim"] is not sim:      # (the last run's looks at that run only: it ends)
        _DMG["sim"] = sim
        th = threading.Thread(target=_damage_loop, args=(sim,), name="chase-damage", daemon=True)
        _DMG["thread"] = th
        th.start()
    if _DMG["run"] != sim.run_id:
        return {"ver": -1, "fine": [], "coarse": [], "cell": [DMG_FINE, DMG_COARSE], "reset": True}
    ver = _DMG["ver"]
    if since == ver:
        return {"ver": ver}
    reset = since > ver
    if reset:
        since = -1
    x0, y0, x1, y1 = (float(v) * 1000.0 for v in box_km)
    out = {"ver": ver, "cell": [DMG_FINE, DMG_COARSE], "reset": reset or since < 0}
    for name, cell in (("fine", DMG_FINE), ("coarse", DMG_COARSE)):
        i0, i1, j0, j1 = x0 / cell, x1 / cell, y0 / cell, y1 / cell
        with _DMG_LOCK:
            items = list(_DMG[name].items())
        out[name] = [[i, j, int(round(v * 10))] for (i, j), (v, vv) in items
                     if vv > since and i0 <= i <= i1 and j0 <= j <= j1]
    return out


# ---------------------------------------------------------------- the lightning
# McCaul et al. (2009, Wea. Forecasting 24, 709-729): the total flash rate density from the model's own fields, per
# column of each storm patch (the parent grids; the nests are too small a share of a storm to matter):
#   F1 = 0.042 w qg   at the -15 C level (w m/s, graupel + hail g/kg)  -- the graupel flux, the storm's charging
#   F2 = 0.20 VII     (vertically integrated ice: graupel, hail, snow and cloud ice, kg/m2) -- its anvil's spread
#   F  = 0.95 F1 + 0.05 F2   flashes per km2 per 5 min
# Chase mode draws flashes at these rates (a Poisson process in each column), in cloud or to the ground.
LTG_MIN = 0.02          # flashes per km2 per 5 min: weaker columns left out
LTG_MAX = 3000          # columns sent at most (the strongest)


def flash_source(sim) -> dict:
    """What the shared lightning (flashes.py) is drawn from: every column's rate, and maps of the high cloud's top and
    underside.  Caller holds sim.lock."""
    from . import flashes, volume
    cells, maps = _ltg_cells(sim, (-1e6, -1e6, 1e6, 1e6)), []
    for p in list(sim.engine.patches) if len(cells) else []:
        if p.state is None or getattr(p.state, "w", None) is None:
            continue
        cl = volume._cloud(p)
        if cl is None:
            continue
        ht = getattr(p.state, "ht", None) if getattr(p.env, "terrain", None) is not None else None
        maps.append(flashes.sky(volume._code("cloud", cl), p.env.z_h, p.world_x0(), p.world_y0(), float(p.env.grid.dx),
                                ht, float(np.asarray(p.env.z_w).ravel()[-1])))
    return {"t": float(sim.engine.t), "cells": cells, "sky": maps}


def lightning(sim, box_km) -> dict:
    """{"t", "cells": [[x km, y km, flashes/s, z of -15 C m, z of the cloud top m], ...], "total": flashes/s} in the
    box (world km).  Caller holds sim.lock."""
    c = _ltg_cells(sim, box_km)
    total = float(c[:, 2].sum())
    cells = c.tolist()
    if len(cells) > LTG_MAX:
        cells.sort(key=lambda c: -c[2])
        cells = cells[:LTG_MAX]
    out = [[round(c[0], 3), round(c[1], 3), round(c[2], 5), round(c[3]), round(c[4])] for c in cells]
    return {"t": float(sim.engine.t), "cells": out, "total": round(total, 4), "half": True}


def _ltg_cells(sim, box_km) -> np.ndarray:
    """(n, 5): x km, y km, flashes/s, z of -15 C m, z of the cloud top m, of every column that charges in the box."""
    import cupy as cp
    x0, y0, x1, y1 = (float(v) * 1000.0 for v in box_km)
    eng = sim.engine
    cells = [np.zeros((0, 5))]
    for p in list(eng.patches):
        st, env = p.state, p.env
        if st is None or getattr(st, "w", None) is None:
            continue
        dx = float(env.grid.dx)
        px0, py0, nx, ny = p.world_x0(), p.world_y0(), p.rect.nx, p.rect.ny
        if px0 > x1 or py0 > y1 or px0 + nx * dx < x0 or py0 + ny * dx < y0:
            continue
        nz = len(env.z_h)
        zh = cp.asarray(np.asarray(env.z_h, np.float32))
        zw = np.asarray(env.z_w, np.float32)
        dz = cp.asarray(zw[1:nz + 1] - zw[:nz])[:, None, None]
        thb = st.thb if getattr(st, "thb", None) is not None and st.thb.ndim == 3 else \
            cp.asarray(np.asarray(env.base.thb, np.float32)[:nz])[:, None, None]
        pr = st.p[:nz]
        T = (st.thp[:nz] + thb) * (pr / 1e5) ** 0.2857
        rho = pr / (287.04 * T)
        rimed = None
        for name in ("qg", "qh"):
            a = getattr(st, name, None)
            if a is not None:
                rimed = a[:nz] if rimed is None else rimed + a[:nz]
        if rimed is None:
            continue                                   # a warm-rain scheme: no graupel, no charging
        ice = rimed
        for name in ("qi", "qs"):
            a = getattr(st, name, None)
            if a is not None:
                ice = ice + a[:nz]
        vii = (rho * ice * dz).sum(axis=0)
        cold = T <= 258.15
        has = cold.any(axis=0)
        k = cp.argmax(cold, axis=0)
        w = 0.5 * (st.w[:nz] + st.w[1:nz + 1])
        wk = cp.take_along_axis(w, k[None], axis=0)[0]
        gk = cp.take_along_axis(rimed, k[None], axis=0)[0] * 1000.0
        F = 0.95 * 0.042 * cp.maximum(wk, 0.0) * gk + 0.05 * 0.20 * vii
        F = cp.where(has, F, 0.0)
        cloud = ice >= 1e-5
        top = cp.where(cloud.any(axis=0), zh[nz - 1 - cp.argmax(cloud[::-1], axis=0)], 0.0)
        jj, ii = cp.nonzero(F >= LTG_MIN)
        if jj.size == 0:
            continue
        xs = px0 + (ii.astype(cp.float64) + 0.5) * dx
        ys = py0 + (jj.astype(cp.float64) + 0.5) * dx
        inb = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        rate = 0.5 * F[jj, ii] * (dx / 1000.0) ** 2 / 300.0
        z15 = zh[k[jj, ii]]
        tp = top[jj, ii]
        a = cp.asnumpy(cp.stack([xs / 1000.0, ys / 1000.0, rate, z15, tp])[:, inb]).T
        cells.append(np.asarray(a, np.float64).reshape(-1, 5))
    return np.concatenate(cells)


# ---------------------------------------------------------------- the gas stations
# OpenStreetMap's fuel stations (amenity=fuel: OpenMapTiles' poi layer, class "fuel", subclass "fuel" -- not the EV
# chargers), from OpenFreeMap's z14 tiles in FUEL_CELL-degree cells, kept in output/cache/osm/fuel: chase mode builds
# a station at each (a canopy over the pumps, a store you can walk into) and routes to the nearest
FUEL_CELL = 0.1
FUEL_DIR = OSM_CACHE / "fuel"


def _f_file(la: float, lo: float):
    return FUEL_DIR / f"{la:+08.2f}_{lo:+08.2f}.json"


def _f_fetch(la: float, lo: float) -> None:
    out, seen = [], set()
    for x, y, L, ext, box in osmfetch._cell_tiles(la, lo, FUEL_CELL, 14, {"poi"}):
        for f in L.get("poi", {}).get("features", []):
            t = f["tags"]
            if f["type"] != 1 or t.get("class") != "fuel" or t.get("subclass", "fuel") != "fuel":
                continue
            for part in f["parts"]:
                for px, py in part:
                    if not (0 <= px < ext and 0 <= py < ext and box[0] <= px < box[2] and box[1] <= py < box[3]):
                        continue                             # in another tile's or cell's share
                    lat, lon = osmfetch._lonlat(14, x + px / ext, y + py / ext)
                    key = (round(lat, 5), round(lon, 5))
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append([round(lat, 6), round(lon, 6), str(t.get("name") or t.get("brand") or "")[:40]])
    f = _f_file(la, lo)
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_name(f.name + ".part")
    part.write_text(json.dumps(out))
    part.replace(f)


_FUEL = osmfetch.CellQueue("fuel", _f_fetch)


def fuel(proj, box_km) -> dict:
    """The gas stations in the box (world km): {"fuel": [[x, y km, name], ...], "pending": n}."""
    x0, y0, x1, y1 = (float(v) for v in box_km)
    xs = np.array([x0, x1, x0, x1]) * 1000.0
    ys = np.array([y0, y0, y1, y1]) * 1000.0
    lat, lon = (np.asarray(v) for v in proj.inv(xs, ys))
    S = FUEL_CELL
    cells = [(round(a * S, 2), round(b * S, 2))
             for a in range(int(math.floor(lat.min() / S)), int(math.floor(lat.max() / S)) + 1)
             for b in range(int(math.floor(lon.min() / S)), int(math.floor(lon.max() / S)) + 1)]
    if len(cells) > 120:
        raise ValueError("the box is too big for the gas stations")
    out, pending = [], 0
    for c in cells:
        f = _f_file(*c)
        if not f.is_file():
            pending += _FUEL.want(c)
            continue
        items = json.loads(f.read_text())
        if not items:
            continue
        X, Y = proj.fwd(np.array([it[0] for it in items]), np.array([it[1] for it in items]))
        for it, xx, yy in zip(items, np.atleast_1d(X), np.atleast_1d(Y)):
            xk, yk = float(xx) / 1000.0, float(yy) / 1000.0
            if x0 <= xk <= x1 and y0 <= yk <= y1:
                out.append([round(xk, 5), round(yk, 5), it[2]])
    return {"fuel": out, "pending": pending}


# ---------------------------------------------------------------- the air at the cars
AIR_MAX = 16                     # points per request


# the model's 10 m wind round the first point (air(grid=True)): GRID_HALF cells each way of the finest grid holding
# it, at most GRID_SPAN m across -- chase mode's car reads its wind from it every physics step (a tornado's winds
# change over tens of metres: one point twice a second is too coarse and too late near one)
GRID_HALF = 20
GRID_SPAN = 2400.0


def air(sim, pts, grid: bool = False, span: float | None = None, half: int | None = None) -> list:
    """The model's air at ground points pts [(x, y) world m]: per point {"u", "v" (m/s at 10 m, ground-relative),
    "gust" (m/s), "t" (deg C), "td" (dew point, deg C), "p" (hPa at the ground), "inside" (a storm patch holds it)},
    the finest grid holding
    the point (the tornado zoom where it is), the environment's lowest level elsewhere.  ``grid``: the first point's
    also carries "grid" {x0, y0 (its first cell's centre, world m), dx, nx, ny, u, v (row by row from the south,
    m/s at 10 m)}: that grid's lowest level round it, taken down to 10 m as the point is.  Caller holds sim.lock."""
    from .metars import GUST_MIN, GUST_SIGMA, _Station
    net, env = sim.metars, sim.env
    z0 = float(env.physics.z0)
    sts = []
    for k, (x, y) in enumerate(pts[:AIR_MAX]):
        hg = hb = 0.0
        if getattr(env, "terrain", None) is not None:
            try:
                hg = float(np.asarray(env.terrain.height(np.array([x]), np.array([y])), float).ravel()[0])
                hb = float(env.broad_ground(np.array([x]), np.array([y])).ravel()[0])
            except Exception:
                pass
        zz = z0
        if env.roughness is not None:
            try:
                zz = float(np.asarray(env.roughness(np.array([x]), np.array([y])), float).ravel()[0])
            except Exception:
                pass
        sts.append(_Station(k, f"car{k}", float(x), float(y), max(zz, 1e-4), hg, hb))
    if not sts:
        return []
    where = net._where(sts)
    vals, by_patch = {}, {}
    for s in sts:
        if s.icao in where:
            p, j, i = where[s.icao]
            by_patch.setdefault(id(p), (p, []))[1].append((s, j, i))
    for p, lst in by_patch.values():
        a = net._gather(p, np.array([q[1] for q in lst]), np.array([q[2] for q in lst]), net._fields)
        z1, zt = float(p.env.z_h[0]), float(p.env.z_w[-1])
        for k, (s, _, _) in enumerate(lst):
            vals[s.icao] = tuple(a[:6, k]) + (z1 * (1.0 - s.hg / zt), True)
    near = None
    if grid and sts and sts[0].icao in where:
        p, j, i = where[sts[0].icao]
        dx = float(p.env.grid.dx)
        # (``span`` / ``half``: a wider grid for the run-ahead buffer's recordings, runahead.air_span)
        h = max(2, min(half or GRID_HALF, int((span or GRID_SPAN) / (2.0 * dx))))
        i0, i1 = max(0, i - h), min(p.rect.nx - 1, i + h)
        j0, j1 = max(0, j - h), min(p.rect.ny - 1, j + h)
        JJ, II = np.meshgrid(np.arange(j0, j1 + 1), np.arange(i0, i1 + 1), indexing="ij")
        g = net._gather(p, JJ.ravel(), II.ravel(), net._fields)
        near = (p, dx, i0, j0, i1 - i0 + 1, j1 - j0 + 1, g[0], g[1])
    rest = [s for s in sts if s.icao not in vals]
    if rest:
        u, v, th, qv, pp, tke = net._environment(rest)
        z1 = float(env.z_h[0])
        for k, s in enumerate(rest):
            vals[s.icao] = (u[k], v[k], th[k], qv[k], pp[k], tke[k], z1, False)
    out = []
    for s in sts:
        u, v, th, qv, pp, tke, z1, inside = (float(c) if not isinstance(c, bool) else c for c in vals[s.icao])
        fac = 1.0 if z1 <= 10.0 else min(max(math.log(10.0 / s.z0) / math.log(z1 / s.z0), 0.4), 1.0)
        u10, v10 = u * fac, v * fac
        spd = math.hypot(u10, v10)
        sig = math.sqrt(max(tke, 0.0) * 2.0 / 3.0) * fac if tke >= 0 else 0.0
        gust = spd + max(GUST_SIGMA * sig, GUST_MIN * spd)
        tk = th * (pp / 1e5) ** 0.2857
        e = max(qv, 1e-7) * pp / (0.622 + max(qv, 1e-7)) / 100.0        # vapour pressure, hPa
        td = 243.5 * math.log(e / 6.112) / (17.67 - math.log(e / 6.112))
        # the pressure at the ground: the lowest level's, taken down its height hydrostatically (virtual temperature)
        ps = pp * math.exp(9.80665 * max(z1, 0.0) / (287.04 * tk * (1.0 + 0.61 * max(qv, 0.0))))
        ok = all(math.isfinite(c) for c in (u10, v10, gust, tk, td, ps))
        d = {"u": round(u10, 2), "v": round(v10, 2), "gust": round(gust, 2), "t": round(tk - 273.15, 2),
             "td": round(min(td, tk - 273.15), 2), "p": round(ps / 100.0, 2), "inside": bool(inside)} if ok else None
        if d is not None and near is not None and s is sts[0]:
            p, dx, i0, j0, nx, ny, gu, gv = near
            gu, gv = np.nan_to_num(gu * fac), np.nan_to_num(gv * fac)          # down to 10 m as the point is
            d["grid"] = {"x0": p.world_x0() + (i0 + 0.5) * dx, "y0": p.world_y0() + (j0 + 0.5) * dx, "dx": dx,
                         "nx": int(nx), "ny": int(ny), "u": np.round(gu, 2).tolist(), "v": np.round(gv, 2).tolist()}
        out.append(d)
    return out


# ---------------------------------------------------------------- multiplayer
_LOCK = threading.Lock()
_HOST = {"on": False, "code": None}
_PLAYERS: dict[str, dict] = {}                  # token -> {id, name, kind, color, s (state), ts, addr, spec, watch}
_FAILS: dict[str, list[float]] = {}
_NEXT = [1]
_CHAT: list[dict] = []                          # [{id, pid, name, color, text, ts, sys}]
_CHAT_SEQ = [1]
CHAT_MAX = 80
STALE = 6.0                                     # s without a sync: gone from the others' lists
# what a joined page on another computer may read (GET) with its token while hosting is on
READ = ("/api/state", "/api/replay", "/api/pmw/targets", "/api/cities", "/api/c/air", "/api/c/wild", "/api/c/smoke", "/api/c/env", "/api/c/lightning", "/api/c/damage", "/api/c/decal", "/api/volume", "/api/volume/times", "/api/volume/roads",
        "/api/volume/landcover", "/api/volume/ground", "/api/volume/buildings", "/api/volume/fuel", "/api/frames", "/api/frame", "/api/ppi")
# (and the detailed map's module, tile worker and landmarks, and the cars' models: the mesonet probes' .glb too)
STATIC = re.compile(r"^/(chase|static/chase\.html|static/js/(volume|landscape|colors)\.js|static/js/chase/[a-z0-9_]+\.js"
                    r"|static/js/chase/world/(world|tileworker)\.js|static/js/chase/world/landmarks\.json"
                    r"|static/models/cars/[a-z0-9_]+\.json|static/models/cars/probes/PROBE_[0-9]+_[A-Za-z]+_LOD[01]\.glb)$")


def host(on: bool | None = None, new_code: bool = False) -> dict:
    if on is False:
        tunnel(False)
    with _LOCK:
        if on is not None:
            _HOST["on"] = bool(on)
            if not on:
                for t in [t for t, p in _PLAYERS.items() if not p.get("local")]:
                    _PLAYERS.pop(t)
        if _HOST["code"] is None or new_code:
            _HOST["code"] = f"{secrets.randbelow(10 ** 6):06d}"
            if new_code:
                for t in [t for t, p in _PLAYERS.items() if not p.get("local")]:
                    _PLAYERS.pop(t)
        return {"on": _HOST["on"], "code": _HOST["code"], "players": _roster()}


def _roster() -> list:
    now = time.monotonic()
    return [{"id": p["id"], "name": p["name"], "local": bool(p.get("local")), "sc": _score(p.get("s")),
             "spec": bool(p.get("spec")), "watch": p.get("watch")}
            for p in _PLAYERS.values() if now - p["ts"] < STALE]


def _spectators(now: float) -> list:
    """The spectators still syncing (the caller holds _LOCK): whom each is watching (a player id, or None)."""
    return [{"id": q["id"], "name": q["name"], "color": q["color"], "watch": q.get("watch")}
            for q in _PLAYERS.values() if q.get("spec") and now - q["ts"] < STALE]


def _sys_chat(p: dict, text: str) -> None:
    """A system line in the chat ('joined the chase', 'is spectating', ...): the caller holds _LOCK."""
    cid = _CHAT_SEQ[0]
    _CHAT_SEQ[0] += 1
    _CHAT.append({"id": cid, "pid": p["id"], "name": p["name"], "color": p["color"], "text": text, "ts": time.time(), "sys": True})
    del _CHAT[:-CHAT_MAX]


def _score(s):
    """A player's chase score from their synced state (score.js through net.js 's.sc'): None when scoring is off or
    the page is older."""
    sc = s.get("sc") if isinstance(s, dict) else None
    return int(sc) if isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(sc) else None


def positions(sim=None) -> list:
    """Where every chaser is now, for the host's own map (the main page, /api/c/players: this PC only): id, name,
    kind, colour, ground x, y (world m), heading (deg, clockwise from the grid's north), speed (m/s), whether on foot,
    velocity (m/s, to glide the marker between polls), how old the position is (s), and their probe wind/weather."""
    now = time.monotonic()
    out = []
    with _LOCK:
        items = [(p, p.get("s")) for p in _PLAYERS.values() if now - p["ts"] < STALE and not p.get("spec")]   # spectators: no car
    cars = {p["id"]: s for p, s in items if isinstance(s, dict)}
    for p, s in items:
        if not isinstance(s, dict):
            continue
        pas = s.get("pas")
        s = cars.get(pas, s)                         # riding along: where the driver is, not the car they left
        try:
            f = None if pas in cars else s.get("f")   # (the driver out on foot: the passenger is still in the car)
            v = [float(c) for c in (s.get("v") or [0.0, 0.0, 0.0])[:2]]
            if f and len(f) >= 4:                    # on foot: the walker (its own heading), not the parked car
                x, y, hd, sp, foot = float(f[0]), float(f[1]), 90.0 - math.degrees(float(f[3])), float(f[10]) if len(f) > 10 else 0.0, True
                v = [0.0, 0.0]
            else:
                x, y = float(s["p"][0]), float(s["p"][1])
                sp = math.hypot(v[0], v[1])
                q = s.get("q") or [0.0, 0.0, 0.0, 1.0]
                hd = _yaw_deg(q) if sp < 1.0 else math.degrees(math.atan2(v[0], v[1]))
                foot = False
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(c) for c in (x, y, hd, sp)):
            continue
        entry = {"id": p["id"], "name": p["name"], "kind": p.get("kind", ""), "color": p.get("color"),
                 "x": round(x, 1), "y": round(y, 1), "heading": round(hd % 360.0, 1) % 360.0, "speed": round(sp, 1),
                 "foot": foot, "riding": pas, "v": [round(v[0], 2), round(v[1], 2)],
                 "local": bool(p.get("local")), "age": round(now - p["ts"], 2)}
        wx_client = s.get("wx")
        if isinstance(wx_client, list) and len(wx_client) >= 3:
            entry["probe"] = {
                "wind": round(float(wx_client[0]), 1),
                "gust": round(float(wx_client[1]), 1),
                "dir": round(float(wx_client[2])) % 360,
                "t": round(float(wx_client[3]), 1) if len(wx_client) > 3 and wx_client[3] is not None else None,
                "td": round(float(wx_client[4]), 1) if len(wx_client) > 4 and wx_client[4] is not None else None,
                "p": round(float(wx_client[5]), 1) if len(wx_client) > 5 and wx_client[5] is not None else None,
            }
        out.append(entry)
    return with_probes(out, sim)


def with_probes(out, sim):
    need_air = [e for e in out if "probe" not in e]
    if need_air and sim is not None and getattr(sim, "engine", None) is not None:
        try:
            got = sim.lock.acquire(timeout=0.04)
            if not got:
                return out
            try:
                airs = air(sim, [(e["x"], e["y"]) for e in need_air], grid=False)
            finally:
                if got:
                    sim.lock.release()
            for e, a in zip(need_air, airs):
                if a:
                    w = math.hypot(a["u"], a["v"])
                    wdir = (math.degrees(math.atan2(-a["u"], -a["v"])) + 360.0) % 360.0
                    e["probe"] = {"wind": round(w, 1), "gust": round(max(a["gust"], w), 1), "dir": round(wdir) % 360,
                                  "t": a.get("t"), "td": a.get("td"), "p": a.get("p")}
        except Exception:
            pass
    return out


def _yaw_deg(q) -> float:
    """A car's heading (deg clockwise from the grid's north) from its orientation quaternion [w, x, y, z] (carphys.js):
    where its forward axis (+x of the car) points on the ground (x east, y north)."""
    w, x, y, z = (float(c) for c in q[:4])
    fx = 1.0 - 2.0 * (y * y + z * z)                    # the car's +x axis in the world (carphys qmat(q)[0])
    fy = 2.0 * (x * y + w * z)
    return math.degrees(math.atan2(fx, fy))


def _clean_name(s) -> str:
    s = re.sub(r"[^\w .'\-]", "", str(s or ""), flags=re.UNICODE).strip()[:20]
    return s or "Chaser"


KINDS = ("suv", "sedan", "truck", "p_suv", "p_pickup", "p_sedan", "p_van")     # the cars of carphys.js (SPECS)


def _kind(k) -> str:
    return k if k in KINDS else "suv"


def join(body: dict, addr: str, local: bool) -> dict:
    """A page joins: on this PC without a code, from elsewhere with the join code while hosting is on; as a
    spectator ('spectate': no car, s stays None; kind and colour kept for the chat and a later switch to driving)."""
    now = time.time()
    if not local:
        with _LOCK:
            recent = [t for t in _FAILS.get(addr, []) if now - t < 300.0]
            _FAILS[addr] = recent
            if len(recent) >= 8:
                raise PermissionError("too many wrong codes: wait a few minutes")
            on, code = _HOST["on"], _HOST["code"]
        if not on:
            raise PermissionError("the host is not taking players: they switch it on in their chase page (Menu, Multiplayer)")
        if not code or not secrets.compare_digest(str(body.get("code", "")).strip(), code):
            with _LOCK:
                _FAILS.setdefault(addr, []).append(now)
            time.sleep(0.6)
            raise PermissionError("wrong join code")
    tok = secrets.token_urlsafe(24)
    with _LOCK:
        pid = _NEXT[0]
        _NEXT[0] += 1
        decal_init = body.get("decal")
        has_d = isinstance(decal_init, str) and decal_init.startswith("data:image/") and len(decal_init) < 600000
        pname = _clean_name(body.get("name"))
        pcol = _color(body.get("color"))
        spec = body.get("spectate") is True
        _PLAYERS[tok] = p = {"id": pid, "name": pname, "kind": _kind(body.get("kind")),
                             "color": pcol, "s": None, "ts": time.monotonic(), "addr": addr,
                             "local": local, "decal": decal_init if has_d else None, "decal_ver": 1 if has_d else 0,
                             "spec": spec, "watch": None}
        _sys_chat(p, "is spectating" if spec else "joined the chase")
    return {"token": tok, "id": pid, "chat_seq": _CHAT[-1]["id"] if _CHAT else 0, "chat": _CHAT[-25:], "spectate": spec}


def _color(c) -> list:
    try:
        return [max(0, min(255, int(v))) for v in list(c)[:3]] if c and len(c) >= 3 else [200, 40, 40]
    except (TypeError, ValueError):
        return [200, 40, 40]


def player(token: str | None) -> dict | None:
    if not token:
        return None
    with _LOCK:
        p = _PLAYERS.get(token)
    if p is None or (not p.get("local") and not _HOST["on"]):
        return None
    return p


def set_decal(token: str | None, body: dict) -> dict:
    """Store or clear a player's custom PNG/JPEG vehicle side decal on the server so all players see it."""
    p = player(token)
    if p is None:
        raise PermissionError("not joined (or hosting was switched off)")
    d = body.get("decal")
    with _LOCK:
        if d is None or d == "":
            p["decal"] = None
            p["decal_ver"] = 0
        elif isinstance(d, str) and d.startswith("data:image/") and len(d) < 600000:
            p["decal"] = d
            p["decal_ver"] = int(p.get("decal_ver") or 0) + 1
        else:
            raise ValueError("decal must be a PNG or JPEG data URL under 450 KB")
        return {"ok": True, "dv": p["decal_ver"]}


def get_decal(pid: int) -> dict:
    with _LOCK:
        for q in _PLAYERS.values():
            if q["id"] == pid:
                return {"id": pid, "dv": q.get("decal_ver", 0), "decal": q.get("decal")}
    return {"id": pid, "dv": 0, "decal": None}


def chat(token: str | None, body: dict) -> dict:
    """Post an in-game chat message from a connected chaser."""
    p = player(token)
    if p is None:
        raise PermissionError("not joined (or hosting was switched off)")
    raw = str(body.get("text") or "").strip()
    text = re.sub(r"[\x00-\x1f\x7f]", "", raw)[:200].strip()
    if not text:
        return {"ok": False}
    with _LOCK:
        cid = _CHAT_SEQ[0]
        _CHAT_SEQ[0] += 1
        msg = {"id": cid, "pid": p["id"], "name": p["name"], "color": p["color"], "text": text, "ts": time.time()}
        _CHAT.append(msg)
        del _CHAT[:-CHAT_MAX]
    return {"ok": True, "msg": msg}


def _nums(v, least: int, most: int | None = None) -> bool:
    """A list of ``least`` (to ``most``) plain numbers, none of them NaN, infinite or absurd."""
    return (isinstance(v, list) and least <= len(v) <= (most or least)
            and all(type(c) in (int, float) and -1e9 < c < 1e9 for c in v))


def _state(s) -> dict | None:
    """A car's state as another computer sent it (net.js tick), checked: it goes to every other player and the host's
    map as it is.  None without a whole car (place, attitude, velocity, wheels); anything else wrong is left out."""
    if not (isinstance(s, dict) and _nums(s.get("p"), 3) and _nums(s.get("q"), 4) and any(s["q"]) and _nums(s.get("v"), 3)
            and _nums(s.get("st"), 2) and _nums(s.get("sp"), 4, 8) and _nums(s.get("L"), 4, 8)):
        return None
    out = {k: s[k] for k in ("p", "q", "v", "st", "sp", "L")}
    out.update((k, s[k]) for k in ("g", "b", "lb", "hl", "hg", "pas", "sc") if _nums([s.get(k)], 1))
    if _nums(s.get("f"), 11):
        out["f"] = s["f"]
    wx = s.get("wx")                                 # wind, gust, direction, then T, Td and pressure where known
    if isinstance(wx, list) and _nums(wx[:3], 3) and _nums([c for c in wx[3:] if c is not None], 0, 3):
        out["wx"] = wx
    return out


def sync(token: str | None, body: dict) -> dict:
    """A car's state in, everyone else's out (server time stamps, s), plus any new chat messages and the spectators.
    A spectator's sync has no car (any 's' is ignored), only 'watch': the id of the player it follows, or None."""
    p = player(token)
    if p is None:
        raise PermissionError("not joined (or hosting was switched off)")
    s = _state(body.get("s"))
    try:
        chat_since = int(body.get("chat", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        chat_since = 0
    w = body.get("watch")
    watch = w if isinstance(w, int) and not isinstance(w, bool) and w > 0 else None
    now = time.monotonic()
    with _LOCK:
        seq = body.get('seq')
        if type(seq) is int:
            if seq <= p.get('last_sync',-1):
                return dict(now=now,discarded=True)
            p['last_sync'] = seq
        if p.get("spec"):
            p["s"], p["watch"] = None, watch
        elif s is not None:
            p["s"] = s
        if body.get("kind"):
            p["kind"] = _kind(body["kind"])
        if body.get("color"):
            p["color"] = _color(body["color"])
        if body.get("name"):
            p["name"] = _clean_name(body["name"])
        p["ts"] = now
        others = [{"id": q["id"], "name": q["name"], "kind": q["kind"], "color": q["color"], "s": q["s"], "ts": q["ts"],
                   "dv": q.get("decal_ver", 0)}
                  for t, q in _PLAYERS.items()
                  if t != token and not q.get("spec") and q["s"] is not None and now - q["ts"] < STALE]
        specs = _spectators(now)
        new_chat = [m for m in _CHAT if m["id"] > chat_since]
        for t in [t for t, q in _PLAYERS.items() if now - q["ts"] > 600.0]:
            _PLAYERS.pop(t)
    return {"now": now, "me": p["id"], "players": others, "chat": new_chat, "hosting": _HOST["on"], "spectators": specs}


def role(token: str | None, body: dict) -> dict:
    """Switch between driving and spectating (/api/c/role {spectate}): a new spectator's car is gone at once (its
    s and watch cleared); a new driver's car turns up with its next sync."""
    p = player(token)
    if p is None:
        raise PermissionError("not joined (or hosting was switched off)")
    spec = body.get("spectate") is True
    with _LOCK:
        if bool(p.get("spec")) != spec:
            p["spec"], p["s"], p["watch"] = spec, None, None
            _sys_chat(p, "is spectating" if spec else "started driving")
        p["ts"] = time.monotonic()
    return {"ok": True, "spectate": spec}


def leave(token: str | None) -> dict:
    with _LOCK:
        p = _PLAYERS.pop(token or "", None)
        if p is not None:
            _sys_chat(p, "left the chase")
    return {"ok": True}


def allowed(path: str, method: str, token: str | None) -> bool:
    """May another computer have this?  The chase page and its scripts, the join, and -- with a joined page's
    token -- what the page reads and its own syncs; only while hosting is on."""
    if not _HOST["on"]:
        return False
    if method == "GET" and STATIC.match(path):
        return True
    if method == "POST" and path == "/api/c/join":
        return True
    if player(token) is None:
        return False
    if method == "POST":
        return path in ("/api/c/sync", "/api/c/leave", "/api/c/decal", "/api/c/chat", "/api/c/role")
    return method == "GET" and path in READ


# ---------------------------------------------------------------- the internet link
# A free Cloudflare quick tunnel (no account): https://<words>.trycloudflare.com reaches this viewer, so friends
# need only a browser.  Its requests reach the server from this PC's own address, so the server spots them
# (server._tunneled: the forwarding headers and the Host) and lets them have chase mode only, like any other
# computer.  cloudflared is found on the PATH or fetched once (GitHub, ~60 MB) into output/cache/tools.
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
CLOUDFLARED_MAC = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz"
CLOUDFLARED_SIGNED = 'anchor apple generic and certificate leaf[subject.OU] = "68WVV388M8"'      # Cloudflare Inc.'s Apple developer team
_TUN = {"proc": None, "url": "", "state": "off", "error": ""}
_TUN_LOCK = threading.Lock()
_TUN_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _mac_cloudflared() -> str:
    """The Mac program, fetched once and used only with Cloudflare's own signature on it."""
    exe = OSM_CACHE.parent / "tools" / "cloudflared"
    if not exe.is_file():
        exe.parent.mkdir(parents=True, exist_ok=True)
        part = exe.with_suffix(".part")
        try:
            with urllib.request.urlopen(CLOUDFLARED_MAC, timeout=180) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
                for m in t:
                    if m.isfile() and m.name.rsplit("/", 1)[-1] == "cloudflared":
                        with open(part, "wb") as f:
                            shutil.copyfileobj(t.extractfile(m), f)
                        break
            if not part.is_file():
                raise RuntimeError("Cloudflare's download did not have cloudflared in it")
            if subprocess.run(["/usr/bin/codesign", "--verify", "--strict", f"-R={CLOUDFLARED_SIGNED}", str(part)],
                              capture_output=True).returncode:
                raise RuntimeError("the cloudflared that was downloaded is not signed by Cloudflare, so it was not used")
            part.chmod(0o755)
            os.replace(part, exe)
        finally:
            part.unlink(missing_ok=True)
    return str(exe)


def _cloudflared() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return _mac_cloudflared()
    if os.name != "nt":                                         # (the download below is the Windows program)
        raise RuntimeError("install cloudflared first, then switch the internet link on again")
    exe = OSM_CACHE.parent / "tools" / "cloudflared.exe"
    if not exe.is_file():
        exe.parent.mkdir(parents=True, exist_ok=True)
        part = exe.with_suffix(".part")
        with urllib.request.urlopen(CLOUDFLARED_URL, timeout=180) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(part, exe)
    return str(exe)


def _tunnel_run(port: int) -> None:
    try:
        exe = _cloudflared()
        flags = 0x08000000 if os.name == "nt" else 0              # no console window
        # HTTP/2 over TCP 443: QUIC needs UDP, which some networks block
        proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
        with _TUN_LOCK:
            if _TUN["state"] != "starting":                         # switched off while it started
                proc.terminate()
                return
            _TUN["proc"] = proc
        t0 = time.time()
        for line in proc.stdout:
            m = _TUN_RE.search(line)
            if m:
                with _TUN_LOCK:
                    _TUN.update(url=m.group(0), state="on", error="")
                for _ in proc.stdout:                               # keep its output drained while it runs
                    pass
                break
            if time.time() - t0 > 90:
                raise RuntimeError("the tunnel did not start (no internet, or cloudflared was blocked)")
        with _TUN_LOCK:
            if _TUN["proc"] is proc and _TUN["state"] != "off":
                _TUN.update(state="error", error=_TUN["error"] or "the tunnel closed", url="")
    except Exception as e:
        with _TUN_LOCK:
            _TUN.update(state="error", error=str(e), url="")


def tunnel(on: bool, port: int | None = None, hosting=None) -> dict:
    """Start (needs hosting on) or stop the internet link; its state."""
    with _TUN_LOCK:
        proc = _TUN["proc"]
        if not on:
            _TUN.update(proc=None, url="", state="off", error="")
            if proc is not None and proc.poll() is None:
                proc.terminate()
            return dict(_tunnel_view())
        if _TUN["state"] in ("starting", "on") and (proc is None or proc.poll() is None):
            return dict(_tunnel_view())
        if not (_HOST["on"] if hosting is None else hosting):
            raise PermissionError("switch on Let friends join first")
        _TUN.update(proc=None, url="", state="starting", error="")
    threading.Thread(target=_tunnel_run, args=(int(port or 8830),), name="chase-tunnel", daemon=True).start()
    return tunnel_state()


def _tunnel_view() -> dict:
    return {"state": _TUN["state"], "url": _TUN["url"], "error": _TUN["error"]}


def tunnel_state() -> dict:
    with _TUN_LOCK:
        return _tunnel_view()


@atexit.register
def _tunnel_close() -> None:
    p = _TUN.get("proc")
    if p is not None and p.poll() is None:
        p.terminate()


# ---------------------------------------------------------------- chase mode's Storm data page
# The model's air over a chaser as a sounding, and what a chaser reads off one (sounding.diagnostics: CAPE and
# CIN, LCL and LFC, bulk shear, storm-relative helicity, STP and SCP, lapse rates, Bunkers' storm motions) with
# its hodograph.  The column is the storm grid nearest 1 km spacing that holds the point (the storm's own inflow,
# outflow or cold pool, as the model has them), else the run's environment sounding.
ENV_CELL = 500.0                 # m: answers shared within a cell this size ...
ENV_EVERY = 30.0                 # ... and this many model seconds
_ENV_CACHE: dict = {}
_ENV_LOCK = threading.Lock()


def _env_column(sim, x: float, y: float):
    """(Sounding, source, dx m) of the model's column at (x, y) world m, or None outside every storm grid.
    Caller holds sim.lock (the column is copied to the host and the lock is let go before any sums)."""
    import cupy as cp
    from .sounding import Sounding
    eng = sim.engine
    best = None
    for p in list(eng.patches) + list(eng.nest_patches()):
        dx = float(p.env.grid.dx)
        x0, y0 = p.world_x0(), p.world_y0()
        i, j = int((x - x0) // dx), int((y - y0) // dx)
        if 0 <= i < p.rect.nx and 0 <= j < p.rect.ny:
            score = abs(math.log(max(dx, 1.0) / 1000.0))
            if best is None or score < best[0]:
                best = (score, p, j, i, dx)
    if best is None:
        return None
    _, p, j, i, dx = best
    st, env = p.state, p.env
    mx, my = env.motion
    nz = st.p.shape[0]
    thb = getattr(st, "thb", None)
    th = st.thp[:, j, i] + (thb[:, j, i] if thb is not None and thb.ndim == 3
                            else cp.asarray(np.asarray(env.base.thb, np.float64).reshape(-1)[:nz]))
    pr = cp.asnumpy(st.p[:, j, i]).astype(np.float64)
    th = cp.asnumpy(th).astype(np.float64)
    qv = np.maximum(cp.asnumpy(st.qv[:, j, i]).astype(np.float64), 1e-7)
    u = cp.asnumpy(0.5 * (st.u[:, j, i] + st.u[:, j, i + 1])).astype(np.float64) + mx
    v = cp.asnumpy(0.5 * (st.v[:, j, i] + st.v[:, j + 1, i])).astype(np.float64) + my
    zh = np.asarray(env.z_h, np.float64).reshape(-1)[:nz]
    hg = 0.0
    if getattr(env, "terrain", None) is not None:
        try:
            hg = float(np.asarray(env.terrain.height(np.array([x]), np.array([y])), float).ravel()[0])
        except Exception:
            hg = 0.0
    zt = float(np.asarray(env.z_w, np.float64).reshape(-1)[-1])
    z = hg + zh * (1.0 - hg / zt)
    T = th * (pr / 1.0e5) ** 0.2854
    return Sounding(z, pr, T, qv, u, v, title="model column", source="model"), f"the {dx / 1000.0:g} km storm grid", dx


def env_payload(s, src: str, dx, t: float, south: bool = False) -> dict:
    """{t, source, dx, diag, hodo} of Sounding s (environment's answer)."""
    from . import sounding as snd
    try:
        d = snd.diagnostics(s, south=south)
    except Exception as e:                       # (a column the parcel sums cannot take: say so, not fail)
        return {"t": t, "source": src, "dx": dx, "err": f"no diagnostics: {e}"}
    agl = np.asarray(s.z, np.float64) - float(s.z[0])
    hz = np.arange(0.0, 10001.0, 250.0)
    hz = hz[hz <= agl[-1]]
    hodo = [[round(float(h) / 1000.0, 2), round(float(np.interp(h, agl, s.u)), 1), round(float(np.interp(h, agl, s.v)), 1)]
            for h in hz]
    return {"t": t, "source": src, "dx": dx, "diag": d, "hodo": hodo}


TEST_SOUNDING = "ARHT violent long-track tornado day"
_TEST_ENV: dict = {}


def test_environment() -> dict | None:
    """The test drive's Storm data numbers (no run loaded): the library sounding TEST_SOUNDING's, said to be so."""
    if "out" not in _TEST_ENV:
        from . import sounding as snd
        lib = Path(__file__).resolve().parents[1] / "data" / "soundings"
        f = lib / f"{TEST_SOUNDING}.txt"
        if not f.exists():
            f = next(iter(sorted(lib.glob("*.txt"))), None)
        if f is None:
            return None
        try:
            s = snd.parse_file(f)
        except Exception:
            return None
        _TEST_ENV["out"] = env_payload(s, f"test drive: the library's \"{f.stem}\" sounding (not the test storm's own air)", None, 0.0)
    return _TEST_ENV["out"]


def environment(sim, x: float, y: float) -> dict | None:
    """Chase mode's numbers for (x, y) world m: {t, source, dx, diag (sounding.diagnostics), hodo [[z km, u, v]
    m/s every 250 m to 10 km AGL], sfc}.  None when the run is busy (try again)."""
    from . import sounding as snd
    t = float(sim.engine.t)
    key = (round(x / ENV_CELL), round(y / ENV_CELL), round(t / ENV_EVERY))
    with _ENV_LOCK:
        hit = _ENV_CACHE.get(key)
    if hit is not None:
        return hit
    if not sim.lock.acquire(timeout=0.5):
        return None
    try:
        col = _env_column(sim, x, y)
        env = sim.env
        south = float(getattr(env, "cyc", 1.0)) < 0.0
    finally:
        sim.lock.release()
    if col is None:
        s = getattr(env, "sounding", None)
        if s is None:                            # (not None: that is "busy", and the page would ask forever)
            return {"t": t, "source": "no storm grid here", "dx": None, "err": "no sounding for this point"}
        src, dx = "the run's environment sounding (no storm grid here)", None
    else:
        s, src, dx = col
    out = env_payload(s, src, dx, t, south)
    with _ENV_LOCK:
        if len(_ENV_CACHE) > 256:
            _ENV_CACHE.clear()
        _ENV_CACHE[key] = out
    return out
