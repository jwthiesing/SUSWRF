"""Atmos-WRF web server: the browser UI, the run API and
GR2Analyst polling (the Iowa-State-style layout: grlevel2.cfg, <SITE>/dir.list,
<SITE>/<file>; polling.py).

    runtime\\venv\\Scripts\\python.exe -m arhtmodelviewer serve [port] [--lan]

--lan also shares the polling feed (and nothing else) with other computers.
"""
from __future__ import annotations

import email.utils
from functools import lru_cache
import gzip
import ipaddress
import json
import logging
import math
import mimetypes
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import struct
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import (PROJECT, boundaries, geo, palettes, placefile, polling, products, radar as rd, setups,
               sounding as snd, synoptic)
from .environment import GRID_PRESETS, microphysics_menu, physics_suites
from .library import LIBRARY, pick_folder

log = logging.getLogger(__name__)

WEB = PROJECT / "web"
_STARTED = time.time()          # Last-Modified of grlevel2.cfg and of a radar's empty dir.list
_POLLERS: set = set()           # (client, site) pairs already logged
_HEARD: dict = {}               # (client, request line + status) -> when last logged
_SWATHS: dict = {}              # (run, swath, version) -> (PNG, box) of the placefiles' images, the newest few
_SWATHS_LOCK = threading.Lock()
_NET = {"port": 8830, "lan": []}   # this server's port and, with --lan, its addresses on the network
# small answers polled every second or so (the tornadoes' places, chase mode's lightning): the newest made, by key
# (and the run's id), handed out while the model holds its lock for a step (seconds with a tornado zoom's nests)
# instead of waiting the step out -- chase mode's pages each had several such requests waiting behind every step,
# and its start waited them out one after another
_QUICK: dict = {}
_QUICK_LOCK = threading.Lock()
QUICK_WAIT, QUICK_AGE = 0.25, 30.0      # s: how long to wait for the lock before the cached answer; its oldest


def _shown_frames(sim) -> list:
    """The run's map frames up to the display clock (the run-ahead buffer: runahead.py), else all of them -- so the
    map's Live and chase mode's minimap never show a frame from ahead of what the game shows."""
    fr = sim.frames
    if not fr or not sim.ra_on():
        return fr
    d = sim.display_t()
    n = len(fr)
    while n > 1 and fr[n - 1].t > d + 1e-6:
        n -= 1
    return fr[:n]


def _quick(sim, key, make):
    """make() under the run's lock if it is free within QUICK_WAIT s (and cached), else the cached answer for key
    (QUICK_AGE s old at most), else make() once the lock is free."""
    k = (sim.run_id, key)
    if sim.lock.acquire(timeout=QUICK_WAIT):
        try:
            d = make()
        finally:
            sim.lock.release()
        with _QUICK_LOCK:
            if len(_QUICK) > 64:
                _QUICK.clear()
            _QUICK[k] = (time.monotonic(), d)
        return d
    with _QUICK_LOCK:
        c = _QUICK.get(k)
    if c is not None and time.monotonic() - c[0] < QUICK_AGE:
        return c[1]
    # nothing cached (a page just opened, a new run): read without the lock, as /api/state does, rather than wait out
    # a whole model step (minutes in a new run's first steps or with a tornado zoom: chase mode's start waited on it)
    try:
        d = make()
    except Exception:                          # changed while read: wait for the lock after all
        with sim.lock:
            d = make()
    with _QUICK_LOCK:
        _QUICK[k] = (time.monotonic(), d)
    return d


def _lan_addresses() -> list[str]:
    """This PC's IPv4 addresses that other computers can reach (LAN, VPN), the default route's first."""
    out = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))           # picks the outgoing interface; sends nothing
            out.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        out += [i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    if sys.platform == "darwin":                  # (a Mac's name leads to only some of them: not to the one Parallels' machines see)
        import subprocess
        try:
            out += re.findall(r"^\s+inet (\d+\.\d+\.\d+\.\d+)", subprocess.run(["/sbin/ifconfig", "-u"], capture_output=True, text=True, timeout=5).stdout, re.M)
        except (OSError, subprocess.TimeoutExpired):
            pass
    keep = []
    for a in out:
        ip = ipaddress.ip_address(a)
        if not (ip.is_loopback or ip.is_link_local or ip.is_unspecified) and a not in keep:
            keep.append(a)
    return keep


def _poll_links() -> dict:
    """The polling URLs to give GR2Analyst: on this PC, and from other computers (--lan)."""
    port = _NET["port"]
    return {"local": f"http://127.0.0.1:{port}/poll/",
            "lan": [f"http://{a}:{port}/poll/" for a in _NET["lan"]], "share": SHARING.state()}


def _poll_frames(sim, lat, lon) -> list:
    """[(the time a listed volume has in GR2Analyst, the model time it ends at)] of the run's radar nearest to a point (metars' placefile)."""
    from . import polling
    radars = [r for r in list(getattr(sim, "radars", ())) if r.export]
    if not radars or getattr(sim, "run_dir", None) is None:
        return []
    r = radars[0]
    if lat is not None and lon is not None:
        r = min(radars, key=lambda q: (q.lat - lat) ** 2 + (q.lon - lon) ** 2)
    out, now, last = [], time.time(), 0
    vols = polling.volumes(sim.run_dir, r.icao, sim.dow_since.get(r.icao, 0.0))
    for k, (p, t) in enumerate(vols):
        m = polling._ARCHIVE.match(p.name)
        if t <= now:
            begin = _dt_utc(m[2] + m[3]).timestamp() - sim.start_ms / 1000.0
            out.append((polling.begins(vols, k, r.volume_seconds), begin + r.volume_seconds))
            last = t
    # and the next volume, which GR2Analyst may get before it reads the plots again: the newest until then
    return out[-polling.LISTED:] + ([(last + 1.0, math.inf)] if out else [])


def _dt_utc(s: str):
    import datetime as _dt
    return _dt.datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=_dt.timezone.utc)



# Chase mode's test drive (3.3.2-test): with no run loaded, the chase page drives under its own made-up storm
# (web/js/chase/testdrive.js) and the map handlers above (roads, buildings, fuel, the ground's picture) answer for a
# map centred on central Oklahoma's open country between El Reno and Moore, instead of "no run"
_TEST_DRIVE = None


def _test_drive():
    global _TEST_DRIVE
    if _TEST_DRIVE is None:
        from types import SimpleNamespace
        from . import geo
        _TEST_DRIVE = SimpleNamespace(proj=geo.Lambert(35.33, -97.62))
    return _TEST_DRIVE

_NOT_REPLAY = object()          # (server._replay_get: a request the replay does not answer)


def _run_active() -> bool:
    """A run is loaded and still going (building, running, paused, waiting): no replay while it is."""
    sim = APP.sim
    return sim is not None and not sim.stopping and sim.status not in ("stopped", "error", "done", "none", "ready", None)


class App:
    """Holds the current Simulation (one at a time)."""

    def __init__(self):
        self.sim = None
        self.replay = None              # a chase replay loaded (chaserec.Replay): chase mode drives it, no model runs
        self.changed = time.time()      # when the run changed (a polling viewer must list it again)
        self.lock = threading.RLock()
        self._sites = None

    def sites(self):
        if self._sites is None:
            self._sites = geo.radar_sites()
        return self._sites

    def new_run(self, settings: dict):
        from .sim import Simulation, free_gpu
        with self.lock:
            # read the settings (sounding) first: settings that fail leave the current run going
            new = Simulation(settings)
            old = self.sim
            if old is not None:
                old.stop()
                if old.stopping:
                    raise RuntimeError("The previous run is still stopping. Wait for cleanup before launching.")
            self.sim = new
            self.replay = None                  # (a new run: the chase replay is put away)
            self.changed = time.time()
            # the new run sizes its memory budget from the free GPU memory when it builds:
            # give the old run's arrays back first, or a run started right after a big one
            # gets a fraction of the card
            if old is not None and old.release_gpu():
                del old
                free_gpu()
            return self.sim


APP = App()

# the synoptic preview: the simulated weather of the page's setup, before a run (one at a time)
_SYN = {"key": None, "world": None, "progress": None, "lock": threading.Lock()}


def _synoptic_world(body: dict):
    """(world, model time, extra payload) for a synoptic request: the running run's weather at its current
    time when ``run`` is set and the run is in synoptic mode, else the preview of ``settings`` at ``hour``
    (built the first time: the weather bank takes ~3 min once, a new day ~20 s)."""
    import datetime as _dt
    import random
    sim = APP.sim
    if body.get("run") and sim is not None and getattr(sim, "synoptic", None) is not None and sim.engine is not None:
        return sim.synoptic, float(sim.engine.t), {"source": "run", "seed": sim.synoptic.seed}
    s = body.get("settings") or {}
    m = s.get("map") or {}
    proj = geo.Lambert(float(m.get("lat0", 35.2)), float(m.get("lon0", -97.6)))
    start = _dt.datetime.fromisoformat(str(s.get("start_time") or "2024-05-06T15:00:00Z").replace("Z", "+00:00"))
    if start.tzinfo is None:
        start = start.replace(tzinfo=_dt.timezone.utc)
    cfg = {**synoptic.DEFAULTS, **(s.get("synoptic") or {})}
    seed = int(cfg.get("seed") or random.SystemRandom().randrange(1, 2 ** 31))
    cfg["seed"] = seed
    key = synoptic.world_key(proj, start, cfg, seed)
    with _SYN["lock"]:
        if _SYN["key"] != key:
            _SYN["world"] = None
            _SYN["progress"] = (0.0, "starting")

            def progress(f, msg):
                _SYN["progress"] = (float(f), msg)

            try:
                w = synoptic.world_for(proj, start, cfg, seed, progress=progress)
            finally:
                _SYN["progress"] = None
            w.keep_hourly = True
            _SYN.update(key=key, world=w, ready=set())
            threading.Thread(target=_synoptic_prefetch, args=(key, w), name="synoptic-prefetch", daemon=True).start()
        w = _SYN["world"]
    hour = min(max(round(float(body.get("hour", 0.0)) * 4.0) / 4.0, 0.0), float(getattr(w, "max_hour", 24)))
    return w, hour * 3600.0, {"source": "preview", "seed": seed, "hour": hour, "ready": sorted(_SYN.get("ready", ()))}


def _synoptic_prefetch(key, w) -> None:
    """Work out every forecast hour of a new preview in the background, in order, so the hour slider and the
    loop show them at once; stops when another preview takes over."""
    for h in range(0, int(getattr(w, "max_hour", 24)) + 1):
        if _SYN["key"] != key:
            return
        try:
            w.payload(h * 3600.0)
        except Exception:
            log.exception("synoptic prefetch")
            return
        if _SYN["key"] == key:
            _SYN["ready"].add(h)


def _synoptic_bank_warmup() -> None:
    """The weather bank (the QG model's climate, ~2.5 min once per PC) built while the viewer starts, not when the
    first preview asks for it."""
    try:
        synoptic.bank(lambda f, msg: _SYN.__setitem__("bank", (float(f), msg)))
    except Exception:
        log.exception("synoptic bank")
    _SYN["bank"] = None


def _sounding_ground(request):
    from . import terrain
    centre = request.get("map") or (request.get("settings") or {}).get("map") or request
    sim = APP.sim
    if "lat0" not in centre or "lon0" not in centre:
        centre = (sim.settings.get("map") or {}) if sim is not None else {}
    if "lat0" not in centre or "lon0" not in centre:
        return None
    try:
        return float(terrain.dem_height(float(centre["lat0"]), float(centre["lon0"]))) or None
    except (OSError, TypeError, ValueError, IndexError):
        return None


def _sounding_payload(s: snd.Sounding, south: bool = False, centre: dict | None = None, made: bool = False) -> dict:
    """``south``: for a map centre in the southern hemisphere, as the run reads it (sounding.diagnostics).
    ``made``: a made-up or simulated sounding, whose ground is 0 m on purpose: no word about it."""
    out = {"warnings": [] if made else s.surface_warnings(_sounding_ground(centre or {})), "sounding": s.to_json(),
            "diag": snd.diagnostics(s, south=south), "sharppy": s.to_sharppy(), "south": south}
    try:
        out["parcel"] = snd.parcel_trace(s)          # the sounding editor's skew-T draws it
    except Exception:                                # a sounding too short to lift a parcel through
        log.debug("no parcel trace", exc_info=True)
    return out


from .chaseperf import players as _players, weather as _weather, quality as _quality, stats as _stats
from .perfrec import Recorder as _PerfRecorder

_perf = _PerfRecorder(sim=lambda: APP.sim)      # chase mode's performance recorder (perfrec.py): off until asked for

_air_guard = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            self.close_connection = True

    server_version = "Atmos-WRF/2.2"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        """The browser UI's own requests stay quiet; anything else (a radar viewer polling, a wrong
        address) is logged, each distinct request at most every 10 minutes."""
        path = urllib.parse.urlparse(getattr(self, "path", "") or "").path
        line = fmt % args
        if path.startswith(("/api/", "/static/")) or path in ("/", "/index.html", "/favicon.ico"):
            log.debug("%s - %s", self.address_string(), line)
            return
        key, now = (self.client_address[0], line), time.time()
        if now - _HEARD.get(key, 0.0) > 600.0:
            _HEARD[key] = now
            headers = getattr(self, "headers", None)
            log.info("request from %s: %s  (%s)", self.client_address[0], line,
                     headers.get("User-Agent", "no user agent") if headers else "no headers")

    # ------------------------------------------------------------ helpers
    def _send(self, code, body: bytes, ctype="application/json", encoding=None, cache=False, modified=None,
              headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if encoding:
            self.send_header("Content-Encoding", encoding)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if modified is not None:
            self.send_header("Last-Modified", email.utils.formatdate(modified, usegmt=True))
        self.send_header("Cache-Control", cache if isinstance(cache, str) else "max-age=3600" if cache else "no-store")
        self.end_headers()
        if self.command != "HEAD":
            if headers and "X-Chase-Quality" in headers and body and not self._is_local():
                _weather.write(self.wfile, body, int(headers["X-Chase-Quality"]), self.headers.get("X-Chase-Token"))
            else:
                self.wfile.write(body)

    def _not_modified(self, modified: float) -> bool:
        """A conditional GET/HEAD (If-Modified-Since) for something unchanged since: answer 304."""
        since = self.headers.get("If-Modified-Since")
        try:
            if since and int(modified) <= email.utils.parsedate_to_datetime(since).timestamp():
                self.send_response(304)
                self.send_header("Last-Modified", email.utils.formatdate(modified, usegmt=True))
                self.end_headers()
                return True
        except (TypeError, ValueError):
            pass
        return False

    def _json(self, obj, code=200):
        try:
            body = json.dumps(obj, default=_jsonable, allow_nan=False).encode()
        except ValueError:                       # (a page cannot parse NaN: one bad number would hide the rest)
            body = json.dumps(_finite(json.loads(json.dumps(obj, default=_jsonable)))).encode()
        if len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            self._send(code, gzip.compress(body, 5), encoding="gzip")
        else:
            self._send(code, body)

    def _error(self, code, msg):
        self._json({"error": msg}, code)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode() or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    _FORWARDED = ("CF-Connecting-IP", "X-Forwarded-For", "Forwarded", "X-Real-IP")
    _LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")

    def _tunneled(self) -> bool:
        """A request that came in through a tunnel or proxy on this PC (chase mode's internet link, or anything
        else forwarding to us): from this PC's own address, but someone else's request -- it carries a forwarding
        header, or a Host that is not this PC's own name."""
        if any(self.headers.get(h) for h in self._FORWARDED):
            return True
        host = (self.headers.get("Host") or "127.0.0.1").rsplit(":", 1)[0].lower()
        if host.startswith("[") and "]" in (self.headers.get("Host") or ""):
            host = (self.headers.get("Host") or "").split("]")[0].lower() + "]"
        if host in self._LOCAL_HOSTS or host.endswith(".localhost"):
            return False
        # another computer on the network (--lan) that asked for the very address it reached: no tunnel.  One forwards from this PC itself,
        # and a website's name that points here is not an address
        try:
            return ipaddress.ip_address(self.client_address[0]).is_loopback or host != self.connection.getsockname()[0]
        except (OSError, ValueError):
            return True

    def _is_local(self) -> bool:
        """This PC's own browser (or program): may use everything."""
        try:
            loop = ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            loop = False
        return loop and not self._tunneled()

    def _foreign_page(self) -> bool:
        """A request sent by some other website's page (any site open in this PC's browser can post to 127.0.0.1): a
        browser names the sending page's own address in Origin with every POST.  A program sends none."""
        origin = self.headers.get("Origin")
        if origin is None:
            return False
        o = urllib.parse.urlsplit(origin)
        return o.scheme not in ("http", "https") or o.netloc.lower() != (self.headers.get("Host") or "").lower()

    def _client_ip(self) -> str:
        """Who is asking: through a tunnel, the address it forwards for (for the join code's slow-down)."""
        for h in ("CF-Connecting-IP", "X-Real-IP"):
            if self.headers.get(h):
                return self.headers[h].strip()[:64]
        xf = self.headers.get("X-Forwarded-For")
        return xf.split(",")[0].strip()[:64] if xf else self.client_address[0]

    def _remote_refused(self, path: str) -> bool:
        """With --lan other computers get the polling feed only: the page and its API can change
        runs and files on this PC.  Through a tunnel (chase mode's internet link) only chase mode."""
        if self._is_local():
            return False
        from . import chase
        tunneled = self._tunneled()
        if not tunneled and path.startswith("/poll"):
            return False
        if not tunneled and (path == "/remote" or path.startswith("/api/r/")):
            return False                          # the phone remote: its API checks its own PIN tokens (remote.py)
        if _players.call("allowed", path, self.command, self.headers.get("X-Chase-Token")):
            return False                          # chase mode's friends, while hosting is on (chase.py)
        if self.command in ("GET", "HEAD") and path in ("/", "/index.html") and _players.call("enabled"):
            # a friend given the bare link (the tunnel's or this PC's address): on to chase mode, with any ?code=
            q = urllib.parse.urlparse(self.path).query
            self.send_response(302)
            self.send_header("Location", "/chase" + (f"?{q}" if q else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        self._send(403, b"Only the GR2Analyst polling feed (/poll/) is shared with other computers.\n",
                   "text/plain")
        return True

    # ------------------------------------------------------------ GET
    def do_GET(self):
        return _perf.timed(self.path, self._get) if _perf.on else self._get()

    def _get(self):
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        path = url.path
        if path == "/api/c/socket" and self.command == "GET":
            from . import chasews
            return chasews.serve(self)
        if self._remote_refused(path):
            return None
        try:
            if path in ("/", "/index.html"):
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path.startswith("/poll"):
                # "/poll/KTLX/dir.list", or "/pollKTLX/dir.list" from a URL entered without its "/"
                return self._poll(path[len("/poll"):])
            if path in ("/api/replays", "/api/replay"):
                return self._replay_info(path, q)
            if APP.replay is not None:
                got = self._replay_get(path, q)
                if got is not _NOT_REPLAY:
                    return got
            if path == "/api/c/testdrive":
                # chase mode's test drive (web/js/chase/testdrive.js): its map, used while no run is loaded
                d = _test_drive()
                return self._json({"proj": d.proj.to_json(), "lat0": d.proj.lat0, "lon0": d.proj.lon0,
                                   "run": APP.sim is not None})
            if path == "/api/state":
                # this PC's own chase page, driving and visible, says so on its poll: the speed target leaves room on
                # the card for its WebGL (sim.Simulation.host_page_on, speedgov.HOST_PAGE_SHARE).  Only from this PC:
                # a friend's page runs on its own GPU
                if self._is_local() and self.headers.get("X-Chase-Host-Page") == "1" and APP.sim is not None:
                    APP.sim.note_host_page()
                # open at all (visible): the run's GPU usage drops from maximum to balanced (sim.Simulation._gpu_mode)
                if self._is_local() and self.headers.get("X-Chase-Open") == "1" and APP.sim is not None:
                    APP.sim.note_chase_page()
                return self._state()
            if path == "/api/update":
                return self._json(_update_state())
            if path == "/api/c/wild":
                return self._wild(q)
            if path == "/api/c/smoke":
                return self._smoke(q)
            if path == "/api/c/air":
                return self._chase_air(q)
            if path == "/api/c/env":
                return self._chase_env(q)
            if path == "/api/run/tornado/aim":
                # where a tornado zoom clicked at (x, y) km would go (engine.tornado_aim): the page's preview under
                # the cursor, so the box lands where it is shown
                sim = APP.sim
                if sim is None or sim.engine is None:
                    return self._error(404, "no run")
                try:
                    x, y = float(q["x"]), float(q["y"])
                    snap = float(q.get("snap", 12))
                except (KeyError, ValueError):
                    return self._error(400, "x, y (world km)")
                key = ("tz_aim", round(x * 4) / 4, round(y * 4) / 4, snap, round(sim.engine.t / 6))
                got = _quick(sim, key, lambda: sim.engine.tornado_aim(1000.0 * x, 1000.0 * y, snap))
                return self._json({**got, "x": got["x"] / 1000.0, "y": got["y"] / 1000.0, "t": sim.engine.t})
            if path == "/api/c/damage":
                # chase mode's damage: the run's peak gusts where they could do damage (chase.py)
                from . import chase
                sim = APP.sim
                if sim is None or sim.engine is None:
                    return self._error(404, "no run")
                try:
                    box = [float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                    since = int(q.get("since", -1))
                except (KeyError, ValueError):
                    return self._error(400, "x0, y0, x1, y1 (world km)")
                return self._json(chase.damage(sim, box, since))
            if path == "/api/c/lightning":
                # chase mode's lightning: McCaul et al. (2009) flash rates from the model's columns (chase.py)
                from . import chase
                sim = APP.sim
                if sim is None or sim.engine is None:
                    return self._error(404, "no run")
                try:
                    box = [float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                except (KeyError, ValueError):
                    return self._error(400, "x0, y0, x1, y1 (world km)")
                if q.get("feed") == "1":          # (the same flashes for every page: flashes.py)
                    from . import flashes

                    def source():
                        if sim.ra_on():
                            sim.tape.ask(("flash",), "flash", {})
                            got = sim.tape.at(("flash",), sim.display_t())
                            if got is not None:
                                return got[1]
                        return _quick(sim, ("flash",), lambda: chase.flash_source(sim))
                    return self._json(flashes.FEED.poll((sim.run_id,), time.monotonic(), source, box))
                if sim.ra_on():                   # (the run-ahead buffer: at the display clock, runahead.py)
                    key = ("ltg", tuple(round(v, 1) for v in box))
                    sim.tape.ask(key, "ltg", {"box": tuple(round(v, 1) for v in box)})
                    got = sim.tape.at(key, sim.display_t())
                    if got is not None:
                        return self._json(got[1])
                return self._json(_quick(sim, ("lightning", tuple(round(v, 1) for v in box)),
                                         lambda: chase.lightning(sim, box)))
            if path == "/api/defaults":
                from . import backend
                from .engine import CELL_BYTES
                from .sim import DEFAULT_SETTINGS
                defaults = DEFAULT_SETTINGS
                if backend.is_cpu():                # 15-40x slower than an NVIDIA card: start at 3 km, and on the
                    defaults = {**DEFAULT_SETTINGS, "grid": "3km",          # built-in core (on Windows and Linux suites are untested there)
                                "physics": {**DEFAULT_SETTINGS["physics"], "suite": ""}}
                elif backend.on_metal():            # (a suite costs speed: it is the player's choice)
                    defaults = {**DEFAULT_SETTINGS, "physics": {**DEFAULT_SETTINGS["physics"], "suite": ""}}
                mp_menu, mp_old = microphysics_menu(sys.platform == "darwin")
                return self._json({"settings": defaults, "cell_bytes": CELL_BYTES,
                                   "backend": backend.describe(), "cpu": backend.is_cpu(),
                                   "grids": {k: {"label": g.label, "dx": g.dx, "nz": g.nz, "dt": g.dt}
                                             for k, g in GRID_PRESETS.items()},
                                   "vcps": rd.VCP_INFO, "products": {k: v[3] for k, v in products.CODECS.items()},
                                   "boundary_kinds": boundaries.KINDS,
                                   "microphysics": mp_menu, "microphysics_old": mp_old,
                                   "suites": _suites(), "speeds": _speeds(), "poll": _poll_links()})
            if path.startswith("/tiles/"):
                # a map tile (tiles.py): fetched from its provider once, then from the cache
                from . import tiles
                parts = path.split("/")
                try:
                    src, z, x, y = parts[2], int(parts[3]), int(parts[4]), int(parts[5].split(".")[0])
                    data = tiles.tile(src, z, x, y)
                except (IndexError, ValueError) as e:
                    return self._error(404, str(e))
                except Exception as e:
                    return self._error(502, f"map tile unavailable: {e}")
                ctype = "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/png"
                return self._send(200, data, ctype, cache=True)
            if path == "/api/tiles":
                from . import tiles
                return self._json(tiles.info())
            if path == "/api/volume/ground":
                # the 3-D view's ground: the map tiles of its box, on the model's plane (tiles.ground)
                from . import tiles
                sim = APP.sim or APP.replay or _test_drive()
                srcs = [s for s in [q.get("src", "sat")] + (["roads", "places"] if q.get("labels") == "1" else []) if s in tiles.SOURCES]
                try:
                    png = tiles.ground(sim.proj, [float(q[k]) for k in ("x0", "y0", "x1", "y1")], srcs,
                                       max(256, min(int(q.get("px", 1024)), 2048)))
                except Exception as e:
                    return self._error(404, str(e))
                return self._send(200, png, "image/jpeg" if png[:3] == b"\xff\xd8\xff" else "image/png")
            if path in ("/api/volume/landcover", "/api/volume/roads"):
                # the 3-D view's landscape from real data (landscape.py): WorldCover's land cover of a box, one
                # byte a pixel (row 0 north), or OpenStreetMap's roads in it (fetched in the background)
                from . import landscape
                sim = APP.sim or APP.replay or _test_drive()
                try:
                    box = [float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                    if path.endswith("roads"):
                        return self._json(landscape.roads(sim.proj, box, q.get("major") == "1"))
                    W, H, a = landscape.landcover(sim.proj, box, max(64, min(int(q.get("px", 1024)), 2048)))
                except Exception as e:
                    return self._error(404, str(e))
                head = json.dumps({"W": W, "H": H, "classes": landscape.CLASSES}).encode()
                return self._send(200, zlib.compress(struct.pack("<I", len(head)) + head + a.tobytes(), 1),
                                  "application/octet-stream", encoding="deflate")
            if path == "/remote":
                return self._send(200, (WEB / "remote.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/chase":
                return self._send(200, (WEB / "chase.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/volume/buildings":
                # chase mode's buildings (chase.py): OpenStreetMap's footprints in the box, fetched in the background
                from . import chase
                sim = APP.sim or APP.replay or _test_drive()
                try:
                    return self._json(chase.buildings(sim.proj, [float(q[k]) for k in ("x0", "y0", "x1", "y1")]))
                except (KeyError, ValueError) as e:
                    return self._error(400, str(e))
            if path == "/api/volume/fuel":
                # chase mode's gas stations (chase.py): OpenStreetMap's in the box, fetched in the background
                from . import chase
                sim = APP.sim or APP.replay or _test_drive()
                try:
                    return self._json(chase.fuel(sim.proj, [float(q[k]) for k in ("x0", "y0", "x1", "y1")]))
                except (KeyError, ValueError) as e:
                    return self._error(400, str(e))
            if path == "/api/c/decal":
                from . import chase
                try:
                    pid = int(q.get("id", 0) or 0)
                except ValueError:
                    pid = 0
                return self._json(_players.call("get_decal", pid))
            if path == "/api/c/players":
                # the chasers' cars on the host's own map (the main page): this PC only
                from . import chase
                if not self._is_local():
                    return self._error(403, "only the host's own PC")
                return self._json({"players": chase.with_probes(_players.call("positions"), APP.sim)})
            if path == "/api/c/host":
                from . import chase
                if not self._is_local():
                    return self._error(403, "only the host's own PC")
                return self._json(dict(_players.call("host"), urls=self._chase_urls(), tunnel=chase.tunnel_state(), stats=_stats.read()))
            if path.startswith("/api/r/"):
                return self._remote_get(path[len("/api/r/"):], q)
            if path == "/api/remote/config":
                from . import remote
                return self._json(dict(remote.config(), urls=self._remote_urls()))
            if path == "/api/loop/sources":
                from . import loops
                d = self._run_dir(q.get("run"))
                return self._json({"run": d.name, "sources": loops.sources(d)})
            if path == "/api/loop/status":
                from .loops import LOOPS
                return self._json(LOOPS.status(q.get("job", "")))
            if path == "/api/loop/file":
                from .loops import OUT
                f = OUT / Path(q.get("name", "")).name
                if f.suffix.lower() != ".gif" or not f.is_file():
                    return self._error(404, "no such loop")
                data = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/gif")
                self.send_header("Content-Length", str(len(data)))
                if q.get("download"):
                    self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                return None
            if path == "/api/survey":
                return self._survey_json(q.get("run"))
            if path == "/api/survey/download":
                return self._survey_download(q.get("run"), q.get("kind", "kml"))
            if path == "/api/soundings":
                return self._json(LIBRARY.soundings())
            if path == "/api/library":
                return self._json(LIBRARY.summary())
            if path == "/api/sounding/stations":
                from . import soundfetch
                return self._json(soundfetch.stations(q.get("source", "raob"), float(q.get("lat", 35.0)), float(q.get("lon", -97.0))))
            if path == "/api/sounding":
                p = Path(q.get("path", ""))
                if not LIBRARY.allowed(p) or not p.is_file():
                    return self._error(404, "sounding not found")
                return self._json(_sounding_payload(snd.parse_file(p), centre=q))
            if path == "/api/map":
                proj = geo.Lambert(float(q.get("lat0", 35.0)), float(q.get("lon0", -97.0)))
                stamp = geo.BASEMAP.stat().st_mtime_ns if geo.BASEMAP.is_file() else 0
                return self._send(200, _map_gzip(proj.lat0, proj.lon0, stamp), encoding="gzip", cache=True)
            if path == "/api/sites":
                proj = geo.Lambert(float(q.get("lat0", 35.0)), float(q.get("lon0", -97.0)))
                out = []
                for s in APP.sites():
                    x, y = proj.fwd(s["lat"], s["lon"])
                    out.append(dict(s, x=float(x) / 1000.0, y=float(y) / 1000.0))
                return self._json(out)
            if path == "/api/cities":
                proj = geo.Lambert(float(q.get("lat0", 35.0)), float(q.get("lon0", -97.0)))
                minpop = float(q.get("minpop", 2500))
                cs = [c for c in geo.cities() if c["pop"] >= minpop]
                if cs:
                    x, y = proj.fwd(np.array([c["lat"] for c in cs]), np.array([c["lon"] for c in cs]))
                    keep = (np.abs(x) < 2.6e6) & (np.abs(y) < 2.6e6)
                    cs = [dict(name=c["name"], pop=c["pop"], x=round(float(xx) / 1000, 2), y=round(float(yy) / 1000, 2))
                          for c, xx, yy, k in zip(cs, x, y, keep) if k]
                return self._json(cs)
            if path == "/api/palettes":
                return self._json(LIBRARY.palettes())
            if path == "/api/palette":
                p = Path(q.get("path", ""))
                if p.suffix.lower() != ".pal" or not LIBRARY.allowed(p) or not p.is_file():
                    return self._error(404, "palette not found")
                return self._json(palettes.parse_pal(p.read_text(errors="replace")))
            if path == "/api/frames":
                sim = APP.sim
                if sim is None:
                    return self._json([])
                fr = _shown_frames(sim)
                return self._json([{"i": i, "t": f.t, "ms": f.epoch_ms, "patches": f.patches, "nests": f.nests,
                                    "radars": list(f.radars)} for i, f in enumerate(fr)])
            if path == "/api/frame":
                return self._frame(q)
            if path in ("/api/metars", "/api/metar"):
                # the simulated METARs (metars.py): the map's station plots at a model time, or one station's
                sim = APP.sim
                net = getattr(sim, "metars", None)
                t = float(q["t"]) if q.get("t") not in (None, "") else None
                if path == "/api/metars":          # finished observations only: no need to wait for the run's lock
                    return self._json(net.to_json(t) if net else {"t": None, "stations": []})
                d = net.detail(q.get("icao", "").upper(), t) if net else None
                return self._json(d) if d else self._error(404, "no observations from that station")
            if path == "/api/ppi":
                return self._ppi(q)
            if path == "/api/volume":
                return self._volume(q)
            if path in ("/api/pmw/frame", "/api/pmw/targets"):
                return self._pmw(path, q)
            if path == "/api/volume/times":
                # the 3-D replay's snapshots (volume.snapshot): model times (s), and the radar frames' clock
                from . import volume
                sim = APP.sim
                times = volume.history_times(sim.run_dir / "vol3d") if sim is not None else []
                t0 = sim.frames[0].epoch_ms - 1000.0 * sim.frames[0].t if sim is not None and sim.frames else None
                return self._json({"times": times, "ms0": t0, "every": volume.HISTORY_EVERY})
            if path == "/api/tornado/paths":
                return self._tornado_paths(q)
            if path == "/api/runs":
                runs = sorted((PROJECT / "output" / "runs").glob("*"), reverse=True)[:50]
                return self._json([{"id": r.name, "radars": sorted(d.name for d in r.iterdir() if d.is_dir())}
                                   for r in runs if r.is_dir()])
            if path == "/api/synoptic/status":
                sim = APP.sim
                run = getattr(sim, "syn_progress", None) if sim is not None else None
                return self._json({"preview": _SYN["progress"] or _SYN.get("bank"), "run": run,
                                   "ready": sorted(_SYN.get("ready", ())),
                                   "scenarios": {k: v["label"] for k, v in synoptic.SCENARIOS.items()}})
            if path == "/api/hrrr/latest":
                from . import hrrr
                c = hrrr.latest_cycle()
                return self._json({"cycle": c.strftime("%Y-%m-%dT%H:00:00Z"), "max_fh": hrrr.max_hours(c)})
            if path == "/api/hrrr/for":
                # the run for a valid time (past, now or up to ~2 days ahead)
                import datetime as _dt
                from . import hrrr
                v = _dt.datetime.fromisoformat(q.get("valid", "").replace("Z", "+00:00"))
                v = v if v.tzinfo else v.replace(tzinfo=_dt.timezone.utc)
                try:
                    c, fh = hrrr.cycle_for(v)
                except LookupError as exc:
                    return self._json({"error": str(exc)})
                return self._json({"cycle": c.strftime("%Y-%m-%dT%H:00:00Z"), "start_fh": fh, "max_fh": hrrr.max_hours(c)})
            if path == "/api/hrrr/check":
                # is this cycle in NOAA's archive, and how long is its forecast
                import datetime as _dt
                from . import hrrr
                c = _dt.datetime.fromisoformat(q.get("cycle", "").replace("Z", "+00:00"))
                c = (c if c.tzinfo else c.replace(tzinfo=_dt.timezone.utc)).replace(minute=0, second=0)
                try:
                    import eccodes  # noqa: F401
                    decoder = True
                except Exception:
                    decoder = False
                return self._json({"cycle": c.strftime("%Y-%m-%dT%H:00:00Z"), "available": hrrr.available(c, 0),
                                   "max_fh": hrrr.max_hours(c), "decoder": decoder})
            if path == "/api/setups":
                return self._json(setups.entries())
            if path == "/api/setups/get":
                return self._json(setups.load(q.get("name", "")))
            if path == "/api/setups/file":
                return self._setup_file(q.get("name", ""))
            return self._error(404, "not found")
        except LookupError:
            return self._error(404, "no such setup")
        except Exception as exc:
            log.exception("GET %s", self.path)
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def _static(self, rel):
        p = Path(os.path.abspath(WEB / rel))     # (not resolve(): that asks the disk, or another PC, before the check)
        if WEB not in p.parents or not p.is_file():
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if p.suffix == ".js":
            ctype = "text/javascript"
        # (3.4.4) kept by the browser but asked about each time ("no-cache" + an ETag of the file's size and time):
        # the page's code is still never stale after an update, but a reload, or a friend joining over the tunnel,
        # gets "not modified" for the ~1 MB of scripts, the 3 MB of landmarks and the car models instead of all of it
        stt = p.stat()
        tag = f'"{stt.st_size:x}-{stt.st_mtime_ns:x}"'
        if tag in (self.headers.get("If-None-Match") or ""):
            self.send_response(304)
            self.send_header("ETag", tag)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        hdr = {"ETag": tag}
        text = ctype.startswith("text/") or p.suffix in (".json", ".svg")
        if text and stt.st_size > 4096 and "gzip" in self.headers.get("Accept-Encoding", ""):
            hdr["Vary"] = "Accept-Encoding"
            return self._send(200, _static_gz(p, tag), ctype, encoding="gzip", cache="no-cache", headers=hdr)
        self._send(200, p.read_bytes(), ctype, cache="no-cache", headers=hdr)

    def _update_restart(self, body):
        """The page found the code changed (_update_state): this server process exits with UPDATE_CODE and the
        supervisor starts it again on the new code.  This PC's page only; a run going on needs ``force``."""
        if not self._is_local():
            return self._error(403, "only this PC's page can restart SUS-WRF")
        u = _update_state()
        if not u["supervised"]:
            return self._error(409, "SUS-WRF was not started from its launcher: close it and start it again")
        if u["busy"] and not body.get("force"):
            return self._error(409, "a run is going: restarting ends it")
        from .sim import UPDATE_CODE
        log.info("restarting on the updated code (asked by the page)")
        threading.Timer(0.4, os._exit, args=(UPDATE_CODE,)).start()
        return self._json({"ok": True})

    def _perf_post(self, what: str, body):
        """Chase mode's performance recorder (perfrec.py), for this PC's own page only: it writes files here."""
        from . import perfrec
        if not self._is_local():
            return self._error(403, "only this PC's page records")
        if not isinstance(body, dict) or int(self.headers.get("Content-Length") or 0) > perfrec.BATCH_MAX:
            return self._error(400, "too much at once")
        if what == "start":
            return self._json(_perf.start())
        if what == "add":
            return self._json(_perf.add(body))
        if what == "stop":
            return self._json(_perf.stop() if body.get("id") == _perf.id else _perf.state())
        return self._error(404, "unknown recorder call")

    def _state(self):
        sim = APP.sim
        if sim is None:
            return self._json(dict({"status": "none"}, **_gpu_notice()))
        # Fast non-blocking state read: if the GPU holds the lock mid-step, return cached info or read without waiting 2 s
        cached = getattr(sim, "_cached_info", None)
        if sim.stopping and cached:
            return self._json(dict(cached, status="stopping", speed=0))
        asked = time.perf_counter()
        got = sim.lock.acquire(timeout=0.05)
        if _perf.on:
            _perf.lock_wait("state", time.perf_counter() - asked)
        try:
            info = sim.info()
        except RuntimeError:
            info = getattr(sim, "_cached_info", None) or {"run_id": sim.run_id, "status": sim.status, "error": sim.error}
        finally:
            if got:
                sim.lock.release()
        if self._is_local():
            # the room left for this PC's chase page: heard from lately (and on in the settings), and applied when a
            # speed target's governor is there to plan with it (uncapped, the model takes what it gets regardless).
            # A copy: info may be the cached dict other polls share
            try:
                seen = bool(sim.host_page_on())
                share = float((sim.settings.get("host_page") or {}).get("share", 0.85) or 0.85)
            except Exception:                     # noqa: BLE001
                seen, share = False, 0.85
            if self.headers.get('X-Chase-Open') == '1':
                info = dict(info, chase_vram=_stats.read()['vram'])
            info = dict(info, host_page={"seen": seen, "applied": seen and sim.gov is not None,
                                         "share": min(max(share, 0.6), 1.0)})
            try:
                from .engine import gpu_mode
                info["gpu_mode"] = gpu_mode()     # GPU usage: "max" or "balanced" (balanced while the chase page is open)
            except Exception:                     # noqa: BLE001
                pass
        if sim.stopping:
            info = dict(info, status="stopping", speed=0)
        return self._json(info)

    # ------------------------------------------------------------ chase mode's multiplayer (chase.py)
    @staticmethod
    def _chase_urls() -> list:
        port = _NET["port"]
        return [f"http://{a}:{port}/chase" for a in _NET["lan"]]

    def _chase_post(self, what: str, body: dict):
        from . import chase
        local = self._is_local()
        tok = self.headers.get("X-Chase-Token")
        try:
            if what in ("host", "tunnel") and not local:
                return self._error(403, "only the host's own PC switches hosting")
            if what == "host":
                if body.get("on") is False:
                    chase.tunnel(False)
                return self._json(dict(_players.call("host", body.get("on"), bool(body.get("new_code"))), urls=self._chase_urls()))
            if what == "tunnel":
                return self._json(chase.tunnel(bool(body.get("on")), _NET["port"], _players.call("enabled")))
            if what == "join":
                return self._json(_players.call("join", body, self._client_ip(), local))
            if what == "sync":
                started = time.perf_counter()
                reply = _players.call("sync", tok, body)
                ms = (time.perf_counter()-started)*1000
                reply["sync_ms"] = round(ms, 1)
                if not local and body.get("sky_load") in (1, 2):
                    _weather.slow(tok,int(body["sky_load"]))
                with _stats.lock:
                    _stats.sync += (ms-_stats.sync)*0.2
                return self._json(reply)
            if what == "decal":
                return self._json(_players.call("set_decal", tok, body))
            if what == "chat":
                return self._json(_players.call("chat", tok, body))
            if what == "role":
                return self._json(_players.call("role", tok, body))
            if what == "leave":
                return self._json(_players.call("leave", tok))
        except PermissionError as e:
            return self._error(403, str(e))
        return self._error(404, "unknown chase call")

    # ------------------------------------------------------------ phone remote (remote.py)
    @staticmethod
    def _remote_urls() -> list:
        port = _NET["port"]
        return [f"http://{a}:{port}/remote" for a in _NET["lan"]] or [f"http://127.0.0.1:{port}/remote"]

    def _remote_role(self):
        from . import remote
        return remote.role_of(self.headers.get("X-Remote-Token"))

    def _remote_get(self, what: str, q: dict):
        from . import remote
        role = self._remote_role()
        if role is None:
            return self._error(401, "sign in with a PIN")
        sim = APP.sim
        if what == "state":
            return self._json(dict(remote.summary(sim), role=role))
        if what == "image":
            try:
                d = self._run_dir(None)
                site = (q.get("site") or (sim.display_radar if sim is not None else "") or "").upper()
                if not site:
                    return self._error(404, "no radar")
                view = q.get("view", "storm")
                if view not in ("storm", "60", "150", "230"):
                    view = "storm"
                prod = q.get("product", "BR").upper()
                if prod not in ("BR", "BV", "CC", "ZDR"):
                    prod = "BR"
                px = max(400, min(int(q.get("px", 900)), 1400))
                return self._send(200, remote.picture(d, site, prod, view, (px, px)), "image/png")
            except Exception as e:
                return self._error(404, str(e))
        if what == "survey":
            try:
                s = self._survey_of(None)
            except Exception as e:
                return self._error(404, str(e))
            rows = [{k: v for k, v in r.items() if not k.startswith("_") and k != "path"} for r in s.rows]
            return self._json({"summary": s.summary(), "rows": rows})
        return self._error(404, "unknown")

    def _remote_post(self, what: str, body: dict):
        from . import remote
        if what == "login":
            try:
                return self._json(remote.login(str(body.get("pin", "")), self.client_address[0]))
            except PermissionError as e:
                return self._error(403, str(e))
        if what == "control":
            if self._remote_role() != "control":
                return self._error(403, "this needs the control PIN")
            sim = APP.sim
            if sim is None:
                return self._error(404, "no run")
            act = body.get("action")
            if act == "pause":
                sim.pause()
            elif act == "resume":
                sim.resume()
            elif act == "stop":
                threading.Thread(target=sim.stop, name="remote-stop", daemon=True).start()
            else:
                return self._error(400, "action is pause, resume or stop")
            log.info("phone remote (%s): %s", self.client_address[0], act)
            return self._json({"ok": True})
        return self._error(404, "unknown")

    @staticmethod
    def _run_dir(run_id):
        """A run's folder: run_id's, else the run on the map's, else the newest."""
        runs = PROJECT / "output" / "runs"
        if run_id:
            d = runs / Path(str(run_id)).name
            if not d.is_dir():
                raise ValueError(f"no run {run_id}")
            return d
        sim = APP.sim
        if sim is not None and getattr(sim, "run_dir", None) is not None and Path(sim.run_dir).is_dir():
            return Path(sim.run_dir)
        got = sorted(p for p in runs.glob("*") if p.is_dir())
        if not got:
            raise ValueError("no runs yet")
        return got[-1]

    # ------------------------------------------------------------ tornado list / damage survey
    def _survey_of(self, run_id):
        """survey.Survey of run ``run_id`` (its state.json), or of the run on the map (live) / the newest run."""
        from .survey import Survey
        sim = APP.sim
        if (not run_id or (sim is not None and run_id == sim.run_id)) and sim is not None and sim.engine is not None:
            got = sim.lock.acquire(timeout=5.0)
            try:
                state = sim.info()
            finally:
                if got:
                    sim.lock.release()
            return Survey(json.loads(json.dumps(state, default=_jsonable)))
        runs = PROJECT / "output" / "runs"
        d = runs / Path(run_id).name if run_id else (sorted(runs.glob("*"))[-1] if any(runs.glob("*")) else None)
        if d is None or not (d / "state.json").is_file():
            raise ValueError("that run has no saved state (state.json)")
        return Survey(json.loads((d / "state.json").read_text()))

    def _survey_json(self, run_id):
        try:
            s = self._survey_of(run_id)
        except Exception as e:
            return self._error(404, str(e))
        return self._json({"run_id": s.run_id, "summary": s.summary(), "rows": s.table()})

    def _survey_download(self, run_id, kind: str):
        try:
            s = self._survey_of(run_id)
        except Exception as e:
            return self._error(404, str(e))
        text, ext, ctype = {"kml": (s.kml, "kml", "application/vnd.google-earth.kml+xml"),
                            "csv": (s.csv, "csv", "text/csv"), "md": (s.markdown, "md", "text/markdown"),
                            "placefile": (lambda: s.placefile(refresh=0), "txt", "text/plain")}.get(kind, (None,) * 3)
        if text is None:
            return self._error(400, "kind is kml, csv, md or placefile")
        data = text().encode("utf-8")
        name = f"{s.run_id} {'damage survey' if kind in ('kml', 'placefile') else 'tornadoes'}.{ext}"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _airmass(self, body):
        return self._json(_airmass_map(body))

    def _setup_file(self, name: str):
        """A saved setup as a download (to send to someone)."""
        f = setups.file_path(name)
        data = f.read_bytes()
        plain = re.sub(r'[^A-Za-z0-9 ._()-]', "_", f.name)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition",
                         f"attachment; filename=\"{plain}\"; filename*=UTF-8''{urllib.parse.quote(f.name)}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _setups(self, action: str, body: dict):
        """Saved setups (setups.py): save, import a file someone sent, delete, show in Explorer."""
        try:
            if action == "save":
                return self._json(setups.save(str(body.get("name", "")), body.get("settings"), str(body.get("note", ""))))
            if action == "import":
                return self._json(setups.import_text(str(body.get("name", "")), str(body.get("text", ""))))
            if action == "delete":
                setups.delete(str(body.get("name", "")))
                return self._json({"ok": True})
            if action == "reveal":
                setups.reveal(str(body.get("name") or "") or None)
                return self._json({"ok": True})
        except LookupError:
            return self._error(404, "no such setup")
        except ValueError as exc:
            return self._error(400, str(exc))
        return self._error(404, "not found")

    def _frame(self, q):
        sim = APP.sim
        if sim is None:
            return self._error(404, "no run")
        i = int(q.get("i", -1))
        fr = _shown_frames(sim)
        if not fr:
            return self._error(404, "no frames yet")
        f = fr[i] if -len(fr) <= i < len(fr) else fr[-1]
        name = q.get("product", "cref")
        blob = f.products.get(name)
        if blob is None:
            return self._error(404, f"no product {name}")
        self._send(200, blob, "application/octet-stream", encoding="deflate")

    def _sst_preview(self, body):
        """The hurricane tab's SST map before a run: the procedural SST (hurricane.ProceduralSST) over the sea
        around the map centre, packed like a map product (one patch, ``step_km`` cells)."""
        from . import hurricane as hur
        proj = geo.Lambert(float(body.get("lat0", 35.0)), float(body.get("lon0", -97.0)))
        half = min(max(float(body.get("half_km", 1800.0)), 200.0), 3000.0) * 1000.0
        step = min(max(float(body.get("step_km", 10.0)), 4.0), 40.0) * 1000.0
        n = int(2 * half / step)
        c = (np.arange(n) + 0.5) * step - half
        X, Y = np.meshgrid(c, c)
        lat, lon = proj.inv(X, Y)
        sst = hur.ProceduralSST(int(body.get("seed", 1) or 1), float(body.get("offset", 0.0) or 0.0)).celsius(lat, lon)
        land = hur.land_mask()
        water = ~land(lat, lon) if land is not None else np.ones(X.shape, bool)
        scale, offset = products.CODECS["sst"][:2]
        codes = np.where(water, np.clip(np.rint(sst * scale + offset), 1, 255), 0).astype(np.uint8)
        meta = {"x0": -half, "y0": -half, "x1": half, "y1": half, "nx": n, "ny": n}
        blob = products.compress(products.pack_frame_product(0.0, "sst", [(meta, codes)]))
        self._send(200, blob, "application/octet-stream", encoding="deflate")

    def _volume(self, q):
        """The 3-D view's volume (volume.py) of the box x0, y0, x1, y1 (km) from the run's latest radar fields."""
        from . import volume
        sim = APP.sim
        if q.get("live") and sim is not None and sim.engine is not None:
            # the tornado view: the patches' state now, the finest grid wherever there is one, up to ztop
            try:
                box = [1000.0 * float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                ztop = min(18000.0, max(1000.0, 1000.0 * float(q.get("ztop", 6))))
            except (KeyError, ValueError):
                return self._error(400, "x0, y0, x1, y1 (km) needed")
            try:
                with sim.lock:
                    blob = volume.extract_live(sim.engine.patches + sim.engine.nest_patches(), box,
                                               q.get("field", "cloud"), ztop)
            except ValueError as exc:
                return self._error(400, str(exc))
            if blob is None:
                return self._error(404, "no storm patch in that box")
            return self._send(200, zlib.compress(blob, 1), "application/octet-stream", encoding="deflate")
        if q.get("t") not in (None, ""):
            # the replay: the snapshot nearest model time t (s)
            if sim is None:
                return self._error(404, "no run")
            try:
                box = [1000.0 * float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                blob, tt = volume.extract_past(sim.run_dir / "vol3d", float(q["t"]), box, q.get("field", "dbz"))
            except (KeyError, ValueError) as exc:
                return self._error(400, str(exc))
            if blob is None:
                return self._error(404, "no 3-D snapshot of that box then" if tt is not None
                                   else "no 3-D snapshots yet: they are saved with the radar frames")
            return self._send(200, zlib.compress(blob, 1), "application/octet-stream", encoding="deflate")
        vf = getattr(sim, "vol_fields", None) if sim is not None else None
        # a dynamic dryline's cumulus (sim.dryline_sky) are there before any storm is
        sky = getattr(sim, "dryline_sky", None) if (sim is not None and sim.engine is not None
                                                     and q.get("field", "dbz") == "cloud") else None
        # (the cloud needs no radar fields of its own: the grids now are enough -- after the GPU ran short, which a
        # zoom's change can bring, the fields were dropped until their next refresh, and chase mode's sky went empty)
        live_cloud = (sim is not None and sim.engine is not None and bool(sim.engine.patches)
                      and (q.get("field", "dbz") == "cloud" or q.get("far") == "1"))
        if not vf and not live_cloud and (sky is None or not sim._dynamic_drylines()):
            return self._error(404, "no storm fields yet: start a run (the 3-D view shows the latest model step)")
        fields, t = vf if vf else ({}, float(sim.engine.t))
        try:
            box = [1000.0 * float(q[k]) for k in ("x0", "y0", "x1", "y1")]
            since = float(q["since"]) if q.get("since") not in (None, "") else None
        except (KeyError, ValueError):
            return self._error(400, "x0, y0, x1, y1 (km) needed")
        live_sky = (q.get("field") == "cloud"
                      and (q.get("wind") == "1" or q.get("far") == "1"))
        remote_sky = live_sky and not self._is_local()
        tier = {"1": 1, "2": 2}.get(q.get("adaptive"), 0) if live_sky else 0
        stream_headers = {"X-Chase-Quality": str(tier)} if remote_sky else {}
        # the run-ahead buffer (runahead.py): the volume recorded at or before the display clock, its model time as
        # X-Model-Time (204 while that is the one chase mode has: since=)
        if sim.engine is not None and sim.ra_on():
            try:
                fq = q.get("field", "dbz")
                far_q = q.get("far") == "1"
                args = {"box": tuple(round(v / 1000.0, 3) for v in box), "field": fq, "wind": q.get("wind") == "1",
                        "far": far_q, "side": max(32, min(320, int(q.get("side", 256)))) if far_q else None,
                        "nz": max(8, min(volume.NZ, int(q.get("nz", 40)))) if far_q else None}
            except ValueError:
                return self._error(400, "side, nz: whole numbers")
            if tier:
                args["tier"] = tier
                if far_q:
                    args["side"] = min(args["side"], _quality(tier)["max_side"])
            key = ("vol",) + tuple(sorted((k, v) for k, v in args.items()))
            sim.tape.ask(key, "vol", args)
            display = sim.display_t()
            got = None if live_sky and display >= sim.engine.t - 1e-6 else sim.tape.at(key, display)
            if got is not None:
                t_e, blob = got
                hdr = {"X-Model-Time": f"{t_e:.3f}", **stream_headers}
                if since is not None and abs(t_e - since) < 1e-3:
                    return self._send(204, b"", "application/octet-stream", headers=hdr)
                if blob is None:
                    return self._error(404, "no storm patch in that box")
                return self._send(200, blob, "application/octet-stream", encoding="deflate", headers=hdr)
        # chase mode asks about once a second with the model time of the volume it has (since=): while the model
        # has not stepped on (paused, or one long step) it gets 204 without waiting for the run's lock
        eng = sim.engine
        if since is not None and eng is not None and abs(float(eng.t) - since) < 1e-3:
            return self._send(204, b"", "application/octet-stream", headers={"X-Model-Time": f"{float(eng.t):.3f}"})
        try:
            # chase mode's far cloud (far=1): a wide box on a coarse grid, no nests, no wind
            far = q.get("far") == "1"
            side = max(32, min(320, int(q.get("side", 256)))) if far else volume.MAX_SIDE
            nz = max(8, min(volume.NZ, int(q.get("nz", 40)))) if far else volume.NZ
        except ValueError:
            return self._error(400, "side, nz: whole numbers")
        if far and tier:
            side = min(side, _quality(tier)["max_side"])
        def build():
            start = time.perf_counter()
            wind = q.get("wind") == "1" and not far
            def encode(pair):
                current, grids = pair
                if far:
                    return volume.extract(current, box, "cloud", grids, max_side=side, nz=nz, insets=False, sky=cloud)
                if wind:
                    return volume.extract(current, box, q.get("field", "dbz"), grids, wind=True, t=t_now,
                                          drift=drift, sky=cloud, **_quality(tier))
                return volume.extract(current, box, q.get("field", "dbz"), grids, sky=cloud)
            with sim.lock:
                acquired = time.perf_counter()
                if live_sky and (APP.sim is not sim or sim.engine is not eng):
                    return None
                patches = ({p.id:p for p in sim.engine.patches + sim.engine.nest_patches()}
                           if sim.engine is not None else {})
                t_now = float(sim.engine.t) if sim.engine is not None else float(t)
                current = (getattr(sim, 'vol_fields', None) or ({}, t_now))[0] if live_sky else fields
                if q.get("field", "dbz") == "cloud" or far:
                    current = volume.live_grids(current, patches)
                drift = tuple(getattr(sim.env, "storm_motion", None) or (0.,0.)) if wind and sim.env is not None else None
                # A dynamic dryline callback reads live state, so keep that path serialized.
                cloud = sky
                if live_sky and sky is not None and not sim._dynamic_drylines():
                    cloud = None
                frozen = volume.chase_snapshot(current, patches, box, wind) if live_sky and cloud is None else None
                if frozen is None:
                    blob = encode((current, patches))
            released = time.perf_counter()
            if _perf.on:
                _perf.lock_wait("volume far" if far else "volume", acquired - start, released - acquired)
            if frozen is not None:
                blob = encode(frozen)
            encoded = time.perf_counter()
            payload = None if blob is None else zlib.compress(blob, 1)
            timings = {"wait": acquired-start, "lock": released-acquired, "sample": encoded-released,
                       "compress": time.perf_counter()-encoded}
            return t_now, payload, ", ".join(f"{k};dur={v*1000:.2f}" for k,v in timings.items())
        if live_sky:
            # Keep results short-lived, scoped to the run, model step, box and wire format.
            key = (sim.run_dir, id(sim), id(eng), float(eng.t) if eng is not None else t, tuple(box),
                   far, side, nz, tier, q.get("wind"))
            result = _weather.get(key, build)
            if result is None:
                return self._send(204, b"", "application/octet-stream")
            t_now, data, timing = result
            stream_headers["Server-Timing"] = timing
        else:
            t_now, data, timing = build()
        if data is None:
            return self._error(404, "no storm patch in that box")
        self._send(200, data, "application/octet-stream", encoding="deflate",
                   headers={"X-Model-Time": f"{t_now:.3f}", **stream_headers})

    def _chase_env(self, q):
        """Chase mode's Storm data page: the model's sounding numbers and hodograph at x, y (world m;
        chase.environment).  204: the run was busy, ask again."""
        from . import chase
        sim = APP.sim
        if (sim is None or sim.engine is None) and q.get("testdrive") == "1":
            out = chase.test_environment()
            return self._json(out) if out is not None else self._error(404, "no sounding")
        if sim is None or sim.engine is None:
            return self._error(404, "no run")
        try:
            x, y = float(q["x"]), float(q["y"])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except (KeyError, ValueError):
            return self._error(400, "x, y (world m)")
        out = chase.environment(sim, x, y)
        return self._json(out) if out is not None else self._send(204, b"")

    def _smoke(self, q):
        """The fires' smoke (smoke.Smoke.packet) at model time t (default: what is shown), 204 when the page has that
        picture (have = its time) or there is none.  demo=1: the test scene's."""
        try:
            have, t = float(q.get("have", -1.0)), float(q["t"]) if "t" in q else None
        except ValueError:
            return self._error(400, "have, t")
        if q.get("demo") == "1":
            from . import fire
            got = fire.demo_smoke()
        else:
            sim = APP.sim
            if sim is None or sim.engine is None:
                return self._error(404, "no run")
            if t is None and sim.ra_on():
                t = sim.display_t()
            f = sim.fire                               # (its album is only ever added to: no need to hold the run up)
            got = f.album.at(t) if f is not None else None
        if got is None or got[3] is None or abs(got[0] - have) < 1e-3:
            return self._send(204, b"")
        return self._send(200, zlib.compress(got[3], 1), "application/octet-stream", encoding="deflate")

    def _wild(self, q):
        """Winter mode's snow and visibility at x, y (world m) and the run's fires (winter.py, fire.py); v = the
        fire version the page has (its burnt map is sent only when it changed); t = model time (default: what is shown).
        demo=1: the made-up fire of chase mode's fire test scene, lit at x, y (no run needed)."""
        try:
            x, y, v = float(q.get("x", 0.0)), float(q.get("y", 0.0)), int(q.get("v", -1))
            t = float(q["t"]) if "t" in q else None
            if not all(math.isfinite(c) for c in (x, y, t or 0.0)):
                raise ValueError
        except ValueError:
            return self._error(400, "x, y (world m), v, t")
        if q.get("demo") == "1":
            from . import fire
            return self._json({"fire": fire.demo(x, y, time.monotonic(), v)})
        sim = APP.sim
        if sim is None or sim.engine is None:
            return self._error(404, "no run")
        if t is None and sim.ra_on():
            t = sim.display_t()
        if sim.winter is None and sim.fire is None:
            return self._json({})
        with sim.lock:
            got = sim.wild(x, y, v, t)
        return self._json(got)

    def _chase_air(self, q):
        """The model's wind, gust, temperature and dew point at chase mode's cars: p=x,y;x,y (world m); grid=1: and
        round the first, the model's 10 m wind on its finest grid (chase.air)."""
        from . import chase
        sim = APP.sim
        if sim is None or sim.engine is None:
            return self._error(404, "no run")
        try:
            pts = [tuple(float(v) for v in s.split(",")) for s in str(q.get("p", "")).split(";") if s.strip()]
            if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in pts):
                raise ValueError
        except ValueError:
            return self._error(400, "p=x,y;x,y (world m)")
        # the run-ahead buffer (runahead.py): chase mode's air poll is what says chase mode is open; with the buffer
        # on, the air recorded at or before the display clock, its wind taken where the car is now
        from . import runahead
        key = ("air", self.headers.get("X-Chase-Token") or self.client_address[0])
        probes = q.get("probes") == "1"            # the field probes' air (fieldprobes.js): recorded apart from the car's
        if probes:
            key += ("probes",)
        sim.tape.ask(key, "air", {"pts": pts[:chase.AIR_MAX], "grid": q.get("grid") == "1"})
        if sim.ra_on():
            got = sim.tape.at(key, sim.display_t())
            if probes:                             # (never the air of a time not shown yet)
                if got is None:
                    return self._send(204, b"")
                return self._json({"t": got[0], "air": runahead.probes_at(got[1], pts[:chase.AIR_MAX]), "dryline": None})
            if got is not None:
                a = runahead.air_at(got[1], pts[:chase.AIR_MAX])
                if a is not None:
                    return self._json({"t": got[0], "air": a, "dryline": got[1].get("dryline")})
        def _make_air():
            out_a = chase.air(sim, pts, grid=q.get("grid") == "1")
            try:
                near_a = sim.dryline_near(*pts[0]) if pts else None
            except Exception:
                near_a = None
            return {"t": float(sim.engine.t), "air": out_a, "dryline": near_a}

        # A short-lived, detached copy from a completed step. Never read a
        # moving nest after a lock timeout. Reuse only nearby single-car samples.
        who = self.headers.get("X-Chase-Token") or self.client_address[0]
        key = (who, q.get("grid") == "1")
        if not sim.lock.acquire(timeout=0.08):
            with _air_guard:
                prev = getattr(sim, "_chase_samples", {}).get(key)
            if (prev and len(pts)==1 and time.monotonic()-prev[0] < 1.5
                    and math.dist(pts[0],prev[1]) < 100):
                return self._json(dict(prev[2], stale=True, age_ms=round((time.monotonic()-prev[0])*1000)))
            return self._send(204,b"")
        try:
            if sim.engine is None:
                return self._send(204,b"")
            res = _make_air()
            if len(pts)==1:
                import copy
                snap = (time.monotonic(), pts[0], copy.deepcopy(res))
                with _air_guard:
                    if not hasattr(sim, "_chase_samples"):
                        sim._chase_samples = {}
                    cache = sim._chase_samples
                    if len(cache)>=64 and key not in cache:
                        del cache[next(iter(cache))]
                    cache[key] = snap
        finally:
            sim.lock.release()
        return self._json(res)

    # ------------------------------------------------------------ chase replays (chaserec.py)
    def _replay_info(self, path, q):
        from . import chaserec
        if path == "/api/replays":
            return self._json({"recordings": chaserec.list_recordings(PROJECT / "output" / "runs"),
                               "loaded": APP.replay.describe() if APP.replay is not None else None,
                               "run_active": _run_active()})
        rp = APP.replay
        if rp is not None and q.get("marks") == "1":       # its bookmarks (this path: who may read the replay reads them)
            return self._json(rp.marks())
        return self._json(rp.describe() if rp is not None else None)

    def _replay_post(self, path, body):
        from . import chaserec
        if path == "/api/replay/load":
            if not self._is_local():
                return self._error(403, "only the host's own PC loads a replay")
            if _run_active():
                return self._error(409, "a run is going: stop it first (a replay is played with no model running)")
            rid = str(body.get("id", ""))
            d = PROJECT / "output" / "runs" / rid
            if not rid or "/" in rid or "\\" in rid or ".." in rid or not d.is_dir():
                return self._error(404, "no such run")
            try:
                rp = chaserec.Replay(d)
            except FileNotFoundError as exc:
                return self._error(404, str(exc))
            with APP.lock:
                APP.replay = rp
                APP.changed = time.time()
            rp.control(speed=float(body.get("speed", 1.0) or 1.0), paused=bool(body.get("paused", False)),
                       seek=body.get("seek"))
            return self._json(rp.describe())
        if path == "/api/replay/unload":
            if not self._is_local():
                return self._error(403, "only the host's own PC unloads a replay")
            with APP.lock:
                APP.replay = None
                APP.changed = time.time()
            return self._json({"ok": True})
        if path == "/api/replay/control":
            rp = APP.replay
            if rp is None:
                return self._error(404, "no replay loaded")
            if not self._is_local():
                return self._error(403, "only the host controls the replay")
            try:
                return self._json(rp.control(speed=body.get("speed"), paused=body.get("paused"), seek=body.get("seek"),
                                             step=body.get("step"), loop=body.get("loop")))
            except (TypeError, ValueError) as exc:
                return self._error(400, str(exc))
        return self._error(404, "not found")

    def _replay_run_post(self, path, body):
        """The run's controls while a replay is loaded: speed, pause and stop act on the replay."""
        rp = APP.replay
        if path == "/api/run/speed":
            lim = float(body.get("limit", 0.0) or 0.0)
            return self._json(dict(rp.control(speed=lim if lim > 0 else rp.speed), ok=True))
        if path == "/api/run/realtime":
            return self._json(dict(rp.control(speed=1.0), ok=True))
        if path == "/api/run/pause":
            return self._json(dict(rp.control(paused=True), ok=True))
        if path in ("/api/run/resume", "/api/run/start"):
            return self._json(dict(rp.control(paused=False), ok=True))
        if path == "/api/run/stop":
            with APP.lock:
                APP.replay = None
                APP.changed = time.time()
            return self._json({"ok": True, "status": "stopped"})
        return self._error(409, "a chase replay is loaded: the model is not running")

    def _replay_get(self, path, q):
        """Chase mode's requests answered from the loaded replay (chaserec.Replay); _NOT_REPLAY for the rest."""
        rp = APP.replay
        if path == "/api/state":
            return self._json(rp.state())
        if path == "/api/pmw/targets":
            return self._json(rp.targets())
        if path == "/api/c/env":
            return self._json(rp.env())
        if path == "/api/c/damage":
            return self._error(404, "no run: a chase replay keeps no damage")
        if path == "/api/c/wild":
            return self._json({})                  # (a chase replay keeps no snow or fire)
        if path == "/api/c/smoke":
            return self._send(204, b"")
        if path == "/api/c/lightning":
            try:
                box = [float(q[k]) for k in ("x0", "y0", "x1", "y1")]
            except (KeyError, ValueError):
                return self._error(400, "x0, y0, x1, y1 (world km)")
            if q.get("feed") == "1":
                from . import flashes
                return self._json(flashes.FEED.poll((rp.run_id, rp.epoch), time.monotonic(), rp.flash_source, box))
            return self._json(rp.lightning(box))
        if path == "/api/c/air":
            try:
                pts = [tuple(float(v) for v in s.split(",")) for s in str(q.get("p", "")).split(";") if s.strip()]
                if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in pts):
                    raise ValueError
            except ValueError:
                return self._error(400, "p=x,y;x,y (world m)")
            return self._json(rp.air(pts, q.get("grid") == "1"))
        if path == "/api/frames":
            return self._json(rp.frame_list())
        if path in ("/api/frame", "/api/ppi"):
            try:
                i = int(q.get("i", -1))
            except ValueError:
                i = -1
            blob = (rp.frame_blob(i, product=q.get("product", "cref")) if path == "/api/frame"
                    else rp.frame_blob(i, icao=q.get("icao", ""), moment=q.get("moment", "REF")))
            if blob is None:
                return self._error(404, "not in this frame")
            return self._send(200, blob, "application/octet-stream", encoding="deflate")
        if path == "/api/volume/times":
            return self._json({"times": [int(t) for t, _ in rp.full if t <= rp.now() + 1e-6],
                               "ms0": rp.start_ms, "every": rp.meta.get("every")})
        if path == "/api/volume":
            from . import volume
            from .chaseperf import quality as _q
            try:
                box = [1000.0 * float(q[k]) for k in ("x0", "y0", "x1", "y1")]
                since = float(q["since"]) if q.get("since") not in (None, "") else None
                far = q.get("far") == "1"
                side = max(32, min(320, int(q.get("side", 256)))) if far else volume.MAX_SIDE
                nz = max(8, min(volume.NZ, int(q.get("nz", 40)))) if far else volume.NZ
                at = float(q["t"]) if q.get("t") not in (None, "") else None
            except (KeyError, ValueError):
                return self._error(400, "x0, y0, x1, y1 (km), side, nz")
            field = q.get("field", "cloud")
            if field != "cloud" and not far:
                return self._error(404, "a chase replay keeps the cloud only")
            tier = {"1": 1, "2": 2}.get(q.get("adaptive"), 0) if not self._is_local() else 0
            if far and tier:
                side = min(side, _q(tier)["max_side"])
            tv = rp.volume_time() if at is None else at
            hdr = {"X-Model-Time": f"{tv:.3f}"}
            if since is not None and abs(tv - since) < 1e-3:
                return self._send(204, b"", "application/octet-stream", headers=hdr)
            try:
                t_e, blob = rp.volume(box, "cloud", q.get("wind") == "1", far, side, nz, _q(tier) if not far else {},
                                      t=tv)
            except Exception as exc:              # noqa: BLE001
                log.exception("replay volume")
                return self._error(500, f"replay volume: {exc}")
            if blob is None:
                return self._error(404, "no storm patch in that box")
            return self._send(200, blob, "application/octet-stream", encoding="deflate",
                              headers={"X-Model-Time": f"{t_e:.3f}"})
        if path in ("/api/tornado/paths", "/api/run/tornado/aim", "/api/metars", "/api/metar"):
            return self._error(404, "not in a replay")
        return _NOT_REPLAY

    def _pmw(self, path, q):
        """The PMWeather addon's live feed (pmw.py): targets as JSON, or a frame around x, y (m; none: the tornado
        zoom, else a tornado, else a storm) with a storm box storm_km and a fine box fine_km a side.  since=t
        (model s): 204 until the model has moved on past t."""
        from . import pmw
        sim = APP.sim
        if sim is None or sim.engine is None:
            return self._error(404, "no run")
        if path == "/api/pmw/targets":
            if sim.ra_on():                       # (the run-ahead buffer: at the display clock, runahead.py)
                sim.tape.ask("targets", "targets", None)
                got = sim.tape.at("targets", sim.display_t())
                if got is not None:
                    return self._json(got[1])
            return self._json(_quick(sim, "targets", lambda: pmw.targets(sim)))
        try:
            since = float(q["since"]) if q.get("since") not in (None, "") else None
            cx = float(q["x"]) if q.get("x") not in (None, "") else None
            cy = float(q["y"]) if q.get("y") not in (None, "") else None
            storm_km = float(q.get("storm_km", 40))
            fine_km = float(q.get("fine_km", 3))
        except ValueError:
            return self._error(400, "x, y (m), storm_km, fine_km, since must be numbers")
        if since is not None and sim.engine.t <= since:
            return self._send(204, b"", "application/octet-stream")
        with sim.lock:
            blob = pmw.frame(sim, cx, cy, storm_km, fine_km, q.get("fine", "1") != "0", q.get("cloud", "1") != "0")
        if blob is None:
            return self._error(404, "no storm patch there")
        return self._send(200, zlib.compress(blob, 1), "application/octet-stream", encoding="deflate")

    def _tornado_paths(self, q=None):
        """A tornado zoom's track and its parcels' paths (tornado.py): x, y, z m triples per path; id= that zoom,
        else the first."""
        sim = APP.sim
        tz = getattr(sim.engine, "tornado", None) if sim is not None and sim.engine is not None else None
        if tz is not None and q and q.get("id") not in (None, ""):
            try:
                tz = next((z for z in sim.engine.zooms if z.id == int(q["id"])), tz)
            except ValueError:
                pass
        if tz is None:
            return self._error(404, "no tornado zoom: drag one on the map during a run")
        with sim.lock:
            d = tz.paths_json()
        return self._json(d)

    def _ppi(self, q):
        sim = APP.sim
        if sim is None:
            return self._error(404, "no run")
        fr = _shown_frames(sim)
        if not fr:
            return self._error(404, "no frames yet")
        i = int(q.get("i", -1))
        f = fr[i] if -len(fr) <= i < len(fr) else fr[-1]
        d = f.radars.get(q.get("icao", "").upper())
        if not d:
            return self._error(404, "radar not in this frame")
        blob = d.get(q.get("moment", "REF").upper())
        if blob is None:
            return self._error(404, "moment not available yet")
        self._send(200, blob, "application/octet-stream", encoding="deflate")

    # ------------------------------------------------------------ polling
    def _poll(self, rest):
        """The layout Iowa State's Level II server uses and GR2Analyst polls: grlevel2.cfg (one
        "Site:" line per radar), <SITE>/dir.list ("size name" per volume, oldest first) and the
        volumes, re-timed to when they were made (polling.py).  GET and HEAD, with Last-Modified,
        If-Modified-Since and Range (GR2Analyst downloads volumes incrementally), like a plain
        web server."""
        sim = APP.sim
        parts = [p for p in rest.split("/") if p]
        if not parts or parts[0].lower() == "grlevel2.cfg":
            # every WSR-88D and TDWR, as Iowa State lists them: GR2Analyst keeps the list it read
            # when the source was added, so radars added to a run later are on it already
            sites = {s["icao"] for s in APP.sites()} | set(rd.DOW_IDS)      # the DOWs, wherever they park
            if sim is not None:
                sites |= {r.icao for r in list(sim.radars)}
            body = "".join(f"Site: {s}\n" for s in sorted(sites)).encode()
            return self._send(200, body, "text/plain", modified=_STARTED)
        if parts[0].lower() == "warnings.txt" and len(parts) == 1:
            # automatic warnings (warnings_auto.py) in the polling feed's clock
            if sim is None or sim.engine is None:
                body = "Title: Atmos-WRF warnings" + chr(10) + "RefreshSeconds: 15" + chr(10)
            else:
                body = sim.warnings.placefile(sim.proj, sim.start_ms / 1000.0, sim.speed)
            return self._send(200, body.encode(), "text/plain")
        if parts[0].lower() == "metars.txt" and len(parts) == 1:
            # the simulated METARs (metars.py): wind barbs, temperature and dewpoint, the METAR on hover
            from . import metars
            host = self.headers.get("Host") or f"127.0.0.1:{_NET['port']}"
            icon = f"http://{host}/poll/metar-barbs.png"
            net = getattr(sim, "metars", None)
            # GR2Analyst names its screen's dots an inch and its radar's place in the request
            q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).items()}

            def number(name, default=None):
                try:
                    v = float(q[name])
                    return v if math.isfinite(v) else default
                except (KeyError, ValueError):
                    return default
            dpi = number("dpi", 96.0)
            size = metars.icon_size(dpi)
            if size != metars.ICON:
                icon = icon.replace(".png", f"-{size}.png")
            body = net.placefile(icon, dpi=dpi, frames=_poll_frames(sim, number("lat"), number("lon"))) if net is not None \
                else metars.empty_placefile(icon, dpi=dpi)
            return self._send(200, body.encode(), "text/plain")
        if parts[0].lower() == "survey.txt" and len(parts) == 1:
            # the damage survey (survey.py) of the run on the map, or the newest one: EF-coloured tracks, labels
            try:
                body = self._survey_of(None).placefile(refresh=60)
            except Exception:
                body = "Title: Atmos-WRF damage survey\nRefreshSeconds: 60\n"
            return self._send(200, body.encode(), "text/plain")
        m = re.fullmatch(r"metar-barbs(?:-(\d{2,3}))?\.png", parts[0].lower())
        if m and len(parts) == 1:
            from . import metars
            size = int(m[1] or metars.ICON)
            if metars.icon_size(size * 96.0 / metars.ICON) != size:
                return self._error(404, "no icons of that size")
            return self._send(200, metars.barb_sheet(size), "image/png", cache=True)
        m = re.fullmatch(r"(uhtrack|windtrack)(?:\.txt|-(\d{8}-\d{6})-(\d+)\.png)", parts[0].lower())
        if m and len(parts) == 1:
            return self._placefile(m[1]) if m[2] is None else self._swath_png(m[1], m[2], int(m[3]))
        site = parts[0].upper()
        if not rd.SITE_NAME.fullmatch(site):
            return self._error(404, "no such radar")
        run_dir = sim.run_dir if sim is not None else None
        if run_dir is None:
            runs = sorted((PROJECT / "output" / "runs").glob("*"))
            run_dir = runs[-1] if runs else None
        since = sim.dow_since.get(site, 0.0) if sim is not None else 0.0     # a DOW: its current deployment
        if len(parts) == 1 or parts[1].lower() == "dir.list":
            body, newest, n = polling.dir_list(run_dir, site, since)
            # never older than this server or the run, so a viewer holding a list from before
            # (another run) fetches it again
            modified = max(newest, _STARTED, APP.changed)
            if self._not_modified(modified):
                return None
            if (self.client_address[0], site) not in _POLLERS:
                _POLLERS.add((self.client_address[0], site))
                log.info("polling: %s asked for %s (%d volumes in %s; %s)", self.client_address[0], site, n,
                         run_dir.name if run_dir is not None else "no run", self.headers.get("User-Agent", "?"))
            return self._send(200, body, "text/plain", modified=modified)
        f, modified = polling.volume_file(run_dir, site, Path(parts[1]).name, since)
        if f is None:
            return self._error(404, "no such volume")
        if self._not_modified(modified):
            return None
        try:
            data = f.read_bytes()
        except OSError:                       # dropped off the list meanwhile
            return self._error(404, "no such volume")
        return self._send_range(data, modified)

    def _placefile(self, name: str):
        """/poll/uhtrack.txt, /poll/windtrack.txt: the run's run-max swath as a GR2Analyst /
        Supercell-Wx placefile (placefile.py), its image at a URL of its own for each update."""
        sim = APP.sim
        env = getattr(sim, "env", None)
        box = url = peak = None
        label = ""
        if sim is not None and env is not None:
            ver = sim.swath_version
            key = (sim.run_id, name, ver)
            with _SWATHS_LOCK:
                got = _SWATHS.get(key)
                if got is None:
                    got = placefile.image(sim.tracks, name, env.grid.dx)
                    if got is not None:
                        _SWATHS[key] = got
                        old = [k for k in _SWATHS if k[0] != sim.run_id]
                        old += sorted((k for k in _SWATHS if k[:2] == key[:2]), key=lambda k: k[2])[:-8]
                        for k in old:
                            del _SWATHS[k]
            if got is not None:
                box = got[1]
                host = self.headers.get("Host") or f"127.0.0.1:{_NET['port']}"
                url = f"http://{host}/poll/{name}-{sim.run_id}-{ver}.png"
            p = sim.uh_peaks[-1] if name == "uhtrack" and sim.uh_peaks else None
            if p is not None:
                peak = p
                from . import level2
                when = level2.utc(sim.start_ms + p["t"] * 1000.0).strftime("%H:%M:%S")     # before 1970 too
                label = (f"Run-max 2-5 km UH {p['value']:.0f} m2/s2 at +{int(p['t'] // 3600)}:"
                         f"{int(p['t'] // 60) % 60:02d} ({when}Z model time)")
        title = f"Atmos-WRF {'storm tracks (run-max UH)' if name == 'uhtrack' else 'wind swaths (run-max)'}" + (
            f" {sim.run_id}" if sim is not None else "")
        body = placefile.text(name, box, sim.proj if sim is not None else None, url, title, peak=peak, label=label)
        return self._send(200, body.encode(), "text/plain")

    def _swath_png(self, name: str, run: str, ver: int):
        with _SWATHS_LOCK:
            got = _SWATHS.get((run, name, ver))
        if got is None:
            return self._error(404, "no such swath image (a newer one is in the placefile)")
        return self._send(200, got[0], "image/png", cache=True)

    def _send_range(self, data: bytes, modified: float):
        """A file, or the part of it a "Range: bytes=a-b" header asks for (one range)."""
        size = len(data)
        m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", self.headers.get("Range") or "")
        if_range = self.headers.get("If-Range")
        if m and (m[1] or m[2]) and (not if_range or if_range == email.utils.formatdate(modified, usegmt=True)):
            if m[1]:
                a, b = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
            else:                                   # bytes=-n: the last n
                a, b = max(size - int(m[2]), 0), size - 1
            if a >= size or a > b:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            part = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            part = data
            self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(part)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Last-Modified", email.utils.formatdate(modified, usegmt=True))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(part)
        return None

    # ------------------------------------------------------------ POST
    def _library(self, action: str, body: dict):
        try:
            return self._json(_library_post(action, body))
        except LookupError:
            return self._error(404, "not found")
        except ValueError as exc:
            return self._error(400, str(exc))

    def do_HEAD(self):
        self.do_GET()               # _send leaves the body out

    def do_POST(self):
        return _perf.timed(self.path, self._post) if _perf.on else self._post()

    def _post(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        body = self._body()
        if self._foreign_page():
            return self._error(403, "sent by another website's page")
        if self._remote_refused(path):
            return None
        try:
            if path == "/api/update/restart":
                return self._update_restart(body)
            if path.startswith("/api/perf/"):
                return self._perf_post(path[len("/api/perf/"):], body)
            if path == "/api/sounding/load":
                from .sim import load_sounding, made_sounding
                spec = body.get("spec", {})
                if spec.get("file"):
                    p = Path(spec["file"])
                    if not p.is_absolute():
                        p = PROJECT / p
                    if not LIBRARY.allowed(p) or not p.is_file():
                        return self._error(404, "sounding not found")
                out = _sounding_payload(load_sounding(spec), south=bool(body.get("south")), centre=body,
                                       made=made_sounding(spec))
                text = p.read_text(errors="replace") if spec.get("file") else spec.get("text")
                if text and (why := snd.misread(text)):
                    out["warning"] = why
                return self._json(out)
            if path == "/api/sounding/parse":
                s = snd.parse_any(body.get("text", ""), body.get("title"))
                return self._json(_sounding_payload(s, centre=body))
            if path == "/api/sounding/fetch":
                # a balloon's or a forecast's sounding, kept with the imported ones (soundfetch.py)
                from . import soundfetch
                try:
                    out = soundfetch.fetch(body)
                    text = out.pop("text")
                    return self._json(dict(out, **LIBRARY.import_file("sounding", out["title"] + ".txt", text)))
                except (LookupError, ValueError) as exc:
                    return self._error(400, str(exc))
            if path == "/api/sounding/analytic":
                s = snd.weisman_klemp(theta_sfc=float(body.get("theta_sfc", 300)), qv0=float(body.get("qv0", 14)),
                                      shear_ms=float(body.get("shear", 35)),
                                      hodograph=body.get("hodograph", "quarter"))
                return self._json(_sounding_payload(s, made=True))
            if path == "/api/airmass":
                return self._airmass(body)
            if path == "/api/synoptic":
                w, t, extra = _synoptic_world(body)
                return self._json(dict(w.payload(t), **extra))
            if path == "/api/synoptic/sounding":
                w, t, extra = _synoptic_world(body)
                s = w.sounding(float(body["x"]) * 1000.0, float(body["y"]) * 1000.0, t)
                return self._json(dict(_sounding_payload(s.ice_capped(), south=w.proj.lat0 < 0.0, made=True), **extra))
            if path == "/api/hurricane/sst":
                return self._sst_preview(body)
            if path == "/api/share":
                # the feeds for other computers (share.py), as --lan
                SHARING.switch(bool(body.get("on")))
                return self._json(_poll_links())
            if path == "/api/gr2/sites":
                from . import gr2sites
                return self._json(gr2sites.install() if body.get("install") else gr2sites.status())
            if path.startswith("/api/r/"):
                return self._remote_post(path[len("/api/r/"):], body)
            if path.startswith("/api/c/"):
                return self._chase_post(path[len("/api/c/"):], body)
            if path == "/api/remote/config":
                from . import remote
                return self._json(dict(remote.update(body), urls=self._remote_urls()))
            if path == "/api/loop/make":
                # a radar loop (loops.py) in the background: its job id, then /api/loop/status
                from .loops import LOOPS, PRODUCTS
                d = self._run_dir(body.get("run"))
                prod = str(body.get("product", "BR")).upper()
                if prod not in PRODUCTS:
                    return self._error(400, f"product is one of {', '.join(PRODUCTS)}")
                pal = body.get("palette") or None
                if pal and not (Path(pal).suffix.lower() == ".pal" and LIBRARY.allowed(Path(pal))):
                    return self._error(400, "that color table is not in the viewer's library")
                size = body.get("size") or [1280, 720]
                job = LOOPS.start(run_dir=d, site=str(body["site"]).upper(), product=prod, tilt=float(body.get("tilt", 0.5)),
                                  first=body.get("first"), last=body.get("last"), box=body["box"], palette_path=pal,
                                  size=(max(320, min(int(size[0]), 3840)), max(240, min(int(size[1]), 2160))),
                                  frame_ms=max(40, min(int(body.get("frame_ms", 250)), 5000)),
                                  tracks=bool(body.get("tracks", True)))
                return self._json({"job": job})
            if path == "/api/gr2/dow":
                # a DOW's new parking spot into GR2Analyst's site table (one Windows prompt); restart GR2Analyst
                from . import gr2sites
                icao = str(body["icao"]).upper()
                sim = APP.sim
                # the truck's ground: the run's (the deployment may still be queued), its mast
                elev = (float(sim.sounding.zsfc) + 4.0 if sim is not None and getattr(sim, "sounding", None) is not None
                        else float(body.get("elev", 300.0)))
                return self._json(gr2sites.set_dow(icao, float(body["lat"]), float(body["lon"]), elev))
            if path.startswith("/api/library/"):
                return self._library(path[len("/api/library/"):], body)
            if path.startswith("/api/setups/"):
                return self._setups(path[len("/api/setups/"):], body)
            if path.startswith("/api/replay/"):
                return self._replay_post(path, body)
            if APP.replay is not None and path.startswith("/api/run/") and path != "/api/run/new":
                return self._replay_run_post(path, body)
            if path == "/api/run/new":
                sim = APP.new_run(body.get("settings", {}))
                if body.get("start", True):
                    sim.start()
                return self._json({"ok": True, "run_id": sim.run_id})
            sim = APP.sim
            if sim is None:
                return self._error(409, "no run; create one first")
            if path == "/api/run/brushes":
                with sim.lock:                   # between model steps: the patches' air changes
                    sim.settings["wind_brushes"] = list(body.get("brushes") or [])
                    sim._apply_boundaries()      # the air masses again, with the brushes' winds
                return self._json({"ok": True})
            if path == "/api/run/pockets":
                with sim.lock:
                    sim.settings["sounding_pockets"] = list(body.get("pockets") or [])
                    sim.set_pockets()            # the air masses again, with the pockets' air (balanced increments)
                return self._json({"ok": True})
            if path == "/api/run/fire_area":
                box = body.get("box")
                sim.settings["fire_area"] = [float(v) for v in box] if box else None
                return self._json({"ok": True})
            if path == "/api/run/start":
                sim.start()
                sim.resume()
            elif path == "/api/run/pause":
                sim.pause()
            elif path == "/api/run/resume":
                sim.resume()
            elif path == "/api/run/stop":
                if body.get("run_id") is not None and body["run_id"] != sim.run_id:
                    return self._error(409, "The active run changed. Refresh the run controls.")
                sim.request_stop()
                return self._json({"ok": True, "run_id": sim.run_id,
                                   "status": "stopping" if sim.stopping else sim.status})
            elif path == "/api/run/storm":
                sim.command("add_storm", **body)
            elif path == "/api/run/ignite":
                x, y = float(body["x"]), float(body["y"])
                if not math.isfinite(x + y):
                    raise ValueError("x, y (world m)")
                sim.command("ignite", x=x, y=y)
            elif path == "/api/run/cyclone":
                sim.command("add_cyclone", **body)
            elif path == "/api/run/cyclone/nest":
                sim.command("cyclone_nest", **body)
            elif path == "/api/run/radar":
                sim.command("add_radar", **body)
            elif path == "/api/run/radar/remove":
                sim.command("remove_radar", **body)
            elif path == "/api/run/zone":
                sim.command("add_zone", **body)
            elif path == "/api/run/zone/remove":
                sim.command("remove_zone", **body)
            elif path == "/api/run/patch/remove":
                sim.command("remove_patch", **body)
            elif path == "/api/run/patch/move":
                sim.command("move_patch", **body)
            elif path == "/api/run/patch/release":
                sim.command("release_patch", **body)
            elif path == "/api/run/nest/move":
                sim.command("move_nest", **body)
            elif path == "/api/run/nest/add":
                sim.command("add_nest", **body)
            elif path == "/api/run/tornado":
                sim.command("tornado_box", **body)
            elif path == "/api/run/tornado/move":         # a running zoom dragged: {"id": n, "x": km, "y": km}
                sim.command("tornado_move", **body)
            elif path == "/api/run/tornado/detail":
                sim.command("tornado_detail", **body)
            elif path == "/api/run/tornado/box":          # one zoom's box size by hand: {"id": n, "size_km": km}
                sim.command("tornado_box_size", **body)
            elif path == "/api/run/tornado/outer":        # one zoom's outer boxes by hand: {"id": n, "out": 1.5-3}
                sim.command("tornado_outer", **body)
            elif path == "/api/run/tornado/core":
                sim.command("tornado_core", **body)
            elif path == "/api/run/tornado/remove":
                sim.command("tornado_clear", **body)         # id: that zoom, else all of them
            elif path == "/api/run/tornado/auto":
                sim.command("auto_zoom", **body)
            elif path == "/api/run/storm_patches":
                sim.command("storm_patches", on=bool(body.get("on")))
            elif path == "/api/run/overlap":
                sim.command("overlap_nests", **body)
            elif path == "/api/run/speed_target":
                sim.command("speed_target", **body)
            elif path == "/api/run/profile":           # where the run's time goes (profiler.py): {"seconds": 60}
                sim.command("profile", seconds=float(body.get("seconds") or 60.0))
            elif path == "/api/run/run_ahead":         # the run-ahead buffer in chase mode: {"on": bool, "lead": s}
                sim.command("run_ahead", on=body.get("on"), lead=body.get("lead"))
            elif path == "/api/run/host_page":         # room for this PC's chase page: {"on": bool, "share": 0.6..1}
                sim.command("host_page", on=body.get("on"), share=body.get("share"))
            elif path == "/api/run/gpu":               # GPU usage: {"max": bool} (maximum unless this PC's chase page is open)
                sim.command("gpu", max=body.get("max"))
            elif path == "/api/run/realtime":          # real-time chase (dynamic time scaling): {"on": bool}
                sim.command("realtime", on=bool(body.get("on")), paced=body.get("paced"), fast=body.get("fast"))
            elif path == "/api/run/regrid":
                sim.command("regrid", **body)
            elif path == "/api/run/nudger":
                sim.command("nudger", **body)
            elif path == "/api/run/nudger/plan":
                sim.command("plan_nudger", **body)
            elif path == "/api/run/nudger/remove":
                sim.command("remove_nudger_plan", **body)
            elif path == "/api/run/boundary":
                sim.command("add_boundary", **body)
            elif path == "/api/run/boundary/update":
                sim.command("update_boundary", **body)
            elif path == "/api/run/boundary/remove":
                sim.command("remove_boundary", **body)
            elif path == "/api/run/low":
                sim.command("set_low", **body)
            elif path == "/api/run/auto":
                sim.command("set_auto", **body)
            elif path == "/api/run/speed":
                lim = max(0.0, float(body.get("limit", 0.0) or 0.0))
                sim.settings["speed_limit"] = lim
                sim._lim_reset = True
                sim.command("speed", limit=lim)
            elif path == "/api/run/refine":
                sim.command("radar_refine", **body)
            elif path == "/api/run/grid":
                sim.command("grid_motion", **body)
            elif path == "/api/run/display":
                sim.display_radar = body.get("icao")
            else:
                return self._error(404, "not found")
            return self._json({"ok": True})
        except Exception as exc:
            log.exception("POST %s", self.path)
            return self._error(500, f"{type(exc).__name__}: {exc}")


_SUITES = None


def _suites():
    global _SUITES
    if _SUITES is None:
        try:
            _SUITES = physics_suites(menu=True)
        except Exception:
            log.exception("ArWen physics suites unavailable")
            _SUITES = []
    return _SUITES


def _speeds() -> dict | None:
    """How fast each scheme and suite ran on a Mac's GPU (environment.mac_speeds); None where that is not what runs the model."""
    from . import backend
    from .environment import mac_speeds
    try:
        return mac_speeds() if backend.on_metal() else None
    except (OSError, ValueError, KeyError) as e:
        log.warning("no speeds for the physics menus: %s", e)
        return None


def _gpu_notice() -> dict:
    """The GPU fault that made the server restart, if it was recent."""
    import time as _time
    from .sim import GPU_FAULT_FILE
    try:
        d = json.loads(GPU_FAULT_FILE.read_text())
    except (OSError, ValueError):
        return {}
    if _time.time() - float(d.get("time", 0)) > 900:
        return {}
    now = " The model runs on the processor until the next start." if os.environ.get("ARHTMODELVIEWER_GPU_FAILED") == "1" else ""
    return {"notice": f"The viewer restarted after a GPU error ({d.get('error', '')}); "
                      f"run {d.get('run_id', '')} stopped at +{float(d.get('model_t', 0)) / 60:.0f} min." + now}


def _parent_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259              # STILL_ACTIVE


@lru_cache(maxsize=4)
def _map_gzip(lat, lon, stamp):
    """Reuse the encoded map for repeat viewers. The basemap file time invalidates the entry."""
    lines = geo.map_lines(geo.Lambert(lat, lon))
    return gzip.compress(json.dumps(lines, separators=(",", ":")).encode(), 3)


_GZ: dict = {}


def _static_gz(p, tag):
    """A text file gzipped once per version (``tag``): the chase page's scripts and landmarks are ~4 MB as text,
    under 1 MB so, and compressing them again for every player each time cost the server more than sending them."""
    hit = _GZ.get(p)
    if hit is None or hit[0] != tag:
        hit = _GZ[p] = (tag, gzip.compress(p.read_bytes(), 6))
    return hit[1]


# Updates without restarting by hand: the page's code is checked each time (no-cache: 3.4.4), and the server's own is
# checked here -- when its files have changed since it started, a reload of the page (Ctrl+F5) restarts it on them
# (app.js checkUpdate), at once when no run is going, else after asking.
_CODE_ROOT = Path(__file__).resolve().parent


def _code_stamp() -> tuple:
    n, latest = 0, 0.0
    for p in _CODE_ROOT.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        try:
            latest = max(latest, p.stat().st_mtime)
            n += 1
        except OSError:
            pass
    return n, round(latest, 3)


_CODE_AT_START = _code_stamp()


def _update_state() -> dict:
    """{"changed": the server's code is newer than this process, "busy": a run would end, "supervised": it can
    restart itself}."""
    sim = APP.sim
    busy = sim is not None and (sim.stopping or getattr(sim, "status", "none") not in ("stopped", "error", "none", "done"))
    return {"changed": _code_stamp() != _CODE_AT_START, "busy": bool(busy),
            "supervised": bool(os.environ.get("ARHTMODELVIEWER_SUPERVISED"))}


def _orphan_guard() -> None:
    """Exit when the supervisor is gone (window closed, process killed)."""
    import time as _time
    try:
        pid = int(os.environ.get("ARHTMODELVIEWER_PARENT", "0"))
    except ValueError:
        return
    if pid <= 0:
        return
    while True:
        _time.sleep(3.0)
        if not _parent_alive(pid):
            os._exit(0)


def _watchdog() -> None:
    """Under the supervisor: a run whose loop has not come round for 5 minutes
    is stuck inside the GPU; restart the server process."""
    import time as _time
    from .sim import GPU_FAULT_FILE, RESTART_CODE
    looks, last = 0, None                 # looks in a row that found the same old heartbeat: one alone is a computer back from sleep
    while True:
        _time.sleep(30.0)
        sim = APP.sim
        beat = None if sim is None or sim.status != "running" else getattr(sim, "heartbeat", None)
        if beat is None or _time.time() - beat < 300.0:
            looks = 0
            continue
        looks, last = looks + 1 if beat == last else 1, beat
        if looks < 3:
            continue
        log.error("run %s has not advanced for 5 minutes: restarting the server", sim.run_id)
        try:
            GPU_FAULT_FILE.write_text(json.dumps({"time": _time.time(), "run_id": sim.run_id,
                                                  "error": "the GPU engine stopped responding",
                                                  "model_t": getattr(sim.engine, "t", 0.0)}))
        except OSError:
            pass
        os._exit(RESTART_CODE)


def _library_post(action: str, body: dict):
    """Library folders, the computer scan and imported files (library.py)."""
    if action == "folder":
        if body.get("remove"):
            LIBRARY.remove_folder(str(body.get("path", "")))
            return LIBRARY.summary()
        LIBRARY.add_folder(str(body.get("path", "")), bool(body.get("recursive", True)))
        return LIBRARY.summary()
    if action == "browse":
        return {"path": pick_folder()}
    if action == "scan":
        if body.get("stop"):
            LIBRARY.stop()
        else:
            LIBRARY.scan_computer()
        return LIBRARY.summary()
    if action == "refresh":
        LIBRARY.refresh()
        return LIBRARY.summary()
    if action == "import":
        kind = body.get("kind", "")
        out = LIBRARY.import_file(kind, str(body.get("name", "imported")), str(body.get("text", "")))
        if kind == "palette":
            out["palette"] = palettes.parse_pal(str(body.get("text", "")))
        return out
    raise LookupError(action)


class _NoWind:
    """Environment stand-in for drawing air masses (their temperature and moisture only)."""
    u_ground = v_ground = z_h = np.zeros(1)


def _airmass_map(body: dict) -> dict:
    """Surface temperature (K) and moisture (fraction) anomalies of a list of
    boundaries on a coarse grid over the view, at model time t."""
    bs, ds = [], []
    for i, d in enumerate(body.get("boundaries") or []):
        try:
            b = boundaries.boundary_from_json(d)
        except Exception:
            continue
        ds.append(d)
        b.seed = int(d.get("seed", d.get("id", i + 1)) or i + 1)
        at = float(d.get("at", 0.0) or 0.0)
        if at:
            b.points = b.anchor(b.points, at)
        bs.append(b)
    nx = int(min(max(int(body.get("nx", 120)), 8), 300))
    ny = int(min(max(int(body.get("ny", 90)), 8), 300))
    x0, x1 = float(body.get("x0", -3e5)), float(body.get("x1", 3e5))
    y0, y1 = float(body.get("y0", -2e5)), float(body.get("y1", 2e5))
    t = float(body.get("t", 0.0))
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    out = {"nx": nx, "ny": ny, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "t": t}
    if not bs:
        out.update(dT=[], dq=[])
        return out
    if not any(b.vel for b in bs):
        # a setup's boundaries: joined where they meet, as the run will join them
        boundaries.join_at_lows(bs, 0.0, boundaries.low_motion(body.get("low")))
    am = boundaries.AirMasses(bs, _NoWind())
    m = am.maps(X, Y, t)
    out["dT"] = np.round(m["dT"], 2).ravel().tolist()
    out["dq"] = np.round(m["dq"], 3).ravel().tolist()
    out["fronts"] = [{"id": d.get("id"), "points": b.points_at(t).tolist(), "kind": b.kind, "side": b.side}
                     for d, b in zip(ds, bs)]
    return out


def _finite(o):
    """``o`` (plain JSON values) with every NaN and infinity as None."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_finite(v) for v in o]
    return None if isinstance(o, float) and not math.isfinite(o) else o


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class _Server(ThreadingHTTPServer):
    request_queue_size = 128
    # On Windows SO_REUSEADDR lets a second viewer bind the same port and share
    # its requests; bind exclusively so a second copy fails instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def server_bind(self):
        import socket
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


from .share import Sharing
SHARING = Sharing(_lan_addresses, lambda a: _Server((a, _NET["port"]), Handler), lambda got: _NET.update(lan=got))


def serve(port: int = 8830, open_browser: bool = True, lan: bool = False):
    """``lan``: listen on every network interface, so that other computers can poll the radars
    (only /poll/ answers them; Windows asks once whether Python may use the network)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url = f"http://127.0.0.1:{port}/"
    try:
        httpd = _Server(("0.0.0.0" if lan else "127.0.0.1", port), Handler)
    except OSError:
        print(f"Port {port} is already in use - the viewer is probably running already: {url}", flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        return
    _players.start()
    _NET["port"] = port
    _NET["lan"] = _lan_addresses() if lan else []
    SHARING.start(forced=lan)
    threading.Thread(target=_synoptic_bank_warmup, name="synoptic-bank", daemon=True).start()
    links = _poll_links()
    print(f"Atmos-WRF on {url}  (GR2Analyst polling: {links['local']})", flush=True)
    if lan:
        print("  other computers poll " + (" or ".join(links["lan"]) or f"http://<this PC's address>:{port}/poll/")
              + "  (the polling feed only)", flush=True)
    LIBRARY.refresh()            # soundings and color tables on this computer (background)
    if os.environ.get("ARHTMODELVIEWER_SUPERVISED") == "1":
        threading.Thread(target=_watchdog, name="arhtmodelviewer-watchdog", daemon=True).start()
        threading.Thread(target=_orphan_guard, name="arhtmodelviewer-orphan-guard", daemon=True).start()
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _perf.stop("server closed")
        _players.close()
        if APP.sim is not None:
            APP.sim.stop()

